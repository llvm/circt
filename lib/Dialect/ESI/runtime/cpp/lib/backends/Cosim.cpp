//===- Cosim.cpp - Connection to ESI simulation ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// DO NOT EDIT!
// This file is distributed as part of an ESI package. The source for this file
// should always be modified within CIRCT
// (lib/dialect/ESI/runtime/cpp/lib/backends/Cosim.cpp).
//
//===----------------------------------------------------------------------===//

#include "esi/backends/Cosim.h"
#include "esi/Engines.h"
#include "esi/Manifest.h"
#include "esi/Ports.h"
#include "esi/Services.h"
#include "esi/Utils.h"
#include "esi/backends/RpcClient.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <string_view>
#include <vector>

using namespace esi;
using namespace esi::services;
using namespace esi::backends::cosim;

namespace {

//===----------------------------------------------------------------------===//
// WriteCosimChannelPort
//===----------------------------------------------------------------------===//

/// Cosim client implementation of a write channel port. Applies the cosim
/// protocol's credit-based flow control: while the number of frames not yet
/// consumed by the simulation is at the in-flight limit, `tryWrite()` fails
/// and `write()` blocks. Frames sent before the simulation has connected its
/// end are held by the server, and count as in flight. The limit is
/// `ConnectOptions::bufferSize` (0 = unbounded) if specified, else
/// `defaultMaxInFlight`.
///
/// Implements callback mode with the RpcClient's equivalent
/// (`connectServerSender()`): the data fetch callback is called on the
/// RpcClient's transport thread whenever the channel is below its in-flight
/// limit (e.g. as the simulation consumes frames) and the application may have
/// data, and each message it returns is sent immediately. So, unlike the
/// default implementation, this needs no polling and never holds a message.
class WriteCosimChannelPort : public WriteChannelPort {
public:
  WriteCosimChannelPort(
      AcceleratorConnection &conn, RpcClient &client,
      const RpcClient::ChannelDesc &desc, const Type *type, std::string name,
      unsigned defaultMaxInFlight = RpcClient::DefaultToServerMaxInFlight)
      : WriteChannelPort(type), conn(conn), client(client), desc(desc),
        name(std::move(name)), defaultMaxInFlight(defaultMaxInFlight) {}
  ~WriteCosimChannelPort() { disconnect(); }

  using WriteChannelPort::connect;
  void connect(DataFetchCallback fetch, WriteErrorCallback onError,
               const ConnectOptions &options = {}) override {
    if (!fetch)
      throw std::invalid_argument(
          "WriteChannelPort::connect: null data fetch callback");
    if (!onError)
      throw std::invalid_argument(
          "WriteChannelPort::connect: null error callback");
    connectCallbackMode(options);
    // Held until `sender` is set, so a callback (which may run as soon as the
    // sender is registered) can't see the port connected without it.
    std::lock_guard<std::mutex> lock(callbackMutex);
    try {
      sender = client.connectServerSender(
          name,
          [this, fetch = std::move(
                     fetch)]() -> std::optional<std::vector<MessageData>> {
            std::unique_ptr<SegmentedMessageData> msg = fetch();
            if (!msg)
              return std::nullopt;
            return toFrames(*msg);
          },
          std::move(onError));
    } catch (...) {
      WriteChannelPort::disconnect();
      throw;
    }
    // Fetch the first message (if any) now.
    sender->notify();
  }

  void notifyAsyncDataAvailable() override {
    std::lock_guard<std::mutex> lock(callbackMutex);
    if (!sender)
      throw std::runtime_error(
          "Cannot call `notifyAsyncDataAvailable()` on a write channel which "
          "is not connected in callback mode.");
    sender->notify();
  }

  void disconnect() override {
    std::unique_ptr<RpcClient::WriteChannelConnection> oldSender;
    {
      std::lock_guard<std::mutex> lock(callbackMutex);
      oldSender = std::move(sender);
    }
    // Waits for a callback in progress on the transport thread to return,
    // unless it's calling this.
    if (oldSender)
      oldSender->disconnect();
    WriteChannelPort::disconnect();
  }

  void connectImpl(const ChannelPort::ConnectOptions &options) override {
    if (desc.dir != RpcClient::ChannelDirection::ToServer)
      throw std::runtime_error("Channel '" + name +
                               "' is not a to server channel");
    client.setToServerMaxInFlight(
        name, options.bufferSize.value_or(defaultMaxInFlight));
  }

protected:
  void traceWrite(const MessageData &data) {
    conn.getLogger().trace(
        [this,
         &data](std::string &subsystem, std::string &msg,
                std::unique_ptr<std::map<std::string, std::any>> &details) {
          subsystem = "cosim_write";
          msg = "Writing message to channel '" + name + "'";
          details = std::make_unique<std::map<std::string, std::any>>();
          (*details)["channel"] = name;
          (*details)["data_size"] = data.getSize();
          (*details)["message_data"] = data.toHex();
        });
  }

  void writeImpl(const MessageData &data) override {
    auto frames = getMessageFrames(data);
    for (const auto &frame : frames) {
      traceWrite(data);
      client.writeToServer(name, frame);
    }
  }
  bool tryWriteImpl(const MessageData &data) override {
    auto frames = getMessageFrames(data);
    // Admit the rest of a translated (windowed) message once its first frame
    // was, like the frames of a multi-frame message, so `tryWrite()` never
    // leaves part of a message waiting for a `flush()` which may not come.
    bool rest = translateMessages && translationBufferIdx > 0;
    if (!client.tryWriteToServer(name, frames, /*force=*/rest))
      return false;
    for (size_t i = 0; i < frames.size(); ++i)
      traceWrite(data);
    return true;
  }

private:
  /// Translate a message into the frames to send.
  std::vector<MessageData> toFrames(const SegmentedMessageData &msg) {
    MessageData scratch;
    const MessageData &data = msg.asMessageData(scratch);
    std::vector<MessageData> frames;
    if (translateMessages) {
      try {
        translateOutgoing(data);
      } catch (...) {
        translationBuffer.clear();
        throw;
      }
      std::vector<MessageData> translated;
      translated.swap(translationBuffer);
      for (const MessageData &frame : translated)
        for (MessageData &wireFrame :
             getMessageFrames(maybePadEmptyMessage(frame)))
          frames.push_back(std::move(wireFrame));
    } else {
      frames = getMessageFrames(maybePadEmptyMessage(data));
    }
    for (size_t i = 0; i < frames.size(); ++i)
      traceWrite(data);
    return frames;
  }

  AcceleratorConnection &conn;
  RpcClient &client;
  RpcClient::ChannelDesc desc;
  std::string name;
  unsigned defaultMaxInFlight;

  /// Protects `sender`.
  std::mutex callbackMutex;
  /// The callback mode connection, if any.
  std::unique_ptr<RpcClient::WriteChannelConnection> sender;
};

//===----------------------------------------------------------------------===//
// ReadCosimChannelPort
//===----------------------------------------------------------------------===//

/// Cosim client implementation of a read channel port. The wire transport
/// (see `CosimRpc`) delivers messages via callback, so this class just
/// forwards them to the registered `ReadChannelPort` consumer.
class ReadCosimChannelPort : public ReadChannelPort {
public:
  ReadCosimChannelPort(AcceleratorConnection &conn, RpcClient &client,
                       const RpcClient::ChannelDesc &desc, const Type *type,
                       std::string name)
      : ReadChannelPort(type), conn(conn), client(client), desc(desc),
        name(std::move(name)) {}

  ~ReadCosimChannelPort() = default;

  void connectImpl(const ChannelPort::ConnectOptions &options) override {
    if (desc.dir != RpcClient::ChannelDirection::ToClient)
      throw std::runtime_error("Channel '" + name +
                               "' is not a to client channel");

    // Connect to the channel and set up callback.
    connection = client.connectClientReceiver(
        name,
        [this](std::unique_ptr<SegmentedMessageData> &data) {
          // Add trace logging for the received message.
          conn.getLogger().trace(
              [this, &data](
                  std::string &subsystem, std::string &msg,
                  std::unique_ptr<std::map<std::string, std::any>> &details) {
                subsystem = "cosim_read";
                msg = "Received message from channel '" + name + "'";
                details = std::make_unique<std::map<std::string, std::any>>();
                MessageData flat = data->toMessageData();
                (*details)["channel"] = name;
                (*details)["data_size"] = flat.getSize();
                (*details)["message_data"] = flat.toHex();
              });

          bool consumed = invokeCallback(data);

          if (consumed) {
            // Log the message consumption.
            conn.getLogger().trace(
                [this](
                    std::string &subsystem, std::string &msg,
                    std::unique_ptr<std::map<std::string, std::any>> &details) {
                  subsystem = "cosim_read";
                  msg = "Message from channel '" + name + "' consumed";
                });
          }

          return consumed;
        },
        options.bufferSize.value_or(RpcClient::DefaultToClientMaxInFlight));
  }

  void disconnect() override {
    conn.getLogger().debug("cosim_read", "Disconnecting channel " + name);
    if (connection) {
      connection->disconnect();
      connection.reset();
    }
    ReadChannelPort::disconnect();
  }

private:
  AcceleratorConnection &conn;
  RpcClient &client;
  RpcClient::ChannelDesc desc;
  std::string name;
  std::unique_ptr<RpcClient::ReadChannelConnection> connection;
};

} // anonymous namespace

//===----------------------------------------------------------------------===//
// CosimAccelerator
//===----------------------------------------------------------------------===//

/// Parse the connection std::string and instantiate the accelerator. Support
/// the traditional 'host:port' syntax and a path to 'cosim.cfg' which is output
/// by the cosimulation when it starts (which is useful when it chooses its own
/// port).
std::unique_ptr<AcceleratorConnection>
CosimAccelerator::connect(Context &ctxt, std::string connectionString) {
  std::string portStr;
  std::string host = "localhost";

  size_t colon;
  if ((colon = connectionString.find(':')) != std::string::npos) {
    portStr = connectionString.substr(colon + 1);
    host = connectionString.substr(0, colon);
  } else if (connectionString.ends_with("cosim.cfg")) {
    std::ifstream cfg(connectionString);
    std::string line, key, value;

    while (getline(cfg, line))
      if ((colon = line.find(":")) != std::string::npos) {
        key = line.substr(0, colon);
        value = line.substr(colon + 1);
        if (key == "port")
          portStr = value;
        else if (key == "host")
          host = value;
      }

    if (portStr.size() == 0)
      throw std::runtime_error("port line not found in file");
  } else if (connectionString == "env") {
    char *hostEnv = getenv("ESI_COSIM_HOST");
    if (hostEnv)
      host = hostEnv;
    else
      host = "localhost";
    char *portEnv = getenv("ESI_COSIM_PORT");
    if (portEnv)
      portStr = portEnv;
    else
      throw std::runtime_error("ESI_COSIM_PORT environment variable not set");
  } else {
    throw std::runtime_error("Invalid connection std::string '" +
                             connectionString + "'");
  }
  uint16_t port = stoul(portStr);
  auto conn = make_unique<CosimAccelerator>(ctxt, host, port);

  // Using the MMIO manifest method is really only for internal debugging, so it
  // doesn't need to be part of the connection string.
  char *manifestMethod = getenv("ESI_COSIM_MANIFEST_MMIO");
  if (manifestMethod != nullptr)
    conn->setManifestMethod(ManifestMethod::MMIO);

  return conn;
}

/// Construct and connect to a cosim server.
CosimAccelerator::CosimAccelerator(Context &ctxt, std::string hostname,
                                   uint16_t port)
    : AcceleratorConnection(ctxt) {
  // Connect to the simulation.
  rpcClient = std::make_unique<RpcClient>(getLogger(), hostname, port);
}
CosimAccelerator::~CosimAccelerator() {
  disconnect();
  clearOwnedObjects();
  channels.clear();
}

namespace {
class CosimSysInfo : public SysInfo {
#pragma pack(push, 1)
  struct CycleInfo {
    uint64_t freq;
    uint64_t cycle;
  };
#pragma pack(pop)

public:
  CosimSysInfo(CosimAccelerator &conn, RpcClient *rpcClient)
      : SysInfo(conn), rpcClient(rpcClient) {
    // This is an optional interface; if the channels aren't present, we simply
    // report no cycle/frequency information.
    RpcClient::ChannelDesc argDesc, resultDesc;
    if (!rpcClient->getChannelDesc("__cosim_cycle_count.arg", argDesc) ||
        !rpcClient->getChannelDesc("__cosim_cycle_count.result", resultDesc))
      return;

    Context &ctxt = conn.getCtxt();
    const esi::Type *i1Type = getType(ctxt, new BitsType("i1", 1));
    const esi::Type *i64Type = getType(ctxt, new BitsType("i64", 64));
    const esi::Type *resultType =
        getType(ctxt, new StructType(resultDesc.type,
                                     {{"cycle", i64Type}, {"freq", i64Type}}));

    reqPort = std::make_unique<WriteCosimChannelPort>(
        conn, *rpcClient, argDesc, i1Type, "__cosim_cycle_count.arg");
    respPort = std::make_unique<ReadCosimChannelPort>(
        conn, *rpcClient, resultDesc, resultType, "__cosim_cycle_count.result");
    auto *bundleType =
        new BundleType("cosimCycleCount",
                       {{"arg", BundleType::Direction::To, i1Type},
                        {"result", BundleType::Direction::From, resultType}});
    func.reset(FuncService::Function::get(AppID("__cosim_cycle_count"),
                                          bundleType, *reqPort, *respPort));
    func->connect();
  }

  uint32_t getEsiVersion() const override { return rpcClient->getEsiVersion(); }
  std::optional<uint64_t> getCycleCount() const override {
    if (!func)
      return std::nullopt;
    return getCycleInfo().cycle;
  }
  std::optional<uint64_t> getCoreClockFrequency() const override {
    if (!func)
      return std::nullopt;
    return getCycleInfo().freq;
  }

  std::vector<uint8_t> getCompressedManifest() const override {
    return rpcClient->getCompressedManifest();
  }

private:
  const esi::Type *getType(Context &ctxt, esi::Type *type) {
    if (auto t = ctxt.getType(type->getID())) {
      delete type;
      return *t;
    }
    ctxt.registerType(type);
    return type;
  }

  RpcClient *rpcClient;
  std::unique_ptr<WriteCosimChannelPort> reqPort;
  std::unique_ptr<ReadCosimChannelPort> respPort;
  std::unique_ptr<FuncService::Function> func;

  CycleInfo getCycleInfo() const {
    MessageData arg({1}); // 1-bit trigger message
    std::future<MessageData> result = func->call(arg);
    result.wait();
    MessageData respMsg = result.get();
    return *respMsg.as<CycleInfo>();
  }
};
} // namespace

namespace {
class CosimMMIO : public MMIO {
public:
  CosimMMIO(CosimAccelerator &conn, Context &ctxt, const AppIDPath &idPath,
            RpcClient *rpcClient, const HWClientDetails &clients)
      : MMIO(conn, idPath, clients) {
    // We have to locate the channels ourselves since this service might be used
    // to retrieve the manifest.
    RpcClient::ChannelDesc cmdArg, cmdResp;
    if (!rpcClient->getChannelDesc("__cosim_mmio_read_write.arg", cmdArg) ||
        !rpcClient->getChannelDesc("__cosim_mmio_read_write.result", cmdResp))
      throw std::runtime_error("Could not find MMIO channels");

    const esi::Type *i64Type = getType(ctxt, new UIntType(cmdResp.type, 64));
    const esi::Type *cmdType = getType(
        ctxt, new StructType(cmdArg.type, {{"write", new BitsType("i1", 1)},
                                           {"offset", new UIntType("ui32", 32)},
                                           {"data", new BitsType("i64", 64)}}));

    // Get ports, create the function, then connect to it.
    cmdArgPort = std::make_unique<WriteCosimChannelPort>(
        conn, *rpcClient, cmdArg, cmdType, "__cosim_mmio_read_write.arg");
    cmdRespPort = std::make_unique<ReadCosimChannelPort>(
        conn, *rpcClient, cmdResp, i64Type, "__cosim_mmio_read_write.result");
    auto *bundleType = new BundleType(
        "cosimMMIO", {{"arg", BundleType::Direction::To, cmdType},
                      {"result", BundleType::Direction::From, i64Type}});
    cmdMMIO.reset(FuncService::Function::get(AppID("__cosim_mmio"), bundleType,
                                             *cmdArgPort, *cmdRespPort));
    cmdMMIO->connect();
  }

#pragma pack(push, 1)
  struct MMIOCmd {
    uint64_t data;
    uint32_t offset;
    bool write;
  };
#pragma pack(pop)

  // Call the read function and wait for a response.
  uint64_t read(uint32_t addr) const override {
    MMIOCmd cmd{.data = 0, .offset = addr, .write = false};
    auto arg = MessageData::from(cmd);
    std::lock_guard<std::mutex> g(mmioCmdLock);
    std::future<MessageData> result = cmdMMIO->call(arg);
    result.wait();
    uint64_t ret = *result.get().as<uint64_t>();
    conn.getLogger().trace(
        [addr, ret](std::string &subsystem, std::string &msg,
                    std::unique_ptr<std::map<std::string, std::any>> &details) {
          subsystem = "cosim_mmio";
          msg = "MMIO[0x" + toHex(addr) + "] = 0x" + toHex(ret);
        });
    return ret;
  }

  void write(uint32_t addr, uint64_t data) override {
    conn.getLogger().trace(
        [addr,
         data](std::string &subsystem, std::string &msg,
               std::unique_ptr<std::map<std::string, std::any>> &details) {
          subsystem = "cosim_mmio";
          msg = "MMIO[0x" + toHex(addr) + "] <- 0x" + toHex(data);
        });
    MMIOCmd cmd{.data = data, .offset = addr, .write = true};
    auto arg = MessageData::from(cmd);
    std::lock_guard<std::mutex> g(mmioCmdLock);
    std::future<MessageData> result = cmdMMIO->call(arg);
    result.wait();
  }

private:
  const esi::Type *getType(Context &ctxt, esi::Type *type) {
    if (auto t = ctxt.getType(type->getID())) {
      delete type;
      return *t;
    }
    ctxt.registerType(type);
    return type;
  }
  std::unique_ptr<WriteCosimChannelPort> cmdArgPort;
  std::unique_ptr<ReadCosimChannelPort> cmdRespPort;
  std::unique_ptr<FuncService::Function> cmdMMIO;
};

#pragma pack(push, 1)
struct HostMemReadReq {
  uint8_t tag;
  uint32_t length;
  uint64_t address;
};

using HostMemWriteResp = uint8_t;
#pragma pack(pop)

// ESI lowers a parallel-window frame MSB-first (the first-declared field
// occupies the highest bits) into a little-endian byte buffer; array elements
// are packed least-index-first (element[0] in the low bits). The sub-byte
// `last` / `data_size` fields make these frames bit-packed and not
// byte-aligned, so -- to stay ABI-portable across toolchains (bit-field and
// sub-byte `#pragma pack` layout is not guaranteed under MSVC) -- each frame is
// a plain byte array whose bits are assembled/extracted explicitly with these
// helpers. `bitOff` counts from the LSB (bit 0 of byte 0).
void putBits(uint8_t *buf, size_t bitOff, size_t width, uint64_t val) {
  for (size_t i = 0; i < width; ++i)
    if ((val >> i) & 1ULL)
      buf[(bitOff + i) >> 3] |= static_cast<uint8_t>(1u << ((bitOff + i) & 7));
}
uint64_t getBits(const uint8_t *buf, size_t bitOff, size_t width) {
  uint64_t val = 0;
  for (size_t i = 0; i < width; ++i)
    if (buf[(bitOff + i) >> 3] & (1u << ((bitOff + i) & 7)))
      val |= (1ULL << i);
  return val;
}

const StructType &getHostMemPayload(const Type *type,
                                    std::string_view direction) {
  auto *payload = getUnwrappedAs<StructType>(type);
  if (!payload)
    throw std::runtime_error(
        std::format("Invalid HostMem {} channel layout", direction));
  return *payload;
}

size_t getHostMemDataBytes(const StructType &payload,
                           std::string_view direction) {
  const auto &fields = payload.getFields();
  auto data = std::find_if(fields.begin(), fields.end(), [](const auto &field) {
    return field.first == "data";
  });
  if (data == fields.end() ||
      !dynamic_cast<const BitVectorType *>(data->second))
    throw std::runtime_error(
        std::format("Invalid HostMem {} field: data", direction));
  auto width = data->second->getBitWidth();
  if (width < 8 || !std::has_single_bit(static_cast<uint64_t>(width)))
    throw std::runtime_error(std::format(
        "HostMem {} width must be a power of two and at least 8", direction));
  return width / 8;
}

void validateHostMemFields(
    const StructType &payload,
    std::initializer_list<std::pair<std::string_view, size_t>> expected,
    std::string_view direction) {
  if (payload.getFields().size() != expected.size())
    throw std::runtime_error(
        std::format("Invalid HostMem {} channel layout", direction));
  auto field = payload.getFields().begin();
  for (auto [name, width] : expected) {
    if (field->first != name ||
        (!dynamic_cast<const BitVectorType *>(field->second) &&
         !(width == 0 && dynamic_cast<const VoidType *>(field->second))) ||
        field->second->getBitWidth() != static_cast<std::ptrdiff_t>(width))
      throw std::runtime_error(
          std::format("Invalid HostMem {} field: {}", direction, field->first));
    ++field;
  }
}

// The device accesses host memory the way a real DMA engine's reads and writes
// land in a host's memory system: as a sequence of naturally aligned accesses,
// each as large as possible (up to 64 bits) and each atomic. An access to an
// unaligned address grows until it reaches 8-byte alignment, continues 64 bits
// at a time, then shrinks for the tail. For example, 3 bytes at an even address
// are a 16-bit access followed by an 8-bit one, while at an odd address they're
// an 8-bit access followed by a 16-bit one. So a host thread using atomic
// accesses never sees a device access to an aligned word only partly done, nor
// does the device see a host access to one only partly done.

// A wide access is only usable if it's a single hardware access that moves a
// little-endian value (as getBits()/putBits() use) to or from memory unchanged:
// a little-endian host, a lock-free atomic_ref, and no alignment stricter than
// natural.
template <typename T>
static constexpr bool isSingleHostMemAccess =
    std::endian::native == std::endian::little &&
    std::atomic_ref<T>::is_always_lock_free &&
    std::atomic_ref<T>::required_alignment == sizeof(T);
// The largest access size usable along with every smaller one.
static constexpr size_t maxHostMemAccessBytes =
    !isSingleHostMemAccess<uint16_t>   ? 1
    : !isSingleHostMemAccess<uint32_t> ? 2
    : !isSingleHostMemAccess<uint64_t> ? 4
                                       : 8;

// The size of the next access to `ptr`, with `remaining` bytes left to access.
size_t hostMemAccessBytes(const uint8_t *ptr, size_t remaining) {
  // The alignment, capped at the maximum, is the address's lowest set bit.
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  size_t align = size_t{1} << std::countr_zero(addr | maxHostMemAccessBytes);
  return std::bit_floor(std::min(remaining, align));
}

template <typename T>
uint64_t atomicLoad(const uint8_t *src) {
  // atomic_ref<const T> is C++26; the load doesn't modify the object.
  return std::atomic_ref<T>(*reinterpret_cast<T *>(const_cast<uint8_t *>(src)))
      .load(std::memory_order_acquire);
}
// Load a `bytes`-byte value with one access, as chosen by hostMemAccessBytes().
uint64_t loadHostMem(const uint8_t *src, size_t bytes) {
  switch (bytes) {
  case 8:
    return atomicLoad<uint64_t>(src);
  case 4:
    return atomicLoad<uint32_t>(src);
  case 2:
    return atomicLoad<uint16_t>(src);
  default:
    return atomicLoad<uint8_t>(src);
  }
}
// Load `n` bytes from `src` into `dst`, as hostMemAccessBytes() splits them.
// The split covers the whole range, so a read response which spans several
// bus beats still loads each aligned word whole.
void loadFromHostMem(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n;) {
    size_t chunk = hostMemAccessBytes(src + i, n - i);
    uint64_t val = loadHostMem(src + i, chunk);
    for (size_t b = 0; b < chunk; ++b)
      dst[i + b] = static_cast<uint8_t>(val >> (8 * b));
    i += chunk;
  }
}

template <typename T>
void atomicStore(uint8_t *dst, uint64_t val) {
  std::atomic_ref<T>(*reinterpret_cast<T *>(dst))
      .store(static_cast<T>(val), std::memory_order_release);
}
// Store a `bytes`-byte value with one access, as chosen by
// hostMemAccessBytes().
void storeHostMem(uint8_t *dst, size_t bytes, uint64_t val) {
  switch (bytes) {
  case 8:
    return atomicStore<uint64_t>(dst, val);
  case 4:
    return atomicStore<uint32_t>(dst, val);
  case 2:
    return atomicStore<uint16_t>(dst, val);
  default:
    return atomicStore<uint8_t>(dst, val);
  }
}

// One read response beat, packed MSB-first: tag | data | last. The data starts
// at bit 1, and unused bytes in a partial final beat are zero-filled.
class HostMemReadRespFrame {
public:
  HostMemReadRespFrame(uint8_t tag, const uint8_t *data, size_t validBytes,
                       size_t wordBytes, bool last)
      : bytes(wordBytes + 2, 0) {
    putBits(bytes.data(), 0, 1, last);
    for (size_t i = 0; i < validBytes; ++i)
      putBits(bytes.data(), 1 + i * 8, 8, data[i]);
    putBits(bytes.data(), 1 + wordBytes * 8, 8, tag);
  }

  MessageData toMessage() const {
    return MessageData(bytes.data(), bytes.size());
  }

private:
  std::vector<uint8_t> bytes;
};

// Write-request frame: one bus beat of a burst write. The upstream write
// request is packed MSB-first: address | tag | data | data_size | last.
// `data_size` holds (valid_bytes - 1), with log2(bus bytes) bits.
// The data width is discovered from the advertised channel type.
class HostMemWriteReqFrame {
public:
  HostMemWriteReqFrame(const uint8_t *raw, size_t dataBytes, size_t sizeWidth)
      : bytes(raw), sizeWidth(sizeWidth), dataOff(1 + sizeWidth),
        tagOff(dataOff + dataBytes * 8), addrOff(tagOff + 8) {}

  uint64_t address() const { return getBits(bytes, addrOff, 64); }
  uint8_t tag() const { return getBits(bytes, tagOff, 8); }
  // Number of valid data bytes in this beat (data_size holds valid_bytes - 1).
  size_t validBytes() const { return getBits(bytes, 1, sizeWidth) + 1; }
  bool last() const { return getBits(bytes, 0, 1) != 0; }

  // Store the valid data bytes at `dst`, as hostMemAccessBytes() splits them.
  void storeTo(uint8_t *dst) const {
    size_t n = validBytes();
    for (size_t i = 0; i < n;) {
      size_t chunk = hostMemAccessBytes(dst + i, n - i);
      storeHostMem(dst + i, chunk, getBits(bytes, dataOff + 8 * i, 8 * chunk));
      i += chunk;
    }
  }

private:
  const uint8_t *bytes;
  size_t sizeWidth, dataOff, tagOff, addrOff;
};

// PCIe caps a single memory read request at the Max_Read_Request_Size, whose
// largest encoding (PCIe Gen 4 and earlier) is 4096 bytes, but root ports often
// negotiate a smaller limit. Model a conservative 64-double-word (256-byte) cap
// here, raised to one beat if the configured cosim word is larger.
static constexpr uint32_t kPcieMaxReadRequestBytes = 64 * 4;

class CosimHostMem : public HostMem {
public:
  CosimHostMem(AcceleratorConnection &acc, Context &ctxt, RpcClient *rpcClient)
      : HostMem(acc), acc(acc), ctxt(ctxt), rpcClient(rpcClient) {}

  void start() override {
    // We have to locate the channels ourselves since this service might be used
    // to retrieve the manifest.

    if (writeRespPort)
      return;

    RpcClient::ChannelDesc writeArg, writeResp;
    if (!rpcClient->getChannelDesc("__cosim_hostmem_write.arg", writeArg) ||
        !rpcClient->getChannelDesc("__cosim_hostmem_write.result", writeResp))
      throw std::runtime_error("Could not find HostMem write channels");

    RpcClient::ChannelDesc readArg, readResp;
    if (!rpcClient->getChannelDesc("__cosim_hostmem_read_req.data", readArg) ||
        !rpcClient->getChannelDesc("__cosim_hostmem_read_resp.data", readResp))
      throw std::runtime_error("Could not find HostMem read channels");

    // HostMem may be started before the caller has parsed the manifest.
    if (!ctxt.getType(writeArg.type) || !ctxt.getType(readResp.type))
      Manifest manifest(ctxt, acc.getService<SysInfo>()->getJsonManifest());
    auto channelType = [this](const RpcClient::ChannelDesc &desc) {
      auto type = ctxt.getType(desc.type);
      if (!type)
        throw std::runtime_error("HostMem channel type not in manifest: " +
                                 desc.type);
      return *type;
    };
    const esi::Type *writeReqType = channelType(writeArg);
    const auto &writePayload = getHostMemPayload(writeReqType, "write");
    writeDataBytes = getHostMemDataBytes(writePayload, "write");
    writeSizeWidth = std::countr_zero(writeDataBytes);
    validateHostMemFields(writePayload,
                          {{"address", 64},
                           {"tag", 8},
                           {"data", writeDataBytes * 8},
                           {"data_size", writeSizeWidth},
                           {"last", 1}},
                          "write");
    writeFrameBytes =
        (64 + 8 + writeDataBytes * 8 + writeSizeWidth + 1 + 7) / 8;

    // Setup the read side callback.
    const esi::Type *readRespType = channelType(readResp);
    const auto &readPayload = getHostMemPayload(readRespType, "read");
    readDataBytes = getHostMemDataBytes(readPayload, "read");
    validateHostMemFields(
        readPayload, {{"tag", 8}, {"data", readDataBytes * 8}, {"last", 1}},
        "read");
    const esi::Type *readReqType = channelType(readArg);

    // Get ports. Unfortunately, we can't model this as a callback since there
    // will sometimes be multiple responses per request. Like PCIe read
    // completions, responses are not flow controlled: the requester must
    // already have room for them, so give them no in-flight limit.
    readRespPort = std::make_unique<WriteCosimChannelPort>(
        conn, *rpcClient, readResp, readRespType,
        "__cosim_hostmem_read_resp.data", /*defaultMaxInFlight=*/0);
    readRespPort->connect();
    readReqPort = std::make_unique<ReadCosimChannelPort>(
        conn, *rpcClient, readArg, readReqType,
        "__cosim_hostmem_read_req.data");
    readReqPort->connect(
        [this](const MessageData &req) { return serviceRead(req); });

    // Setup the write side callback.
    const esi::Type *writeRespType = channelType(writeResp);

    // Get ports, create the function, then connect to it. Write completions
    // are unbounded for the same reason as read responses.
    writeRespPort = std::make_unique<WriteCosimChannelPort>(
        conn, *rpcClient, writeResp, writeRespType,
        "__cosim_hostmem_write.result", /*defaultMaxInFlight=*/0);
    writeReqPort = std::make_unique<ReadCosimChannelPort>(
        conn, *rpcClient, writeArg, writeReqType, "__cosim_hostmem_write.arg");
    auto *bundleType = new BundleType(
        "cosimHostMem",
        {{"arg", BundleType::Direction::To, writeReqType},
         {"result", BundleType::Direction::From, writeRespType}});
    write.reset(CallService::Callback::get(acc, AppID("__cosim_hostmem_write"),
                                           bundleType, *writeRespPort,
                                           *writeReqPort));
    write->connect([this](const MessageData &req) { return serviceWrite(req); },
                   true);
  }

  // Service the read request as a callback. Simply reads the data from the
  // location specified. TODO: check that the memory has been mapped.
  bool serviceRead(const MessageData &reqBytes) {
    const HostMemReadReq *req = reqBytes.as<HostMemReadReq>();
    acc.getLogger().trace(
        [&](std::string &subsystem, std::string &msg,
            std::unique_ptr<std::map<std::string, std::any>> &details) {
          subsystem = "hostmem";
          msg = "Read request: addr=0x" + toHex(req->address) +
                " len=" + std::to_string(req->length) +
                " tag=" + std::to_string(req->tag);
        });
    // Load the whole request before splitting it into beats, so the beat
    // boundaries don't split any aligned word's load.
    std::vector<uint8_t> data(req->length);
    loadFromHostMem(data.data(),
                    reinterpret_cast<const uint8_t *>(req->address),
                    data.size());
    // Send one response per bus word. Zero-length reads (e.g. void / zero-width
    // types) indicates a bug in the hardware and we log an error, but we still
    // send a single response.
    size_t numDataResps =
        req->length == 0 ? 0 : 1 + (req->length - 1) / readDataBytes;
    if (numDataResps == 0)
      acc.getLogger().error(
          "hostmem",
          std::format("Read request with length=0 from addr=0x{} tag={}. "
                      "Reads of length 0 are not valid and indicate a bug "
                      "in the requester.",
                      toHex(req->address), req->tag));
    size_t maxReadBytes =
        std::max<size_t>(kPcieMaxReadRequestBytes, readDataBytes);
    if (req->length > maxReadBytes)
      acc.getLogger().error(
          "hostmem",
          std::format("Read request length={} from addr=0x{} tag={} exceeds "
                      "the cosim maximum read request size ({} bytes). The "
                      "requester must split reads larger than this into "
                      "multiple requests.",
                      req->length, toHex(req->address), req->tag,
                      maxReadBytes));
    size_t numResps = std::max<size_t>(numDataResps, 1);
    for (size_t i = 0; i < numResps; ++i) {
      size_t offset = i * readDataBytes;
      size_t validBytes = std::min<size_t>(req->length - offset, readDataBytes);
      bool last = i + 1 == numResps;
      HostMemReadRespFrame frame(req->tag,
                                 validBytes ? data.data() + offset : nullptr,
                                 validBytes, readDataBytes, last);
      acc.getLogger().trace(
          [&](std::string &subsystem, std::string &msg,
              std::unique_ptr<std::map<std::string, std::any>> &details) {
            subsystem = "HostMem";
            msg = std::format("Read result: valid_bytes={} tag={} last={:d}",
                              validBytes, req->tag, last);
          });
      readRespPort->write(frame.toMessage());
    }
    return true;
  }

  // Service a write request as a callback. Simply write the data to the
  // location specified. TODO: check that the memory has been mapped.
  MessageData serviceWrite(const MessageData &reqBytes) {
    if (reqBytes.getSize() != writeFrameBytes)
      throw std::runtime_error("HostMem write frame size mismatch. Size is " +
                               std::to_string(reqBytes.getSize()) +
                               ", expected " + std::to_string(writeFrameBytes) +
                               ".");
    HostMemWriteReqFrame req(reqBytes.getBytes(), writeDataBytes,
                             writeSizeWidth);
    acc.getLogger().trace(
        [&](std::string &subsystem, std::string &msg,
            std::unique_ptr<std::map<std::string, std::any>> &details) {
          subsystem = "hostmem";
          msg = "Write request: addr=0x" + toHex(req.address()) +
                " valid_bytes=" + std::to_string(req.validBytes()) +
                " tag=" + std::to_string(req.tag()) +
                " last=" + std::to_string(req.last());
        });
    req.storeTo(reinterpret_cast<uint8_t *>(req.address()));
    HostMemWriteResp resp = req.tag();
    return MessageData::from(resp);
  }

  struct CosimHostMemRegion : public HostMemRegion {
    CosimHostMemRegion(std::size_t size) : ptr(malloc(size)), size(size) {
      if (ptr)
        memset(ptr, 0xFF, size);
    }
    virtual ~CosimHostMemRegion() { free(ptr); }
    virtual void *getPtr() const override { return ptr; }
    virtual std::size_t getSize() const override { return size; }

  private:
    void *ptr;
    std::size_t size;
  };

  virtual std::unique_ptr<HostMemRegion>
  allocate(std::size_t size, HostMem::Options opts) const override {
    if (size == 0)
      return nullptr;
    std::unique_ptr<HostMemRegion> ret(new (std::nothrow)
                                           CosimHostMemRegion(size));
    if (!ret || !ret->getPtr())
      return nullptr;
    acc.getLogger().debug(
        [&](std::string &subsystem, std::string &msg,
            std::unique_ptr<std::map<std::string, std::any>> &details) {
          subsystem = "HostMem";
          msg = "Allocated host memory region at 0x" + toHex(ret->getPtr()) +
                " of size " + std::to_string(size);
        });
    return ret;
  }
  virtual bool mapMemory(void *ptr, std::size_t size,
                         HostMem::Options opts) const override {
    return true;
  }
  virtual void unmapMemory(void *ptr) const override {}

private:
  AcceleratorConnection &acc;
  Context &ctxt;
  RpcClient *rpcClient;
  size_t readDataBytes = 0;
  size_t writeDataBytes = 0;
  size_t writeSizeWidth = 0;
  size_t writeFrameBytes = 0;
  std::unique_ptr<WriteCosimChannelPort> readRespPort;
  std::unique_ptr<ReadCosimChannelPort> readReqPort;
  std::unique_ptr<CallService::Callback> read;
  std::unique_ptr<WriteCosimChannelPort> writeRespPort;
  std::unique_ptr<ReadCosimChannelPort> writeReqPort;
  std::unique_ptr<CallService::Callback> write;
};
} // namespace

namespace esi::backends::cosim {
/// Implement the magic cosim channel communication.
class CosimEngine : public Engine {
public:
  CosimEngine(CosimAccelerator &conn, AppIDPath idPath,
              const ServiceImplDetails &details, const HWClientDetails &clients)
      : Engine(conn), conn(conn) {
    // Compute our parents idPath path.
    AppIDPath prefix = std::move(idPath);
    if (prefix.size() > 0)
      prefix.pop_back();

    for (auto client : clients) {
      AppIDPath fullClientPath = prefix + client.relPath;
      std::map<std::string, std::string> channelAssignments;
      for (auto assignment : client.channelAssignments)
        if (assignment.second.type == "cosim")
          channelAssignments[assignment.first] = std::any_cast<std::string>(
              assignment.second.implOptions.at("name"));
      clientChannelAssignments[fullClientPath] = std::move(channelAssignments);
    }
  }

  std::unique_ptr<ChannelPort> createPort(AppIDPath idPath,
                                          const std::string &channelName,
                                          BundleType::Direction dir,
                                          const Type *type) override;

private:
  CosimAccelerator &conn;
  std::map<AppIDPath, std::map<std::string, std::string>>
      clientChannelAssignments;
};
} // namespace esi::backends::cosim

std::unique_ptr<ChannelPort>
CosimEngine::createPort(AppIDPath idPath, const std::string &channelName,
                        BundleType::Direction dir, const Type *type) {

  // Find the client details for the port at 'fullPath'.
  auto f = clientChannelAssignments.find(idPath);
  if (f == clientChannelAssignments.end())
    throw std::runtime_error("Could not find port for '" + idPath.toStr() +
                             "." + channelName + "'");
  const std::map<std::string, std::string> &channelAssignments = f->second;
  auto cosimChannelNameIter = channelAssignments.find(channelName);
  if (cosimChannelNameIter == channelAssignments.end())
    throw std::runtime_error("Could not find channel '" + idPath.toStr() + "." +
                             channelName + "' in cosimulation");

  // Get the endpoint, which may or may not exist. Construct the port.
  // Everything is validated when the client calls 'connect()' on the port.
  RpcClient::ChannelDesc chDesc;
  if (!conn.rpcClient->getChannelDesc(cosimChannelNameIter->second, chDesc))
    throw std::runtime_error("Could not find channel '" + idPath.toStr() + "." +
                             channelName + "' in cosimulation");

  std::unique_ptr<ChannelPort> port;
  std::string fullChannelName = idPath.toStr() + "." + channelName;
  if (BundlePort::isWrite(dir))
    port = std::make_unique<WriteCosimChannelPort>(
        conn, *conn.rpcClient, chDesc, type, fullChannelName);
  else
    port = std::make_unique<ReadCosimChannelPort>(conn, *conn.rpcClient, chDesc,
                                                  type, fullChannelName);
  return port;
}

void CosimAccelerator::createEngine(const std::string &engineTypeName,
                                    AppIDPath idPath,
                                    const ServiceImplDetails &details,
                                    const HWClientDetails &clients) {

  std::unique_ptr<Engine> engine = nullptr;
  if (engineTypeName == "cosim")
    engine = std::make_unique<CosimEngine>(*this, idPath, details, clients);
  else
    engine = ::esi::registry::createEngine(*this, engineTypeName, idPath,
                                           details, clients);
  registerEngine(idPath, std::move(engine), clients);
}
Service *CosimAccelerator::createService(Service::Type svcType,
                                         AppIDPath idPath, std::string implName,
                                         const ServiceImplDetails &details,
                                         const HWClientDetails &clients) {
  if (svcType == typeid(services::MMIO)) {
    return new CosimMMIO(*this, getCtxt(), idPath, rpcClient.get(), clients);
  } else if (svcType == typeid(services::HostMem)) {
    return new CosimHostMem(*this, getCtxt(), rpcClient.get());
  } else if (svcType == typeid(SysInfo)) {
    switch (manifestMethod) {
    case ManifestMethod::Cosim:
      return new CosimSysInfo(*this, rpcClient.get());
    case ManifestMethod::MMIO:
      return new MMIOSysInfo(getService<services::MMIO>());
    }
  }
  return nullptr;
}

void CosimAccelerator::setManifestMethod(ManifestMethod method) {
  manifestMethod = method;
}

REGISTER_ACCELERATOR("cosim", backends::cosim::CosimAccelerator);
