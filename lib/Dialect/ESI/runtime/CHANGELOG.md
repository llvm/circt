# ESI Accelerator Runtime changelog

## Unreleased

### Added

- **DRAM service implementation (`bsp.dram.ChannelDram`)** for the new
  `esi.Dram` standard service (`esi.service.std.dram`). Each DRAM channel is
  its own service declaration (`esi.Dram[i]`), implemented by its own
  `ChannelDram` instance. That instance multiplexes the channel's clients onto
  a generic, word-addressed read/write bundle pair (word address, burst count,
  byte enable, in-order responses) which maps almost 1:1 onto Avalon-MM.
  Client addresses must be word-aligned, and list elements are laid out at a
  word-multiple stride. `HostmemReadProcessor` and `HostMemWriteProcessor`
  gain an `element_alignment` option for this. `ChannelDram` also accepts
  `max_outstanding_reads`, which `CosimBSP` passes through.
- **Cosim DRAM.** `CosimBSP` provides `dram_channels` (default 2) DRAM
  channels, `esi.Dram[0]` through `esi.Dram[dram_channels - 1]`, each backed
  by `EsiDramModel.sv`. This is a Verilator-compatible behavioral model with
  sparse storage, fixed latency plus random jitter, and optional random
  backpressure.

### Changed

- **Faster generated accessors for byte-aligned array elements.** The
  `BitAccess.h` `*Dyn` helpers now copy whole bytes, not single bits, at
  byte-aligned offsets: reading a 64-byte element drops from ~180 ns to
  ~30 ns. Existing generated headers benefit without regeneration.
- **Faster serial list decoding.** `SerialListTypeDeserializer` copies whole
  frames straight from each message and grows its frame vector
  geometrically, roughly halving the cost per frame.
- **Fewer context switches on polled reads.** `PollingBuffer` fulfils a
  waiting reader's promise after releasing its lock, so the woken reader's
  next `readAsync()` doesn't block on it.
- **Generated whole-array accessors copy bytes where the layout allows.**
  Byte-aligned arrays of 8-bit integers, of whole-byte structs and unions,
  and (on little-endian hosts) of 16-, 32- and 64-bit integers are one byte
  copy: ~1 ns for 64 bytes, down from ~30 ns. Regenerate headers to benefit.

### Fixed

- **Cosim's device-to-host memory writes no longer tear 64-bit words.**
  `CosimHostMem` stored DMA write data a byte at a time, low byte first, so a
  host thread polling a 64-bit value (such as a DMA engine's published ring
  index) could read new low bytes with old high bytes. A real host's memory
  system doesn't do that. A write is now stored as a sequence of naturally
  aligned atomic stores, each as large as possible up to 64 bits, so a host
  thread polling with atomic loads sees each aligned word change at once.
- **Cosim's device reads of host memory no longer tear 64-bit words.**
  `CosimHostMem` read DMA read data a byte at a time, so a device reading a
  64-bit value a host thread was updating (such as a ring index the host
  publishes) could get a mix of old and new bytes. Reads now load host memory
  with the same naturally aligned atomic accesses as writes, so a host thread
  updating with atomic stores never has its aligned word read half-written.
- **Cosim no longer drops bits of host-to-device messages under Questa.**
  `Cosim_Endpoint_FromHost` copied the last byte of a message whose width
  isn't a multiple of 8 out of the DPI call's buffer with a continuous
  assignment, which Questa didn't always update. Such messages lost their top
  bits: a 4-bit argument arrived as 0, and MMIO writes became reads. The
  endpoint now packs each message in the clocked block which receives it.
- **`esi-cosim`'s Verilator build now enables C++ coroutines**, with
  `-fcoroutines` (GCC) or `/await:strict` (MSVC). Verilator implements timing
  constructs with C++20 coroutines. `esi-cosim` builds models as C++17, where
  GCC and MSVC support coroutines only with those flags, so models with timing
  failed to compile. Verilator 5.054 enables timing more often than earlier
  versions: an unused class with a `mailbox` is enough.

## 0.9.0

### Breaking changes

- **Cosim protocol v4: backpressure.** Cosim channels now apply credit-based
  flow control in both directions. The cosim wire protocol is bumped to v4
  and the version is checked exactly in `hello`, so the runtime and the
  simulator's DPI library must be rebuilt together. See `cosim-protocol.md`.
  - Host→simulation: `WriteChannelPort::tryWrite()` now returns `false` while
    16 frames (or `ConnectOptions::bufferSize`; `0` = unbounded) are
    unconsumed by the simulation, and `write()` blocks until there's room.
    Frames held for a simulator port which isn't connected count too.
  - Simulation→host: `Cosim_Endpoint_ToHost` now deasserts `DataInReady` while
    32 frames (or the read port's `ConnectOptions::bufferSize`; `0` =
    unbounded) are queued or unconsumed by the host. Software which writes a
    long burst before reading any results may now deadlock, as it would on
    hardware. Connect such read ports with `bufferSize = 0`.
  - The `cosim_ep_tryput` DPI call returns a positive value when the channel
    is full and the message was not accepted.
  - For windowed (translated) ports, `WriteChannelPort::tryWrite()` now
    returns `false`, keeping nothing for a later `flush()`, when the backend
    doesn't accept the message's first frame. Previously it returned `true`
    and left the whole message buffered.
  - `RpcClient::connectClientReceiver()` takes a `maxInFlight` argument;
    `RpcClient` gains `tryWriteToServer()` and `setToServerMaxInFlight()`, and
    `RpcServer` gains `messageConsumed()`. `RpcServer` write ports'
    `tryWrite()` fails, and `write()` blocks, at the in-flight limit.
- **`HostMemRegion` is now defined at namespace scope** as
  `esi::services::HostMemRegion`. `services::HostMem::HostMemRegion` remains
  as an alias, so existing source compiles unchanged, but code linking against
  the runtime must be rebuilt.
- **`HostMem::allocate()` can fail and return nullptr** (`None` in Python),
  and always does so when `size` is 0. Callers must check the result.
  `HostMem` implementations must follow the same contract; the built-in
  backends now return nullptr rather than crashing or throwing when an
  allocation fails.
- **`SegmentedMessageDataCursor::reset()` has been removed.** Rewinding to
  retransmit is unsafe once segments may have been `take()`n. To start over,
  construct a new cursor (e.g. via `std::optional::emplace()`).

### Added

- **Cosim write ports implement callback mode natively.** In callback mode, a
  cosim write port calls the data fetch callback on the cosim client's
  transport thread whenever the channel is below its in-flight limit (e.g. as
  the simulation consumes frames) and the application may have data, and sends
  each message immediately. So it needs no `poll()`, never holds a fetched
  message, and `notifyAsyncDataAvailable()` doesn't block. It's built on
  `RpcClient::connectServerSender()`, the client's equivalent of a write
  port's callback mode, which fetches a message's frames whenever a
  server-bound channel has room and its data source may have data.
- **`SegmentedMessageData::asMessageData(scratch)`** returns the message
  itself if it is already a `MessageData`, otherwise flattens it into
  `scratch`. It replaces the internal `detail::getMessageDataRef()` helper.
  The default segmented `WriteChannelPort::write()` and `tryWrite()` use it,
  so they no longer copy messages which are already a `MessageData`, and
  `MessageData` gained (noexcept) move operations.
- **Non-blocking segmented writes.** `WriteChannelPort` gains
  `bool tryWrite(std::unique_ptr<SegmentedMessageData> &msg)` and
  `TypedWritePort<T>` gains `bool tryWrite(std::unique_ptr<T> &data)`. They
  take ownership of the message (leaving the pointer null) only when they
  return true; on false the caller keeps the message and can retry. The
  default implementation flattens the message and writes it like
  `tryWrite(const MessageData &)`.
- **Segmented write backend hooks.** The segmented `WriteChannelPort::write()`
  and `tryWrite()` are no longer virtual: backends override the new
  `writeSegmentedImpl()` and `tryWriteSegmentedImpl()` hooks instead (e.g. for
  scatter-gather support), so the public methods can enforce the port's mode.
- **Callback mode for `WriteChannelPort`.** Mirroring `ReadChannelPort`,
  connecting a write port with callbacks (`connect(DataFetchCallback,
  WriteErrorCallback, options)`) puts it in callback mode, in which the port
  pulls messages from the application: it calls the fetch callback whenever it
  can accept a message, and the callback returns the next `SegmentedMessageData`
  or nullptr if it has none. After nullptr, the port doesn't call it again until
  `notifyAsyncDataAvailable()` (which throws unless the port is in callback
  mode). `write()`/`tryWrite()`/`flush()` throw in callback mode. `connect()`
  and `notifyAsyncDataAvailable()` are virtual, so backends may replace the
  default implementation, which is only allocated while in use. The default
  writes fetched messages with the segmented `tryWrite()` (so backends which
  override that for scatter-gather support avoid flattening), immediately on the
  notifying thread unless another thread is already writing. Under backpressure
  it holds the one message the backend didn't accept and retries it from
  `poll()` (e.g. the accelerator service thread via `addPoll()`), so messages
  are never queued in the runtime. Each call writes at most
  `kMaxAsyncWritesPerCall` messages, leaving the rest for `poll()`. Write errors
  (and exceptions from the fetch callback) are reported to the error callback;
  exceptions it throws propagate out of `notifyAsyncDataAvailable()` or
  `poll()`. A fetched message which hasn't been written when the port is
  disconnected or destroyed is dropped. Connecting in callback mode throws if a
  windowed message written in sync mode still has unsent frames.
  `TypedWritePort` gained matching `connect()` and `notifyAsyncDataAvailable()`
  overloads. `WriteChannelPort::pollImpl()` is now `final`: write port backends
  override the new `pollWriteImpl()` instead.
- **Multiple outstanding host memory reads per client.**
  `HostMemReadReqSplitter` takes a new optional `max_outstanding` parameter
  (default `1`, which keeps the previous one-request-at-a-time behavior). With
  a larger value it accepts up to that many logical read requests while
  earlier ones are still returning data, and frames each request's response
  burst (`last`, `valid_bytes`) from a small metadata FIFO. Single-chunk
  requests can be accepted every cycle and response bursts flow back to back
  with no bubble. The upstream must return each client's response words in
  request order. `HostmemReadProcessor` and `ChannelHostMem` pass the limit
  through as `max_outstanding_reads` (default `1`). `CosimBSP` and
  `CosimBSP_DMA` take the same parameter and default it to `4`, since the
  cosim host answers reads in order.
- `HostMem.start()` is now available from Python, so Python code can enable
  the host memory service (needed before the accelerator reads host memory
  under cosim).
- `CosimBSP` accepts a `channel_service` implementation class for custom channel
  transports, including engines shared by multiple channels. The BSP satisfies
  the implementation's MMIO and HostMem requests. This option is mutually
  exclusive with the existing `dma_engine_pair` shorthand.
- `ChannelEngineService` connects an engine's `hostmem_read_list` port to
  HostMem as a burst (`read_list`) read, as it already does for `hostmem_read`
  and `hostmem_write`. Engines can now read many host memory words per request.
- **Zero-copy DMA from HostMem regions through segmented messages.** A
  `Segment` can point (non-owningly) at the `HostMemRegion` holding its bytes
  via the new `region` field, and `Segment::getDeviceAddress()` returns the
  device address of those bytes, so a scatter-gather backend can DMA
  region-backed segments directly. The message keeps its regions alive.
  Optionally, a message which owns its
  regions exclusively can override the new virtual
  `SegmentedMessageData::take(segIdx)` to transfer a segment's region to the
  backend once transmitted (to keep, re-use, or pool); by default it returns
  nullptr. Once taken, a segment is no longer accessible via `segment()`.
  Several segments may share a region; `take()` returns it once the last of
  them has been taken. `SegmentedMessageDataCursor::remainingSegment()` returns
  the unconsumed part of the current segment with its `region`.
  `Segment{ptr, size}` initialization is unchanged. Also added
  `HostMemRegion::getDeviceAddress(ptr, size)`, a bounds-checked device
  address for a host range within the region. See `docs/MessageData.md`.
- **`services::HostMemAllocator` interface.** Anything which can allocate
  `HostMemRegion`s; `HostMem` now implements it. `HostMem::Options` is now
  defined on the interface (still accessible as `HostMem::Options`). Code
  which only needs to allocate regions (e.g. message types which keep their
  data in HostMem) can accept a `HostMemAllocator` so callers can supply
  other allocators, such as pools.
### Fixed

- **The accelerator service thread no longer dies on an exception** thrown by a
  listener callback or task (including a module's `poll()`). It logs the
  exception to the connection's logger (or, if constructed without a context,
  to stderr) and carries on. `AcceleratorServiceThread`'s constructors take an
  optional `Context *`.
- **Cosim no longer drops frames sent before the simulator connects.** Frames
  sent to a simulator port which isn't connected yet are held by the server
  and handed over, in order, once it connects.
- **Void messages are no longer rejected when re-delivered.** A backed-up
  zero-width (void) to-host channel on the one-item DMA engines could crash
  with "zero-width message must use a single-byte placeholder payload".
  Zero-width ports now accept empty messages as well as the single-byte
  placeholder, so transports may also send void messages without the pad.

## 0.8.0

### Breaking changes

- **Union field alignment has changed.** Union fields narrower than the union
  now align at the least-significant bit (LSB), rather than at the
  most-significant bit (MSB). Unused bits are padded with zeros on the MSB side.
  This matches CIRCT's corrected `hw.union` bitcast layout and PyCDE's
  `UnionType` layout
  ([#11226](https://github.com/llvm/circt/pull/11226)).

  `esiaccel` 0.8.0 requires accelerator images built with PyCDE 0.12.1. Images
  built with earlier PyCDE versions use the previous union layout and are not
  wire-compatible for affected fields. Regenerate accelerator images and
  update the runtime together.
