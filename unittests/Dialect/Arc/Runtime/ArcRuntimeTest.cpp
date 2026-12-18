#include "gtest/gtest.h"

#define ARC_RUNTIME_JITBIND_FNDECL
#include "circt/Dialect/Arc/ArcConstants.h"
#include "circt/Dialect/Arc/Runtime/ArcRuntime.h"
#include "circt/Dialect/Arc/Runtime/JITBind.h"
#include "circt/Dialect/Arc/Runtime/TraceTaps.h"

struct TestImpl {
  uint64_t foo = 0x123456;
};

TEST(ArcRuntimeTest, InstanceLifecycle) {
  const uint64_t bogusStateBytes = 2048;
  auto bogusModel = ArcRuntimeModelInfo();
  bogusModel.apiVersion = ARC_RUNTIME_API_VERSION;
  bogusModel.modelName = "bogus";
  bogusModel.numStateBytes = bogusStateBytes;
  ArcState *state0 = arcRuntimeAllocateInstance(&bogusModel, nullptr);
  ArcState *state1 = arcRuntimeAllocateInstance(&bogusModel, "foo;bar");
  EXPECT_NE(state0, nullptr);
  EXPECT_NE(state1, nullptr);
  EXPECT_NE(state0, state1);
  EXPECT_EQ(state0->magic, ARC_RUNTIME_MAGIC);
  EXPECT_NE(state0->impl, nullptr);
  EXPECT_EQ((intptr_t)(state0->modelState) % 16, 0);
  EXPECT_EQ(state1->magic, ARC_RUNTIME_MAGIC);
  EXPECT_NE(state1->impl, nullptr);
  EXPECT_EQ((intptr_t)(state1->modelState) % 16, 0);
  bool notZero = false;
  for (uint64_t i = 0; i < bogusStateBytes; ++i)
    notZero |= (state0->modelState[i] != 0);
  EXPECT_FALSE(notZero);
  for (uint64_t i = 0; i < bogusStateBytes; ++i)
    notZero |= (state1->modelState[i] != 0);
  EXPECT_FALSE(notZero);

  EXPECT_EQ(arcRuntimeInitialize(state1), 0u);
  EXPECT_EQ(arcRuntimeInitialize(state0), 0u);

  for (auto i = 0; i < 24; ++i)
    EXPECT_EQ(arcRuntimeEval(state0), 0u);

  EXPECT_EQ(arcRuntimeFinalize(state0), 0u);
  EXPECT_EQ(arcRuntimeFinalize(state1), 0u);

  arcRuntimeDeleteInstance(state0);
  arcRuntimeDeleteInstance(state1);
}

TEST(ArcRuntimeTest, DieOnWrongAPIVersion) {
  auto bogusModel = ArcRuntimeModelInfo();
  bogusModel.apiVersion = ARC_RUNTIME_API_VERSION + 1;
  bogusModel.modelName = "bogus";
  bogusModel.numStateBytes = 8;
  EXPECT_DEATH(arcRuntimeAllocateInstance(&bogusModel, nullptr), "");
}

TEST(ArcRuntimeTest, GetStateFromModelState) {
  auto impl = TestImpl();
  auto state = ArcState();
  state.impl = static_cast<void *>(&impl);
  state.magic = ARC_RUNTIME_MAGIC;
  EXPECT_EQ(arcRuntimeGetStateFromModelState(state.modelState, 0), &state);
  EXPECT_EQ(arcRuntimeGetStateFromModelState(&state.modelState[123], 123),
            &state);
}

TEST(ArcRuntimeTest, DieOnWrongMagic) {
  auto impl = TestImpl();
  auto state = ArcState();
  state.impl = static_cast<void *>(&impl);
  state.magic = ~ARC_RUNTIME_MAGIC;
  EXPECT_DEATH(arcRuntimeGetStateFromModelState(state.modelState, 0), "");
}

TEST(ArcRuntimeTest, GetAPIVersion) {
  EXPECT_EQ(arcRuntimeGetAPIVersion(), ARC_RUNTIME_API_VERSION);
}

TEST(ArcRuntimeTest, InstanceLifecycleIR) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();
  const uint64_t bogusStateBytes = 2048;
  auto bogusModel = ArcRuntimeModelInfo();
  bogusModel.apiVersion = ARC_RUNTIME_API_VERSION;
  bogusModel.modelName = "bogus";
  bogusModel.numStateBytes = bogusStateBytes;
  uint8_t *modelState = api.fnAllocInstance(&bogusModel, nullptr);
  EXPECT_NE(modelState, nullptr);
  ArcState *state = arcRuntimeGetStateFromModelState(modelState, 0);
  EXPECT_EQ(state->magic, ARC_RUNTIME_MAGIC);
  EXPECT_NE(state->impl, nullptr);
  EXPECT_EQ(&state->modelState[0], modelState);
  EXPECT_EQ((intptr_t)(state->modelState) % 16, 0);
  bool notZero = false;
  for (uint64_t i = 0; i < bogusStateBytes; ++i)
    notZero |= (state->modelState[i] != 0);
  EXPECT_FALSE(notZero);
  EXPECT_EQ(api.fnInitialize(modelState), 0u);
  for (auto i = 0; i < 128; ++i)
    EXPECT_EQ(api.fnEval(modelState), 0u);
  EXPECT_EQ(api.fnFinalize(modelState), 0u);
  api.fnDeleteInstance(modelState);
}

// Runtime should accept a valid trace buffer
TEST(ArcRuntimeTest, SwapTraceBuffer) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();

  ArcRuntimeModelInfo bogusModel{};
  ArcModelTraceInfo traceInfo;
  ArcTraceTap traceTap;

  bogusModel.apiVersion = ARC_RUNTIME_API_VERSION;
  bogusModel.modelName = "bogus";
  bogusModel.numStateBytes = 2048;
  bogusModel.traceInfo = &traceInfo;

  traceInfo.numTraceTaps = 1;
  traceInfo.traceTaps = &traceTap;
  traceInfo.traceTapNames = "fooTap";
  traceTap.stateOffset = 16;
  traceInfo.traceBufferCapacity = 8;

  traceTap.nameOffset = 0;
  traceTap.typeBits = 32;

  uint8_t *modelState = api.fnAllocInstance(&bogusModel, nullptr);
  ASSERT_NE(modelState, nullptr);
  ArcState *state = arcRuntimeGetStateFromModelState(modelState, 0);
  EXPECT_NE(state->traceBuffer, nullptr);

  memset(state->traceBuffer, 0, traceInfo.traceBufferCapacity * 8);
  state->traceBufferSize = 2;
  state->traceBuffer = api.fnSwapTraceBuffer(state->modelState);
  EXPECT_NE(state->traceBuffer, nullptr);

  api.fnDeleteInstance(modelState);
}

// Runtime should error on overwritten trace buffer sentinel
TEST(ArcRuntimeTest, TraceBufferOverflow) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();

  ArcRuntimeModelInfo bogusModel{};
  ArcModelTraceInfo traceInfo;
  ArcTraceTap traceTap;

  bogusModel.apiVersion = ARC_RUNTIME_API_VERSION;
  bogusModel.modelName = "bogus";
  bogusModel.numStateBytes = 2048;
  bogusModel.traceInfo = &traceInfo;

  traceInfo.numTraceTaps = 1;
  traceInfo.traceTaps = &traceTap;
  traceInfo.traceTapNames = "fooTap";
  traceTap.stateOffset = 16;
  traceInfo.traceBufferCapacity = 8;

  traceTap.nameOffset = 0;
  traceTap.typeBits = 32;

  uint8_t *modelState = api.fnAllocInstance(&bogusModel, nullptr);
  ASSERT_NE(modelState, nullptr);
  ArcState *state = arcRuntimeGetStateFromModelState(modelState, 0);
  ASSERT_NE(state->traceBuffer, nullptr);

  // Write one byte over limit
  memset(state->traceBuffer, 0, traceInfo.traceBufferCapacity * 8 + 1);
  state->traceBufferSize = 2;
  EXPECT_DEATH(api.fnSwapTraceBuffer(state->modelState), "");
}

// Runtime should error on trace buffer size beyond capacity
TEST(ArcRuntimeTest, TraceBufferExceededCapacity) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();

  ArcRuntimeModelInfo bogusModel{};
  ArcModelTraceInfo traceInfo;
  ArcTraceTap traceTap;

  bogusModel.apiVersion = ARC_RUNTIME_API_VERSION;
  bogusModel.modelName = "bogus";
  bogusModel.numStateBytes = 2048;
  bogusModel.traceInfo = &traceInfo;

  traceInfo.numTraceTaps = 1;
  traceInfo.traceTaps = &traceTap;
  traceInfo.traceTapNames = "fooTap";
  traceTap.stateOffset = 16;
  traceInfo.traceBufferCapacity = 8;

  traceTap.nameOffset = 0;
  traceTap.typeBits = 32;

  uint8_t *modelState = api.fnAllocInstance(&bogusModel, nullptr);
  ASSERT_NE(modelState, nullptr);
  ArcState *state = arcRuntimeGetStateFromModelState(modelState, 0);
  ASSERT_NE(state->traceBuffer, nullptr);

  memset(state->traceBuffer, 0, traceInfo.traceBufferCapacity * 8);
  // Invalid size
  state->traceBufferSize = traceInfo.traceBufferCapacity + 1;
  EXPECT_DEATH(api.fnSwapTraceBuffer(state->modelState), "");
}

//===----------------------------------------------------------------------===//
// Model Functions
//===----------------------------------------------------------------------===//
//
// The following tests use a fake model whose initial, eval, and final
// functions count how often they run in the model state, and terminate the
// simulation from a nested call when instructed to by a control byte in the
// model state. Code after a termination sets a marker byte, which must never
// happen since termination does not return. The runtime treats non-zero
// termination statuses as opaque, so the tests use arbitrary values.

namespace {
enum FakeModelByte : unsigned {
  kNumInitial = circt::arc::kStateOffset,
  kNumEval,
  kNumFinal,
  kPastTermination,
  kTerminateInInitial,
  kTerminateInEvalAt,
  kTerminateInFinal,
  kLastEvalTime,
  kFakeModelStateBytes,
};

/// Arbitrary termination statuses. Eval terminates with a status that uses
/// the full 64 bits.
constexpr uint64_t kEvalStatus = 0x8000'0000'0000'002A;
constexpr uint8_t kStatusA = 7;
constexpr uint8_t kStatusB = 42;
} // namespace

[[gnu::noinline]] static void fakeTerminate(uint8_t *modelState,
                                            uint64_t status) {
  circt::arc::runtime::getArcRuntimeAPICallbacks().fnTerminate(modelState,
                                                               status);
  modelState[kPastTermination] = 1;
}

static void fakeInitial(uint8_t *modelState) {
  ++modelState[kNumInitial];
  if (auto status = modelState[kTerminateInInitial])
    fakeTerminate(modelState, status);
}

static void fakeEval(uint8_t *modelState) {
  if (++modelState[kNumEval] == modelState[kTerminateInEvalAt])
    fakeTerminate(modelState, kEvalStatus);
}

/// Returns the 64-bit word at the given byte offset into the model state.
static uint64_t &word(uint8_t *modelState, unsigned offset) {
  return *reinterpret_cast<uint64_t *>(modelState + offset);
}

// Behaves like a model that schedules a wakeup 10 time units after each
// evaluation, and goes quiescent after its fifth evaluation. Records the time
// of the last evaluation.
static void fakeTickingEval(uint8_t *modelState) {
  uint64_t time = word(modelState, circt::arc::kTimeOffset);
  modelState[kLastEvalTime] = time;
  word(modelState, circt::arc::kNextWakeupOffset) =
      modelState[kNumEval] < 4 ? time + 10 : UINT64_MAX;
  fakeEval(modelState);
}

// Behaves like a model with two final procedures, the first of which may
// terminate the simulation.
static void fakeFinal(uint8_t *modelState) {
  ++modelState[kNumFinal];
  if (auto status = modelState[kTerminateInFinal])
    fakeTerminate(modelState, status);
  ++modelState[kNumFinal];
}

static ArcRuntimeModelInfo getFakeModel() {
  ArcRuntimeModelInfo model{};
  model.apiVersion = ARC_RUNTIME_API_VERSION;
  model.modelName = "fake";
  model.numStateBytes = kFakeModelStateBytes;
  model.initialFn = fakeInitial;
  model.evalFn = fakeEval;
  model.finalFn = fakeFinal;
  return model;
}

namespace {

// The runtime calls the model's initial and final functions exactly once, and
// its eval function once per step.
TEST(ArcRuntimeTest, ModelFunctions) {
  auto model = getFakeModel();
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  uint8_t *s = state->modelState;

  EXPECT_EQ(arcRuntimeInitialize(state), 0u);
  EXPECT_EQ(arcRuntimeInitialize(state), 0u);
  EXPECT_EQ(s[kNumInitial], 1);
  EXPECT_EQ(s[kNumEval], 0);

  for (int i = 0; i < 5; ++i)
    EXPECT_EQ(arcRuntimeEval(state), 0u);
  EXPECT_EQ(s[kNumEval], 5);
  EXPECT_EQ(s[kNumFinal], 0);

  EXPECT_EQ(arcRuntimeFinalize(state), 0u);
  EXPECT_EQ(arcRuntimeFinalize(state), 0u);
  EXPECT_EQ(s[kNumInitial], 1);
  EXPECT_EQ(s[kNumEval], 5);
  EXPECT_EQ(s[kNumFinal], 2);

  arcRuntimeDeleteInstance(state);
}

TEST(ArcRuntimeTest, ModelFunctionsIR) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();
  auto model = getFakeModel();
  uint8_t *s = api.fnAllocInstance(&model, nullptr);

  EXPECT_EQ(api.fnInitialize(s), 0u);
  EXPECT_EQ(api.fnEval(s), 0u);
  EXPECT_EQ(api.fnEval(s), 0u);
  EXPECT_EQ(api.fnFinalize(s), 0u);
  EXPECT_EQ(s[kNumInitial], 1);
  EXPECT_EQ(s[kNumEval], 2);
  EXPECT_EQ(s[kNumFinal], 2);

  api.fnDeleteInstance(s);
}

TEST(ArcRuntimeTest, TerminateInEval) {
  auto model = getFakeModel();
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  ArcState *other = arcRuntimeAllocateInstance(&model, nullptr);
  uint8_t *s = state->modelState;
  s[kTerminateInEvalAt] = 3;

  EXPECT_EQ(arcRuntimeInitialize(state), 0u);
  EXPECT_EQ(arcRuntimeInitialize(other), 0u);
  EXPECT_EQ(arcRuntimeEval(state), 0u);
  EXPECT_EQ(arcRuntimeEval(state), 0u);
  EXPECT_EQ(arcRuntimeEval(state), kEvalStatus);
  EXPECT_EQ(s[kNumEval], 3);
  EXPECT_EQ(s[kPastTermination], 0);

  // A terminated instance no longer evaluates.
  EXPECT_EQ(arcRuntimeEval(state), kEvalStatus);
  EXPECT_EQ(s[kNumEval], 3);

  // Other instances are unaffected.
  for (int i = 0; i < 5; ++i)
    EXPECT_EQ(arcRuntimeEval(other), 0u);
  EXPECT_EQ(other->modelState[kNumEval], 5);

  // Final procedures still run, exactly once.
  EXPECT_EQ(arcRuntimeFinalize(state), kEvalStatus);
  EXPECT_EQ(s[kNumFinal], 2);
  EXPECT_EQ(arcRuntimeFinalize(state), kEvalStatus);
  EXPECT_EQ(s[kNumFinal], 2);
  EXPECT_EQ(arcRuntimeFinalize(other), 0u);

  arcRuntimeDeleteInstance(state);
  arcRuntimeDeleteInstance(other);
}

// Run evaluates the model at each scheduled wakeup until it goes quiescent.
TEST(ArcRuntimeTest, RunUntilQuiescent) {
  auto model = getFakeModel();
  model.evalFn = fakeTickingEval;
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  uint8_t *s = state->modelState;
  word(s, circt::arc::kNextWakeupOffset) = 5;

  EXPECT_EQ(arcRuntimeInitialize(state), 0u);
  EXPECT_EQ(arcRuntimeRun(state), 0u);
  EXPECT_EQ(s[kNumEval], 5);
  EXPECT_EQ(s[kLastEvalTime], 45);
  EXPECT_EQ(word(s, circt::arc::kTimeOffset), 45u);

  // A quiescent model is not evaluated again.
  EXPECT_EQ(arcRuntimeRun(state), 0u);
  EXPECT_EQ(s[kNumEval], 5);

  EXPECT_EQ(arcRuntimeFinalize(state), 0u);
  EXPECT_EQ(s[kNumFinal], 2);
  arcRuntimeDeleteInstance(state);
}

// A termination ends the run immediately.
TEST(ArcRuntimeTest, TerminateInRun) {
  auto model = getFakeModel();
  model.evalFn = fakeTickingEval;
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  uint8_t *s = state->modelState;
  s[kTerminateInEvalAt] = 3;

  EXPECT_EQ(arcRuntimeInitialize(state), 0u);
  EXPECT_EQ(arcRuntimeRun(state), kEvalStatus);
  EXPECT_EQ(s[kNumEval], 3);
  EXPECT_EQ(s[kLastEvalTime], 20);
  EXPECT_EQ(s[kPastTermination], 0);

  // A terminated instance no longer evaluates.
  EXPECT_EQ(arcRuntimeRun(state), kEvalStatus);
  EXPECT_EQ(arcRuntimeEval(state), kEvalStatus);
  EXPECT_EQ(s[kNumEval], 3);

  EXPECT_EQ(arcRuntimeFinalize(state), kEvalStatus);
  EXPECT_EQ(s[kNumFinal], 2);
  arcRuntimeDeleteInstance(state);
}

TEST(ArcRuntimeTest, TerminateInInitial) {
  auto model = getFakeModel();
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  uint8_t *s = state->modelState;
  s[kTerminateInInitial] = kStatusA;

  EXPECT_EQ(arcRuntimeInitialize(state), kStatusA);
  EXPECT_EQ(arcRuntimeInitialize(state), kStatusA);
  EXPECT_EQ(s[kNumInitial], 1);
  EXPECT_EQ(s[kPastTermination], 0);
  EXPECT_EQ(arcRuntimeEval(state), kStatusA);
  EXPECT_EQ(arcRuntimeRun(state), kStatusA);
  EXPECT_EQ(s[kNumEval], 0);
  EXPECT_EQ(arcRuntimeFinalize(state), kStatusA);
  EXPECT_EQ(s[kNumFinal], 2);

  arcRuntimeDeleteInstance(state);
}

TEST(ArcRuntimeTest, TerminateInFinal) {
  auto model = getFakeModel();
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  uint8_t *s = state->modelState;
  s[kTerminateInFinal] = kStatusB;

  EXPECT_EQ(arcRuntimeInitialize(state), 0u);
  EXPECT_EQ(arcRuntimeEval(state), 0u);

  // Termination skips the remaining final procedures.
  EXPECT_EQ(arcRuntimeFinalize(state), kStatusB);
  EXPECT_EQ(s[kNumFinal], 1);
  EXPECT_EQ(s[kPastTermination], 0);
  EXPECT_EQ(arcRuntimeFinalize(state), kStatusB);
  EXPECT_EQ(s[kNumFinal], 1);

  arcRuntimeDeleteInstance(state);
}

// The first termination determines the status. Later terminations, such as
// from final procedures, keep it, regardless of their own status.
TEST(ArcRuntimeTest, FirstTerminationStatusIsKept) {
  for (auto [first, second] :
       {std::pair{kStatusA, kStatusB}, std::pair{kStatusB, kStatusA}}) {
    auto model = getFakeModel();
    ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
    uint8_t *s = state->modelState;
    s[kTerminateInInitial] = first;
    s[kTerminateInFinal] = second;

    EXPECT_EQ(arcRuntimeInitialize(state), first);
    EXPECT_EQ(arcRuntimeFinalize(state), first);
    EXPECT_EQ(s[kNumFinal], 1);

    arcRuntimeDeleteInstance(state);
  }
}

TEST(ArcRuntimeTest, TerminateInIRLifecycle) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();
  auto model = getFakeModel();
  uint8_t *s = api.fnAllocInstance(&model, nullptr);
  s[kTerminateInEvalAt] = 2;

  EXPECT_EQ(api.fnInitialize(s), 0u);
  EXPECT_EQ(api.fnEval(s), 0u);
  EXPECT_EQ(api.fnEval(s), kEvalStatus);
  EXPECT_EQ(api.fnEval(s), kEvalStatus);
  EXPECT_EQ(api.fnFinalize(s), kEvalStatus);
  EXPECT_EQ(s[kNumEval], 2);
  EXPECT_EQ(s[kNumFinal], 2);
  EXPECT_EQ(s[kPastTermination], 0);

  api.fnDeleteInstance(s);
}

TEST(ArcRuntimeTest, TerminateInIRRun) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();
  auto model = getFakeModel();
  model.evalFn = fakeTickingEval;
  uint8_t *s = api.fnAllocInstance(&model, nullptr);
  s[kTerminateInEvalAt] = 2;

  EXPECT_EQ(api.fnInitialize(s), 0u);
  EXPECT_EQ(api.fnRun(s), kEvalStatus);
  EXPECT_EQ(api.fnRun(s), kEvalStatus);
  EXPECT_EQ(api.fnFinalize(s), kEvalStatus);
  EXPECT_EQ(s[kNumEval], 2);
  EXPECT_EQ(s[kNumFinal], 2);
  EXPECT_EQ(s[kPastTermination], 0);

  api.fnDeleteInstance(s);
}

// All model functions are optional.
TEST(ArcRuntimeTest, NoModelFunctions) {
  auto model = getFakeModel();
  model.initialFn = nullptr;
  model.evalFn = nullptr;
  model.finalFn = nullptr;
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  arcRuntimeInitialize(state);
  arcRuntimeEval(state);
  arcRuntimeRun(state);
  arcRuntimeFinalize(state);
  arcRuntimeDeleteInstance(state);
}

TEST(ArcRuntimeTest, DieOnTerminateOutsideModelFunction) {
  auto &api = circt::arc::runtime::getArcRuntimeAPICallbacks();
  auto model = getFakeModel();
  uint8_t *s = api.fnAllocInstance(&model, nullptr);
  EXPECT_DEATH(api.fnTerminate(s, kStatusA), "");
  api.fnDeleteInstance(s);
}

// Zero means "not terminated", so it is not a valid termination status.
TEST(ArcRuntimeTest, DieOnTerminateWithZeroStatus) {
  auto model = getFakeModel();
  model.evalFn = [](uint8_t *modelState) { fakeTerminate(modelState, 0); };
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  arcRuntimeInitialize(state);
  EXPECT_DEATH(arcRuntimeEval(state), "");
  arcRuntimeDeleteInstance(state);
}

TEST(ArcRuntimeTest, DieOnEvalBeforeInitialize) {
  auto model = getFakeModel();
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  EXPECT_DEATH(arcRuntimeEval(state), "");
  EXPECT_DEATH(arcRuntimeRun(state), "");
  EXPECT_DEATH(arcRuntimeFinalize(state), "");
  arcRuntimeDeleteInstance(state);
}

TEST(ArcRuntimeTest, DieOnEvalAfterFinalize) {
  auto model = getFakeModel();
  ArcState *state = arcRuntimeAllocateInstance(&model, nullptr);
  arcRuntimeInitialize(state);
  arcRuntimeFinalize(state);
  EXPECT_DEATH(arcRuntimeEval(state), "");
  EXPECT_DEATH(arcRuntimeRun(state), "");
  arcRuntimeDeleteInstance(state);
}

} // namespace
