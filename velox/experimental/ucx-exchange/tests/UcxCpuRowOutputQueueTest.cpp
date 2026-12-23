/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/ucx-exchange/UcxCpuRowQueues.h"

#include <atomic>
#include <cstdlib>
#include <optional>

#include <folly/ScopeGuard.h>
#include <folly/io/IOBuf.h>
#include <gtest/gtest.h>

#include "velox/common/memory/Memory.h"
#include "velox/core/PlanFragment.h"
#include "velox/core/QueryCtx.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowExchange.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowExchangeQueue.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowOutputQueueManager.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowPartitionedOutput.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#include "velox/serializers/PrestoSerializer.h"

namespace facebook::velox::ucx_exchange {

TEST(CpuRowFetchTest, oneReceiverGrantPerResponseIncludingEnd) {
  CpuRowFetchGate gate;
  CpuRowFetchGrant request;
  EXPECT_FALSE(gate.consume()); // no unsolicited first data
  EXPECT_TRUE(gate.accept(request, 0));
  EXPECT_FALSE(gate.accept(request, 0));
  EXPECT_TRUE(gate.consume());
  EXPECT_FALSE(gate.consume()); // a local send completion isn't a grant
  EXPECT_FALSE(gate.accept(request, 1));
  request.sequence = 1;
  request.maxBytes--;
  EXPECT_FALSE(gate.accept(request, 1));
  request.maxBytes++;
  EXPECT_TRUE(gate.accept(request, 1));
  EXPECT_TRUE(gate.consume()); // EOS at sequence 1
  EXPECT_EQ(gate.accepted, 2);
  EXPECT_NE(getCpuRowFetchTag(17), getCpuRowAbortTag(17));
}

TEST(CpuRowFetchTest, boundedPullRequiresPostedDataBeforeTheNextGrant) {
  EXPECT_EQ(parseCpuRowFetchDepth(nullptr, CpuRowFetchMode::Pull), 1);
  EXPECT_EQ(parseCpuRowFetchDepth(" 2\n", CpuRowFetchMode::Pull), 2);
  EXPECT_EQ(parseCpuRowFetchDepth("4", CpuRowFetchMode::Pull), 4);
  EXPECT_THROW(
      parseCpuRowFetchDepth("2", CpuRowFetchMode::Push), std::invalid_argument);
  EXPECT_THROW(
      parseCpuRowFetchDepth("-1", CpuRowFetchMode::Pull),
      std::invalid_argument);
  CpuRowPullWindow w;
  EXPECT_TRUE(w.mayGrant(0, 0, 2));
  EXPECT_FALSE(w.mayGrant(1, 0, 2)); // First response could be EOS.
  w.framesPosted(0);
  EXPECT_FALSE(w.mayGrant(1, 0, 1));
  EXPECT_TRUE(w.mayGrant(1, 0, 2)); // Data 0 is posted but not yet enqueued.
  EXPECT_THROW(w.framesPosted(0), std::logic_error);
  w.framesPosted(1);
  EXPECT_FALSE(w.mayGrant(2, 0, 2)); // Even if seq 1 completed ahead of seq 0.
  EXPECT_TRUE(w.mayGrant(2, 1, 2));
  EXPECT_FALSE(w.mayGrant(3, 2, 2)); // seq 2 is terminal: no fourth grant.
}

TEST(CpuRowFetchTest, pipelineCreditsAreOwnedUntilEnqueueOrTerminalCleanup) {
  CpuRowFetchBudget budget;
  CpuRowReservations a, b;
  for (unsigned i = 0; i < 4; ++i) {
    EXPECT_TRUE(a.acquire(i, budget));
    EXPECT_TRUE(b.acquire(i, budget));
  }
  EXPECT_THROW(a.acquire(4, budget), std::logic_error);
  EXPECT_THROW(a.settle(4, 1, budget), std::logic_error);
  a.settle(0, 4096, budget);
  EXPECT_TRUE(a.acquire(4, budget));
  a.releaseAll(budget); // Abort; do not release the other source's credits.
  EXPECT_EQ(a.count, 0);
  EXPECT_EQ(budget.queued, 4096);
  EXPECT_EQ(budget.reserved, 4 * budget.kGrant);
  b.releaseAll(budget);
  b.releaseAll(budget);
  EXPECT_EQ(budget.reserved, 0);
}

TEST(CpuRowFetchTest, payloadOverlapUsesLastFrameNotOrderedEnqueue) {
  CpuRowFrameWindows w;
  w.observe(15, 50);
  w.observe(21, 39);
  w.observe(42, 60); // Prior bundle completed out of order, first still active.
  w.observe(60, 70); // Touching intervals are not overlapping.
  EXPECT_EQ(w.seen, 4);
  EXPECT_EQ(w.overlapped, 2);
  EXPECT_THROW(w.observe(40, 50), std::logic_error);
}

TEST(CpuRowFetchTest, sharedBudgetChargesOutstandingAndQueuedBytes) {
  CpuRowFetchBudget budget;
  for (unsigned i = 0; i < budget.kLimit / budget.kGrant; ++i) {
    ASSERT_TRUE(budget.acquire());
  }
  EXPECT_FALSE(budget.acquire());
  budget.settle(8 << 20);
  EXPECT_FALSE(budget.acquire()); // completed but unread bytes still count
  budget.queued -= 8 << 20;
  EXPECT_TRUE(budget.acquire());
  EXPECT_THROW(budget.settle(budget.kGrant + 1), std::logic_error);
  while (budget.reserved) {
    budget.settle(0); // return unused reservation on EOS/close
  }
  EXPECT_EQ(budget.peak, budget.kLimit);
  EXPECT_THROW(budget.settle(0), std::logic_error);
}

class UcxCpuRowOutputQueueTest : public testing::Test {
 protected:
  using Destination = UcxCpuRowPartitionedOutput::Destination;

  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    if (!isRegisteredNamedVectorSerde("Presto")) {
      serializer::presto::PrestoVectorSerde::registerNamedVectorSerde();
    }
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool();
  }

  std::shared_ptr<exec::Task> makeTask(const std::string& taskId) {
    const auto rowType = ROW({"c0"}, {BIGINT()});
    auto input =
        BaseVector::create<RowVector>(rowType, /*size=*/1, pool_.get());
    core::PlanFragment plan{std::make_shared<core::ValuesNode>(
        "values", std::vector<RowVectorPtr>{std::move(input)})};
    auto queryCtx =
        core::QueryCtx::Builder()
            .queryConfig(
                core::QueryConfig{{
                    {core::QueryConfig::kMaxOutputBufferSize, "1073741824"},
                }})
            .build();
    return exec::Task::create(
        taskId,
        std::move(plan),
        /*destination=*/0,
        std::move(queryCtx),
        exec::Task::ExecutionMode::kSerial,
        exec::Consumer{});
  }

  static std::unique_ptr<UcxCpuRowPayload> makePayload(
      std::string_view bytes,
      std::optional<int64_t> accountingBytes = std::nullopt) {
    auto payload = std::make_unique<UcxCpuRowPayload>();
    payload->data = folly::IOBuf::copyBuffer(bytes);
    payload->numRows = 1;
    payload->numBytes = accountingBytes.value_or(bytes.size());
    return payload;
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

class TestCpuRowExchangeServerLifecycle
    : public UcxCpuRowExchangeServerLifecycle {
 public:
  TestCpuRowExchangeServerLifecycle(std::string taskId, uint32_t destination)
      : key_{std::move(taskId), destination} {}

  const PartitionKey& getPartitionKey() const override {
    return key_;
  }

  void requestAbort() override {
    bool expected = false;
    if (abortRequested_.compare_exchange_strong(expected, true)) {
      ++abortRequests_;
    }
  }

  bool activate() override {
    if (closed_.load() || abortRequested_.load()) {
      return false;
    }
    activated_.store(true);
    return true;
  }

  bool isClosed() const override {
    return closed_.load();
  }

  int abortRequests() const {
    return abortRequests_.load();
  }

  bool isActivated() const {
    return activated_.load();
  }

  void completeClose() {
    closed_.store(true);
  }

 private:
  const PartitionKey key_;
  std::atomic<int> abortRequests_{0};
  std::atomic<bool> abortRequested_{false};
  std::atomic<bool> closed_{false};
  std::atomic<bool> activated_{false};
};

using ExchangeServerAdmission =
    UcxCpuRowOutputQueueManager::ExchangeServerAdmission;

TEST(CpuRowHandshakeResponseTest, rejectionIsCompatibleWithVersionOneReaders) {
  CpuRowHandshakeResponseHeader accepted;
  EXPECT_EQ(accepted.status, CpuRowHandshakeResponseStatus::kAccepted);
  EXPECT_EQ(accepted.dataEndpointMode, CpuRowDataEndpointMode::kBootstrap);

  CpuRowHandshakeResponseHeader rejected;
  rejected.status = CpuRowHandshakeResponseStatus::kTaskRemoved;
  rejected.dataEndpointMode = CpuRowDataEndpointMode::kRejected;
  rejected.serverWorkerAddressBytes = 0;
  rejected.serverHostIdHash = 0;

  EXPECT_NE(rejected.dataEndpointMode, CpuRowDataEndpointMode::kBootstrap);
  EXPECT_NE(
      rejected.dataEndpointMode,
      CpuRowDataEndpointMode::kSameHostWorkerAddress);
  EXPECT_EQ(sizeof(rejected), sizeof(accepted));
  EXPECT_EQ(rejected.version, kCpuRowHandshakeResponseVersion);
}

TEST(CpuRowAbortProtocolTest, usesPartitionScopedControlTag) {
  constexpr uint32_t kTaskHash = 0xa1b2c3d4;
  const auto abortTag = getCpuRowAbortTag(kTaskHash);

  EXPECT_EQ(abortTag >> 32, kTaskHash);
  EXPECT_EQ(abortTag & 0xff000000ULL, CPU_ROW_ABORT_TAG);
  EXPECT_EQ(abortTag & 0x00ffffffULL, 0);
  EXPECT_NE(abortTag, getHandshakeAckTag(kTaskHash));
  EXPECT_NE(abortTag, getMetadataTag(kTaskHash, 0));
  EXPECT_NE(abortTag, getDataTag(kTaskHash, 0));

  CpuRowAbortHeader abort;
  EXPECT_EQ(abort.magic, kCpuRowAbortMagic);
  EXPECT_EQ(abort.version, kCpuRowAbortVersion);
  EXPECT_EQ(abort.headerSize, sizeof(CpuRowAbortHeader));
}

TEST_F(UcxCpuRowOutputQueueTest, outputSlicesPreserveRowsAndRetainBuffers) {
  for (const vector_size_t limit : {32768, 65536}) {
    CpuRowOutputSlices slices;
    const vector_size_t size = 2 * limit + 1;
    auto child =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), size, pool_.get());
    for (vector_size_t i = 0; i < size; ++i) {
      child->set(i, i);
    }
    child->setNull(limit, true);
    auto batch = std::make_shared<RowVector>(
        pool_.get(),
        ROW({"c0"}, {BIGINT()}),
        nullptr,
        size,
        std::vector<VectorPtr>{child});
    child.reset();
    EXPECT_EQ(slices.start(batch, 0), batch);
    EXPECT_EQ(slices.start(batch, size), batch);
    EXPECT_FALSE(slices.pending());
    auto a = slices.start(std::move(batch), limit);
    ASSERT_TRUE(slices.pending());
    auto b = slices.next();
    ASSERT_TRUE(slices.pending());
    auto c = slices.next();
    EXPECT_FALSE(slices.pending());
    ASSERT_EQ(a->size(), limit);
    ASSERT_EQ(b->size(), limit);
    ASSERT_EQ(c->size(), 1);
    vector_size_t index = 0;
    for (const auto& view : {a, b, c}) {
      const auto* values = view->childAt(0)->as<FlatVector<int64_t>>();
      ASSERT_NE(values, nullptr);
      for (vector_size_t i = 0; i < view->size(); ++i, ++index) {
        if (index == limit) {
          EXPECT_TRUE(values->isNullAt(i));
        } else {
          EXPECT_EQ(values->valueAt(i), index);
        }
      }
    }
    ASSERT_EQ(index, size);
    // Early close must discard any remaining slices.
    slices.start(a, limit / 2);
    ASSERT_TRUE(slices.pending());
    slices.clear();
    EXPECT_FALSE(slices.pending());
  }
}

TEST_F(UcxCpuRowOutputQueueTest, exportedPageRetainsReleaseOwner) {
  const std::string taskId = "exported-page-retains-release-owner";
  auto task = makeTask(taskId);
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);

  auto child =
      BaseVector::create<FlatVector<int64_t>>(BIGINT(), 1, pool_.get());
  child->set(0, 42);
  auto output = std::make_shared<RowVector>(
      pool_.get(),
      ROW({"c0"}, {BIGINT()}),
      nullptr,
      1,
      std::vector<VectorPtr>{child});

  Destination destination(
      /*destination=*/0,
      getNamedVectorSerde("Presto"),
      /*serdeOptions=*/nullptr,
      pool_.get(),
      /*eagerFlush=*/false,
      UcxCpuRowPartitionedOutput::kTargetNumRows,
      queueManager->getTaskQueue(taskId),
      [](uint64_t /*bytes*/, uint64_t /*rows*/) {});
  destination.beginBatch();
  destination.addRow(0);

  std::vector<vector_size_t> sizes{sizeof(int64_t)};
  bool atEnd = false;
  Scratch scratch;
  auto releaseOwner = std::make_shared<int>(42);
  std::weak_ptr<int> weakReleaseOwner = releaseOwner;
  std::function<void()> releaseFn = [releaseOwner]() {};

  EXPECT_EQ(
      destination.advance(
          1 << 20,
          sizes,
          output,
          releaseFn,
          &atEnd,
          /*future=*/nullptr,
          scratch),
      exec::BlockingReason::kNotBlocked);
  EXPECT_TRUE(atEnd);
  EXPECT_EQ(
      destination.flush(releaseFn, /*future=*/nullptr),
      exec::BlockingReason::kNotBlocked);

  auto payload = queueManager->tryGetData(taskId, /*destination=*/0);
  ASSERT_NE(payload, nullptr);
  ASSERT_NE(payload->data, nullptr);

  releaseOwner.reset();
  releaseFn = nullptr;
  EXPECT_FALSE(weakReleaseOwner.expired());

  // The release callback is part of the exported IOBuf ownership. It must
  // remain alive after the serializer and caller drop their references, then
  // release only after the transport drops the page.
  payload.reset();
  EXPECT_TRUE(weakReleaseOwner.expired());

  task->requestAbort().wait();
  queueManager->removeTask(taskId);
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    abnormalTaskRemovalAbortsAllAndOnlyMatchingServers) {
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();
  auto taskA = makeTask("aborted-task-a");
  auto taskB = makeTask("unrelated-task-b");
  queueManager->initializeTask(
      taskA,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/2,
      /*numDrivers=*/1);
  queueManager->initializeTask(
      taskB,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);

  auto a0 =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskA->taskId(), 0);
  auto a0Duplicate =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskA->taskId(), 0);
  auto a1 =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskA->taskId(), 1);
  auto b0 =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskB->taskId(), 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(a0),
      ExchangeServerAdmission::kAccepted);
  EXPECT_EQ(
      queueManager->registerExchangeServer(a0Duplicate),
      ExchangeServerAdmission::kDuplicateServer);
  EXPECT_EQ(
      queueManager->registerExchangeServer(a1),
      ExchangeServerAdmission::kAccepted);
  EXPECT_EQ(
      queueManager->registerExchangeServer(b0),
      ExchangeServerAdmission::kAccepted);
  EXPECT_TRUE(a0->isActivated());
  EXPECT_FALSE(a0Duplicate->isActivated());
  EXPECT_TRUE(a1->isActivated());
  EXPECT_TRUE(b0->isActivated());
  EXPECT_EQ(a0Duplicate->abortRequests(), 1);

  taskA->requestAbort().wait();
  queueManager->removeTask(taskA->taskId());

  EXPECT_EQ(a0->abortRequests(), 1);
  EXPECT_EQ(a0Duplicate->abortRequests(), 1);
  EXPECT_EQ(a1->abortRequests(), 1);
  EXPECT_EQ(b0->abortRequests(), 0);

  // Repeated removal must preserve the tombstone. requestAbort() is
  // idempotent while the servers remain registered until close completes.
  queueManager->removeTask(taskA->taskId());
  EXPECT_EQ(a0->abortRequests(), 1);
  EXPECT_EQ(a0Duplicate->abortRequests(), 1);
  EXPECT_EQ(a1->abortRequests(), 1);

  auto lateA =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskA->taskId(), 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(lateA),
      ExchangeServerAdmission::kTaskRemoved);
  EXPECT_EQ(lateA->abortRequests(), 1);

  // Unregistering the unrelated server prevents later task cleanup from
  // touching a server that has already completed normally.
  queueManager->unregisterExchangeServer(b0);
  queueManager->unregisterExchangeServer(b0);
  taskB->requestAbort().wait();
  queueManager->removeTask(taskB->taskId());
  EXPECT_EQ(b0->abortRequests(), 0);
}

TEST_F(UcxCpuRowOutputQueueTest, removedTaskTombstoneRejectsReinitialization) {
  const std::string taskId = "removed-before-initialization";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();

  queueManager->removeTask(taskId);
  queueManager->removeTask(taskId);

  auto rejected =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(rejected),
      ExchangeServerAdmission::kTaskRemoved);
  EXPECT_EQ(rejected->abortRequests(), 1);

  auto task = makeTask(taskId);
  EXPECT_ANY_THROW(queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1));
  task->requestAbort().wait();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    finishedTaskServersDrainInsteadOfBeingAborted) {
  const std::string taskId = "normally-finished-task";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();
  auto task = makeTask(taskId);
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);

  auto active = std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(active),
      ExchangeServerAdmission::kAccepted);

  task->testingFinish();
  queueManager->removeTask(taskId);
  EXPECT_EQ(active->abortRequests(), 0);

  auto reusedTask = makeTask(taskId);
  EXPECT_ANY_THROW(queueManager->initializeTask(
      reusedTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1));

  queueManager->unregisterExchangeServer(active);

  // A server admitted before normal removal drains its final marker. A server
  // arriving after the finished tombstone is stale and must never start an
  // empty stream.
  auto late = std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(late),
      ExchangeServerAdmission::kTaskRemoved);
  EXPECT_FALSE(late->isActivated());
  EXPECT_EQ(late->abortRequests(), 1);

  // UCX tags contain no generation. Cleanup makes the old server reclaimable
  // but cannot prove that no unexpected old message remains in the worker.
  EXPECT_ANY_THROW(queueManager->initializeTask(
      reusedTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1));
  reusedTask->requestAbort().wait();
}

TEST_F(UcxCpuRowOutputQueueTest, taskIdTombstoneOutlivesAbortedServerCleanup) {
  const std::string taskId = "tombstone-after-asynchronous-abort";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();
  auto task = makeTask(taskId);
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);

  auto draining =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(draining),
      ExchangeServerAdmission::kAccepted);

  task->requestAbort().wait();
  queueManager->removeTask(taskId);
  EXPECT_EQ(draining->abortRequests(), 1);
  EXPECT_FALSE(draining->isClosed());

  auto reusedTask = makeTask(taskId);
  EXPECT_ANY_THROW(queueManager->initializeTask(
      reusedTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1));

  draining->completeClose();
  queueManager->unregisterExchangeServer(draining);
  EXPECT_ANY_THROW(queueManager->initializeTask(
      reusedTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1));
  reusedTask->requestAbort().wait();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    activationFailureRetainsRegistrationUntilClose) {
  const std::string taskId = "abort-before-activation";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();

  auto aborting =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  aborting->requestAbort();
  EXPECT_EQ(
      queueManager->registerExchangeServer(aborting),
      ExchangeServerAdmission::kServerUnavailable);
  EXPECT_EQ(aborting->abortRequests(), 1);

  auto duplicate =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(duplicate),
      ExchangeServerAdmission::kDuplicateServer);
  EXPECT_EQ(duplicate->abortRequests(), 1);

  aborting->completeClose();
  queueManager->unregisterExchangeServer(aborting);

  auto replacement =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(replacement),
      ExchangeServerAdmission::kDuplicateServer);
  EXPECT_EQ(replacement->abortRequests(), 1);

  queueManager->removeTask(taskId);
  auto afterRemoval =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(afterRemoval),
      ExchangeServerAdmission::kTaskRemoved);
}

TEST_F(UcxCpuRowOutputQueueTest, closedServerKeepsKeyClaimUntilTaskRemoval) {
  const std::string taskId = "closed-active-task-server";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();

  auto server = std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(server),
      ExchangeServerAdmission::kAccepted);
  server->completeClose();
  queueManager->unregisterExchangeServer(server);

  auto retry = std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(retry),
      ExchangeServerAdmission::kDuplicateServer);

  queueManager->removeTask(taskId);
  auto afterRemoval =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(afterRemoval),
      ExchangeServerAdmission::kTaskRemoved);
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    closedBeforeRegistrationClaimsKeyUntilTaskRemoval) {
  const std::string taskId = "closed-before-registration";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();

  auto closed = std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  closed->requestAbort();
  closed->completeClose();
  EXPECT_EQ(
      queueManager->registerExchangeServer(closed),
      ExchangeServerAdmission::kServerUnavailable);

  auto retry = std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(retry),
      ExchangeServerAdmission::kDuplicateServer);

  queueManager->removeTask(taskId);
  auto afterRemoval =
      std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(afterRemoval),
      ExchangeServerAdmission::kTaskRemoved);
}

TEST_F(UcxCpuRowOutputQueueTest, serverMayArriveBeforeFirstTaskInitialization) {
  const std::string taskId = "server-before-task-initialization";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();
  auto early = std::make_shared<TestCpuRowExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager->registerExchangeServer(early),
      ExchangeServerAdmission::kAccepted);

  auto task = makeTask(taskId);
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  EXPECT_EQ(early->abortRequests(), 0);

  task->requestAbort().wait();
  queueManager->removeTask(taskId);
  EXPECT_EQ(early->abortRequests(), 1);
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    earlyConsumerAndProducerCacheSameQueueIdentity) {
  const std::string taskId = "stable-placeholder-identity";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();

  std::shared_ptr<UcxCpuRowPayload> received;
  auto earlyQueue = queueManager->getData(
      taskId,
      /*destination=*/1,
      [&](std::shared_ptr<UcxCpuRowPayload> data,
          std::vector<int64_t> /*remainingBytes*/) {
        received = std::move(data);
      });
  ASSERT_NE(earlyQueue, nullptr);
  EXPECT_FALSE(earlyQueue->isInitialized());

  auto task = makeTask(taskId);
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/2,
      /*numDrivers=*/1);

  auto producerQueue = queueManager->getTaskQueue(taskId);
  EXPECT_EQ(producerQueue.get(), earlyQueue.get());
  EXPECT_TRUE(producerQueue->isInitialized());

  producerQueue->enqueue(
      /*destination=*/1, makePayload("same-queue"), /*numRows=*/1);
  ASSERT_NE(received, nullptr);
  EXPECT_EQ(received->numBytes, 10);
  EXPECT_EQ(producerQueue->stats().bufferedBytes, 0);

  task->requestAbort().wait();
  queueManager->removeTask(taskId);
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    deletedPlaceholderDestinationStaysDeletedAfterInitialization) {
  const std::string taskId = "deleted-placeholder-destination";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();

  int endNotifications = 0;
  auto earlyQueue = queueManager->getData(
      taskId,
      /*destination=*/1,
      [&](std::shared_ptr<UcxCpuRowPayload> data,
          std::vector<int64_t> /*remainingBytes*/) {
        EXPECT_EQ(data, nullptr);
        ++endNotifications;
      });
  ASSERT_NE(earlyQueue, nullptr);
  EXPECT_FALSE(earlyQueue->isInitialized());

  earlyQueue->deleteResults(/*destination=*/1);
  EXPECT_EQ(endNotifications, 1);

  auto task = makeTask(taskId);
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/2,
      /*numDrivers=*/1);
  auto producerQueue = queueManager->getTaskQueue(taskId);
  EXPECT_EQ(producerQueue.get(), earlyQueue.get());

  producerQueue->enqueue(
      /*destination=*/1, makePayload("must-be-dropped"), /*numRows=*/1);
  const auto stats = producerQueue->stats();
  EXPECT_EQ(stats.bufferedBytes, 0);
  EXPECT_EQ(stats.bufferedPages, 0);
  EXPECT_EQ(endNotifications, 1);

  task->requestAbort().wait();
  queueManager->removeTask(taskId);
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    removedTaskReleasesQueueAndTaskWithoutServerOwnership) {
  const std::string taskId = "weak-producer-queue-ownership";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();
  auto task = makeTask(taskId);
  std::weak_ptr<exec::Task> weakTask = task;
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);

  auto producerQueue = queueManager->getTaskQueue(taskId);
  std::weak_ptr<UcxCpuRowOutputQueue> weakQueue = producerQueue;
  producerQueue.reset();

  task->requestAbort().wait();
  queueManager->removeTask(taskId);
  task.reset();

  EXPECT_TRUE(weakQueue.expired());
  EXPECT_TRUE(weakTask.expired());
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    simulatedServerOwnershipRetainsQueueUntilServerClose) {
  const std::string taskId = "strong-server-queue-ownership";
  auto queueManager = std::make_shared<UcxCpuRowOutputQueueManager>();
  auto task = makeTask(taskId);
  std::weak_ptr<exec::Task> weakTask = task;
  queueManager->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);

  int endNotifications = 0;
  auto serverQueue = queueManager->getData(
      taskId,
      /*destination=*/0,
      [&](std::shared_ptr<UcxCpuRowPayload> data,
          std::vector<int64_t> /*remainingBytes*/) {
        EXPECT_EQ(data, nullptr);
        ++endNotifications;
      });
  ASSERT_NE(serverQueue, nullptr);
  std::weak_ptr<UcxCpuRowOutputQueue> weakQueue = serverQueue;

  task->requestAbort().wait();
  queueManager->removeTask(taskId);
  task.reset();

  EXPECT_EQ(endNotifications, 1);
  EXPECT_FALSE(weakQueue.expired());
  EXPECT_FALSE(weakTask.expired());

  // The transport server is the final strong queue owner after task removal.
  // Its close path must release the queue, which in turn releases the Task.
  serverQueue.reset();
  EXPECT_TRUE(weakQueue.expired());
  EXPECT_TRUE(weakTask.expired());
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    lateBroadcastDestinationReceivesBackfillAfterRegisteringFirst) {
  auto task = makeTask("late-broadcast-destination");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kBroadcast);

  constexpr std::string_view kData = "broadcast-before-registration";
  auto payload = makePayload(kData);
  const auto* expectedPayload = payload.get();
  queue->enqueue(/*destination=*/0, std::move(payload), /*numRows=*/1);

  int callbackCount = 0;
  std::shared_ptr<UcxCpuRowPayload> received;
  queue->getData(
      /*destination=*/1,
      [&](std::shared_ptr<UcxCpuRowPayload> data,
          std::vector<int64_t> /* remainingBytes */) {
        ++callbackCount;
        received = std::move(data);
      });

  EXPECT_EQ(callbackCount, 1);
  EXPECT_EQ(received.get(), expectedPayload);

  // The exchange server can register a destination before the coordinator
  // announces the new buffer count. The later update must not leave that
  // already-created destination without the preceding broadcast payload.
  queue->updateOutputBuffers(/*numBuffers=*/2, /*noMoreBuffers=*/false);

  EXPECT_EQ(callbackCount, 1);
  EXPECT_EQ(received.get(), expectedPayload);
  if (received != nullptr) {
    EXPECT_EQ(received->numRows, 1);
    EXPECT_EQ(received->numBytes, kData.size());
  }

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    lateBroadcastDestinationAfterNoMoreDataReceivesPayloadsThenOneEnd) {
  auto task = makeTask("late-broadcast-after-end");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kBroadcast);

  auto first = makePayload("first");
  const auto* expectedFirst = first.get();
  queue->enqueue(/*destination=*/0, std::move(first), /*numRows=*/1);

  auto second = makePayload("second");
  const auto* expectedSecond = second.get();
  queue->enqueue(/*destination=*/0, std::move(second), /*numRows=*/1);
  queue->noMoreData();

  int callbackCount = 0;
  int endCount = 0;
  std::vector<std::shared_ptr<UcxCpuRowPayload>> received;
  auto getData = [&]() {
    queue->getData(
        /*destination=*/1,
        [&](std::shared_ptr<UcxCpuRowPayload> data,
            std::vector<int64_t> /* remainingBytes */) {
          ++callbackCount;
          if (data == nullptr) {
            ++endCount;
          } else {
            received.push_back(std::move(data));
          }
        });
  };

  // The first request registers the late destination before the coordinator
  // announces it. The retained payload must be immediately available.
  getData();
  queue->updateOutputBuffers(/*numBuffers=*/2, /*noMoreBuffers=*/false);
  getData();
  getData();

  ASSERT_EQ(received.size(), 2);
  EXPECT_EQ(received[0].get(), expectedFirst);
  EXPECT_EQ(received[1].get(), expectedSecond);
  EXPECT_EQ(callbackCount, 3);
  EXPECT_EQ(endCount, 1);

  // A fourth request parks instead of consuming a duplicate end marker.
  getData();
  EXPECT_EQ(callbackCount, 3);
  EXPECT_EQ(endCount, 1);

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    rejectsGrowthAfterNoMoreBuffersWithoutBreakingExistingDestination) {
  auto task = makeTask("broadcast-growth-after-no-more-buffers");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kBroadcast);

  auto payload = makePayload("existing-destination");
  const auto* expectedPayload = payload.get();
  queue->enqueue(/*destination=*/0, std::move(payload), /*numRows=*/1);
  queue->updateOutputBuffers(/*numBuffers=*/1, /*noMoreBuffers=*/true);

  EXPECT_THROW(
      queue->updateOutputBuffers(/*numBuffers=*/2, /*noMoreBuffers=*/true),
      VeloxRuntimeError);
  EXPECT_THROW(
      queue->getData(
          /*destination=*/1,
          [](std::shared_ptr<UcxCpuRowPayload>,
             std::vector<int64_t> /* remainingBytes */) {}),
      VeloxRuntimeError);

  int callbackCount = 0;
  std::shared_ptr<UcxCpuRowPayload> received;
  queue->getData(
      /*destination=*/0,
      [&](std::shared_ptr<UcxCpuRowPayload> data,
          std::vector<int64_t> /* remainingBytes */) {
        ++callbackCount;
        received = std::move(data);
      });
  EXPECT_EQ(callbackCount, 1);
  EXPECT_EQ(received.get(), expectedPayload);

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    updateFirstBroadcastBackfillAccountsPerDestinationOnlyOnce) {
  auto task = makeTask("broadcast-backfill-stats");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kBroadcast);

  constexpr std::string_view kData = "broadcast-stats";
  const auto numBytes = static_cast<int64_t>(kData.size());
  queue->enqueue(
      /*destination=*/0, makePayload(kData), /*numRows=*/1);
  queue->updateOutputBuffers(/*numBuffers=*/3, /*noMoreBuffers=*/false);

  auto stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 3 * numBytes);
  EXPECT_EQ(stats.bufferedPages, 3);
  EXPECT_EQ(stats.totalBytesSent, numBytes);
  EXPECT_EQ(stats.totalRowsSent, 1);
  EXPECT_EQ(stats.totalPagesSent, 1);
  ASSERT_EQ(stats.buffersStats.size(), 3);
  for (const auto& bufferStats : stats.buffersStats) {
    EXPECT_EQ(bufferStats.bytesBuffered, numBytes);
    EXPECT_EQ(bufferStats.rowsBuffered, 1);
    EXPECT_EQ(bufferStats.pagesBuffered, 1);
  }

  // Repeating the same buffer-count announcement is not additional growth.
  queue->updateOutputBuffers(/*numBuffers=*/3, /*noMoreBuffers=*/false);
  stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 3 * numBytes);
  EXPECT_EQ(stats.bufferedPages, 3);
  EXPECT_EQ(stats.totalBytesSent, numBytes);
  EXPECT_EQ(stats.totalRowsSent, 1);
  EXPECT_EQ(stats.totalPagesSent, 1);

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    partitionedQueueMaintainsExactIncrementalAccounting) {
  auto task = makeTask("partitioned-incremental-accounting");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kPartitioned);

  queue->enqueue(
      /*destination=*/0, makePayload("abc"), /*numRows=*/1);
  queue->enqueue(
      /*destination=*/0, makePayload("12345"), /*numRows=*/1);
  auto stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 8);
  EXPECT_EQ(stats.bufferedPages, 2);

  auto first = queue->tryGetData(/*destination=*/0);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->numBytes, 3);
  stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 5);
  EXPECT_EQ(stats.bufferedPages, 1);

  std::shared_ptr<UcxCpuRowPayload> received;
  queue->getData(
      /*destination=*/0,
      [&](std::shared_ptr<UcxCpuRowPayload> data,
          std::vector<int64_t> /*remainingBytes*/) {
        received = std::move(data);
      });
  ASSERT_NE(received, nullptr);
  EXPECT_EQ(received->numBytes, 5);
  stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 0);
  EXPECT_EQ(stats.bufferedPages, 0);

  queue->deleteResults(/*destination=*/0);
  stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 0);
  EXPECT_EQ(stats.bufferedPages, 0);

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(UcxCpuRowOutputQueueTest, latePagePreservesFifoCreditAndEndMarker) {
  auto task = makeTask("late-page");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task, 1, 1, core::PartitionedOutputNode::Kind::kPartitioned);
  constexpr int64_t kHigh = 1LL << 30;
  EXPECT_EQ(queue->tryGetData(0, kHigh), nullptr);
  auto first = makePayload("large", kHigh);
  const auto* expected = first.get();
  queue->enqueue(0, std::move(first), 1);
  queue->enqueue(0, makePayload("x"), 1);
  ContinueFuture blocked;
  ASSERT_TRUE(queue->checkBlocked(&blocked));
  EXPECT_EQ(queue->tryGetData(0, kHigh - 1), nullptr);
  EXPECT_EQ(queue->stats().bufferedBytes, kHigh + 1);
  EXPECT_FALSE(blocked.isReady());
  auto late = queue->tryGetData(0, kHigh);
  ASSERT_EQ(late.get(), expected);
  EXPECT_TRUE(blocked.isReady());
  EXPECT_EQ(queue->stats().bufferedBytes, 1);
  queue->noMoreData();
  auto next = queue->tryGetData(0);
  ASSERT_NE(next, nullptr);
  EXPECT_EQ(next->numBytes, 1);
  EXPECT_EQ(queue->tryGetData(0, kHigh), nullptr);
  int ends = 0;
  queue->getData(0, [&](auto data, auto) { ends += !data; });
  EXPECT_EQ(ends, 1);
  EXPECT_EQ(queue->stats().bufferedPages, 0);
  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(UcxCpuRowOutputQueueTest, directHandoffAccountsUntilCallbackReturns) {
  auto task = makeTask("direct-handoff-accounting");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kPartitioned);

  int callbackCount = 0;
  int64_t bytesObservedInCallback = 0;
  queue->getData(
      /*destination=*/0,
      [&](std::shared_ptr<UcxCpuRowPayload> data,
          std::vector<int64_t> /*remainingBytes*/) {
        ++callbackCount;
        ASSERT_NE(data, nullptr);
        bytesObservedInCallback = queue->stats().bufferedBytes;
      });

  queue->enqueue(
      /*destination=*/0, makePayload("direct"), /*numRows=*/1);
  EXPECT_EQ(callbackCount, 1);
  EXPECT_EQ(bytesObservedInCallback, 6);
  const auto stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 0);
  EXPECT_EQ(stats.bufferedPages, 0);
  EXPECT_EQ(stats.totalBytesSent, 6);
  EXPECT_EQ(stats.totalPagesSent, 1);

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(UcxCpuRowOutputQueueTest, partitionedProducerResumeBoundary) {
  constexpr auto kEnv = "VELOX_UCX_CPU_OUTPUT_RESUME_PCT";
  const auto* raw = std::getenv(kEnv);
  const std::optional<std::string> previous =
      raw ? std::make_optional<std::string>(raw) : std::nullopt;
  SCOPE_EXIT {
    if (previous) {
      setenv(kEnv, previous->c_str(), 1);
    } else {
      unsetenv(kEnv);
    }
  };
  constexpr int64_t kHigh = 1LL << 30; // makeTask's maxOutputBufferSize
  auto task = makeTask("partitioned-producer-resume");
  for (const char* setting :
       {static_cast<const char*>(nullptr), "50", " 90 "}) {
    ASSERT_EQ(setting ? setenv(kEnv, setting, 1) : unsetenv(kEnv), 0);
    const auto low = kHigh *
        (setting && std::string_view(setting) == " 90 " ? 90 : 50) / 100;
    for (bool late : {false, true}) {
      auto queue =
          std::make_shared<UcxCpuRowOutputQueue>(late ? nullptr : task, 1, 1);
      if (late) {
        ASSERT_TRUE(queue->initialize(task, 1, 1));
      }
      queue->enqueue(0, makePayload("to low+1", kHigh - low - 1), 1);
      queue->enqueue(0, makePayload("to low", 1), 1);
      EXPECT_FALSE(queue->checkBlocked(nullptr));
      queue->enqueue(0, makePayload("rest", low), 1);
      ContinueFuture future;
      ASSERT_TRUE(queue->checkBlocked(&future)); // exactly at high
      ASSERT_NE(queue->tryGetData(0), nullptr);
      EXPECT_FALSE(future.isReady()); // one byte above low
      ASSERT_NE(queue->tryGetData(0), nullptr);
      EXPECT_TRUE(future.isReady()); // exactly at low
      queue->terminate();
    }
  }
  ASSERT_EQ(setenv(kEnv, "91", 1), 0);
  EXPECT_THROW(
      std::make_shared<UcxCpuRowOutputQueue>(task, 1, 1), VeloxUserError);
  for (auto kind :
       {core::PartitionedOutputNode::Kind::kArbitrary,
        core::PartitionedOutputNode::Kind::kBroadcast}) {
    EXPECT_NO_THROW(std::make_shared<UcxCpuRowOutputQueue>(task, 1, 1, kind));
  }
  task->requestAbort().wait();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    dequeueBelowLowWaterUnblocksProducerWithoutReconciliation) {
  auto task = makeTask("incremental-low-water-unblock");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kPartitioned);

  constexpr int64_t kMaxOutputBufferBytes = 1LL << 30;
  queue->enqueue(
      /*destination=*/0,
      makePayload("small allocation", kMaxOutputBufferBytes),
      /*numRows=*/1);

  ContinueFuture future;
  EXPECT_TRUE(queue->checkBlocked(&future));
  EXPECT_TRUE(future.valid());

  auto payload = queue->tryGetData(/*destination=*/0);
  ASSERT_NE(payload, nullptr);
  EXPECT_TRUE(future.isReady());
  const auto stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 0);
  EXPECT_EQ(stats.bufferedPages, 0);

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    arbitraryQueueClearsUnassignedPayloadAccounting) {
  auto task = makeTask("arbitrary-clear-accounting");
  auto queue = std::make_shared<UcxCpuRowOutputQueue>(
      task,
      /*numDestinations=*/1,
      /*numDrivers=*/1,
      core::PartitionedOutputNode::Kind::kArbitrary);

  queue->enqueue(
      /*destination=*/0, makePayload("first"), /*numRows=*/1);
  queue->enqueue(
      /*destination=*/0, makePayload("second"), /*numRows=*/1);
  auto stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 11);
  EXPECT_EQ(stats.bufferedPages, 2);

  // With the only destination deleted, the shared arbitrary pool is no longer
  // consumable and must be dropped and accounted without a full queue scan.
  queue->deleteResults(/*destination=*/0);
  stats = queue->stats();
  EXPECT_EQ(stats.bufferedBytes, 0);
  EXPECT_EQ(stats.bufferedPages, 0);

  task->requestAbort().wait();
  queue->terminate();
}

TEST_F(UcxCpuRowOutputQueueTest, slotTraceNeedsBothEmptyQueueAndWaitingDriver) {
  UcxCpuRowExchangeQueue queue(2, true);
  std::vector<ContinuePromise> wake;
  ContinuePromise stale = ContinuePromise::makeEmpty();
  ContinueFuture future;
  CpuRowSlotTrace::Row row{};
  bool end = false;
  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    queue.enqueueLocked(makePayload("not starved"), wake, &row);
    EXPECT_EQ(row[3], 0);
    ASSERT_NE(queue.dequeueLocked(0, &end, &future, &stale), nullptr);
    EXPECT_EQ(queue.dequeueLocked(0, &end, &future, &stale), nullptr);
    // One driver is parked. One buffered payload can be consumed by the
    // other driver, so this first enqueue need not wake the parked driver.
    queue.enqueueLocked(makePayload("ready"), wake, &row);
    EXPECT_GT(row[3], 0);
    EXPECT_GE(row[4], row[3]);
    EXPECT_TRUE(wake.empty());
    ASSERT_NE(queue.dequeueLocked(1, &end, &future, &stale), nullptr);
    queue.enqueueLocked(makePayload("next"), wake, &row);
    EXPECT_GT(row[3], 0);
    queue.enqueueLocked(makePayload("already buffered"), wake, &row);
    EXPECT_EQ(row[3], 0);
  }
  for (auto& p : wake) {
    p.setValue();
  }
}

TEST_F(UcxCpuRowOutputQueueTest, handoffObservesWithoutChangingWakeSelection) {
  UcxCpuRowExchangeQueue queue(
      2, true, UcxCpuRowExchangeQueue::WakePolicy::kBacklog);
  std::vector<ContinuePromise> wakes;
  ContinuePromise stale = ContinuePromise::makeEmpty();
  ContinueFuture parked;
  CpuRowSlotTrace::Row row{};
  bool end = false;
  auto observed = [&]() {
    auto p = makePayload("bundle");
    p->observation = std::make_unique<CpuRowBundleObservation>();
    return p;
  };
  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    queue.enqueueLocked(makePayload("first"), wakes);
    auto busy = queue.dequeueLocked(0, &end, &parked, &stale);
    ASSERT_NE(busy, nullptr); // Driver 0 still owns the first bundle.
    ASSERT_EQ(queue.dequeueLocked(1, &end, &parked, &stale), nullptr);
    queue.enqueueLocked(observed(), wakes, &row);
    EXPECT_TRUE(wakes.empty()); // Not parked is not the same as ready for work.
    queue.enqueueLocked(observed(), wakes, &row);
    EXPECT_EQ(wakes.size(), 1);
    auto a = queue.dequeueLocked(0, &end, &parked, &stale);
    auto b = queue.dequeueLocked(0, &end, &parked, &stale);
    ASSERT_TRUE(a && b);
    const auto& x = a->observation->handoff;
    const auto& y = b->observation->handoff;
    EXPECT_EQ(x.consumers, 2);
    EXPECT_EQ(x.waiters, 1);
    EXPECT_EQ(x.selected, 0);
    EXPECT_EQ(x.queuedBefore, 0);
    EXPECT_EQ(y.waiters, 1);
    EXPECT_EQ(y.selected, 1);
    EXPECT_EQ(y.queuedBefore, 1);
    EXPECT_GT(x.enqueueNs, 0);
    EXPECT_GE(y.enqueueNs, x.enqueueNs);
    EXPECT_GE(x.dequeueNs, y.enqueueNs);
    EXPECT_GE(y.dequeueNs, x.dequeueNs);
    queue.enqueueLocked(observed(), wakes); // Slot trace off for this payload.
    auto off = queue.dequeueLocked(0, &end, &parked, &stale);
    ASSERT_NE(off, nullptr);
    EXPECT_EQ(off->observation->handoff.enqueueNs, 0);
    EXPECT_EQ(off->observation->handoff.dequeueNs, 0);
  }
  for (auto& w : wakes) {
    w.setValue();
  }
}

TEST_F(UcxCpuRowOutputQueueTest, wakeOnePerArrival) {
  using Policy = UcxCpuRowExchangeQueue::WakePolicy;
  for (auto policy : {Policy::kBacklog, Policy::kOne}) {
    UcxCpuRowExchangeQueue queue(4, true, policy);
    std::vector<ContinuePromise> wakes;
    ContinuePromise stale = ContinuePromise::makeEmpty();
    ContinueFuture parked[3];
    bool end = false;
    CpuRowSlotTrace::Row row{};
    {
      std::lock_guard<std::mutex> lock(queue.mutex());
      // Three parked drivers and one unparked driver, no intervening dequeues.
      for (int id = 0; id < 3; ++id) {
        EXPECT_EQ(queue.dequeueLocked(id, &end, &parked[id], &stale), nullptr);
      }
      for (int i = 0; i < 4; ++i) {
        auto payload = makePayload("bundle");
        payload->observation = std::make_unique<CpuRowBundleObservation>();
        auto& h = payload->observation->handoff;
        const auto before = wakes.size();
        queue.enqueueLocked(std::move(payload), wakes, &row);
        const int selected = policy == Policy::kOne ? i < 3 : i > 0;
        EXPECT_EQ(wakes.size(), before + selected);
        EXPECT_EQ(h.queuedBefore, i);
        EXPECT_EQ(h.waiters, 3 - static_cast<int>(before));
        EXPECT_EQ(h.selected, selected);
      }
    }
    for (auto& w : wakes) {
      w.setValue();
    }
  }
}

TEST_F(UcxCpuRowOutputQueueTest, wakeOneDoesNotChangeEos) {
  UcxCpuRowExchangeQueue queue(
      3, false, UcxCpuRowExchangeQueue::WakePolicy::kOne);
  std::vector<ContinuePromise> wakes;
  ContinuePromise stale = ContinuePromise::makeEmpty();
  ContinueFuture parked[3];
  bool end = false;
  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    queue.addSourceLocked("q.4.0", "q.3.1", {256, 128});
    queue.addSourceLocked("q.4.1", "q.3.1", {256, 128});
    for (int id = 0; id < 3; ++id) {
      EXPECT_EQ(queue.dequeueLocked(id, &end, &parked[id], &stale), nullptr);
    }
  }
  queue.noMoreSources();
  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    queue.enqueueLocked(nullptr, wakes);
    EXPECT_TRUE(wakes.empty());
    queue.enqueueLocked(nullptr, wakes);
    EXPECT_EQ(wakes.size(), 3);
  }
  for (auto& w : wakes) {
    w.setValue();
  }
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    registerFirstBackpressureWakeIsLinearizedWithDrain) {
  UcxCpuRowExchangeQueue queue(/*numberOfConsumers=*/1);
  std::vector<ContinuePromise> promises;
  int sourceA = 0;
  int sourceB = 0;
  int resumeA = 0;
  int resumeB = 0;

  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    queue.enqueueLocked(UcxCpuRowOutputQueueTest::makePayload("a"), promises);
    queue.enqueueLocked(UcxCpuRowOutputQueueTest::makePayload("b"), promises);
    queue.enqueueLocked(UcxCpuRowOutputQueueTest::makePayload("c"), promises);
    EXPECT_TRUE(queue.registerBackpressuredSourceLocked(
        &sourceA, /*highWaterMark=*/1, [&]() { ++resumeA; }));
    EXPECT_TRUE(queue.registerBackpressuredSourceLocked(
        &sourceB, /*highWaterMark=*/1, [&]() { ++resumeB; }));
  }
  EXPECT_TRUE(promises.empty());

  bool atEnd = false;
  ContinueFuture future;
  ContinuePromise stalePromise = ContinuePromise::makeEmpty();
  std::vector<std::function<void()>> resumes;
  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    EXPECT_NE(queue.dequeueLocked(0, &atEnd, &future, &stalePromise), nullptr);
    resumes = queue.takeBackpressuredSourcesLocked(/*lowWaterMark=*/1);
    EXPECT_TRUE(resumes.empty());

    EXPECT_NE(queue.dequeueLocked(0, &atEnd, &future, &stalePromise), nullptr);
    resumes = queue.takeBackpressuredSourcesLocked(/*lowWaterMark=*/1);
  }

  ASSERT_EQ(resumes.size(), 2);
  for (auto& resume : resumes) {
    resume();
  }
  EXPECT_EQ(resumeA, 1);
  EXPECT_EQ(resumeB, 1);

  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    EXPECT_TRUE(
        queue.takeBackpressuredSourcesLocked(/*lowWaterMark=*/1).empty());
  }
  EXPECT_EQ(resumeA, 1);
}

TEST_F(
    UcxCpuRowOutputQueueTest,
    drainFirstBackpressureRegistrationDoesNotPark) {
  UcxCpuRowExchangeQueue queue(/*numberOfConsumers=*/1);
  std::vector<ContinuePromise> promises;
  int source = 0;
  int resumeCount = 0;

  bool atEnd = false;
  ContinueFuture future;
  ContinuePromise stalePromise = ContinuePromise::makeEmpty();
  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    queue.enqueueLocked(UcxCpuRowOutputQueueTest::makePayload("a"), promises);
    queue.enqueueLocked(UcxCpuRowOutputQueueTest::makePayload("b"), promises);

    // Model the consumer winning queue_->mutex(): it crosses low water before
    // the source can register. The later registration must observe the
    // drained size and remain runnable instead of parking without a wake.
    EXPECT_NE(queue.dequeueLocked(0, &atEnd, &future, &stalePromise), nullptr);
    EXPECT_TRUE(
        queue.takeBackpressuredSourcesLocked(/*lowWaterMark=*/1).empty());
    EXPECT_FALSE(queue.registerBackpressuredSourceLocked(
        &source, /*highWaterMark=*/1, [&]() { ++resumeCount; }));
  }

  EXPECT_TRUE(promises.empty());
  EXPECT_EQ(resumeCount, 0);
}

TEST_F(UcxCpuRowOutputQueueTest, closeDropsRegisteredBackpressureCallbacks) {
  UcxCpuRowExchangeQueue queue(/*numberOfConsumers=*/1);
  std::vector<ContinuePromise> promises;
  int source = 0;
  int resumeCount = 0;

  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    queue.enqueueLocked(UcxCpuRowOutputQueueTest::makePayload("a"), promises);
    queue.enqueueLocked(UcxCpuRowOutputQueueTest::makePayload("b"), promises);
    EXPECT_TRUE(queue.registerBackpressuredSourceLocked(
        &source, /*highWaterMark=*/1, [&]() { ++resumeCount; }));
  }

  queue.close();

  {
    std::lock_guard<std::mutex> lock(queue.mutex());
    EXPECT_TRUE(
        queue.takeBackpressuredSourcesLocked(/*lowWaterMark=*/1).empty());
  }
  EXPECT_TRUE(promises.empty());
  EXPECT_EQ(resumeCount, 0);
}

} // namespace facebook::velox::ucx_exchange
