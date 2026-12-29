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
#include "velox/experimental/ucx-exchange/UcxOutputQueueManager.h"
#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <folly/Executor.h>
#include <folly/ScopeGuard.h>
#include <folly/synchronization/EventCount.h>
#include <gtest/gtest.h>
#include <rmm/device_buffer.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/ExchangeTransportRegistry.h"
#include "velox/exec/OutputTransportRegistry.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#include "velox/experimental/ucx-exchange/UcxExchangeRegistration.h"
#include "velox/experimental/ucx-exchange/tests/UcxPartitionedOutputMock.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

using namespace facebook::velox::ucx_exchange;
using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::core;

class UcxOutputQueueManagerTest : public testing::Test {
 protected:
  UcxOutputQueueManagerTest() {}

  void SetUp() override {
    pool_ = facebook::velox::memory::memoryManager()->addLeafPool();
    queueManager_ = std::make_shared<UcxOutputQueueManager>();
  }

  std::shared_ptr<Task> initializeTask(
      const std::string& taskId,
      int numDestinations,
      int numDrivers,
      core::PartitionedOutputNode::Kind kind =
          core::PartitionedOutputNode::Kind::kPartitioned,
      uint64_t maxOutputBufferSize = FOUR_GBYTES) {
    auto task = createSourceTask(
        taskId, pool_, UcxTestData::kTestRowType, maxOutputBufferSize);

    queueManager_->initializeTask(
        task, kind, numDestinations, numDrivers, /*transportOptions=*/"");
    return task;
  }

  std::unique_ptr<cudf::packed_columns> makePackedColumns(std::size_t numRows) {
    cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
    auto table = facebook::velox::ucx_exchange::makeTable(
        numRows, UcxTestData::kTestRowType, stream);
    auto cols = std::make_unique<cudf::packed_columns>(
        cudf::pack(table->view(), stream));
    stream.sync();
    return cols;
  }

  std::unique_ptr<cudf::packed_columns> makeZeroColumnPackedColumns() {
    cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
    cudf::table table;
    auto cols = std::make_unique<cudf::packed_columns>(
        cudf::pack(table.view(), stream));
    stream.sync();
    return cols;
  }

  void enqueue(std::string_view taskId, vector_size_t size) {
    enqueue(taskId, 0, size);
  }

  void enqueue(std::string_view taskId, int destination, vector_size_t size) {
    auto data = makePackedColumns(size);
    queueManager_->enqueue(taskId, destination, std::move(data), size);
  }

  void noMoreData(std::string_view taskId) {
    queueManager_->noMoreData(taskId);
  }

  void fetch(
      std::string_view taskId,
      int destination,
      bool expectedEndMarker = false) {
    bool receivedData = false;
    queueManager_->getDataWithQueue(
        taskId,
        destination,
        [destination, expectedEndMarker, &receivedData](
            std::shared_ptr<UcxOutputQueue> outputQueue,
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t /*numRows*/,
            std::vector<int64_t> remainingBytes) {
          ASSERT_EQ(expectedEndMarker, data == nullptr)
              << "for destination " << destination;
          if (data) {
            outputQueue->releaseInFlightBytes(
                destination, static_cast<int64_t>(data->gpu_data->size()), 1);
          }
          receivedData = true;
        });
    ASSERT_TRUE(receivedData) << "for destination " << destination;
  }

  UcxDataAvailableCallback receiveEndMarker(
      int destination,
      bool& receivedEndMarker) {
    return [destination, &receivedEndMarker](
               std::shared_ptr<cudf::packed_columns> data,
               vector_size_t /*numRows*/,
               std::vector<int64_t> remainingBytes) {
      EXPECT_FALSE(receivedEndMarker) << "for destination " << destination;
      EXPECT_TRUE(data == nullptr) << "for destination " << destination;
      EXPECT_TRUE(remainingBytes.empty());
      receivedEndMarker = true;
    };
  }

  void fetchEndMarker(std::string_view taskId, int destination) {
    bool receivedData = false;
    queueManager_->getData(
        taskId, destination, receiveEndMarker(destination, receivedData));
    EXPECT_TRUE(receivedData) << "for destination " << destination;
    queueManager_->deleteResults(taskId, destination);
  }

  void deleteResults(std::string_view taskId, int destination) {
    queueManager_->deleteResults(taskId, destination);
  }

  void registerForEndMarker(
      std::string_view taskId,
      int destination,
      bool& receivedEndMarker) {
    receivedEndMarker = false;
    queueManager_->getData(
        taskId, destination, receiveEndMarker(destination, receivedEndMarker));
    EXPECT_FALSE(receivedEndMarker) << "for destination " << destination;
  }

  UcxDataAvailableCallback receiveData(int destination, bool& receivedData) {
    receivedData = false;
    return [destination, &receivedData](
               std::shared_ptr<cudf::packed_columns> data,
               vector_size_t /*numRows*/,
               std::vector<int64_t> /*remainingBytes*/) {
      EXPECT_FALSE(receivedData) << "for destination " << destination;
      EXPECT_TRUE(data != nullptr) << "for destination " << destination;
      receivedData = true;
    };
  }

  void registerForData(
      std::string_view taskId,
      int destination,
      bool& receivedData) {
    receivedData = false;
    queueManager_->getDataWithQueue(
        taskId,
        destination,
        [destination, &receivedData](
            std::shared_ptr<UcxOutputQueue> outputQueue,
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t /*numRows*/,
            std::vector<int64_t> /*remainingBytes*/) {
          EXPECT_FALSE(receivedData) << "for destination " << destination;
          EXPECT_NE(outputQueue, nullptr) << "for destination " << destination;
          EXPECT_NE(data, nullptr) << "for destination " << destination;
          if (outputQueue && data) {
            outputQueue->releaseInFlightBytes(
                destination, static_cast<int64_t>(data->gpu_data->size()), 1);
          }
          receivedData = true;
        });
    EXPECT_FALSE(receivedData) << "for destination " << destination;
  }

  void dataFetcher(
      std::string_view taskId,
      int destination,
      int64_t& fetchedPackedColumns,
      bool earlyTermination) {
    int64_t received{0};
    while (true) {
      if (earlyTermination && folly::Random().oneIn(200)) {
        queueManager_->deleteResults(taskId, destination);
        return;
      }
      bool atEnd{false};
      folly::EventCount dataWait;
      auto dataWaitKey = dataWait.prepareWait();
      queueManager_->getDataWithQueue(
          taskId,
          destination,
          [&](std::shared_ptr<UcxOutputQueue> outputQueue,
              std::shared_ptr<cudf::packed_columns> data,
              vector_size_t /*numRows*/,
              std::vector<int64_t> /*remainingBytes*/) {
            if (data == nullptr) {
              atEnd = true;
            } else {
              received++;
              outputQueue->releaseInFlightBytes(
                  destination, static_cast<int64_t>(data->gpu_data->size()), 1);
            }
            dataWait.notify();
          });
      dataWait.wait(dataWaitKey);
      if (atEnd) {
        break;
      }
    }
    queueManager_->deleteResults(taskId, destination);
    // out of order requests are allowed (fetch after delete)
    {
      struct Response {
        std::shared_ptr<cudf::packed_columns> data;
        std::vector<int64_t> remainingBytes;
      };
      folly::Promise<Response> promise;
      auto future = promise.getSemiFuture();
      queueManager_->getData(
          taskId,
          destination,
          [&promise](
              std::shared_ptr<cudf::packed_columns> data,
              vector_size_t /*numRows*/,
              std::vector<int64_t> remainingBytes) {
            promise.setValue(
                Response{std::move(data), std::move(remainingBytes)});
          });
      future.wait();
      ASSERT_TRUE(future.isReady());
      auto& response = future.value();
      ASSERT_EQ(response.remainingBytes.size(), 0);
      ASSERT_EQ(response.data, nullptr);
    }

    fetchedPackedColumns = received;
  }

  std::shared_ptr<facebook::velox::memory::MemoryPool> pool_;
  std::shared_ptr<UcxOutputQueueManager> queueManager_;
};

// Drives all eight exec::OutputBufferManager virtuals through a base-class
// pointer, which is the only surface exec::Task and the Presto stats layer see.
// The utilization pair is pinned to the queue's own byte accounting rather than
// to a loose bound, so a constant-returning implementation cannot satisfy it.
TEST_F(UcxOutputQueueManagerTest, implementsOutputBufferManager) {
  static_assert(
      std::is_base_of_v<exec::OutputBufferManager, UcxOutputQueueManager>);

  std::shared_ptr<exec::OutputBufferManager> mgr = queueManager_;
  ASSERT_NE(mgr, nullptr);

  // An unknown task is tolerated by every method, and the two observability
  // methods report "no answer" rather than inventing one.
  const std::string unknownTaskId = "outputBufferManagerIface.unknown";
  EXPECT_NO_THROW(mgr->toString(unknownTaskId));
  EXPECT_FALSE(mgr->updateNumDrivers(unknownTaskId, 1));
  EXPECT_FALSE(mgr->updateOutputBuffers(unknownTaskId, 1, true));
  EXPECT_EQ(mgr->stats(unknownTaskId), std::nullopt);
  EXPECT_EQ(mgr->getUtilization(unknownTaskId), std::nullopt);
  EXPECT_EQ(mgr->isOverutilized(unknownTaskId), std::nullopt);

  // Use an id unique to this case: the manager is a process-wide singleton
  // shared with every other case in the binary.
  const std::string taskId = "outputBufferManagerIface";
  const int numDestinations = 2;
  // A capacity small enough that a handful of pages crosses the
  // over-utilization threshold, so isOverutilized() is seen in both states.
  const uint64_t maxOutputBufferSize{4'096};
  auto task = initializeTask(
      taskId,
      numDestinations,
      1 /*numDrivers*/,
      core::PartitionedOutputNode::Kind::kPartitioned,
      maxOutputBufferSize);

  // Empty but bounded: a real ratio of exactly zero, which is a different
  // answer from the unbounded placeholder queue's nullopt (see
  // lateTaskCreation).
  auto stats = mgr->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  ASSERT_EQ(stats->bufferedBytes, 0);
  EXPECT_EQ(mgr->getUtilization(taskId), 0.0);
  EXPECT_EQ(mgr->isOverutilized(taskId), false);

  // One page: utilization is queued bytes over the configured capacity.
  // Producers are only blocked *after* adding data (UcxOutputQueue::
  // checkBlocked), so queuedBytes_ may exceed maxSize_ and the ratio is not
  // bounded by 1.0.
  enqueue(taskId, 0, /*size=*/10);
  stats = mgr->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  const int64_t bufferedBytes = stats->bufferedBytes;
  ASSERT_GT(bufferedBytes, 0);

  auto utilization = mgr->getUtilization(taskId);
  ASSERT_TRUE(utilization.has_value());
  EXPECT_GT(*utilization, 0.0);
  EXPECT_DOUBLE_EQ(
      *utilization, bufferedBytes / static_cast<double>(maxOutputBufferSize));

  const auto halfCapacity = static_cast<int64_t>(maxOutputBufferSize / 2);
  auto overutilized = mgr->isOverutilized(taskId);
  ASSERT_TRUE(overutilized.has_value());
  EXPECT_EQ(*overutilized, bufferedBytes > halfCapacity);

  // Fill past half the capacity: the flag must follow the queued bytes. The
  // iteration bound only stops a runaway loop if enqueue ever stops
  // accumulating; the assertion after it is what the case actually checks.
  for (int i = 0; i < 100 && mgr->stats(taskId)->bufferedBytes <= halfCapacity;
       ++i) {
    enqueue(taskId, 0, /*size=*/10);
  }
  ASSERT_GT(mgr->stats(taskId)->bufferedBytes, halfCapacity);
  EXPECT_EQ(mgr->isOverutilized(taskId), true);
  ASSERT_TRUE(mgr->getUtilization(taskId).has_value());
  EXPECT_GT(*mgr->getUtilization(taskId), 0.5);

  EXPECT_TRUE(mgr->updateNumDrivers(taskId, 2));
  EXPECT_TRUE(mgr->updateOutputBuffers(taskId, numDestinations, true));
  EXPECT_FALSE(mgr->toString(taskId).empty());

  mgr->removeTask(taskId);
  EXPECT_EQ(mgr->stats(taskId), std::nullopt);
}

// The output half of the kUcx registration: the entry the manager is published
// under, and that a second registration replaces rather than rejects.
TEST_F(UcxOutputQueueManagerTest, registersUcxOutputTransport) {
  // Start from a clean baseline so this case does not depend on registration
  // state left behind by other suites in the binary. unregisterAll() re-seeds
  // the built-in in-memory default, so only kUcx is actually cleared.
  exec::OutputTransportRegistry::unregisterAll();
  ASSERT_EQ(
      exec::OutputTransportRegistry::tryGet(
          std::string{core::TransportKind::kUcx}),
      nullptr);

  registerUcxTransports();
  auto entry = exec::OutputTransportRegistry::tryGet(
      std::string{core::TransportKind::kUcx});
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->manager, UcxOutputQueueManager::getInstanceRef());
  EXPECT_TRUE(static_cast<bool>(entry->makeOutputOperator));

  // Idempotent: a second call replaces the entry rather than throwing on the
  // duplicate key.
  registerUcxTransports();
  auto entryAfterSecondCall = exec::OutputTransportRegistry::tryGet(
      std::string{core::TransportKind::kUcx});
  ASSERT_NE(entryAfterSecondCall, nullptr);
  EXPECT_EQ(
      entryAfterSecondCall->manager, UcxOutputQueueManager::getInstanceRef());

  // unregisterUcxTransports() erases kUcx from both registries and leaves the
  // in-memory default alone.
  unregisterUcxTransports();
  EXPECT_EQ(
      exec::OutputTransportRegistry::tryGet(
          std::string{core::TransportKind::kUcx}),
      nullptr);
  EXPECT_EQ(
      exec::ExchangeTransportRegistry::tryGet(
          std::string{core::TransportKind::kUcx}),
      nullptr);
  EXPECT_NE(
      exec::OutputTransportRegistry::tryGet(
          std::string{core::TransportKind::kInMemory}),
      nullptr);
}

class TestExchangeServerLifecycle : public UcxExchangeServerLifecycle {
 public:
  TestExchangeServerLifecycle(std::string taskId, uint32_t destination)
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

 private:
  const PartitionKey key_;
  std::atomic<int> abortRequests_{0};
  std::atomic<bool> abortRequested_{false};
  std::atomic<bool> closed_{false};
  std::atomic<bool> activated_{false};
};

using ExchangeServerAdmission = UcxOutputQueueManager::ExchangeServerAdmission;

TEST(GpuHandshakeResponseTest, admissionStatusPreservesWireLayout) {
  HandshakeResponse accepted;
  EXPECT_FALSE(accepted.isIntraNodeTransfer);
  EXPECT_EQ(accepted.status, GpuHandshakeResponseStatus::kAccepted);

  HandshakeResponse rejected;
  rejected.status = GpuHandshakeResponseStatus::kTaskRemoved;

  EXPECT_EQ(sizeof(rejected), sizeof(accepted));
  EXPECT_EQ(rejected.status, GpuHandshakeResponseStatus::kTaskRemoved);
}

TEST(GpuAbortProtocolTest, usesDedicatedTaskScopedControlTags) {
  constexpr uint32_t kTaskHash = 0xa1b2c3d4;
  const auto ackTag = getGpuHandshakeAckTag(kTaskHash);
  const auto abortTag = getGpuAbortTag(kTaskHash);

  EXPECT_EQ(ackTag >> 32, kTaskHash);
  EXPECT_EQ(ackTag & 0xff000000ULL, GPU_HANDSHAKE_ACK_TAG);
  EXPECT_EQ(ackTag & 0x00ffffffULL, 0);
  EXPECT_EQ(abortTag >> 32, kTaskHash);
  EXPECT_EQ(abortTag & 0xff000000ULL, GPU_ABORT_TAG);
  EXPECT_EQ(abortTag & 0x00ffffffULL, 0);
  EXPECT_NE(abortTag, ackTag);
  EXPECT_NE(ackTag, getHandshakeAckTag(kTaskHash));
  EXPECT_NE(abortTag, getCpuRowAbortTag(kTaskHash));
  EXPECT_NE(abortTag, getMetadataTag(kTaskHash, 0));
  EXPECT_NE(abortTag, getDataTag(kTaskHash, 0));

  GpuHandshakeAckHeader ack;
  EXPECT_EQ(ack.magic, kGpuHandshakeAckMagic);
  EXPECT_EQ(ack.version, kGpuHandshakeAckVersion);
  EXPECT_EQ(ack.headerSize, sizeof(GpuHandshakeAckHeader));

  GpuAbortHeader abort;
  EXPECT_EQ(abort.magic, kGpuAbortMagic);
  EXPECT_EQ(abort.version, kGpuAbortVersion);
  EXPECT_EQ(abort.headerSize, sizeof(GpuAbortHeader));
}

TEST(GpuMetadataProtocolTest, preservesLogicalRowCount) {
  MetadataMsg metadata;
  metadata.cudfMetadata = std::make_unique<std::vector<uint8_t>>(
      std::initializer_list<uint8_t>{1, 2, 3, 4});
  metadata.dataSizeBytes = 37;
  metadata.numRows = 123;
  metadata.remainingBytes = {19, 7};
  metadata.atEnd = false;

  auto [serialized, size] = metadata.serialize();
  EXPECT_EQ(size, metadata.getSerializedSize());
  auto decoded = MetadataMsg::deserializeMetadataMsg(serialized.get(), size);
  EXPECT_EQ(*decoded.cudfMetadata, *metadata.cudfMetadata);
  EXPECT_EQ(decoded.dataSizeBytes, metadata.dataSizeBytes);
  EXPECT_EQ(decoded.numRows, metadata.numRows);
  EXPECT_EQ(decoded.remainingBytes, metadata.remainingBytes);
  EXPECT_EQ(decoded.atEnd, metadata.atEnd);

  // The combined wire format requires the complete, bounded record.
  EXPECT_ANY_THROW(
      MetadataMsg::deserializeMetadataMsg(serialized.get(), size - 1));
}

TEST_F(UcxOutputQueueManagerTest, preservesLogicalRowCount) {
  const std::string taskId = "logical-row-count";
  constexpr vector_size_t kNumRows = 17;
  initializeTask(taskId, 1, 1);
  queueManager_->enqueue(taskId, 0, makeZeroColumnPackedColumns(), kNumRows);

  std::shared_ptr<cudf::packed_columns> received;
  vector_size_t receivedRows = 0;
  auto stableQueue = queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue>,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t>) {
        received = std::move(data);
        receivedRows = numRows;
      });
  ASSERT_NE(received, nullptr);
  ASSERT_NE(stableQueue, nullptr);
  EXPECT_EQ(receivedRows, kNumRows);
  EXPECT_EQ(cudf::unpack(*received).num_rows(), 0);
  const auto bytes = received->gpu_data->size();
  received.reset();
  stableQueue->releaseInFlightBytes(0, bytes, 1);
  noMoreData(taskId);
  fetchEndMarker(taskId, 0);
  queueManager_->removeTask(taskId);
}

TEST_F(
    UcxOutputQueueManagerTest,
    abnormalTaskRemovalAbortsAllAndOnlyMatchingServers) {
  auto taskA = initializeTask(
      "gpu-aborted-task-a", 2 /* numDestinations */, 1 /* numDrivers */);
  auto taskB = initializeTask(
      "gpu-unrelated-task-b", 1 /* numDestinations */, 1 /* numDrivers */);

  auto a0 = std::make_shared<TestExchangeServerLifecycle>(taskA->taskId(), 0);
  auto a0Duplicate =
      std::make_shared<TestExchangeServerLifecycle>(taskA->taskId(), 0);
  auto a1 = std::make_shared<TestExchangeServerLifecycle>(taskA->taskId(), 1);
  auto b0 = std::make_shared<TestExchangeServerLifecycle>(taskB->taskId(), 0);

  EXPECT_EQ(
      queueManager_->registerExchangeServer(a0),
      ExchangeServerAdmission::kAccepted);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(a0Duplicate),
      ExchangeServerAdmission::kDuplicateServer);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(a1),
      ExchangeServerAdmission::kAccepted);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(b0),
      ExchangeServerAdmission::kAccepted);
  EXPECT_TRUE(a0->isActivated());
  EXPECT_FALSE(a0Duplicate->isActivated());
  EXPECT_TRUE(a1->isActivated());
  EXPECT_TRUE(b0->isActivated());
  EXPECT_EQ(a0Duplicate->abortRequests(), 1);

  taskA->requestAbort().wait();
  queueManager_->removeTask(taskA->taskId());

  EXPECT_EQ(a0->abortRequests(), 1);
  EXPECT_EQ(a0Duplicate->abortRequests(), 1);
  EXPECT_EQ(a1->abortRequests(), 1);
  EXPECT_EQ(b0->abortRequests(), 0);

  // Repeated removal preserves the tombstone and does not reissue aborts.
  queueManager_->removeTask(taskA->taskId());
  EXPECT_EQ(a0->abortRequests(), 1);
  EXPECT_EQ(a1->abortRequests(), 1);

  auto late = std::make_shared<TestExchangeServerLifecycle>(taskA->taskId(), 0);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(late),
      ExchangeServerAdmission::kTaskRemoved);
  EXPECT_EQ(late->abortRequests(), 1);

  queueManager_->unregisterExchangeServer(b0);
  taskB->requestAbort().wait();
  queueManager_->removeTask(taskB->taskId());
  EXPECT_EQ(b0->abortRequests(), 0);
}

TEST_F(
    UcxOutputQueueManagerTest,
    finishedTaskServersDrainInsteadOfBeingAborted) {
  const std::string taskId = "gpu-normally-finished-task";
  auto task =
      initializeTask(taskId, 1 /* numDestinations */, 1 /* numDrivers */);
  auto active = std::make_shared<TestExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(active),
      ExchangeServerAdmission::kAccepted);

  task->testingFinish();
  queueManager_->removeTask(taskId);
  EXPECT_EQ(active->abortRequests(), 0);

  auto late = std::make_shared<TestExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(late),
      ExchangeServerAdmission::kTaskRemoved);
  EXPECT_FALSE(late->isActivated());
  EXPECT_EQ(late->abortRequests(), 1);

  auto reusedTask = createSourceTask(taskId, pool_, UcxTestData::kTestRowType);
  EXPECT_ANY_THROW(queueManager_->initializeTask(
      reusedTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      1 /* numDestinations */,
      1 /* numDrivers */));
  reusedTask->requestAbort().wait();
}

TEST_F(
    UcxOutputQueueManagerTest,
    removedTaskTombstoneRejectsLateServerAndReinitialization) {
  const std::string taskId = "gpu-removed-before-initialization";

  queueManager_->removeTask(taskId);
  queueManager_->removeTask(taskId);

  auto late = std::make_shared<TestExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(late),
      ExchangeServerAdmission::kTaskRemoved);
  EXPECT_EQ(late->abortRequests(), 1);

  auto task = createSourceTask(taskId, pool_, UcxTestData::kTestRowType);
  EXPECT_ANY_THROW(queueManager_->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      1 /* numDestinations */,
      1 /* numDrivers */));
  task->requestAbort().wait();
}

TEST_F(UcxOutputQueueManagerTest, serverMayArriveBeforeTaskInitialization) {
  const std::string taskId = "gpu-server-before-task-initialization";
  auto early = std::make_shared<TestExchangeServerLifecycle>(taskId, 0);
  EXPECT_EQ(
      queueManager_->registerExchangeServer(early),
      ExchangeServerAdmission::kAccepted);
  EXPECT_TRUE(early->isActivated());

  auto task =
      initializeTask(taskId, 1 /* numDestinations */, 1 /* numDrivers */);
  EXPECT_EQ(early->abortRequests(), 0);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
  EXPECT_EQ(early->abortRequests(), 1);
}

TEST_F(UcxOutputQueueManagerTest, diagnostics) {
  const std::string taskId = "diagnostics";
  initializeTask(taskId, 2 /* numDestinations */, 1 /* numDrivers */);

  const auto diagnostics = queueManager_->toString(taskId);
  EXPECT_NE(
      diagnostics.find("UcxOutputQueue task=" + taskId), std::string::npos);
  EXPECT_NE(diagnostics.find("queues="), std::string::npos);
  EXPECT_NE(diagnostics.find("numFinished=0/1"), std::string::npos);

  queueManager_->removeTask(taskId);
  EXPECT_EQ(
      queueManager_->toString(taskId),
      "UcxOutputQueue[" + taskId + " not found]");
}

TEST_F(UcxOutputQueueManagerTest, basicPartitioned) {
  vector_size_t size = 100;
  std::string taskId = "basic-partitioned";
  auto task = initializeTask(taskId, 5 /* numDestinations*/, 1 /*numDrivers*/);

  ASSERT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 5; ++destination) {
    enqueue(taskId, destination, size);
  }
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 5; destination++) {
    fetch(taskId, destination);
  }

  EXPECT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 3; destination++) {
    enqueue(taskId, destination, size);
  }

  for (int destination = 0; destination < 3; destination++) {
    fetch(taskId, destination);
  }

  // destinations 0-2 received 2 packed_columns each
  // destinations 3-4 received 1 packed_columns each

  bool receivedEndMarker3;
  registerForEndMarker(taskId, 3, receivedEndMarker3);

  bool receivedData4;
  registerForData(taskId, 4, receivedData4);

  enqueue(taskId, 4, size);
  EXPECT_TRUE(receivedData4);

  noMoreData(taskId);
  EXPECT_TRUE(receivedEndMarker3);
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 3; destination++) {
    fetchEndMarker(taskId, destination);
  }

  EXPECT_TRUE(task->isRunning());

  deleteResults(taskId, 3);
  fetchEndMarker(taskId, 4);
  EXPECT_TRUE(queueManager_->isFinished(taskId));

  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}

TEST_F(UcxOutputQueueManagerTest, invalidReaderDestinations) {
  const std::string taskId = "invalidReaderDestinations";
  initializeTask(taskId, 1, 1);
  for (int destination : {-1, 1, std::numeric_limits<int>::max()}) {
    bool receivedEnd{false};
    queueManager_->getData(
        taskId, destination, receiveEndMarker(destination, receivedEnd));
    EXPECT_TRUE(receivedEnd);
    queueManager_->deleteResults(taskId, destination);
  }
  noMoreData(taskId);
  fetchEndMarker(taskId, 0);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, basicAsyncFetch) {
  const vector_size_t size = 10;
  const std::string taskId = "basic-async-fetch";
  int numPartitions = 1;
  bool earlyTermination = false;

  initializeTask(taskId, numPartitions, 1);

  // asynchronously fetch data.
  int64_t fetchedPackedColumns = 0;
  std::thread thread([&]() {
    dataFetcher(taskId, 0, fetchedPackedColumns, earlyTermination);
  });
  const int totalPackedColumns = 100;
  int64_t producedPackedColumns = 0;

  for (int i = 0; i < totalPackedColumns; ++i) {
    const int partition = 0;
    try {
      enqueue(taskId, partition, size);
    } catch (...) {
      // Early termination might cause the task to fail early.
      ASSERT_TRUE(earlyTermination);
      break;
    }
    ++producedPackedColumns;
    if (folly::Random().oneIn(4)) {
      std::this_thread::sleep_for(std::chrono::microseconds(5)); // NOLINT
    }
  }
  noMoreData(taskId);

  thread.join();

  if (!earlyTermination) {
    ASSERT_EQ(fetchedPackedColumns, producedPackedColumns);
  }
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, lateTaskCreation) {
  const vector_size_t size = 10;
  const std::string taskId = "lateTaskCreation.placeholder";
  int numPartitions = 1;
  int destination = 0;

  // Fetch data from a non-existing task.
  struct Response {
    std::shared_ptr<UcxOutputQueue> outputQueue;
    std::shared_ptr<cudf::packed_columns> data;
    std::vector<int64_t> remainingBytes;
  };
  folly::Promise<Response> promise;
  auto future = promise.getSemiFuture();
  queueManager_->getDataWithQueue(
      taskId,
      destination,
      [&promise](
          std::shared_ptr<UcxOutputQueue> outputQueue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t /*numRows*/,
          std::vector<int64_t> remainingBytes) {
        promise.setValue(
            Response{
                std::move(outputQueue),
                std::move(data),
                std::move(remainingBytes)});
      });

  // A placeholder has no configured capacity until initializeTask().
  std::shared_ptr<exec::OutputBufferManager> mgr = queueManager_;
  EXPECT_EQ(mgr->getUtilization(taskId), std::nullopt);
  EXPECT_EQ(mgr->isOverutilized(taskId), std::nullopt);

  // initialize task.
  auto task = initializeTask(taskId, numPartitions, 1);
  // enqueue some data.
  enqueue(taskId, destination, size);
  noMoreData(taskId);
  uint32_t i = 0;
  while (true) {
    ++i;
    future.wait();
    ASSERT_TRUE(future.isReady());
    Response& response = future.value();
    if (!response.data) {
      // nullptr -> end of transmission.
      break;
    }
    response.outputQueue->releaseInFlightBytes(
        destination, static_cast<int64_t>(response.data->gpu_data->size()), 1);
    folly::Promise<Response> promise;
    future = promise.getSemiFuture();
    queueManager_->getDataWithQueue(
        taskId,
        destination,
        [&promise](
            std::shared_ptr<UcxOutputQueue> outputQueue,
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t /*numRows*/,
            std::vector<int64_t> remainingBytes) {
          promise.setValue(
              Response{
                  std::move(outputQueue),
                  std::move(data),
                  std::move(remainingBytes)});
        });
  }
  ASSERT_EQ(i, 2);

  queueManager_->deleteResults(taskId, destination);
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}

TEST_F(UcxOutputQueueManagerTest, pendingReadersBeforeInitialization) {
  for (auto kind :
       {core::PartitionedOutputNode::Kind::kPartitioned,
        core::PartitionedOutputNode::Kind::kBroadcast}) {
    SCOPED_TRACE(kind);
    const std::string taskId =
        fmt::format("pendingBeforeInit.{}", static_cast<int>(kind));
    bool receivedEnd{false};
    queueManager_->getData(taskId, 3, receiveEndMarker(3, receivedEnd));
    EXPECT_FALSE(receivedEnd);
    bool receivedData{false};
    queueManager_->getData(taskId, 0, receiveData(0, receivedData));
    int endCount{0};
    queueManager_->getData(
        taskId,
        std::numeric_limits<int>::max(),
        [&](std::shared_ptr<cudf::packed_columns> data,
            vector_size_t,
            std::vector<int64_t>) {
          EXPECT_EQ(data, nullptr);
          EXPECT_TRUE(queueManager_->stats(taskId).has_value());
          ++endCount;
        });
    EXPECT_FALSE(queueManager_->isFinished(taskId));
    initializeTask(taskId, 1, 1, kind);
    EXPECT_EQ(
        endCount,
        kind == core::PartitionedOutputNode::Kind::kPartitioned ? 1 : 0);
    enqueue(taskId, 0, 10);
    EXPECT_TRUE(receivedData);
    EXPECT_NO_THROW(queueManager_->updateOutputBuffers(taskId, 1, true));
    EXPECT_TRUE(receivedEnd);
    EXPECT_EQ(endCount, 1);
    noMoreData(taskId);
    fetchEndMarker(taskId, 0);
    EXPECT_TRUE(queueManager_->isFinished(taskId));
    queueManager_->removeTask(taskId);
  }
}

TEST_F(UcxOutputQueueManagerTest, multiFetchers) {
  const std::vector<bool> earlyTerminations = {false, true};
  for (const auto earlyTermination : earlyTerminations) {
    SCOPED_TRACE(fmt::format("earlyTermination {}", earlyTermination));

    const vector_size_t size = 10;
    const std::string taskId =
        earlyTermination ? "multi-fetchers-early" : "multi-fetchers-complete";
    int numPartitions = 10;
    initializeTask(taskId, numPartitions, 1);

    // create one thread per partition to asynchronously fetch data.
    std::vector<std::thread> threads;
    std::vector<int64_t> fetchedPackedColumns(numPartitions, 0);

    for (size_t i = 0; i < numPartitions; ++i) {
      threads.emplace_back([&, i]() {
        dataFetcher(taskId, i, fetchedPackedColumns.at(i), earlyTermination);
      });
    }

    // enqueue packed columns.
    folly::Random::DefaultGenerator rng;
    rng.seed(1234);
    const int totalPackedColumns = 1000;
    std::vector<int64_t> producedPackedColumns(numPartitions, 0);
    for (int i = 0; i < totalPackedColumns; ++i) {
      // randomly chose a partition.
      const int partition = folly::Random().rand32(rng) % numPartitions;
      try {
        enqueue(taskId, partition, size);
      } catch (...) {
        // Early termination might cause the task to fail early.
        ASSERT_TRUE(earlyTermination);
        break;
      }
      ++producedPackedColumns[partition];
      if (folly::Random().oneIn(4)) {
        std::this_thread::sleep_for(std::chrono::microseconds(5)); // NOLINT
      }
    }
    noMoreData(taskId);

    for (int i = 0; i < threads.size(); ++i) {
      threads[i].join();
    }

    if (!earlyTermination) {
      for (int i = 0; i < numPartitions; ++i) {
        ASSERT_EQ(fetchedPackedColumns[i], producedPackedColumns[i]);
      }
    }
    queueManager_->removeTask(taskId);
  }
}

// UcxPartitionedOutputMock waits while the queue is over capacity, as
// UcxPartitionedOutput does. A task then keeps at most its capacity plus one
// chunk per driver queued, however much the mock has left to send, which is
// what bounds the GPU memory of the exchange tests.
TEST_F(UcxOutputQueueManagerTest, mockProducersWaitOverCapacity) {
  const std::string taskId = "mockBackpressure";
  const int numDrivers = 4;
  const int numPartitions = 1;
  const int numChunks = 100;
  const vector_size_t numRowsPerChunk = 10'000;
  // Chunks of the same number of rows have the same size.
  const int64_t chunkBytes =
      makePackedColumns(numRowsPerChunk)->gpu_data->size();
  const int64_t capacity = 4 * chunkBytes;
  initializeTask(
      taskId,
      numPartitions,
      numDrivers,
      core::PartitionedOutputNode::Kind::kPartitioned,
      capacity);

  UcxPartitionedOutputMock mock(
      taskId, numDrivers, numPartitions, numChunks, numRowsPerChunk);
  mock.run();

  // Without a consumer the producers fill the queue and wait. The queue stops
  // growing then; without the wait it would stop growing only once it holds
  // every chunk.
  int64_t bufferedBytes = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (true) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto current = queueManager_->stats(taskId)->bufferedBytes;
    if (current >= capacity && current == bufferedBytes) {
      break;
    }
    bufferedBytes = current;
    if (std::chrono::steady_clock::now() > deadline) {
      ADD_FAILURE() << "The queue did not reach its capacity";
      break;
    }
  }
  const auto stats = queueManager_->stats(taskId);
  EXPECT_LE(stats->bufferedBytes, capacity + numDrivers * chunkBytes);
  EXPECT_LT(stats->totalPagesSent, numDrivers * numChunks);
  EXPECT_FALSE(stats->noMoreData);

  // A consumer that drains the queue lets the producers finish.
  int64_t fetchedChunks = 0;
  auto drained = std::async(std::launch::async, [&]() {
    dataFetcher(taskId, 0, fetchedChunks, false);
  });
  auto joined = std::async(std::launch::async, [&]() { mock.joinThreads(); });
  const auto drainDeadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  if (joined.wait_until(drainDeadline) != std::future_status::ready ||
      drained.wait_until(drainDeadline) != std::future_status::ready) {
    ADD_FAILURE() << "The producers or the consumer did not finish";
    // Producers that return early do not call noMoreData(), so the consumer
    // gets its end marker from removeTask().
    mock.requestStop();
    joined.wait();
    queueManager_->removeTask(taskId);
  }
  drained.get();
  EXPECT_EQ(fetchedChunks, numDrivers * numChunks);
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, removedPlaceholderEndsNewDestinations) {
  const std::string taskId = "adaptive.transport.removedPlaceholder";
  bool originalEnded = false;
  auto stableQueue = queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t> remainingBytes) {
        EXPECT_NE(queue, nullptr);
        EXPECT_EQ(data, nullptr);
        EXPECT_EQ(numRows, 0);
        EXPECT_TRUE(remainingBytes.empty());
        originalEnded = true;
      });
  ASSERT_NE(stableQueue, nullptr);
  EXPECT_FALSE(originalEnded);
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(originalEnded);

  // Model getData retaining the exact queue immediately before removal, then
  // entering the queue after terminate() for a previously absent destination.
  bool lateDestinationEnded = false;
  stableQueue->getData(
      3,
      [&](std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t> remainingBytes) {
        EXPECT_EQ(data, nullptr);
        EXPECT_EQ(numRows, 0);
        EXPECT_TRUE(remainingBytes.empty());
        lateDestinationEnded = true;
      });
  EXPECT_TRUE(lateDestinationEnded);
  // Also clear a pending callback if a regression made the assertion fail.
  stableQueue->terminate();
}

// requestStop() ends the producers' wait for capacity, so a test can stop and
// join the mock while nothing drains the queue.
TEST_F(UcxOutputQueueManagerTest, mockProducersStopOverCapacity) {
  const std::string taskId = "mockStopOverCapacity";
  const int numDrivers = 4;
  const int numPartitions = 1;
  const int numChunks = 100;
  const vector_size_t numRowsPerChunk = 10'000;
  // A capacity of one chunk makes every producer wait after its first chunk.
  const int64_t capacity = makePackedColumns(numRowsPerChunk)->gpu_data->size();
  initializeTask(
      taskId,
      numPartitions,
      numDrivers,
      core::PartitionedOutputNode::Kind::kPartitioned,
      capacity);

  UcxPartitionedOutputMock mock(
      taskId, numDrivers, numPartitions, numChunks, numRowsPerChunk);
  mock.run();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (queueManager_->stats(taskId)->totalPagesSent < numDrivers) {
    if (std::chrono::steady_clock::now() > deadline) {
      ADD_FAILURE() << "The producers did not enqueue their first chunks";
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  // Without a consumer the producers stay in the wait until they are stopped.
  auto joined = std::async(std::launch::async, [&]() { mock.joinThreads(); });
  EXPECT_EQ(
      joined.wait_for(std::chrono::milliseconds(100)),
      std::future_status::timeout)
      << "The producers did not wait for capacity";
  mock.requestStop();
  if (joined.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
    ADD_FAILURE() << "requestStop() did not end the producers' wait";
    // Draining the queue ends the wait. The producers then see the stop request
    // before their next chunk, and the consumer gets its end marker from
    // removeTask().
    int64_t fetchedChunks = 0;
    std::thread consumer(
        [&]() { dataFetcher(taskId, 0, fetchedChunks, false); });
    joined.wait();
    queueManager_->removeTask(taskId);
    consumer.join();
    return;
  }

  // The stopped producers enqueued nothing more and did not end the output.
  const auto stats = queueManager_->stats(taskId);
  EXPECT_EQ(stats->totalPagesSent, numDrivers);
  EXPECT_FALSE(stats->noMoreData);
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, callbackFiredOnTerminateBeforeInit) {
  const std::string taskId = "orphanTest";
  queueManager_->removeTask(taskId);

  bool receivedEndMarker{false};
  registerForEndMarker(taskId, 0, receivedEndMarker);

  queueManager_->removeTask(taskId);
  EXPECT_TRUE(receivedEndMarker);
}

TEST_F(UcxOutputQueueManagerTest, callbackFiredOnTerminateAfterInit) {
  const std::string taskId = "crashTest";
  constexpr int kNumDestinations = 2;
  auto task = initializeTask(taskId, kNumDestinations, 1);

  std::array<bool, kNumDestinations> receivedEndMarkers{};
  for (int destination = 0; destination < kNumDestinations; ++destination) {
    registerForEndMarker(taskId, destination, receivedEndMarkers[destination]);
  }

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);

  for (int destination = 0; destination < kNumDestinations; ++destination) {
    EXPECT_TRUE(receivedEndMarkers[destination])
        << "for destination " << destination;
  }
}

TEST_F(UcxOutputQueueManagerTest, terminateUnpublishedReader) {
  const std::string taskId = "terminatedPendingReader";
  auto task = initializeTask(
      taskId, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
  auto queue = std::make_shared<UcxOutputQueue>(
      task, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
  int endCount{0};
  queue->getData(
      5,
      [&](std::shared_ptr<cudf::packed_columns> data,
          vector_size_t,
          std::vector<int64_t>) {
        EXPECT_EQ(data, nullptr);
        // A racing reader must not register another pending callback.
        bool receivedEnd{false};
        queue->getData(10, receiveEndMarker(10, receivedEnd));
        EXPECT_TRUE(receivedEnd);
        ++endCount;
      });
  EXPECT_EQ(endCount, 0);
  queue->terminate();
  queue->terminate();
  EXPECT_EQ(endCount, 1);
  queue->updateOutputBuffers(3, true);
  EXPECT_FALSE(queue->stats().noMoreBuffers);
  bool receivedEnd{false};
  queue->getData(0, receiveEndMarker(0, receivedEnd));
  EXPECT_TRUE(receivedEnd);
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, callbackFiredOnDeleteResults) {
  const std::string taskId = "callbackOnDeleteResults.fresh";
  auto task =
      initializeTask(taskId, 1 /* numDestinations */, 1 /* numDrivers */);

  bool callbackFired = false;
  queueManager_->getData(
      taskId,
      0,
      [&](std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t> remainingBytes) {
        EXPECT_EQ(data, nullptr);
        EXPECT_EQ(numRows, 0);
        EXPECT_TRUE(remainingBytes.empty());
        callbackFired = true;
      });
  ASSERT_FALSE(callbackFired);

  queueManager_->deleteResults(taskId, 0);
  EXPECT_TRUE(callbackFired);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

// --- Broadcast tests ---

// Basic broadcast: enqueue data, all destinations receive the same data.
TEST_F(UcxOutputQueueManagerTest, broadcastBasic) {
  const vector_size_t size = 100;
  const std::string taskId = "broadcast0";
  const int numDestinations = 3;

  auto task = initializeTask(
      taskId,
      numDestinations,
      1 /* numDrivers */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  // Broadcast must not be finished before noMoreQueues.
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  // Tell the queue manager the final number of destinations.
  queueManager_->updateOutputBuffers(taskId, numDestinations, true);

  // Enqueue one batch (broadcast always uses destination 0).
  enqueue(taskId, 0, size);

  // All destinations should receive the data.
  for (int dest = 0; dest < numDestinations; ++dest) {
    fetch(taskId, dest);
  }

  // Signal no more data.
  noMoreData(taskId);

  // Fetch end markers from all destinations.
  for (int dest = 0; dest < numDestinations; ++dest) {
    fetchEndMarker(taskId, dest);
  }

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

// Broadcast: late destination receives backfilled data.
TEST_F(UcxOutputQueueManagerTest, broadcastLateDestination) {
  const vector_size_t size = 50;
  const std::string taskId = "broadcast1";

  // Start with 2 destinations.
  auto task = initializeTask(
      taskId,
      2 /* numDestinations */,
      1 /* numDrivers */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  // Enqueue 2 batches before the 3rd destination arrives.
  enqueue(taskId, 0, size);
  enqueue(taskId, 0, size);

  // Fetch from existing destinations to verify data is there.
  fetch(taskId, 0);
  fetch(taskId, 1);

  // Now add a 3rd destination (late arrival). It should be backfilled.
  queueManager_->updateOutputBuffers(taskId, 3, false);

  // The new destination should have both batches.
  fetch(taskId, 2);
  fetch(taskId, 2);

  // Finalize destinations and data.
  queueManager_->updateOutputBuffers(taskId, 3, true);
  noMoreData(taskId);

  // Fetch remaining data + end markers.
  fetch(taskId, 0);
  fetchEndMarker(taskId, 0);
  fetch(taskId, 1);
  fetchEndMarker(taskId, 1);
  fetchEndMarker(taskId, 2);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, broadcastReaderArrivesBeforeBufferUpdate) {
  for (bool hasData : {false, true}) {
    for (bool atEnd : {false, true}) {
      SCOPED_TRACE(fmt::format("hasData={} atEnd={}", hasData, atEnd));
      const std::string taskId =
          fmt::format("broadcastPendingReader.{}.{}", hasData, atEnd);
      initializeTask(
          taskId, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
      if (hasData) {
        enqueue(taskId, 0, 10);
      }
      if (atEnd) {
        noMoreData(taskId);
      }
      int dataCount{0};
      int endCount{0};
      auto receive = [&](std::shared_ptr<cudf::packed_columns> data,
                         vector_size_t rows,
                         std::vector<int64_t>) {
        // Re-enter the manager and queue to detect notifications under locks.
        EXPECT_TRUE(queueManager_->stats(taskId).has_value());
        if (data) {
          ++dataCount;
          EXPECT_EQ(rows, 10);
        } else {
          ++endCount;
          EXPECT_EQ(rows, 0);
        }
      };
      const auto bytes = queueManager_->stats(taskId)->bufferedBytes;
      queueManager_->getData(taskId, 1, receive);
      EXPECT_EQ(dataCount, 0);
      EXPECT_EQ(endCount, 0);
      EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);

      queueManager_->updateOutputBuffers(taskId, 2, false);
      EXPECT_EQ(dataCount, hasData ? 1 : 0);
      EXPECT_EQ(endCount, !hasData && atEnd ? 1 : 0);
      if (hasData) {
        queueManager_->getData(taskId, 1, receive);
      }
      if (!atEnd) {
        EXPECT_EQ(endCount, 0);
        noMoreData(taskId);
      }
      EXPECT_EQ(endCount, 1);
      queueManager_->updateOutputBuffers(taskId, 2, true);
      queueManager_->deleteResults(taskId, 0);
      queueManager_->deleteResults(taskId, 1);
      EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
      EXPECT_TRUE(queueManager_->isFinished(taskId));
      queueManager_->removeTask(taskId);
    }
  }
}

TEST_F(UcxOutputQueueManagerTest, broadcastLargeDestinationBothArrivalOrders) {
  for (bool readerFirst : {false, true}) {
    SCOPED_TRACE(readerFirst);
    const std::string taskId =
        fmt::format("broadcastLargeDestination.{}", readerFirst);
    constexpr int kDestination = 4096;
    initializeTask(taskId, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
    enqueue(taskId, 0, 10);
    noMoreData(taskId);
    bool receivedData{false};
    if (readerFirst) {
      queueManager_->getData(
          taskId, kDestination, receiveData(kDestination, receivedData));
      EXPECT_FALSE(receivedData);
      queueManager_->updateOutputBuffers(taskId, 2, false);
      EXPECT_FALSE(receivedData);
    }
    queueManager_->updateOutputBuffers(taskId, kDestination + 1, true);
    if (!readerFirst) {
      queueManager_->getData(
          taskId, kDestination, receiveData(kDestination, receivedData));
    }
    EXPECT_TRUE(receivedData);
    fetchEndMarker(taskId, kDestination);
    for (int destination = 0; destination < kDestination; ++destination) {
      queueManager_->deleteResults(taskId, destination);
    }
    EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
    EXPECT_TRUE(queueManager_->isFinished(taskId));
    queueManager_->removeTask(taskId);
  }
}

TEST_F(UcxOutputQueueManagerTest, deleteUnpublishedReader) {
  const std::string taskId = "deletedPendingReader";
  initializeTask(taskId, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
  enqueue(taskId, 0, 10);
  bool receivedEnd{false};
  queueManager_->getData(taskId, 1, receiveEndMarker(1, receivedEnd));
  EXPECT_FALSE(receivedEnd);
  queueManager_->deleteResults(taskId, 1);
  EXPECT_TRUE(receivedEnd);
  const auto bytes = queueManager_->stats(taskId)->bufferedBytes;
  queueManager_->updateOutputBuffers(taskId, 2, true);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);
  bool retryEnd{false};
  queueManager_->getData(taskId, 1, receiveEndMarker(1, retryEnd));
  EXPECT_TRUE(retryEnd);
  noMoreData(taskId);
  queueManager_->deleteResults(taskId, 0);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, deleteUnpublishedDestinationBeforeGetData) {
  const std::string taskId = "deletedUnpublishedDestination";
  initializeTask(taskId, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
  enqueue(taskId, 0, 10);
  const auto pageBytes = queueManager_->stats(taskId)->bufferedBytes;
  queueManager_->deleteResults(taskId, -1);
  queueManager_->deleteResults(taskId, 2);
  bool receivedEnd{false};
  queueManager_->getData(taskId, 2, receiveEndMarker(2, receivedEnd));
  EXPECT_TRUE(receivedEnd);
  queueManager_->updateOutputBuffers(taskId, 3, true);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 2 * pageBytes);
  noMoreData(taskId);
  for (int destination : {0, 1}) {
    fetch(taskId, destination);
    fetchEndMarker(taskId, destination);
  }
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

// Broadcast: isFinished requires noMoreQueues.
TEST_F(UcxOutputQueueManagerTest, broadcastNotFinishedWithoutNoMoreQueues) {
  const std::string taskId = "broadcast2";

  auto task = initializeTask(
      taskId,
      2 /* numDestinations */,
      1 /* numDrivers */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  // Signal no more data.
  noMoreData(taskId);

  // Fetch end markers and delete results from all destinations.
  fetchEndMarker(taskId, 0);
  fetchEndMarker(taskId, 1);

  // Still not finished because noMoreQueues hasn't been signaled.
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  // Signal no more queues.
  queueManager_->updateOutputBuffers(taskId, 2, true);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, broadcastEndsReaderAfterFinalBuffers) {
  const std::string taskId = "broadcastReaderAfterFinalBuffers";
  initializeTask(taskId, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
  queueManager_->updateOutputBuffers(taskId, 1, true);
  bool receivedEnd{false};
  queueManager_->getData(taskId, 1, receiveEndMarker(1, receivedEnd));
  EXPECT_TRUE(receivedEnd);
  EXPECT_TRUE(queueManager_->updateOutputBuffers(taskId, 1, true));
  VELOX_ASSERT_THROW(
      queueManager_->updateOutputBuffers(taskId, 2, true),
      "Cannot add broadcast destinations after no more output buffers");
  queueManager_->deleteResults(taskId, 1);
  noMoreData(taskId);
  fetchEndMarker(taskId, 0);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, unpublishedReadersDoNotAmplifyBackpressure) {
  const std::string taskId = "broadcastSparseReaders";
  auto page = makePackedColumns(10);
  const auto pageBytes = page->gpu_data->size();
  ASSERT_GT(pageBytes, 0);
  // One queued page fits; a phantom destination would block the producer.
  auto task = initializeTask(
      taskId,
      1,
      1,
      core::PartitionedOutputNode::Kind::kBroadcast,
      pageBytes * 2);
  int endCount{0};
  for (int destination : {5, 4095, std::numeric_limits<int>::max()}) {
    queueManager_->getData(
        taskId,
        destination,
        [&](std::shared_ptr<cudf::packed_columns> data,
            vector_size_t rows,
            std::vector<int64_t> remaining) {
          EXPECT_EQ(data, nullptr);
          EXPECT_EQ(rows, 0);
          EXPECT_TRUE(remaining.empty());
          EXPECT_TRUE(queueManager_->stats(taskId).has_value());
          ++endCount;
        });
  }
  EXPECT_EQ(endCount, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  queueManager_->updateOutputBuffers(taskId, 1, false);
  EXPECT_EQ(endCount, 0);
  queueManager_->enqueue(taskId, 0, std::move(page), 10);
  EXPECT_EQ(endCount, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, pageBytes);
  EXPECT_DOUBLE_EQ(*queueManager_->getUtilization(taskId), 0.5);
  ContinueFuture future;
  EXPECT_FALSE(queueManager_->checkBlocked(taskId, &future));
  noMoreData(taskId);
  fetch(taskId, 0);
  fetchEndMarker(taskId, 0);
  EXPECT_EQ(endCount, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  EXPECT_FALSE(task->isFinished());
  queueManager_->updateOutputBuffers(taskId, 1, true);
  EXPECT_EQ(endCount, 3);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  EXPECT_TRUE(task->isFinished());
  queueManager_->removeTask(taskId);
  EXPECT_EQ(endCount, 3);
}

// Broadcast: end marker propagated to late-arriving destinations.
TEST_F(UcxOutputQueueManagerTest, broadcastEndMarkerToLateDestination) {
  const std::string taskId = "broadcast3";

  auto task = initializeTask(
      taskId,
      1 /* numDestinations */,
      1 /* numDrivers */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  enqueue(taskId, 0, 10);
  noMoreData(taskId);

  // Add a late destination after end marker was set.
  queueManager_->updateOutputBuffers(taskId, 2, true);

  // Destination 0: data + end marker.
  fetch(taskId, 0);
  fetchEndMarker(taskId, 0);

  // Destination 1 (late): backfilled data + end marker.
  fetch(taskId, 1);
  fetchEndMarker(taskId, 1);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, transferReservationBlocksAndWakes) {
  const std::string taskId = "adaptive.reservation";
  auto task = initializeTask(taskId, 2, 1);

  EXPECT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, 100, 100, nullptr));
  ContinueFuture destinationFuture;
  EXPECT_TRUE(queueManager_->reserveTransferBytes(
      taskId, 0, 1, 100, &destinationFuture));
  EXPECT_FALSE(destinationFuture.isReady());

  // Destination windows are independent.
  EXPECT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 1, 100, 100, nullptr));
  queueManager_->releaseTransferReservation(taskId, 0, 100);
  EXPECT_TRUE(destinationFuture.isReady());
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(taskId, 0, 1));

  ContinueFuture cancelledFuture;
  EXPECT_TRUE(
      queueManager_->reserveTransferBytes(taskId, 1, 1, 100, &cancelledFuture));
  EXPECT_FALSE(cancelledFuture.isReady());
  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(cancelledFuture.isReady());
}

TEST_F(
    UcxOutputQueueManagerTest,
    anyTransferCapacityWakesWithoutRetainingOldWaiters) {
  const std::string taskId = "adaptive.anyTransferCapacity";
  auto task = initializeTask(taskId, 2, 1);
  auto cleanup = folly::makeGuard([&] { queueManager_->removeTask(taskId); });
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, 100, 100, nullptr));
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 1, 100, 100, nullptr));
  const std::vector<UcxOutputQueue::TransferCapacityRequest> requests{
      {0, 1, 100}, {1, 1, 100}};

  // Destination zero remains full through every wakeup. Repeatedly collecting
  // fresh destination-local futures would leave abandoned waiters there.
  for (int attempt = 0; attempt < 32; ++attempt) {
    ContinueFuture future;
    ASSERT_TRUE(
        queueManager_->waitForAnyTransferCapacity(taskId, requests, &future));
    EXPECT_FALSE(future.isReady());
    EXPECT_NE(
        queueManager_->toString(taskId).find("waitingAnyTransferProducers=1"),
        std::string::npos);
    queueManager_->releaseTransferReservation(taskId, 1, 100);
    ASSERT_TRUE(future.isReady());
    std::move(future).get();
    EXPECT_NE(
        queueManager_->toString(taskId).find("waitingAnyTransferProducers=0"),
        std::string::npos);

    // Capacity freed between the caller's probes and waiter installation must
    // prevent parking. The successful probe must not reserve bytes itself.
    ContinueFuture unblockedFuture = ContinueFuture::makeEmpty();
    EXPECT_FALSE(queueManager_->waitForAnyTransferCapacity(
        taskId, requests, &unblockedFuture));
    EXPECT_FALSE(unblockedFuture.valid());
    ASSERT_FALSE(
        queueManager_->reserveTransferBytes(taskId, 1, 100, 100, nullptr));
  }
  queueManager_->releaseTransferReservation(taskId, 0, 100);
  queueManager_->releaseTransferReservation(taskId, 1, 100);
}

TEST_F(UcxOutputQueueManagerTest, anyTransferCapacityChecksExactRequestBytes) {
  const std::string taskId = "adaptive.anyExactAdmission";
  auto task = initializeTask(taskId, 2, 1);
  auto cleanup = folly::makeGuard([&] { queueManager_->removeTask(taskId); });
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, 90, 100, nullptr));
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 1, 90, 100, nullptr));
  const std::vector<UcxOutputQueue::TransferCapacityRequest> requests{
      {0, 20, 100}, {1, 20, 100}};
  ContinueFuture future;
  ASSERT_TRUE(
      queueManager_->waitForAnyTransferCapacity(taskId, requests, &future));
  EXPECT_FALSE(future.isReady());
  queueManager_->releaseTransferReservation(taskId, 1, 10);
  ASSERT_TRUE(future.isReady());
  std::move(future).get();
  ContinueFuture unblockedFuture = ContinueFuture::makeEmpty();
  EXPECT_FALSE(queueManager_->waitForAnyTransferCapacity(
      taskId, requests, &unblockedFuture));
  EXPECT_FALSE(unblockedFuture.valid());
  EXPECT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 1, 20, 100, nullptr));
  queueManager_->releaseTransferReservation(taskId, 0, 90);
  queueManager_->releaseTransferReservation(taskId, 1, 100);
}

TEST_F(
    UcxOutputQueueManagerTest,
    anyTransferCapacityWakesOnDestinationDeletionAndTaskRemoval) {
  const std::string taskId = "adaptive.anyTerminalWakeup";
  auto task = initializeTask(taskId, 2, 1);
  auto cleanup = folly::makeGuard([&] { queueManager_->removeTask(taskId); });
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, 100, 100, nullptr));
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 1, 100, 100, nullptr));
  ContinueFuture deletedFuture;
  ASSERT_TRUE(queueManager_->waitForAnyTransferCapacity(
      taskId, {{0, 1, 100}, {1, 1, 100}}, &deletedFuture));
  queueManager_->deleteResults(taskId, 1);
  ASSERT_TRUE(deletedFuture.isReady());
  std::move(deletedFuture).get();

  ContinueFuture removedFuture;
  ASSERT_TRUE(queueManager_->waitForAnyTransferCapacity(
      taskId, {{0, 1, 100}}, &removedFuture));
  queueManager_->removeTask(taskId);
  ASSERT_TRUE(removedFuture.isReady());
  std::move(removedFuture).get();
  ContinueFuture terminalFuture = ContinueFuture::makeEmpty();
  EXPECT_FALSE(queueManager_->waitForAnyTransferCapacity(
      taskId, {{0, 1, 100}}, &terminalFuture));
  EXPECT_FALSE(terminalFuture.valid());
}

TEST_F(UcxOutputQueueManagerTest, waitingConsumerWakesAnyTransferCapacity) {
  const std::string taskId = "adaptive.anyWaitingConsumer";
  auto task = initializeTask(taskId, 2, 1);
  auto cleanup = folly::makeGuard([&] { queueManager_->removeTask(taskId); });
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, 100, 100, nullptr));
  enqueue(taskId, 1, 100);

  struct Received {
    bool called{false};
    std::shared_ptr<UcxOutputQueue> queue;
    std::shared_ptr<cudf::packed_columns> page;
  };
  auto held = std::make_shared<Received>();
  queueManager_->getDataWithQueue(
      taskId,
      1,
      [held](
          std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> page,
          vector_size_t,
          std::vector<int64_t>) {
        held->called = true;
        held->queue = std::move(queue);
        held->page = std::move(page);
      });
  ASSERT_TRUE(held->called);
  ASSERT_NE(held->page, nullptr);
  const auto bytes = static_cast<int64_t>(held->page->gpu_data->size());
  ASSERT_GT(bytes, 100);

  ContinueFuture future;
  const std::vector<UcxOutputQueue::TransferCapacityRequest> requests{
      {0, 1, 100}, {1, 1, 100}};
  ASSERT_TRUE(
      queueManager_->waitForAnyTransferCapacity(taskId, requests, &future));
  ASSERT_FALSE(future.isReady());

  // A request arriving at an empty destination makes the waiting-consumer
  // admission exception eligible even while an earlier send remains in flight.
  // Registering that consumer is therefore a capacity-changing event.
  auto waiting = std::make_shared<Received>();
  queueManager_->getDataWithQueue(
      taskId,
      1,
      [waiting](
          std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> page,
          vector_size_t,
          std::vector<int64_t>) {
        waiting->called = true;
        waiting->queue = std::move(queue);
        waiting->page = std::move(page);
      });
  ASSERT_FALSE(waiting->called);
  ASSERT_TRUE(future.isReady());
  std::move(future).get();
  ContinueFuture unblockedFuture = ContinueFuture::makeEmpty();
  EXPECT_FALSE(queueManager_->waitForAnyTransferCapacity(
      taskId, requests, &unblockedFuture));
  EXPECT_FALSE(unblockedFuture.valid());
  ASSERT_FALSE(queueManager_->reserveTransferBytes(taskId, 1, 1, 100, nullptr));
  queueManager_->releaseTransferReservation(taskId, 1, 1);

  held->page.reset();
  CUDF_CUDA_TRY(cudaStreamSynchronize(cudaStreamDefault));
  held->queue->releaseInFlightBytes(1, bytes, 1);
  queueManager_->releaseTransferReservation(taskId, 0, 100);
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(waiting->called);
  EXPECT_EQ(waiting->page, nullptr);
}

TEST_F(
    UcxOutputQueueManagerTest,
    smallerPublishedPayloadWakesTransferCapacity) {
  const std::string taskId = "adaptive.smallerPublishedPayload";
  auto task = initializeTask(taskId, 2, 1);
  auto cleanup = folly::makeGuard([&] { queueManager_->removeTask(taskId); });
  auto page = makePackedColumns(10);
  const auto bytes = static_cast<int64_t>(page->gpu_data->size());
  constexpr int64_t kUnusedReservation = 100;
  constexpr int64_t kUnrelatedReservation = 17;
  const auto limit = bytes + kUnusedReservation;
  auto reservationBytes = static_cast<uint64_t>(limit);
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, limit, limit, nullptr));
  ASSERT_FALSE(queueManager_->reserveTransferBytes(
      taskId, 1, kUnrelatedReservation, kUnrelatedReservation, nullptr));

  ContinueFuture anyFuture;
  ASSERT_TRUE(queueManager_->waitForAnyTransferCapacity(
      taskId, {{0, 1, limit}, {1, 1, kUnrelatedReservation}}, &anyFuture));
  ASSERT_FALSE(anyFuture.isReady());
  ContinueFuture destinationFuture;
  ASSERT_TRUE(queueManager_->reserveTransferBytes(
      taskId, 0, 1, limit, &destinationFuture));
  ASSERT_FALSE(destinationFuture.isReady());

  // Publication consumes the whole estimate but retains only the smaller
  // actual payload. This returns capacity without a send-completion callback.
  queueManager_->enqueue(taskId, 0, std::move(page), 10, &reservationBytes);
  EXPECT_EQ(reservationBytes, 0);
  ASSERT_TRUE(anyFuture.isReady());
  std::move(anyFuture).get();
  ASSERT_TRUE(destinationFuture.isReady());
  std::move(destinationFuture).get();
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);
  ASSERT_FALSE(queueManager_->reserveTransferBytes(
      taskId, 0, kUnusedReservation, limit, nullptr));
  queueManager_->releaseTransferReservation(taskId, 0, kUnusedReservation);
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(taskId, 0, 1));
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(
      taskId, 1, kUnrelatedReservation + 1));
  queueManager_->releaseTransferReservation(taskId, 1, kUnrelatedReservation);
  fetch(taskId, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
}

TEST_F(UcxOutputQueueManagerTest, enqueueConsumesReservationExactlyOnce) {
  const std::string taskId = "adaptive.enqueueReservationCommit";
  auto task = initializeTask(taskId, 1, 1);
  auto page = makePackedColumns(10);
  const auto bytes = static_cast<int64_t>(page->gpu_data->size());
  ASSERT_GT(bytes, 0);

  std::shared_ptr<UcxOutputQueue> stableQueue;
  std::shared_ptr<cudf::packed_columns> received;
  queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> outputQueue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t /*numRows*/,
          std::vector<int64_t> /*remainingBytes*/) {
        stableQueue = std::move(outputQueue);
        received = std::move(data);
      });
  ASSERT_EQ(received, nullptr);

  EXPECT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, bytes, bytes, nullptr));
  auto reservationBytes = static_cast<uint64_t>(bytes);
  EXPECT_NO_THROW(queueManager_->enqueue(
      taskId, 0, std::move(page), /*numRows=*/10, &reservationBytes));
  ASSERT_NE(stableQueue, nullptr);
  ASSERT_NE(received, nullptr);

  // enqueue atomically converted the reservation into in-flight ownership.
  EXPECT_EQ(reservationBytes, 0);
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(taskId, 0, bytes));
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);
  stableQueue->releaseInFlightBytes(0, bytes, 1);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(
    UcxOutputQueueManagerTest,
    enqueueConsumesReservationBeforeCallbackFailure) {
  for (const bool allocationFailure : {false, true}) {
    const auto taskId = std::string("adaptive.enqueueCallbackFailure.") +
        (allocationFailure ? "allocation" : "consumer");
    auto task = initializeTask(taskId, 1, 1);
    auto page = makePackedColumns(10);
    const auto bytes = static_cast<int64_t>(page->gpu_data->size());
    ASSERT_GT(bytes, 0);
    auto reservationBytes = static_cast<uint64_t>(bytes);

    // Another producer's reservation must survive both this enqueue and its
    // caller's exception cleanup, even though it uses the same destination.
    constexpr int64_t kOtherReservation = 37;
    ASSERT_FALSE(queueManager_->reserveTransferBytes(
        taskId, 0, kOtherReservation, bytes + kOtherReservation, nullptr));
    ASSERT_FALSE(queueManager_->reserveTransferBytes(
        taskId, 0, bytes, bytes + kOtherReservation, nullptr));

    std::shared_ptr<UcxOutputQueue> stableQueue;
    std::shared_ptr<cudf::packed_columns> received;
    queueManager_->getDataWithQueue(
        taskId,
        0,
        [&](std::shared_ptr<UcxOutputQueue> outputQueue,
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t /*numRows*/,
            std::vector<int64_t> /*remainingBytes*/) {
          EXPECT_EQ(reservationBytes, 0);
          stableQueue = std::move(outputQueue);
          received = std::move(data);
          if (allocationFailure) {
            throw std::bad_alloc{};
          }
          throw std::runtime_error("consumer failed");
        });

    bool rolledBack = false;
    auto enqueueWithRollback = [&]() {
      auto rollback = folly::makeGuard([&]() {
        if (reservationBytes != 0) {
          rolledBack = true;
          queueManager_->releaseTransferReservation(
              taskId, 0, static_cast<int64_t>(reservationBytes));
        }
      });
      queueManager_->enqueue(
          taskId, 0, std::move(page), /*numRows=*/10, &reservationBytes);
    };
    if (allocationFailure) {
      // A post-commit bad_alloc must not trigger the producer's allocation
      // retry: its row-progress marker has not advanced past enqueue yet.
      EXPECT_THROW(enqueueWithRollback(), VeloxRuntimeError);
    } else {
      EXPECT_THROW(enqueueWithRollback(), std::runtime_error);
    }
    EXPECT_FALSE(rolledBack);
    EXPECT_EQ(reservationBytes, 0);
    ASSERT_NE(stableQueue, nullptr);
    ASSERT_NE(received, nullptr);
    EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);

    // Only the unrelated reservation remains. Keep the strict accounting
    // assertion: accepting excess release would hide a double rollback.
    EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(
        taskId, 0, kOtherReservation + 1));
    EXPECT_NO_THROW(queueManager_->releaseTransferReservation(
        taskId, 0, kOtherReservation));
    EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(taskId, 0, 1));
    stableQueue->releaseInFlightBytes(0, bytes, 1);
    received.reset();
    EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
    task->requestAbort().wait();
    queueManager_->removeTask(taskId);
  }
}

TEST_F(UcxOutputQueueManagerTest, enqueueFailureRetainsReservationForRollback) {
  const std::string taskId = "adaptive.enqueueBeforeCommitFailure";
  auto task = initializeTask(taskId, 1, 1);
  auto page = makePackedColumns(10);
  const auto bytes = static_cast<int64_t>(page->gpu_data->size());
  ASSERT_GT(bytes, 0);
  auto reservationBytes = static_cast<uint64_t>(bytes);
  constexpr int64_t kOtherReservation = 37;
  ASSERT_FALSE(queueManager_->reserveTransferBytes(
      taskId, 0, kOtherReservation, bytes + kOtherReservation, nullptr));
  ASSERT_FALSE(queueManager_->reserveTransferBytes(
      taskId, 0, bytes, bytes + kOtherReservation, nullptr));
  ContinueFuture future;
  ASSERT_TRUE(queueManager_->reserveTransferBytes(
      taskId, 0, 1, bytes + kOtherReservation, &future));
  EXPECT_FALSE(future.isReady());

  uint64_t rolledBackBytes = 0;
  auto enqueueWithRollback = [&]() {
    auto rollback = folly::makeGuard([&]() {
      rolledBackBytes = reservationBytes;
      if (reservationBytes != 0) {
        queueManager_->releaseTransferReservation(
            taskId, 0, static_cast<int64_t>(reservationBytes));
        reservationBytes = 0;
      }
    });
    // Invalid row metadata fails before publishing any page or consuming the
    // reservation. The producer must still release exactly its own bytes.
    queueManager_->enqueue(
        taskId, 0, std::move(page), /*numRows=*/-1, &reservationBytes);
  };
  EXPECT_THROW(enqueueWithRollback(), VeloxRuntimeError);
  EXPECT_EQ(rolledBackBytes, bytes);
  EXPECT_EQ(reservationBytes, 0);
  EXPECT_TRUE(future.isReady());
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(
      taskId, 0, kOtherReservation + 1));
  EXPECT_NO_THROW(
      queueManager_->releaseTransferReservation(taskId, 0, kOtherReservation));
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(taskId, 0, 1));
  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, enqueueClearsCancelledReservation) {
  for (const bool removeTask : {false, true}) {
    const auto taskId = std::string("adaptive.enqueueCancelledReservation.") +
        (removeTask ? "removed" : "aborted");
    auto task = initializeTask(taskId, 1, 1);
    auto page = makePackedColumns(10);
    const auto bytes = static_cast<int64_t>(page->gpu_data->size());
    auto reservationBytes = static_cast<uint64_t>(bytes);
    ASSERT_FALSE(
        queueManager_->reserveTransferBytes(taskId, 0, bytes, bytes, nullptr));
    task->requestAbort().wait();
    if (removeTask) {
      queueManager_->removeTask(taskId);
    }
    EXPECT_NO_THROW(queueManager_->enqueue(
        taskId, 0, std::move(page), /*numRows=*/10, &reservationBytes));
    EXPECT_EQ(reservationBytes, 0);
    if (!removeTask) {
      EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
      EXPECT_NE(
          queueManager_->toString(taskId).find("transferReservedBytes=0,"),
          std::string::npos);
      queueManager_->removeTask(taskId);
    }
  }
}

TEST_F(UcxOutputQueueManagerTest, enqueueClearsDeletedDestinationReservation) {
  const std::string taskId = "adaptive.enqueueDeletedDestinationReservation";
  auto task = initializeTask(taskId, 2, 1);
  auto page = makePackedColumns(10);
  const auto bytes = static_cast<int64_t>(page->gpu_data->size());
  auto reservationBytes = static_cast<uint64_t>(bytes);
  ASSERT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, bytes, bytes, nullptr));
  constexpr int64_t kOtherReservation = 37;
  ASSERT_FALSE(queueManager_->reserveTransferBytes(
      taskId, 1, kOtherReservation, kOtherReservation, nullptr));
  queueManager_->deleteResults(taskId, 0);
  EXPECT_NO_THROW(queueManager_->enqueue(
      taskId, 0, std::move(page), /*numRows=*/10, &reservationBytes));
  EXPECT_EQ(reservationBytes, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(
      taskId, 1, kOtherReservation + 1));
  EXPECT_NO_THROW(
      queueManager_->releaseTransferReservation(taskId, 1, kOtherReservation));
  EXPECT_ANY_THROW(queueManager_->releaseTransferReservation(taskId, 1, 1));
  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, retainedUntilTransferCompletion) {
  const std::string taskId = "adaptive.inFlight";
  auto task = initializeTask(
      taskId,
      1,
      1,
      core::PartitionedOutputNode::Kind::kPartitioned,
      1 /* maxOutputBufferSize */);

  enqueue(taskId, 0, 10);
  const auto queuedStats = queueManager_->stats(taskId);
  ASSERT_TRUE(queuedStats.has_value());
  ASSERT_GT(queuedStats->bufferedBytes, 0);

  ContinueFuture blockedFuture;
  ASSERT_TRUE(queueManager_->checkBlocked(taskId, &blockedFuture));
  std::shared_ptr<UcxOutputQueue> stableQueue;
  std::shared_ptr<cudf::packed_columns> packet;
  queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t /*numRows*/,
          std::vector<int64_t> /*remainingBytes*/) {
        stableQueue = std::move(queue);
        packet = std::move(data);
      });
  ASSERT_NE(packet, nullptr);
  EXPECT_EQ(
      queueManager_->stats(taskId)->bufferedBytes, queuedStats->bufferedBytes);
  EXPECT_TRUE(queueManager_->checkBlocked(taskId, nullptr));
  EXPECT_FALSE(blockedFuture.isReady());

  stableQueue->releaseInFlightBytes(
      0, static_cast<int64_t>(packet->gpu_data->size()), 1);
  EXPECT_TRUE(blockedFuture.isReady());
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 0);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, cancellationRetainsExactInFlightQueue) {
  const std::string taskId = "adaptive.transport.cancelInFlight";
  auto task = initializeTask(
      taskId, 1, 1, core::PartitionedOutputNode::Kind::kPartitioned, 1);
  auto server = std::make_shared<TestExchangeServerLifecycle>(taskId, 0);
  ASSERT_EQ(
      queueManager_->registerExchangeServer(server),
      ExchangeServerAdmission::kAccepted);
  enqueue(taskId, 0, 10);

  std::shared_ptr<UcxOutputQueue> stableQueue;
  std::shared_ptr<cudf::packed_columns> packet;
  auto returnedQueue = queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t>) {
        EXPECT_EQ(numRows, 10);
        stableQueue = std::move(queue);
        packet = std::move(data);
      });
  ASSERT_NE(stableQueue, nullptr);
  ASSERT_NE(packet, nullptr);
  EXPECT_EQ(returnedQueue, stableQueue);
  const auto bytes = static_cast<int64_t>(packet->gpu_data->size());
  ASSERT_GT(bytes, 0);

  bool terminalCallback = false;
  queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t> remainingBytes) {
        // Abort must be visible before terminate wakes a pending sender.
        EXPECT_EQ(server->abortRequests(), 1);
        EXPECT_EQ(queue, stableQueue);
        EXPECT_EQ(data, nullptr);
        EXPECT_EQ(numRows, 0);
        EXPECT_TRUE(remainingBytes.empty());
        terminalCallback = true;
      });
  EXPECT_FALSE(terminalCallback);
  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(terminalCallback);
  EXPECT_EQ(queueManager_->stats(taskId), std::nullopt);
  EXPECT_EQ(stableQueue->stats().bufferedBytes, bytes);

  // Transfer completion owns the exact queue after its manager entry is gone.
  packet.reset();
  stableQueue->releaseInFlightBytes(0, bytes, 1);
  EXPECT_EQ(stableQueue->stats().bufferedBytes, 0);
  EXPECT_EQ(stableQueue->stats().bufferedPages, 0);
}

TEST_F(UcxOutputQueueManagerTest, adaptiveWindowDecreaseAndGrowth) {
  const std::string taskId = "adaptive.window";
  auto task = initializeTask(taskId, 1, 1);

  EXPECT_EQ(queueManager_->transferWindowBytes(taskId, 0, 100, 200, 800), 200);
  // Keep enough destination-local demand present that the getter doesn't
  // immediately perform idle recovery from the decreased window.
  EXPECT_FALSE(
      queueManager_->reserveTransferBytes(taskId, 0, 60, 800, nullptr));
  queueManager_->recordTransferCongestion(taskId, 0, 100);
  EXPECT_EQ(queueManager_->transferWindowBytes(taskId, 0, 100, 200, 800), 100);
  queueManager_->recordTransferDemand(taskId, 0, 350, 100, 800);
  EXPECT_EQ(queueManager_->transferWindowBytes(taskId, 0, 100, 200, 800), 350);
  queueManager_->recordTransferDemand(taskId, 0, 100, 100, 800);
  EXPECT_EQ(queueManager_->transferWindowBytes(taskId, 0, 100, 200, 800), 450);
  queueManager_->recordTransferCongestion(taskId, 0, 100);
  EXPECT_EQ(queueManager_->transferWindowBytes(taskId, 0, 100, 200, 800), 225);
  queueManager_->releaseTransferReservation(taskId, 0, 60);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, zeroBytePageReleasesPackedColumn) {
  const std::string taskId = "adaptive.zeroByte";
  auto task = initializeTask(taskId, 1, 1);
  auto zeroColumnPage = makeZeroColumnPackedColumns();
  ASSERT_EQ(zeroColumnPage->gpu_data->size(), 0);
  queueManager_->enqueue(taskId, 0, std::move(zeroColumnPage), /*numRows=*/17);
  ASSERT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  ASSERT_EQ(queueManager_->stats(taskId)->bufferedPages, 1);

  std::shared_ptr<UcxOutputQueue> stableQueue;
  vector_size_t receivedRows = 0;
  queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t> /*remainingBytes*/) {
        stableQueue = std::move(queue);
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(data->gpu_data->size(), 0);
        receivedRows = numRows;
      });
  ASSERT_NE(stableQueue, nullptr);
  EXPECT_EQ(receivedRows, 17);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 1);
  EXPECT_NO_THROW(stableQueue->releaseInFlightBytes(0, 0, 1));
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 0);
  EXPECT_ANY_THROW(stableQueue->releaseInFlightBytes(0, 0, 1));

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, broadcastHistoryRetainsOneCopy) {
  const std::string taskId = "adaptive.broadcastHistory";
  auto task = initializeTask(
      taskId,
      1,
      1,
      core::PartitionedOutputNode::Kind::kBroadcast,
      1 /* maxOutputBufferSize */);

  enqueue(taskId, 0, 10);
  std::shared_ptr<UcxOutputQueue> stableQueue;
  std::shared_ptr<cudf::packed_columns> packet;
  queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> queue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t /*numRows*/,
          std::vector<int64_t> /*remainingBytes*/) {
        stableQueue = std::move(queue);
        packet = std::move(data);
      });
  ASSERT_NE(packet, nullptr);
  const auto bytes = static_cast<int64_t>(packet->gpu_data->size());
  ASSERT_GT(bytes, 0);
  stableQueue->releaseInFlightBytes(0, bytes, 1);

  // The current destination is complete, but the same physical GPU buffer is
  // still retained for a possible late broadcast destination.
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 1);
  ContinueFuture historyFuture;
  EXPECT_TRUE(queueManager_->checkBlocked(taskId, &historyFuture));
  EXPECT_FALSE(historyFuture.isReady());

  queueManager_->updateOutputBuffers(taskId, 1, true);
  EXPECT_TRUE(historyFuture.isReady());
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 0);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, removeTaskTombstoneIsIdempotent) {
  const std::string taskId = "lifecycle.idempotentTombstone";
  queueManager_->removeTask(taskId);
  queueManager_->removeTask(taskId);

  int staleCallbacks = 0;
  auto staleQueue = queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> outputQueue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t /*numRows*/,
          std::vector<int64_t> /*remainingBytes*/) {
        EXPECT_EQ(outputQueue, nullptr);
        EXPECT_EQ(data, nullptr);
        ++staleCallbacks;
      });
  EXPECT_EQ(staleQueue, nullptr);
  EXPECT_EQ(staleCallbacks, 1);

  // Tags contain no task generation; even explicit initialization cannot
  // safely reuse a removed ID while old messages may still be unmatched.
  auto task = createSourceTask(taskId, pool_, UcxTestData::kTestRowType);
  VELOX_ASSERT_THROW(
      queueManager_->initializeTask(
          task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1),
      "Cannot reuse removed GPU exchange task ID");
  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
  EXPECT_EQ(queueManager_->stats(taskId), std::nullopt);
  auto removedQueue = queueManager_->getDataWithQueue(
      taskId,
      0,
      [&](std::shared_ptr<UcxOutputQueue> outputQueue,
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t numRows,
          std::vector<int64_t> remainingBytes) {
        EXPECT_EQ(outputQueue, nullptr);
        EXPECT_EQ(data, nullptr);
        EXPECT_EQ(numRows, 0);
        EXPECT_TRUE(remainingBytes.empty());
        ++staleCallbacks;
      });
  EXPECT_EQ(removedQueue, nullptr);
  EXPECT_EQ(staleCallbacks, 2);
}

TEST_F(UcxOutputQueueManagerTest, maximumConfiguredCapacityDoesNotOverflow) {
  constexpr uint64_t kMaximumCapacity =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  auto directTask = createSourceTask(
      "capacity.maximum.direct",
      pool_,
      UcxTestData::kTestRowType,
      kMaximumCapacity);
  std::shared_ptr<UcxOutputQueue> directQueue;
  EXPECT_NO_THROW(
      directQueue = std::make_shared<UcxOutputQueue>(directTask, 1, 1));
  ASSERT_NE(directQueue, nullptr);
  EXPECT_EQ(directQueue->getUtilization(), 0.0);

  auto initializedTask = createSourceTask(
      "capacity.maximum.initialize",
      pool_,
      UcxTestData::kTestRowType,
      kMaximumCapacity);
  auto placeholder = std::make_shared<UcxOutputQueue>(nullptr, 1, 0);
  bool initialized = false;
  std::vector<UcxDataAvailable> notifications;
  EXPECT_NO_THROW(
      initialized = placeholder->initialize(
          initializedTask,
          1,
          1,
          core::PartitionedOutputNode::Kind::kPartitioned,
          notifications));
  EXPECT_TRUE(notifications.empty());
  EXPECT_TRUE(initialized);
  EXPECT_EQ(placeholder->getUtilization(), 0.0);
}

TEST_F(UcxOutputQueueManagerTest, fullTransferWindowRecoveryIsBounded) {
  const std::string taskId = "adaptive.fullWindowRecovery";
  auto task = initializeTask(
      taskId,
      2,
      1,
      core::PartitionedOutputNode::Kind::kPartitioned,
      100 /* maxOutputBufferSize */);

  queueManager_->recordFullTransferCongestion(taskId);
  auto diagnostics = queueManager_->toString(taskId);
  EXPECT_NE(
      diagnostics.find("fullTransferRetainedLimit=175"), std::string::npos);
  EXPECT_NE(diagnostics.find("fullTransferCongested=1"), std::string::npos);

  EXPECT_FALSE(queueManager_->reserveFullTransferBytes(taskId, 0, 50, nullptr));
  // With 50 retained bytes, the 175-byte learned window is below half full.
  // One additive recovery step reaches the 200-byte default (100 * 2
  // destinations) and exits custom congestion mode.
  EXPECT_FALSE(queueManager_->waitForFullTransferCapacity(taskId, 1, nullptr));
  const auto recovered = queueManager_->toString(taskId);
  EXPECT_NE(recovered.find("fullTransferRetainedLimit=200"), std::string::npos);
  EXPECT_NE(recovered.find("fullTransferCongested=0"), std::string::npos);
  EXPECT_FALSE(queueManager_->waitForFullTransferCapacity(taskId, 1, nullptr));
  EXPECT_EQ(queueManager_->toString(taskId), recovered);

  queueManager_->releaseTransferReservation(taskId, 0, 50);
  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, fullTransferCanAdmitMaterializedAggregate) {
  const std::string taskId = "adaptive.fullWindowAggregateAdmission";
  auto task = initializeTask(
      taskId,
      2,
      1,
      core::PartitionedOutputNode::Kind::kPartitioned,
      100 /* maxOutputBufferSize */);

  EXPECT_FALSE(
      queueManager_->reserveFullTransferBytes(taskId, 0, 150, nullptr));
  // The already-materialized full split is larger than the ordinary
  // 100-bytes-per-destination aggregate. Before any congestion signal, admit
  // it exactly rather than deadlocking on memory that is already resident.
  EXPECT_FALSE(
      queueManager_->reserveFullTransferBytes(taskId, 1, 100, nullptr));
  queueManager_->releaseTransferReservation(taskId, 0, 150);
  queueManager_->releaseTransferReservation(taskId, 1, 100);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(
    UcxOutputQueueManagerTest,
    fullTransferWindowClampsAfterDestinationDelete) {
  const std::string taskId = "adaptive.fullWindowDestinationShrink";
  auto task = initializeTask(
      taskId,
      4,
      1,
      core::PartitionedOutputNode::Kind::kPartitioned,
      100 /* maxOutputBufferSize */);

  EXPECT_FALSE(
      queueManager_->reserveFullTransferBytes(taskId, 0, 300, nullptr));
  queueManager_->recordFullTransferCongestion(taskId);
  EXPECT_NE(
      queueManager_->toString(taskId).find("fullTransferRetainedLimit=263"),
      std::string::npos);

  queueManager_->deleteResults(taskId, 1);
  queueManager_->deleteResults(taskId, 2);
  queueManager_->deleteResults(taskId, 3);
  const auto shrunk = queueManager_->toString(taskId);
  EXPECT_NE(shrunk.find("fullTransferRetainedLimit=100"), std::string::npos);
  EXPECT_NE(shrunk.find("fullTransferCongested=1"), std::string::npos);
  EXPECT_TRUE(queueManager_->waitForFullTransferCapacity(taskId, 1, nullptr));

  queueManager_->releaseTransferReservation(taskId, 0, 300);
  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, broadcastInFlightIsRetained) {
  const std::string taskId = "adaptive.broadcastInFlight";
  auto task = initializeTask(
      taskId,
      2,
      1,
      core::PartitionedOutputNode::Kind::kBroadcast,
      1 /* maxOutputBufferSize */);
  // Disable late-destination history so this case isolates the two committed
  // sends. Broadcast has no transfer reservations, so base backpressure must
  // account for them directly.
  queueManager_->updateOutputBuffers(taskId, 2, true);
  enqueue(taskId, 0, 10);

  std::vector<std::shared_ptr<cudf::packed_columns>> packets(2);
  std::shared_ptr<UcxOutputQueue> stableQueue;
  for (int destination = 0; destination < 2; ++destination) {
    queueManager_->getDataWithQueue(
        taskId,
        destination,
        [&, destination](
            std::shared_ptr<UcxOutputQueue> queue,
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t /*numRows*/,
            std::vector<int64_t> /*remainingBytes*/) {
          stableQueue = std::move(queue);
          packets[destination] = std::move(data);
        });
    ASSERT_NE(packets[destination], nullptr);
  }

  ContinueFuture retainedFuture;
  ASSERT_TRUE(queueManager_->checkBlocked(taskId, &retainedFuture));
  EXPECT_FALSE(retainedFuture.isReady());
  stableQueue->releaseInFlightBytes(
      0, static_cast<int64_t>(packets[0]->gpu_data->size()), 1);
  EXPECT_FALSE(retainedFuture.isReady());
  EXPECT_TRUE(queueManager_->checkBlocked(taskId, nullptr));
  stableQueue->releaseInFlightBytes(
      1, static_cast<int64_t>(packets[1]->gpu_data->size()), 1);
  EXPECT_TRUE(retainedFuture.isReady());
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 0);

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, arbitraryPreservesRowsAndTransferAccounting) {
  const std::string taskId = "adaptive.transport.arbitrary";
  auto task = initializeTask(
      taskId, 2, 1, core::PartitionedOutputNode::Kind::kArbitrary);
  std::vector<vector_size_t> received;
  auto receive = [&](int destination) {
    queueManager_->getDataWithQueue(
        taskId,
        destination,
        [&, destination](
            std::shared_ptr<UcxOutputQueue> queue,
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t rows,
            std::vector<int64_t>) {
          ASSERT_NE(data, nullptr);
          received.push_back(rows);
          queue->releaseInFlightBytes(
              destination, static_cast<int64_t>(data->gpu_data->size()), 1);
        });
  };
  // A waiting destination receives the first page. The next page is retained
  // once in the shared pool and can be claimed by either destination.
  receive(1);
  // A producer may explicitly pass a zero reservation. Arbitrary output
  // validates the byte value, not whether the ownership pointer is null.
  uint64_t reservationBytes = 0;
  queueManager_->enqueue(
      taskId, 0, makeZeroColumnPackedColumns(), 17, &reservationBytes);
  EXPECT_EQ(reservationBytes, 0);
  EXPECT_EQ(received, std::vector<vector_size_t>{17});
  queueManager_->enqueue(taskId, 0, makeZeroColumnPackedColumns(), 23);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 1);
  receive(0);
  EXPECT_EQ(received, (std::vector<vector_size_t>{17, 23}));
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 0);
  noMoreData(taskId);
  fetchEndMarker(taskId, 0);
  fetchEndMarker(taskId, 1);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, arbitraryWaitsForReaderPublication) {
  const std::string taskId = "arbitrary.pending";
  initializeTask(taskId, 1, 1, core::PartitionedOutputNode::Kind::kArbitrary);
  std::vector<vector_size_t> rows;
  auto read = [&](int dest) {
    queueManager_->getDataWithQueue(
        taskId,
        dest,
        [&, dest](
            std::shared_ptr<UcxOutputQueue> queue,
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t size,
            std::vector<int64_t>) {
          ASSERT_NE(data, nullptr);
          rows.push_back(size);
          queue->releaseInFlightBytes(dest, data->gpu_data->size(), 1);
        });
  };
  read(1);
  queueManager_->enqueue(taskId, 0, makeZeroColumnPackedColumns(), 17);
  read(2);
  EXPECT_TRUE(rows.empty());
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 1);
  queueManager_->updateOutputBuffers(taskId, 3, true);
  EXPECT_EQ(rows, std::vector<vector_size_t>{17});
  queueManager_->enqueue(taskId, 0, makeZeroColumnPackedColumns(), 23);
  EXPECT_EQ(rows, (std::vector<vector_size_t>{17, 23}));
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 0);
  noMoreData(taskId);
  for (int dest = 0; dest < 3; ++dest) {
    fetchEndMarker(taskId, dest);
  }
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, arbitraryDrainsSharedPagesBeforeEnd) {
  const std::string taskId = "adaptive.transport.arbitrary.end";
  auto task = initializeTask(
      taskId, 2, 1, core::PartitionedOutputNode::Kind::kArbitrary);
  queueManager_->enqueue(taskId, 0, makeZeroColumnPackedColumns(), 11);
  queueManager_->enqueue(taskId, 0, makeZeroColumnPackedColumns(), 19);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 2);
  noMoreData(taskId);
  fetch(taskId, 0);
  fetch(taskId, 1);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedPages, 0);
  fetchEndMarker(taskId, 0);
  fetchEndMarker(taskId, 1);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}
