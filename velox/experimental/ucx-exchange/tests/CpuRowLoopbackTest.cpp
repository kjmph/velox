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

#include <chrono>
#include <thread>

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

#include "velox/common/memory/Memory.h"
#include "velox/core/PlanFragment.h"
#include "velox/core/QueryCtx.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowExchangeSource.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowOutputQueueManager.h"

namespace facebook::velox::ucx_exchange::test {
namespace {

TEST(CpuRowLoopbackTest, sharedEndpointSurvivesBadDestinationAndParkedAbort) {
  memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  auto pool = memory::memoryManager()->addLeafPool();
  const std::string taskId = "loopback";
  const auto rowType = ROW({"c0"}, {BIGINT()});
  auto input = BaseVector::create<RowVector>(rowType, 1, pool.get());
  core::PlanFragment plan{std::make_shared<core::ValuesNode>(
      "values", std::vector<RowVectorPtr>{std::move(input)})};
  auto task = exec::Task::create(
      taskId,
      std::move(plan),
      0,
      core::QueryCtx::Builder().build(),
      exec::Task::ExecutionMode::kSerial,
      exec::Consumer{});
  auto manager = UcxCpuRowOutputQueueManager::getInstanceRef();
  manager->initializeTask(
      task, core::PartitionedOutputNode::Kind::kPartitioned, 3, 1);
  auto cleanup = folly::makeGuard([&] {
    task->requestAbort().wait();
    manager->removeTask(taskId);
  });

  ContinueFuture ready;
  auto comm = Communicator::initAndGet(0, "", &ready);
  std::thread dispatcher([&] { comm->run(); });
  auto stop = folly::makeGuard([&] {
    comm->stop();
    dispatcher.join();
  });
  ready.wait();
  ASSERT_TRUE(comm->progressReady());
  ASSERT_GT(comm->getListenerPort(), 3);
  auto start = [&](uint32_t destination, const auto& queue) {
    auto url = fmt::format(
        "http://127.0.0.1:{}/v1/task/{}/results/{}",
        comm->getListenerPort() - 3,
        taskId,
        destination);
    auto source = UcxCpuRowExchangeSource::create("receiver", url, queue);
    {
      std::lock_guard lock(queue->mutex());
      queue->addSourceLocked();
      source->setRegistered();
    }
    queue->noMoreSources();
    source->start();
    return source;
  };
  auto until = [](auto predicate) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      if (predicate())
        return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  };
  auto bad = std::make_shared<UcxCpuRowExchangeQueue>(1);
  auto failed = start(7, bad);
  ASSERT_TRUE(until([&] {
    std::lock_guard lock(bad->mutex());
    return bad->isInError();
  }));
  ASSERT_TRUE(comm->progressReady());

  const std::string bytes(2 << 20, 'v');
  auto produce = [&](int destination) {
    auto page = std::make_unique<UcxCpuRowPayload>();
    page->numBytes = bytes.size();
    page->data = folly::IOBuf::copyBuffer(bytes);
    manager->enqueue(taskId, destination, std::move(page), 1);
  };
  // Force credit exhaustion, independent of the timing of the consumer.
  auto parked = std::make_shared<UcxCpuRowExchangeQueue>(1);
  const auto limit = comm->cpuSettings().windowBytes;
  auto credit = parked->window->request(limit, limit, [] {});
  produce(0);
  auto aborted = start(0, parked);
  ASSERT_TRUE(until([&] {
    return manager->getTaskQueue(taskId)->stats().bufferedBytes == 0;
  }));
  aborted->close();
  ASSERT_TRUE(
      until([&] { return aborted->toJson()["closed"].asString() == "1"; }));
  {
    std::lock_guard lock(parked->mutex());
    EXPECT_TRUE(parked->empty());
    EXPECT_FALSE(parked->isInError());
  }
  // A different stream on the same endpoints must still deliver exactly
  // one complete large payload, without waiting for the credit above.
  produce(1);
  manager->noMoreData(taskId);
  auto good = std::make_shared<UcxCpuRowExchangeQueue>(1);
  auto delivered = start(1, good);
  ASSERT_TRUE(
      until([&] { return delivered->toJson()["closed"].asString() == "1"; }));
  std::lock_guard lock(good->mutex());
  ASSERT_FALSE(good->isInError());
  ASSERT_EQ(good->size(), 1);
  ContinueFuture future;
  auto stale = ContinuePromise::makeEmpty();
  bool atEnd = false;
  auto page = good->dequeueLocked(0, &atEnd, &future, &stale);
  ASSERT_TRUE(page);
  EXPECT_EQ(page->data->moveToFbString().toStdString(), bytes);
  EXPECT_FALSE(good->dequeueLocked(0, &atEnd, &future, &stale));
  EXPECT_TRUE(atEnd);
}

} // namespace
} // namespace facebook::velox::ucx_exchange::test
