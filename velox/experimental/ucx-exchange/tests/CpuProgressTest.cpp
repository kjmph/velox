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

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <sys/socket.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cstdlib>
#include <future>
#include <set>
#include <thread>

#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/CpuGetProtocol.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowMetadataMsg.h"

namespace facebook::velox::ucx_exchange {

TEST(CpuRowMetadataTest, largestDirectReadyAndTruncatedReceives) {
  CpuGetReady ready;
  ready.key.assign(CpuGetReady::kMaxKey, 'k');
  ready.offsets.resize(CpuGetTicket::kMaxRanges);
  UcxCpuRowMetadataMsg msg;
  msg.frameSizes.assign(ready.offsets.size(), 1);
  msg.dataSizeBytes = msg.frameSizes.size();
  msg.remainingBytes = ready.encode();
  auto [buf, size] = msg.serialize();
  ASSERT_LE(size, UcxCpuRowMetadataMsg::kCompactBytes);
  auto decoded = UcxCpuRowMetadataMsg::deserialize(buf.get(), size);
  EXPECT_EQ(decoded.frameSizes, msg.frameSizes);
  EXPECT_EQ(decoded.remainingBytes, msg.remainingBytes);
  EXPECT_ANY_THROW(UcxCpuRowMetadataMsg::deserialize(buf.get(), size - 1));
  EXPECT_ANY_THROW(
      UcxCpuRowMetadataMsg::deserialize(buf.get(), kMetaHeaderSize - 1));
}

TEST(CpuRowMetadataTest, largerPageHandoffRetainsFullCapacity) {
  UcxCpuRowMetadataMsg msg;
  msg.frameSizes.assign(65536, 1);
  msg.dataSizeBytes = msg.frameSizes.size();
  auto [buf, size] = msg.serialize();
  ASSERT_GT(size, UcxCpuRowMetadataMsg::kCompactBytes);
  EXPECT_ANY_THROW(
      UcxCpuRowMetadataMsg::deserialize(
          buf.get(), UcxCpuRowMetadataMsg::kCompactBytes));
  EXPECT_EQ(
      UcxCpuRowMetadataMsg::deserialize(buf.get(), size).frameSizes,
      msg.frameSizes);
}

// Separate test process: Communicator is a start-once singleton. The test
// binds kernel-assigned ephemeral ports, not the production host ports.
struct CpuProgressTestAccess {
  static void checkBusyPort(uint16_t bound) {
    Communicator c;
    c.port_ = bound - 4 * CpuProgressLayout::kStride;
    c.progressLayout_ = CpuProgressLayout(
        "4",
        "127.0.0.1:" + std::to_string(c.port_) +
            ",127.0.0.2:18083,127.0.0.2:18087,127.0.0.3:18083,127.0.0.3:18087",
        "127.0.0.1",
        c.port_,
        "1");
    auto ready = c.promise_.getSemiFuture();
    // Even if a platform unexpectedly allows reusing the busy socket,
    // exit the loop and fail the exception assertion instead of hanging.
    c.stop();
    c.run();
    ASSERT_TRUE(ready.isReady());
    EXPECT_ANY_THROW(std::move(ready).get());
    EXPECT_FALSE(c.progressReady());
    for (const auto& lane : c.lanes_) {
      EXPECT_FALSE(lane.listener);
      EXPECT_FALSE(lane.worker && lane.worker->isProgressThreadRunning());
    }
  }
  static void configure(Communicator& c, bool split) {
    c.progressLayout_ = CpuProgressLayout(
        "4",
        "127.0.0.1:18083,127.0.0.2:18083,127.0.0.2:18087,"
        "127.0.0.3:18083,127.0.0.3:18087",
        "127.0.0.1",
        18083,
        split ? "1" : "0");
  }
  static uint16_t port(Communicator& c, size_t index) {
    return c.lanes_.at(index).listener->getPort();
  }
  static std::shared_ptr<EndpointRef> incoming(Communicator& c, size_t index) {
    std::lock_guard<std::mutex> lock(c.acceptor_.mutex_);
    for (const auto& item : c.acceptor_.handleToEndpointRef_) {
      if (item.second->progressLane == index)
        return item.second;
    }
    return nullptr;
  }
};

namespace {
TEST(CpuProgressTest, failedListenerNeverPublishesPartialStartup) {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  auto guard = folly::makeGuard([&] { close(fd); });
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  socklen_t len = sizeof(addr);
  ASSERT_EQ(bind(fd, reinterpret_cast<sockaddr*>(&addr), len), 0);
  ASSERT_EQ(listen(fd, 1), 0);
  ASSERT_EQ(getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
  ASSERT_GE(ntohs(addr.sin_port), 1024 + 4 * CpuProgressLayout::kStride);
  CpuProgressTestAccess::checkBusyPort(ntohs(addr.sin_port));
}

template <typename F>
bool untilReady(F ok) {
  auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!ok()) {
    if (std::chrono::steady_clock::now() >= end)
      return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

template <size_t kWidth>
void checkOwners() {
  ContinueFuture ready;
  auto c = Communicator::initAndGet(0, "", &ready);
  ASSERT_NE(c, nullptr);
  CpuProgressTestAccess::configure(*c, kWidth == 5);
  ASSERT_EQ(c->progressLayout().size(), kWidth);
  auto ctx = ucxx::contextBuilder(
                 UCP_FEATURE_AM | UCP_FEATURE_TAG | UCP_FEATURE_WAKEUP)
                 .build();
  auto peer =
      ctx->workerBuilder().delayedSubmission(true).pythonFuture(false).build();
  std::array<std::shared_ptr<ucxx::Endpoint>, kWidth> clients;
  std::array<std::shared_ptr<EndpointRef>, kWidth> servers;
  std::array<std::shared_ptr<ucxx::Request>, kWidth> tx, rx, pending;
  std::array<uint64_t, kWidth> sent{}, received{}, cancelled{};
  auto stopPeer = folly::makeGuard([&] {
    if (peer->isProgressThreadRunning())
      peer->stopProgressThread();
  });
  peer->startProgressThread(true, 1);
  std::thread dispatcher([&] { c->run(); });
  auto stop = folly::makeGuard([&] {
    c->stop();
    if (dispatcher.joinable())
      dispatcher.join();
  });
  ASSERT_NO_THROW(std::move(ready).get());
  ASSERT_TRUE(c->progressReady());
  std::set<uint16_t> ports;
  for (size_t i = 0; i < kWidth; ++i) {
    auto port = CpuProgressTestAccess::port(*c, i);
    ASSERT_NE(port, 0);
    ASSERT_TRUE(ports.insert(port).second);
    clients[i] = peer->endpointBuilder("127.0.0.1", port)
                     .endpointErrorHandling(false)
                     .build();
    ASSERT_NE(clients[i], nullptr);
  }
  std::set<ucxx::Worker*> owners;
  for (size_t i = 0; i < kWidth; ++i) {
    ASSERT_TRUE(untilReady([&] {
      servers[i] = CpuProgressTestAccess::incoming(*c, i);
      return servers[i] != nullptr;
    }));
    ASSERT_TRUE(owners.insert(servers[i]->endpoint_->getWorker().get()).second);
    rx[i] = servers[i]
                ->endpoint_
                ->tagRecvBuilder(
                    &received[i],
                    sizeof(uint64_t),
                    ucxx::Tag{1234},
                    ucxx::TagMaskFull)
                .pythonFuture(false)
                .callbackFunction(nullptr)
                .callbackData(nullptr)
                .build();
  }
  for (size_t i = kWidth; i-- > 0;) {
    sent[i] = 41 + i;
    tx[i] = clients[i]
                ->tagSendBuilder(&sent[i], sizeof(uint64_t), ucxx::Tag{1234})
                .pythonFuture(false)
                .callbackFunction(nullptr)
                .callbackData(nullptr)
                .build();
  }
  for (size_t i = 0; i < kWidth; ++i) {
    ASSERT_TRUE(untilReady(
        [&] { return tx[i]->isCompleted() && rx[i]->isCompleted(); }));
    ASSERT_EQ(tx[i]->getStatus(), UCS_OK);
    ASSERT_EQ(rx[i]->getStatus(), UCS_OK);
    EXPECT_EQ(received[i], sent[i]);
  }

  // Freeze every worker in the previous delayed-submission snapshot.
  // A sentinel posted to worker zero instead of the endpoint's worker can
  // now run before the receive is published. Release zero first.
  std::array<std::promise<void>, kWidth> gates;
  std::array<std::future<std::thread::id>, kWidth> tickets;
  auto unblock = folly::makeGuard([&] {
    for (auto& g : gates)
      g.set_value();
  });
  for (size_t i = 0; i < kWidth; ++i) {
    auto entered = std::make_shared<std::promise<std::thread::id>>();
    tickets[i] = entered->get_future();
    auto resume = gates[i].get_future().share();
    servers[i]->endpoint_->getWorker()->registerDelayedSubmission(
        nullptr, [entered, resume] {
          entered->set_value(std::this_thread::get_id());
          resume.wait();
        });
  }
  std::set<std::thread::id> threads;
  for (size_t i = 0; i < kWidth; ++i) {
    ASSERT_EQ(
        tickets[i].wait_for(std::chrono::seconds(5)),
        std::future_status::ready);
    ASSERT_TRUE(threads.insert(tickets[i].get()).second);
    pending[i] = servers[i]
                     ->endpoint_
                     ->tagRecvBuilder(
                         &cancelled[i],
                         sizeof(uint64_t),
                         ucxx::Tag{9876},
                         ucxx::TagMaskFull)
                     .pythonFuture(false)
                     .callbackFunction(nullptr)
                     .callbackData(nullptr)
                     .build();
    c->deferTagReceiveCancellation({pending[i]}, servers[i]->progressLane);
  }
  c->stop();
  ASSERT_TRUE(untilReady([&] { return c->isShutdownDraining(); }));
  unblock.dismiss();
  for (size_t i = 0; i < kWidth; ++i) {
    gates[i].set_value();
    EXPECT_TRUE(untilReady([&] { return pending[i]->isCompleted(); }));
  }
  dispatcher.join();
  stop.dismiss();
  for (size_t i = 0; i < kWidth; ++i) {
    EXPECT_EQ(pending[i]->getStatus(), UCS_ERR_CANCELED);
    EXPECT_FALSE(servers[i]->endpoint_->getWorker()->isProgressThreadRunning());
  }
}
TEST(
    CpuProgressTest,
    identicalTagsAreWorkerLocalAndCancellationDrainsOnEveryOwner) {
  if (std::getenv("VELOX_TEST_DEDICATED_SHM")) {
    checkOwners<5>();
  } else {
    checkOwners<4>();
  }
}
} // namespace
} // namespace facebook::velox::ucx_exchange
