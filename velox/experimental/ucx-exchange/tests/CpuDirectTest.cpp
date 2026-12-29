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

#include <gtest/gtest.h>
#include <ucxx/request_tag_builder.h>
#include <atomic>
#include <barrier>
#include <thread>

#include "velox/experimental/ucx-exchange/CpuGetArena.h"
#include "velox/experimental/ucx-exchange/CpuReceiveWindow.h"

namespace facebook::velox::ucx_exchange::test {
namespace {

TEST(CpuDirectTest, nativeDataLane) {
  ucp_transport_entry_t lanes[2]{};
  lanes[0].device_name = "";
  lanes[0].transport_name = "rdmacm";
  lanes[1].transport_name = "rc_mlx5";
  lanes[1].device_name = "mlx5_0:1";
  EXPECT_TRUE(cpuNativeRcLanes(lanes, 2));
  lanes[0].transport_name = "tcp";
  EXPECT_TRUE(cpuNativeRcLanes(lanes, 2));
  lanes[0].device_name = "eth0";
  EXPECT_FALSE(cpuNativeRcLanes(lanes, 2));
  EXPECT_FALSE(cpuNativeRcLanes(lanes, 1));
  lanes[0].device_name = "";
  EXPECT_FALSE(cpuNativeRcLanes(lanes, 1));
  lanes[1].transport_name = "posix";
  EXPECT_FALSE(cpuNativeRcLanes(lanes, 2));
  EXPECT_FALSE(cpuNativeRcLanes(nullptr, 0));
}

TEST(CpuDirectTest, writerAndExhaustion) {
  constexpr size_t unit = CpuDirectPool::kUnit;
  auto pool = std::make_shared<CpuDirectPool>(4 * unit);
  auto page = pool->reserve(2 * unit + 1);
  ASSERT_TRUE(page);
  EXPECT_FALSE(pool->reserve(1));
  CpuDirectWriter out(*page);
  out.append("testdata", 8);
  out.seek(0);
  out.append("abcd", 4);
  EXPECT_THROW(out.finish(), std::logic_error);
  out.seek(8);
  EXPECT_EQ(out.finish(), 8u);
  EXPECT_EQ(std::memcmp(page->data(), "abcddata", 8), 0);
  EXPECT_THROW(out.seek(-1), std::out_of_range);
  std::array<char, 4 * unit> overflow{};
  EXPECT_THROW(out.append(overflow.data(), overflow.size()), std::length_error);
  page.reset();
  EXPECT_TRUE(pool->reserve(pool->size()));
}

TEST(CpuDirectTest, streamIdsNeverReused) {
  constexpr size_t count = 16384;
  std::array<std::vector<uint32_t>, 4> ids;
  std::array<std::thread, 4> workers;
  for (size_t i = 0; i < workers.size(); ++i) {
    workers[i] = std::thread([&list = ids[i]] {
      for (size_t n = 0; n < count; ++n) {
        list.push_back(nextCpuStream());
      }
    });
  }
  std::vector<uint32_t> all;
  for (size_t i = 0; i < workers.size(); ++i) {
    workers[i].join();
    all.insert(all.end(), ids[i].begin(), ids[i].end());
  }
  std::sort(all.begin(), all.end());
  EXPECT_NE(all.front(), 0u);
  EXPECT_TRUE(std::adjacent_find(all.begin(), all.end()) == all.end());
  EXPECT_NE(cpuTag(0x06000000ULL), 0x06000000ULL);
  EXPECT_NE(nextCpuGetCookie(1), nextCpuGetCookie(1));
}

TEST(CpuDirectTest, grantsAreSequenceAndProducerScoped) {
  auto tag = CpuTaggedGrant::tag(3, 7);
  EXPECT_NE(tag, CpuTaggedGrant::tag(3, 8));
  EXPECT_NE(tag, CpuTaggedGrant::tag(4, 7));
  CpuGetTicket ticket;
  ticket.sequence = 7;
  ticket.stream = 3;
  EXPECT_NE(tag, ticket.tag());
  EXPECT_THROW(CpuTaggedGrant::tag(3, 0xffffff), std::invalid_argument);
  EXPECT_THROW(CpuTaggedGrant::tag(0, 1), std::invalid_argument);
}

TEST(CpuDirectTest, malformedReady) {
  CpuGetReady d{
      {3, 5, 7, 9, CpuGetTicket::kSeal}, 1024, 16384, "key", {0, 8192}};
  const auto wire = d.encode(42);
  auto decode = [](const auto& data) {
    return CpuGetReady::decode(data, 3, 5, 9, {4, 5}, 0, 42);
  };
  EXPECT_EQ(decode(wire).offsets, d.offsets);
  EXPECT_THROW(
      CpuGetReady::decode(wire, 3, 5, 9, {4, 5}, 0, 43), std::invalid_argument);
  auto badKey = wire;
  badKey.at(8) ^= 1;
  EXPECT_THROW(decode(badKey), std::invalid_argument);
  for (size_t i = 0; i < wire.size(); ++i) {
    auto truncated = wire;
    truncated.resize(i);
    EXPECT_THROW(decode(truncated), std::invalid_argument);
  }
  for (auto i : {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11}) {
    auto corrupt = wire;
    corrupt.at(i) = -1;
    EXPECT_THROW(decode(corrupt), std::invalid_argument);
  }
  EXPECT_THROW(
      CpuGetReady::decode(wire, 3, 5, 9, {4, 5}, 16384, 42),
      std::invalid_argument);
  EXPECT_THROW(
      CpuGetReady::decode(wire, 3, 5, 9, {4, 4}, 0, 42), std::invalid_argument);
  EXPECT_THROW(
      CpuGetReady::decode(wire, 3, 5, 9, {0, 9}, 0, 42), std::invalid_argument);
  d.base = 0;
  d.key.clear();
  auto more = d.encode(42);
  EXPECT_THROW(decode(more), std::invalid_argument);
  EXPECT_EQ(
      CpuGetReady::decode(more, 3, 5, 9, {4, 5}, 16384, 42).offsets, d.offsets);
}

TEST(CpuDirectTest, broadcastAndStaleRelease) {
  auto context =
      ucxx::contextBuilder(UCP_FEATURE_RMA | UCP_FEATURE_TAG).build();
  auto pool = std::make_shared<CpuDirectPool>(CpuDirectPool::kUnit);
  CpuGetArena arena(context, pool, true);
  auto page = pool->reserve(100);
  auto a = arena.publish(1, 2, 100, {page}, true);
  auto b = arena.publish(1, 3, 100, {page}, true);
  page.reset();
  EXPECT_FALSE(pool->reserve(1));
  EXPECT_FALSE(arena.retire(a.ticket, b.ticket));
  EXPECT_TRUE(arena.retire(a.ticket, a.ticket));
  EXPECT_FALSE(arena.retire(a.ticket, a.ticket));
  EXPECT_FALSE(pool->reserve(1));
  EXPECT_TRUE(arena.retire(b.ticket, b.ticket));
  auto again = arena.publish(1, 2, 100, {pool->reserve(100)}, true);
  EXPECT_FALSE(arena.retire(again.ticket, a.ticket));
  EXPECT_FALSE(pool->reserve(1));
  EXPECT_TRUE(arena.retire(again.ticket, again.ticket));
  EXPECT_TRUE(pool->reserve(1));
}

// Use software UCX to exercise actual GETs and tagged RELEASEs. RC selection
// is tested separately: the software endpoint must not qualify as native RC.
TEST(CpuDirectTest, pipelinedReadAndReverseRelease) {
  constexpr size_t depth = 4;
  constexpr size_t pageBytes = 8192;
  constexpr uint64_t cookie = 42;
  constexpr auto features =
      UCP_FEATURE_RMA | UCP_FEATURE_TAG | UCP_FEATURE_WAKEUP;
  auto tx = ucxx::contextBuilder(features).build();
  auto rx = ucxx::contextBuilder(features).build();
  auto producer =
      tx->workerBuilder().delayedSubmission(true).pythonFuture(false).build();
  auto consumer =
      rx->workerBuilder().delayedSubmission(true).pythonFuture(false).build();
  auto ep = consumer->endpointBuilder(producer->addressBuilder().build())
                .endpointErrorHandling(false)
                .build();
  auto other = producer->endpointBuilder(consumer->addressBuilder().build())
                   .endpointErrorHandling(false)
                   .build();
  auto pool = std::make_shared<CpuDirectPool>(2 * depth * CpuDirectPool::kUnit);
  CpuGetArena arena(tx, pool, true);
  auto receive = std::make_shared<CpuDirectPool>(depth * CpuDirectPool::kUnit);
  CpuGetArena local(rx, receive, false);
  producer->startProgressThread(true);
  consumer->startProgressThread(true);
  auto wait = [](const auto& request) {
    while (!request->isCompleted()) {
      std::this_thread::yield();
    }
    EXPECT_EQ(request->getStatus(), UCS_OK);
  };
  // A parked tagged fallback can be discarded without submitting an
  // unmatched rendezvous. Then reuse the very same two endpoints.
  for (uint32_t seq = 0; seq < 8; ++seq) {
    const ucxx::Tag grantTag{CpuTaggedGrant::tag(11, seq)};
    const ucxx::Tag payloadTag{cpuTag((uint64_t{13} << 32) | 0x03000000 | seq)};
    uint8_t grant = 0;
    auto response =
        other
            ->tagRecvBuilder(&grant, sizeof(grant), grantTag, ucxx::TagMaskFull)
            .pythonFuture(false)
            .build();
    const uint8_t action =
        seq % 2 ? CpuTaggedGrant::kReceive : CpuTaggedGrant::kDiscard;
    std::shared_ptr<ucxx::Request> receiveData;
    std::vector<uint8_t> destination;
    if (action == CpuTaggedGrant::kReceive) {
      destination.resize(2 << 20);
      receiveData = ep->tagRecvBuilder(
                          destination.data(),
                          destination.size(),
                          payloadTag,
                          ucxx::TagMaskFull)
                        .pythonFuture(false)
                        .build();
    }
    auto permit = ep->tagSendBuilder(&action, sizeof(action), grantTag)
                      .pythonFuture(false)
                      .build();
    wait(permit);
    wait(response);
    EXPECT_EQ(grant, action);
    if (grant == CpuTaggedGrant::kReceive) {
      std::vector<uint8_t> bytes(2 << 20, seq);
      auto send = other->tagSendBuilder(bytes.data(), bytes.size(), payloadTag)
                      .pythonFuture(false)
                      .build();
      wait(receiveData);
      wait(send);
      EXPECT_EQ(bytes, destination);
    }
  }
  auto liveKeys = std::make_shared<std::atomic<size_t>>(0);
  {
    using Request = std::shared_ptr<ucxx::Request>;
    struct Bundle {
      CpuGetTicket expected, reply, release;
      std::shared_ptr<CpuDirectPool::Page> destination;
      Request control;
      std::array<Request, 2> reads;
    };
    std::unique_ptr<CpuGetRemote> remote;
    for (uint32_t first = 0; first < 1024; first += depth) {
      std::array<Bundle, depth> pending;
      for (size_t i = 0; i < depth; ++i) {
        auto& item = pending[i];
        auto seq = first + i;
        CpuGetArena::Pages pages;
        for (int part = 0; part < 2; ++part) {
          auto page = pool->reserve(pageBytes);
          ASSERT_TRUE(page);
          std::memset(page->data(), seq + part, pageBytes);
          pages.push_back(std::move(page));
        }
        auto desc =
            arena.publish(seq, 11, 2 * pageBytes, std::move(pages), seq == 0);
        item.expected = desc.ticket;
        item.control = other
                           ->tagRecvBuilder(
                               &item.reply,
                               sizeof(item.reply),
                               ucxx::Tag{desc.ticket.tag()},
                               ucxx::TagMaskFull)
                           .pythonFuture(false)
                           .build();
        auto ready = CpuGetReady::decode(
            desc.encode(cookie),
            seq,
            11,
            2 * pageBytes,
            {pageBytes, pageBytes},
            remote ? remote->extent() : 0,
            cookie);
        if (!remote) {
          remote = std::make_unique<CpuGetRemote>(ep, ready, liveKeys);
          EXPECT_EQ(liveKeys->load(), 1u);
        }
        item.release = ready.ticket;
        item.destination = receive->reserve(2 * pageBytes);
        ASSERT_TRUE(item.destination);
        for (size_t part = 0; part < 2; ++part) {
          item.reads[part] =
              remote
                  ->readDirect(
                      item.destination->data() + part * pageBytes,
                      ready.offsets.at(part),
                      pageBytes)
                  .pythonFuture(false)
                  .build();
        }
      }
      EXPECT_FALSE(pool->reserve(1));
      for (size_t i = depth; i-- > 0;) {
        auto& item = pending[i];
        for (size_t part = 0; part < 2; ++part) {
          wait(item.reads[part]);
          const auto* start = item.destination->data() + part * pageBytes;
          const uint8_t expected = static_cast<uint8_t>(first + i + part);
          EXPECT_TRUE(
              std::all_of(start, start + pageBytes, [expected](uint8_t c) {
                return c == expected;
              }));
        }
        auto ack = ep->tagSendBuilder(
                         &item.release,
                         sizeof(item.release),
                         ucxx::Tag{item.release.tag()})
                       .pythonFuture(false)
                       .build();
        wait(ack);
        wait(item.control);
        EXPECT_TRUE(arena.retire(item.expected, item.reply));
      }
      EXPECT_TRUE(pool->reserve(pool->size()));
    }
  }
  EXPECT_EQ(liveKeys->load(), 0u);
  ep->closeBlocking();
  other->closeBlocking();
  consumer->stopProgressThread();
  producer->stopProgressThread();
}

TEST(CpuDirectTest, boundedReceiveAndCancellation) {
  auto window = std::make_shared<CpuReceiveWindow>();
  int wakes = 0;
  auto wake = [&] { ++wakes; };
  auto first = window->request(6, 10, wake);
  auto next = window->request(7, 10, wake);
  auto last = window->request(3, 10, wake);
  EXPECT_TRUE(first->ready());
  EXPECT_FALSE(next->ready());
  EXPECT_FALSE(last->ready());
  next.reset();
  EXPECT_TRUE(last->ready());
  EXPECT_EQ(wakes, 1);
  auto big = window->request(13, 10, wake);
  first.reset();
  EXPECT_FALSE(big->ready());
  last.reset();
  EXPECT_TRUE(big->ready());
  EXPECT_EQ(wakes, 2);
}

TEST(CpuDirectTest, racingCancellation) {
  auto window = std::make_shared<CpuReceiveWindow>();
  std::barrier sync(3);
  std::shared_ptr<CpuReceiveWindow::Credit> first, second;
  constexpr int rounds = 25000;
  auto release = [&](auto* ptr) {
    for (int i = 0; i < rounds; ++i) {
      sync.arrive_and_wait();
      ptr->reset();
      sync.arrive_and_wait();
    }
  };
  std::thread a(release, &first);
  std::thread b(release, &second);
  for (int i = 0; i < rounds; ++i) {
    first = window->request(1, 1, [] {});
    second = window->request(1, 1, [] {});
    auto tail = window->request(1, 1, [] {});
    EXPECT_FALSE(tail->ready());
    sync.arrive_and_wait();
    sync.arrive_and_wait();
    EXPECT_TRUE(tail->ready());
  }
  a.join();
  b.join();
}
} // namespace
} // namespace facebook::velox::ucx_exchange::test
