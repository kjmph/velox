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
// Standalone CPU test: no UCX, Velox runtime, or accelerator required.
#include <atomic>
#include <iostream>
#include <thread>
#include "velox/experimental/ucx-exchange/CpuRowFetch.h"
#include "velox/experimental/ucx-exchange/CpuSelfHandoff.h"

namespace {
using namespace facebook::velox::ucx_exchange;
using Result = CpuSelfStream::Result;
constexpr auto kUnit = CpuDirectPool::kUnit;
const PartitionKey kKey{"task.2.12", 7};

void check(bool condition) {
  if (!condition) {
    throw std::runtime_error("CPU self test failure");
  }
}

template <typename F>
void rejects(F fn) {
  try {
    fn();
  } catch (const std::logic_error&) {
    return;
  }
  throw std::runtime_error("Unexpected self handoff success");
}

void ownership() {
  auto pool = std::make_shared<CpuDirectPool>(4 * kUnit);
  auto page = pool->reserve(20);
  auto other = pool->reserve(kUnit + 1);
  CpuSelfHandoff dir(3 * kUnit);
  auto stream = dir.open(kKey);
  check(
      dir.find(kKey) == stream && !dir.find({"task.2.12", 8}) &&
      !dir.find({"task.2.1", 7}));
  rejects([&] { dir.open(kKey); });
  rejects([&] { stream->publish(0, {}); });
  rejects([&] { stream->publish(0, {{page, -1}}); });
  rejects([&] { stream->publish(0, {{page, kUnit + 1}}); });
  rejects([&] { stream->publish(1, {{page, 20}}); });
  auto broadcast = page;
  page->data()[19] = 23;
  other->data()[kUnit] = 42;
  check(
      stream->publish(0, {{page, 20}, {other, kUnit + 1}}) ==
      Result::Published);
  rejects([&] { stream->publish(1, {{page, 20}}); });
  rejects([&] { stream->take(1, {20, kUnit + 1}); });
  rejects([&] { stream->take(0, {20}); });
  auto views = stream->take(0, {20, kUnit + 1});
  rejects([&] { stream->take(0, {20, kUnit + 1}); });
  rejects([&] { stream->publish(0, {{page, 20}}); });
  check(
      views.at(0).get() == page->data() && views.at(1).get() == other->data());
  page.reset();
  other.reset();
  auto last = views.at(1);
  views.clear();
  auto tail = pool->reserve(1);
  check(!pool->reserve(1));
  check(stream->publish(1, {{tail, 1}}) == Result::Fallback);
  check(dir.budget->used == 3 * kUnit && dir.budget->fallback == 1);
  check(last.get()[kUnit] == 42);
  last.reset();
  check(broadcast->data()[19] == 23 && pool->stats().used == 2 * kUnit);
  check(stream->publish(2, {{tail, 1}}) == Result::Published);
  auto retained = stream->take(2, {1});
  check(stream->publish(3, {{broadcast, 20}}) == Result::Published);
  dir.close(kKey, stream);
  check(!dir.find(kKey) && dir.budget->used == kUnit);
  check(stream->publish(4, {{tail, 1}}) == Result::Closed);
  auto next = dir.open(kKey);
  dir.close(kKey, stream);
  check(dir.find(kKey) == next);
  check(next->publish(0, {{tail, 1}}) == Result::Published);
  rejects([&] { next->take(0, {2}); });
  dir.close(kKey, next);
  tail.reset();
  broadcast.reset();
  check(pool->stats().used == kUnit);
  std::weak_ptr<CpuDirectPool> storage = pool;
  pool.reset();
  check(!storage.expired());
  retained.clear();
  check(storage.expired() && dir.budget->used == 0);
}

void latePage() {
  struct Payload {
    int64_t numBytes;
    std::shared_ptr<CpuDirectPool::Page> page;
  };
  auto pool = std::make_shared<CpuDirectPool>(2 * kUnit);
  auto first = pool->reserve(5);
  auto ready = std::make_shared<Payload>(Payload{9, pool->reserve(9)});
  ready->page->data()[8] = 42;
  int calls = 0;
  auto pop = [&](int64_t room) -> std::shared_ptr<Payload> {
    ++calls;
    if (!ready || ready->numBytes > room) {
      return nullptr;
    }
    return std::exchange(ready, nullptr);
  };
  CpuSelfHandoff off(2 * kUnit);
  check(!off.open(kKey)->tryLatePage(1, 5, 8, 14, pop));
  CpuSelfHandoff dir(2 * kUnit, true);
  auto stream = dir.open(kKey);
  check(!stream->tryLatePage(CpuSelfStream::kMaxPages, 5, 8, 14, pop));
  check(!stream->tryLatePage(1, 8, 8, 14, pop));
  check(!stream->tryLatePage(1, 5, 8, 5, pop));
  check(calls == 0);
  check(!stream->tryLatePage(1, 5, 8, 13, pop));
  check(ready && calls == 1);
  auto extra = stream->tryLatePage(1, 5, 8, 14, pop);
  check(extra && !ready && calls == 2);
  check(
      stream->publish(0, {{first, 5}, {extra->page, extra->numBytes}}) ==
      Result::Published);
  check(!stream->tryLatePage(1, 5, 8, 14, pop));
  check(
      calls == 3 && dir.budget->lateChecks == 3 && dir.budget->lateHits == 1 &&
      dir.budget->lateBytes == 9);
  auto views = stream->take(0, {5, 9});
  check(views[1].get() == extra->page->data());
  check(
      stream->publish(1, {{first, 5}, {extra->page, extra->numBytes}}) ==
      Result::Fallback);
  dir.close(kKey, stream);
  first.reset();
  extra.reset();
  check(views[1].get()[8] == 42 && dir.budget->used == 2 * kUnit);
  views.clear();
  check(!dir.budget->used && !pool->stats().used);
}

void flow() {
  auto pool = std::make_shared<CpuDirectPool>(8 * kUnit);
  CpuSelfHandoff dir(4 * kUnit);
  auto stream = dir.open(kKey);
  CpuRowPullWindow window;
  CpuRowFetchBudget budget;
  CpuRowReservations credits;
  std::array<std::vector<std::shared_ptr<uint8_t>>, 4> views;
  for (uint32_t first = 0; first < 40000; first += 4) {
    for (uint32_t i = 0; i < 4; ++i) {
      const auto seq = first + i;
      check(window.mayGrant(seq, first, 4) && credits.acquire(seq, budget));
      auto page = pool->reserve(1);
      page->data()[0] = static_cast<uint8_t>(seq);
      check(stream->publish(seq, {{page, 1}}) == Result::Published);
      check(!window.mayGrant(seq + 1, first, 4));
      views[i] = stream->take(seq, {1});
      window.framesPosted(seq);
    }
    check(!window.mayGrant(first + 4, first, 4));
    for (uint32_t i = 0; i < 4; ++i) {
      credits.settle(first + i, 1, budget);
      check(views[i][0].get()[0] == static_cast<uint8_t>(first + i));
    }
    check(!credits.count && budget.queued == 4 && !budget.reserved);
    for (auto i : {3, 0, 2, 1}) {
      views[i].clear();
      --budget.queued;
    }
  }
  check(credits.acquire(40000, budget)); // terminal grant
  credits.releaseAll(budget);
  dir.close(kKey, stream);
  check(
      !budget.reserved && !pool->stats().used && !dir.budget->used &&
      dir.budget->published == 40000 && dir.budget->received == 40000);
}

// Contend for one process-wide budget from independent streams. Pin the
// initial publications until every thread has attempted admission.
void pressure() {
  CpuSelfHandoff dir(4 * kUnit);
  auto pool = std::make_shared<CpuDirectPool>(8 * kUnit);
  std::atomic<int> ready{0};
  std::vector<std::thread> threads;
  for (uint32_t index = 0; index < 8; ++index) {
    threads.emplace_back([&, index] {
      const PartitionKey key{"pressure", index};
      auto channel = dir.open(key);
      auto page = pool->reserve(1);
      page->data()[0] = index;
      for (uint32_t seq = 0; seq < 10000; ++seq) {
        auto result = channel->publish(seq, {{page, 1}});
        if (seq == 0) {
          ++ready;
          while (ready.load() != 8) {
            std::this_thread::yield();
          }
        }
        if (result == Result::Published) {
          auto views = channel->take(seq, {1});
          check(views[0].get() == page->data() && *views[0] == index);
        } else {
          check(result == Result::Fallback);
        }
      }
      dir.close(key, channel);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  check(
      !pool->stats().used && !dir.budget->used &&
      dir.budget->peak == 4 * kUnit && dir.budget->fallback >= 4 &&
      dir.budget->published == dir.budget->received &&
      dir.budget->published + dir.budget->fallback == 80000);
}

// Persistent threads so the test stresses interleavings, not thread startup.
// Alternate publish-vs-close and take-vs-close. No reused page may be
// returned until the final reader, including a reader racing close, lets go.
void race(uint32_t rounds, bool late) {
  const auto capacity = (late ? 2 : 1) * kUnit;
  auto pool = std::make_shared<CpuDirectPool>(capacity);
  CpuSelfHandoff dir(capacity, late);
  std::shared_ptr<CpuSelfStream> stream;
  const std::vector<int64_t> lengths(late ? 2 : 1, 1);
  auto publish = [&](uint32_t i) {
    struct Payload {
      int64_t numBytes{1};
      std::shared_ptr<CpuDirectPool::Page> page;
    };
    std::vector<CpuSelfStream::Slice> slices{{pool->reserve(1), 1}};
    slices[0].page->data()[0] = static_cast<uint8_t>(i);
    auto extra = stream->tryLatePage(1, 1, 2, 2, [&](int64_t room) {
      check(late && room == 1);
      auto payload = std::make_shared<Payload>();
      payload->page = pool->reserve(1);
      return payload;
    });
    if (extra) {
      extra->page->data()[0] = static_cast<uint8_t>(i + 1);
      slices.push_back({extra->page, 1});
    }
    check(slices.size() == lengths.size());
    return stream->publish(0, std::move(slices));
  };
  std::atomic<uint32_t> start{0}, finished{0};
  std::thread peer([&] {
    for (uint32_t i = 1; i <= rounds; ++i) {
      while (start.load(std::memory_order_acquire) != i) {
        std::this_thread::yield();
      }
      if (i % 2) {
        auto result = publish(i);
        check(result == Result::Published || result == Result::Closed);
      } else {
        try {
          auto views = stream->take(0, lengths);
          check(!pool->reserve(1));
          for (size_t j = 0; j < views.size(); ++j) {
            check(views[j].get()[0] == static_cast<uint8_t>(i + j));
          }
        } catch (const std::logic_error&) {
          // Close won; there must be no parked pages after both return.
        }
      }
      finished.store(i, std::memory_order_release);
    }
  });
  for (uint32_t i = 1; i <= rounds; ++i) {
    stream = dir.open(kKey);
    if (i % 2 == 0) {
      check(publish(i) == Result::Published);
    }
    start.store(i, std::memory_order_release);
    if (i % 4 < 2) {
      std::this_thread::yield();
    }
    dir.close(kKey, stream);
    while (finished.load(std::memory_order_acquire) != i) {
      std::this_thread::yield();
    }
    check(!pool->stats().used && !dir.budget->used && !dir.find(kKey));
  }
  peer.join();
  check(dir.budget->lateHits == (late ? rounds : 0));
}
} // namespace

int main() {
  ownership();
  latePage();
  flow();
  pressure();
  race(100000, false);
  race(100000, true);
  std::cout
      << "PASS self handoff: late page, ownership, 80000 contended offers, 40000 credits, 200000 shutdown races\n";
}
