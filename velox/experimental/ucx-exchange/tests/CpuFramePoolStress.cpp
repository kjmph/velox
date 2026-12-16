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

#include "velox/experimental/ucx-exchange/CpuFramePool.h"

#include <algorithm>
#include <array>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {
using facebook::velox::ucx_exchange::CpuFramePool;
using Kind = CpuFramePool::Kind;
constexpr size_t kUnit = CpuFramePool::kMinBytes;

void check(bool ok, const char* message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

void boundaries() {
  CpuFramePool off;
  check(!off.enabled(), "not opt in");
  off.acquire(Kind::Receive, kUnit).reset();
  check(off.stats(Kind::Receive).ownedBytes == 0, "disabled retained memory");

  CpuFramePool pool(true, 2 * kUnit);
  auto first = pool.acquire(Kind::Receive, kUnit + 1);
  auto* original = first.get();
  std::fill_n(original, kUnit + 1, 42);
  auto iobuf = first;
  std::weak_ptr<uint8_t> old = first;
  first.reset();
  auto fallback = pool.acquire(Kind::Receive, 2 * kUnit);
  check(fallback.get() != original, "leased frame reused");
  fallback.get()[2 * kUnit - 1] = 1;
  fallback.reset();
  check(pool.stats(Kind::Receive).idleBytes == 0, "fallback retained");
  check(iobuf.get()[kUnit] == 42, "reader overwritten");
  iobuf.reset();
  check(old.expired(), "expired lease still usable");
  auto send = pool.acquire(Kind::PackedSend, kUnit + 5);
  check(send.get() != original, "direction mix");
  auto next = pool.acquire(Kind::Receive, 2 * kUnit);
  check(next.get() == original && !old.lock(), "missing or unsafe reuse");
  next.get()[2 * kUnit - 1] = 17;
  next.reset();
  pool.acquire(Kind::Receive, 1).reset();
  pool.acquire(Kind::Receive, kUnit - 1).reset();
  pool.acquire(Kind::Receive, 2 * kUnit + 1).reset();
  const auto stats = pool.stats(Kind::Receive);
  check(
      stats.misses == 1 && stats.hits == 1 && stats.bypasses == 4 &&
          stats.idleBytes == 2 * kUnit && stats.ownedBytes == stats.idleBytes,
      "full, small or oversize accounting");

  CpuFramePool normal(true);
  for (auto kind : {Kind::Receive, Kind::PackedSend}) {
    const auto limit = kind == Kind::Receive ? 32UL << 20 : 2UL << 20;
    for (size_t n = kUnit; n <= limit; n *= 2) {
      auto lease = normal.acquire(kind, n);
      lease.get()[n - 1] = 123;
      lease.reset();
      normal.acquire(kind, n).reset();
    }
    normal.acquire(kind, limit + 1).reset();
    const auto s = normal.stats(kind);
    check(
        s.ownedBytes == 2 * limit - kUnit && s.idleBytes == s.ownedBytes &&
            s.hits == s.misses && s.bypasses == 1,
        "bin limits");
  }
}

// Transfer ownership between producers and consumers. Maintain a separate
// live set and check sentinels under concurrent releases and stats sampling.
void stress(size_t rounds) {
  using Lease = std::shared_ptr<uint8_t>;
  struct Item {
    Lease lease;
    size_t last;
    uint8_t stamp;
  };
  constexpr size_t kThreads = 8;
  std::mutex mutex;
  std::unordered_set<uint8_t*> live;
  std::vector<Item> pending;
  CpuFramePool pool(true, 16 * kUnit);
  auto consume = [&](Item item) {
    auto* p = item.lease.get();
    check(p[0] == item.stamp && p[item.last] == item.stamp, "payload changed");
    {
      std::lock_guard<std::mutex> lock(mutex);
      check(live.erase(p) == 1, "duplicate release");
    }
    item.lease.reset();
  };
  std::vector<std::future<void>> tasks;
  for (size_t t = 0; t < kThreads; ++t) {
    tasks.push_back(std::async(std::launch::async, [&, t] {
      for (size_t i = 0; i < rounds; ++i) {
        const auto kind = (t + i) % 2 ? Kind::Receive : Kind::PackedSend;
        const auto length = kUnit + 1 + (t * 11 + i * 13) % 137;
        const auto stamp = static_cast<uint8_t>(t * 17 + i);
        auto lease = pool.acquire(kind, length);
        auto* p = lease.get();
        {
          std::lock_guard<std::mutex> lock(mutex);
          check(live.insert(p).second, "concurrent duplicate lease");
        }
        p[0] = p[length - 1] = stamp;
        Item item{lease, length - 1, stamp};
        lease.reset();
        {
          std::lock_guard<std::mutex> lock(mutex);
          if (pending.size() < kThreads) {
            pending.push_back(std::move(item));
            continue;
          }
          std::swap(item, pending[(i + t) % kThreads]);
        }
        consume(std::move(item));
        if (i % 31 == 0) {
          const auto s = pool.stats(kind);
          check(s.idleBytes <= s.ownedBytes, "invalid snapshot");
        }
      }
    }));
  }
  for (auto& task : tasks) {
    task.get();
  }
  for (auto& item : pending) {
    consume(std::move(item));
  }
  check(live.empty(), "leaked lease");
  uint64_t total = 0;
  for (auto kind : {Kind::Receive, Kind::PackedSend}) {
    const auto s = pool.stats(kind);
    check(s.ownedBytes <= 16 * kUnit && s.ownedBytes == s.idleBytes, "cap");
    check(s.hits > 0, "no reuse");
    total += s.hits + s.misses + s.bypasses;
  }
  check(total == kThreads * rounds, "missing acquisitions");
}

// Delayed cancellation and final IOBuf releases race owner destruction. No
// new acquisitions are permitted once destruction starts.
void teardown(size_t rounds) {
  std::atomic<size_t> published{0}, consumed{0};
  std::shared_ptr<uint8_t> callback;
  auto late = std::async(std::launch::async, [&] {
    bool intact = true;
    for (size_t i = 1; i <= rounds; ++i) {
      while (published.load(std::memory_order_acquire) != i) {
        std::this_thread::yield();
      }
      intact &= callback.get()[kUnit - 1] == static_cast<uint8_t>(i);
      callback.reset();
      consumed.store(i, std::memory_order_release);
    }
    return intact;
  });
  for (size_t i = 1; i <= rounds; ++i) {
    {
      CpuFramePool pool(true, kUnit);
      callback = pool.acquire(Kind::Receive, kUnit);
      callback.get()[kUnit - 1] = static_cast<uint8_t>(i);
      published.store(i, std::memory_order_release);
    }
    while (consumed.load(std::memory_order_acquire) != i) {
      std::this_thread::yield();
    }
  }
  check(late.get(), "late lease changed");
}
} // namespace

int main(int argc, char** argv) {
  const size_t rounds = argc == 2 ? std::stoul(argv[1]) : 10000;
  check(rounds >= 100 && rounds <= 1000000, "expected 100..1000000 rounds");
  boundaries();
  stress(rounds);
  teardown(rounds);
  std::cout << "PASS: " << 8 * rounds << " frame acquisitions, " << rounds
            << " concurrent teardown rounds\n";
}
