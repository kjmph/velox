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
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include "velox/experimental/ucx-exchange/CpuRowFetch.h"

namespace {
using namespace facebook::velox::ucx_exchange;
constexpr auto kGrant = CpuRowFetchBudget::kGrant;
constexpr auto kPull = CpuRowFetchMode::Pull;

void check(bool ok) {
  if (!ok) {
    throw std::runtime_error("CPU FETCH window invariant");
  }
}

template <typename F>
void rejects(F fn) {
  try {
    fn();
  } catch (const std::logic_error&) {
    return;
  }
  throw std::runtime_error("accepted invalid CPU FETCH window");
}

void verifyPolicy() {
  for (auto raw :
       {"",
        " ",
        "4",
        "4:3",
        "4::3:2",
        "4:3:",
        "4:3:3",
        "4:3:4x",
        "-4:3:2",
        "4::2"}) {
    rejects([&] { CpuRowFetchWindow::parse(raw, kPull); });
  }
  rejects([] { CpuRowFetchWindow::parse("4:3:4", CpuRowFetchMode::Push); });
  const auto wide = CpuRowFetchWindow::parse(" \t4:3:4\n", kPull);
  check(wide.matches("q.4.0.5", "q.3.0.0"));
  check(!wide.matches("q.40.0", "q.3.0") && !wide.matches("q.4.1", "q.30.0"));
  CpuRowFetchBudget other;
  other.bind(wide, "q.5.0", "q.3.1", true);
  check(!other.selected && other.limit == 32 * kGrant);
  rejects([&] { other.bind(wide, "q.4.0", "q.3.1", false); });
  check(other.limit == 32 * kGrant);
  other.bind(CpuRowFetchWindow::parse(nullptr, kPull), "q.4.0", "q.3.1", true);
  check(!other.selected && other.limit == 32 * kGrant);
  CpuRowFetchWait intervals;
  intervals.park(10);
  intervals.park(12);
  intervals.wake(24);
  intervals.wake(25);
  intervals.park(28);
  intervals.wake(30);
  check(intervals.parks == 3 && intervals.nanos == 16 && !intervals.since);
}

void stress(const char* raw, uint64_t slots) {
  const auto window = CpuRowFetchWindow::parse(raw, kPull);
  CpuRowFetchBudget budget;
  budget.bind(window, "q.4.0", "q.3.1", true);
  check(budget.selected && budget.limit == slots * kGrant);
  for (uint64_t n = 0; n < slots; ++n) {
    check(budget.acquire());
  }
  check(!budget.acquire());
  budget.settle(1);
  check(!budget.acquire());
  --budget.queued;
  check(budget.acquire());
  rejects([&] { budget.settle(kGrant + 1); });
  while (budget.reserved) {
    budget.settle(0);
  }

  // One mutex as in the receive queue. Race six four-deep source windows,
  // alternating ordered delivery and abort. No real payload allocation.
  std::mutex mutex;
  std::vector<std::thread> sources;
  for (int i = 0; i < 6; ++i) {
    sources.emplace_back([&] {
      CpuRowReservations r;
      for (uint32_t seq = 0; seq < 100000; seq += 4) {
        {
          std::lock_guard<std::mutex> l(mutex);
          for (uint32_t j = 0; j < 4; ++j) {
            check(r.acquire(seq + j, budget));
          }
          check(budget.queued + budget.reserved <= budget.limit);
        }
        if (seq % 256 == 0) {
          std::this_thread::yield();
        }
        {
          std::lock_guard<std::mutex> l(mutex);
          const auto bytes = kGrant - (seq % 8191);
          r.settle(seq, bytes, budget);
          r.releaseAll(budget);
          r.releaseAll(budget);
          check(budget.queued == bytes && r.count == 0);
          budget.queued -= bytes;
        }
      }
    });
  }
  for (auto& thread : sources) {
    thread.join();
  }
  check(budget.peak == budget.limit && budget.peakQueued == kGrant);
  check(!budget.queued && !budget.reserved);
}
} // namespace

int main() {
  verifyPolicy();
  stress("4:3:2", 32);
  stress("4:3:4", 64);
  std::cout << "PASS: edge isolation, both limits, wait accounting and "
               "1,200,000 concurrent reservations\n";
}
