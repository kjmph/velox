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
constexpr CpuRowWatermarks kInherited{111, 63};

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
        "4:3:08",
        "4:3:8x",
        "4:3:16:2048:256",
        "4:3:4x",
        "4:3:4:256",
        "4:3:4:0:0",
        "4:3:4:128:129",
        "4:3:4:16385:1",
        "4:3:4:4294967296:0",
        "4:3:4:-1:0",
        "4:3:4:1024:",
        "4:3:4:1024:512:1",
        "4:3:4:1024:512x",
        "-4:3:2",
        "4::2"}) {
    rejects([&] { CpuRowFetchWindow::parse(raw, kPull); });
  }
  rejects([] { CpuRowFetchWindow::parse("4:3:4", CpuRowFetchMode::Push); });
  rejects([] { CpuRowFetchWindow::parse("3:2:8", CpuRowFetchMode::Legacy); });
  const auto wide = CpuRowFetchWindow::parse(" \t4:3:4\n", kPull);
  check(wide.matches("q.4.0.5", "q.3.0.0"));
  check(!wide.matches("q.40.0", "q.3.0") && !wide.matches("q.4.1", "q.30.0"));
  CpuRowFetchBudget other;
  other.bind(wide, "q.5.0", "q.3.1", true, kInherited);
  check(!other.selected && other.limit == 32 * kGrant);
  rejects([&] { other.bind(wide, "q.4.0", "q.3.1", false, kInherited); });
  check(other.limit == 32 * kGrant);
  other.bind(
      CpuRowFetchWindow::parse(nullptr, kPull),
      "q.4.0",
      "q.3.1",
      true,
      kInherited);
  check(!other.selected && other.limit == 32 * kGrant);
  other.bind(wide, "q.4.0", "q.3.1", true, kInherited);
  check(other.selected && other.marks.high == 111 && other.marks.low == 63);
  const auto count = CpuRowFetchWindow::parse(" 4:3:4:1024:512\t", kPull);
  CpuRowFetchBudget probe, build;
  for (int i = 0; i < 6; ++i) {
    probe.bind(count, "q.4." + std::to_string(i), "q.3.1", !i, kInherited);
    build.bind(count, "q.5." + std::to_string(i), "q.3.1", !i, kInherited);
  }
  check(
      probe.marks.high == 1024 && probe.marks.low == 512 &&
      probe.limit == 64 * kGrant);
  check(
      build.marks.high == 111 && build.marks.low == 63 &&
      build.limit == 32 * kGrant);
  rejects([&] { probe.bind(wide, "q.4.1", "q.3.1", false, kInherited); });
  check(probe.marks.high == 1024 && probe.marks.low == 512);
  CpuRowFetchWait intervals;
  intervals.park(10);
  intervals.park(12);
  intervals.wake(24);
  intervals.wake(25);
  intervals.park(28);
  intervals.wake(30);
  check(intervals.parks == 3 && intervals.nanos == 16 && !intervals.since);
}

void verifyTaggedWindow() {
  const auto base = CpuRowFetchWindow::parse("4:3:4:256:128", kPull);
  check(!CpuRowTaggedWindow::parse(nullptr, kPull, base).matches("wide"));
  for (auto raw :
       {"",
        "wide",
        "=3:2:8",
        "wide=",
        "a,b=3:2:8",
        "a b=3:2:8",
        "wide=3:2:16",
        "wide=3:2:8:8:9",
        "wide=3:2:8=4"}) {
    rejects([&] { CpuRowTaggedWindow::parse(raw, kPull, base); });
  }
  rejects([&] { CpuRowTaggedWindow::parse("wide=3:2:8", kPull, {}); });
  rejects([&] {
    CpuRowTaggedWindow::parse("wide=3:2:8", CpuRowFetchMode::Push, base);
  });
  check(setenv("VELOX_UCX_CPU_FETCH_MODE", "pull", 1) == 0);
  check(setenv("VELOX_UCX_CPU_FETCH_WINDOW", "4:3:4:256:128", 1) == 0);
  check(
      setenv(
          "VELOX_UCX_CPU_TAGGED_FETCH_WINDOW", "  wide=3:2:8:2048:256\n", 1) ==
      0);

  // Race first use and exercise overlapping queries with identical stage ids.
  std::vector<std::thread> queries;
  for (auto tags :
       {"",
        "wide",
        "wider",
        "x,wide",
        "wide,x",
        "x,wide,y",
        "xwide",
        "x,wi,y",
        "WIDE",
        "wide=3:2:8"}) {
    queries.emplace_back([tags] {
      const std::string_view s(tags);
      const bool wide =
          s == "wide" || s == "x,wide" || s == "wide,x" || s == "x,wide,y";
      for (int i = 0; i < 10000; ++i) {
        const auto* tagged = cpuRowTaggedWindow(std::string(s));
        check((tagged != nullptr) == wide);
        auto budget = [&](auto producer, auto consumer) {
          CpuRowFetchBudget b;
          const auto& w = cpuRowWindowForEdge(tagged, producer, consumer);
          b.bind(w, producer, consumer, true, kInherited);
          b.bind(w, producer, consumer, false, kInherited);
          return b;
        };
        auto orders = budget("q.3.0", "q.2.0");
        check(orders.limit == (wide ? 128 : 32) * kGrant);
        check(orders.marks.high == (wide ? 2048 : kInherited.high));
        check(orders.marks.low == (wide ? 256 : kInherited.low));
        check(budget("q.4.0", "q.3.0").limit == 64 * kGrant);
        check(budget("q.4.0", "q.2.0").limit == 32 * kGrant);
      }
    });
  }
  for (auto& query : queries) {
    query.join();
  }
}

void verifyLargeWindow() {
  const auto window = CpuRowFetchWindow::parse(" 3:2:8:2048:256\n", kPull);
  const auto control = CpuRowFetchWindow::parse("3:2:4:2048:256", kPull);
  CpuRowFetchBudget orders, lineitem;
  orders.bind(window, "q.3.0", "q.2.0", true, kInherited);
  lineitem.bind(window, "q.4.0", "q.2.0", true, kInherited);
  check(orders.selected && orders.limit == 128 * kGrant);
  check(orders.marks.high == 2048 && orders.marks.low == 256);
  check(!lineitem.selected && lineitem.limit == 32 * kGrant);
  check(lineitem.marks.high == 111 && lineitem.marks.low == 63);
  rejects([&] { orders.bind(control, "q.3.1", "q.2.0", false, kInherited); });

  // Cross 4 GiB in queued payload, not just in-flight reservations.
  for (int i = 0; i < 104; ++i) {
    check(orders.acquire());
    orders.settle(kGrant);
  }
  check(orders.queued == 104 * kGrant && orders.peakQueued == orders.queued);
  for (int i = 0; i < 24; ++i) {
    check(orders.acquire());
  }
  check(!orders.acquire() && orders.peak == orders.limit);
  while (orders.reserved) {
    orders.settle(0);
  }
  check(orders.room() && orders.queued == 104 * kGrant);
}

void stress(const char* raw, uint64_t slots) {
  const auto window = CpuRowFetchWindow::parse(raw, kPull);
  CpuRowFetchBudget budget;
  budget.bind(window, "q.4.0", "q.3.1", true, kInherited);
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
  verifyTaggedWindow();
  verifyPolicy();
  verifyLargeWindow();
  stress("4:3:2", 32);
  stress("4:3:4:256:128", 64);
  stress("4:3:4:1024:512", 64);
  stress("4:3:8:2048:256", 128);
  std::cout
      << "PASS: tag and edge isolation, byte and count limits, wait accounting "
         "and 2,400,000 concurrent reservations\n";
}
