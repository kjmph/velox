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

#include "velox/experimental/ucx-exchange/CpuDirectPool.h"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <thread>

namespace {
using namespace facebook::velox::ucx_exchange;
void check(bool ok) {
  if (!ok) {
    throw std::logic_error("CPU GET invariant failed");
  }
}
void invalid(const std::vector<int64_t>& words) {
  try {
    CpuGetReady::decode(words, 0, 42);
  } catch (const std::invalid_argument&) {
    return;
  }
  check(false);
}

void boundaries() {
  CpuGetSlots slots;
  std::vector<CpuGetTicket> window;
  for (uint32_t i = 0; i < CpuGetTicket::kCount; ++i) {
    auto next = slots.reserve(i, i ? CpuGetTicket::kCapacity : 42).value();
    check(next.offset() + next.bytes <= CpuGetTicket::kArena);
    window.push_back(next);
  }
  check(!slots.reserve(0, 1));
  const auto first = window.front();
  auto key = std::string("abc\0d", 5);
  auto words = CpuGetReady{first, 4096, key}.encode();
  auto decoded = CpuGetReady::decode(words, 0, 42);
  check(
      decoded.key == key && decoded.base == 4096 &&
      decoded.ticket.matches(first));
  for (size_t i = 0; i < words.size(); ++i) {
    auto truncated = words;
    truncated.resize(i);
    invalid(truncated);
  }
  for (size_t i = 0; i < 7; ++i) {
    auto corrupt = words;
    corrupt[i] = -1;
    invalid(corrupt);
  }
  auto tail = CpuGetReady{window.back(), 0, {}}.encode();
  check(
      CpuGetReady::decode(tail, window.back().sequence, CpuGetTicket::kCapacity)
          .ticket.matches(window.back()));
  auto stale = first;
  ++stale.sequence;
  check(!slots.retire(stale));
  stale = first;
  ++stale.bytes;
  check(!slots.retire(stale));
  std::reverse(window.begin(), window.end());
  for (auto ticket : window) {
    check(slots.retire(ticket) && !slots.retire(ticket));
  }
  auto reused = slots.reserve(0, 42).value();
  check(reused.slot == first.slot && !slots.retire(first));
  check(slots.active() == 1 && slots.retire(reused));
  for (auto size : {uint64_t{0}, CpuGetTicket::kCapacity + 1}) {
    try {
      slots.reserve(0, size);
      check(false);
    } catch (const std::invalid_argument&) {
    }
  }
  check(!slots.active());
}

template <typename F>
void mustThrow(F fn) {
  try {
    fn();
  } catch (const std::logic_error&) {
    return;
  }
  check(false);
}

void directBoundaries() {
  constexpr size_t unit = CpuDirectPool::kUnit;
  auto pool = std::make_shared<CpuDirectPool>(4 * unit);
  auto first = pool->reserve(1);
  auto second = pool->reserve(unit);
  auto tail = pool->reserve(2 * unit);
  check(first && second && tail && !pool->reserve(1));
  check(
      first->offset(*pool) == 0 && second->offset(*pool) == unit &&
      tail->offset(*pool) == 2 * unit);
  mustThrow([&] { pool->reserve(0); });
  mustThrow([&] { pool->reserve(CpuGetTicket::kCapacity + 1); });
  CpuDirectWriter writer(*first);
  mustThrow([&] { writer.finish(); });
  writer.append("0000data", 8);
  writer.seek(0);
  writer.append("test", 4);
  mustThrow([&] { writer.finish(); });
  mustThrow([&] { writer.seek(-1); });
  mustThrow([&] { writer.seek(9); });
  mustThrow([&] { writer.append("x", -1); });
  mustThrow([&] { writer.append("x", unit); });
  writer.seek(8);
  check(writer.finish() == 8 && std::memcmp(first->data(), "testdata", 8) == 0);
  auto retained = first;
  first.reset();
  second.reset();
  check(!pool->reserve(2 * unit));
  retained.reset();
  tail.reset();
  check(pool->reserve(4 * unit) != nullptr);

  CpuGetSlots slots;
  auto t = slots.reserve(0, 42).value();
  auto words = CpuGetReady{t, 4096, "key", {0, unit}}.encode();
  check(CpuGetReady::decode(words, 0, 42, {8, 34}).offsets.at(1) == unit);
  invalid(words);
  mustThrow([&] { CpuGetReady::decode(words, 0, 42, {8}); });
  mustThrow([&] { CpuGetReady::decode(words, 0, 42, {8, 35}); });
  mustThrow([&] { CpuGetReady::decode(words, 0, 42, {8, 33}); });
  mustThrow([&] { CpuGetReady::decode(words, 0, 42, {0, 42}); });
  words.back() = CpuGetTicket::kDirectBytes - 33;
  mustThrow([&] { CpuGetReady::decode(words, 0, 42, {8, 34}); });
  words.back() = -1;
  mustThrow([&] { CpuGetReady::decode(words, 0, 42, {8, 34}); });
}
} // namespace

int main(int argc, char** argv) {
  boundaries();
  directBoundaries();
  const size_t rounds = argc == 2 ? std::stoull(argv[1]) : 100000;
  check(rounds > 0 && rounds < CpuGetTicket::kMaxSequence);
  CpuGetSlots slots;
  std::array<std::atomic<bool>, CpuGetTicket::kCount> held{};
  std::array<std::shared_ptr<CpuDirectPool::Page>, CpuGetTicket::kCount> pins{};
  for (auto& h : held) {
    h.store(false);
  }
  std::atomic<size_t> pending{0};
  constexpr size_t unit = CpuDirectPool::kUnit;
  constexpr size_t units = 128;
  auto pool = std::make_shared<CpuDirectPool>(units * unit);
  std::array<std::atomic<bool>, units> writing{};
  for (auto& w : writing) {
    w.store(false);
  }
  std::array<CpuGetTicket, 8> tail{};
  std::vector<std::thread> threads;
  std::atomic<bool> stop{false};
  for (size_t p = 0; p < tail.size(); ++p) {
    threads.emplace_back([&, p] {
      CpuGetTicket stale;
      for (size_t i = 0; i < rounds; ++i) {
        auto t = slots.reserve(i, 1 + i % 65536).value();
        auto page = pool->reserve(1 + ((i * 257 + p * 19) % (4 * unit)));
        check(page != nullptr);
        const auto begin = page->offset(*pool) / unit;
        const auto end = begin + page->capacity() / unit;
        for (auto j = begin; j < end; ++j) {
          check(!writing.at(j).exchange(true));
        }
        page->data()[0] = static_cast<uint8_t>(p);
        page->data()[page->capacity() - 1] = static_cast<uint8_t>(i);
        check(!held.at(t.slot).exchange(true));
        check(!pins.at(t.slot));
        pins[t.slot] = std::move(page);
        check(!slots.retire(stale, []() noexcept { std::abort(); }));
        if (i % 64 == 0) {
          std::this_thread::yield();
        }
        check(held.at(t.slot).exchange(false));
        check(slots.retire(t, [&]() noexcept { page.swap(pins[t.slot]); }));
        check(page != nullptr);
        check(
            page->data()[0] == p &&
            page->data()[page->capacity() - 1] == static_cast<uint8_t>(i));
        for (auto j = begin; j < end; ++j) {
          check(writing.at(j).exchange(false));
        }
        stale = t;
      }
      tail[p] = slots.reserve(0, 1).value();
      ++pending;
      while (!stop.load()) {
        std::this_thread::yield();
      }
    });
  }
  while (pending.load() != tail.size()) {
    std::this_thread::yield();
  }
  stop.store(true);
  for (auto& t : threads) {
    t.join();
  }
  check(slots.active() == tail.size());
  // Duplicate completions compete with the final drain. Only one may
  // retire each export, even with all origin threads already gone.
  std::atomic<size_t> wins{0};
  threads.clear();
  for (size_t i = 0; i < 8; ++i) {
    threads.emplace_back([&] {
      for (auto t : tail) {
        if (slots.retire(t)) {
          ++wins;
        }
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  check(wins == tail.size() && !slots.active());
  check(pool->reserve(units * unit) != nullptr);
  std::cout
      << "PASS: " << rounds * tail.size()
      << " concurrent page and slot leases, backpatch, ranges, stale releases and final drain\n";
}
