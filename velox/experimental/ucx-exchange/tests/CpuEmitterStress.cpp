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

#include "velox/experimental/ucx-exchange/CpuAsyncEmitter.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using facebook::velox::ucx_exchange::CpuAsyncEmitter;
using namespace std::chrono_literals;

void check(bool ok, const char* message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

struct Producer {
  std::recursive_mutex processMutex_;
  std::atomic<bool> queued{true};
  std::function<void()> emit;
  bool closed{false};

  void clearQueued() {
    check(queued.exchange(false), "duplicate turn");
  }

  void process() {
    if (!closed) {
      emit();
    }
  }
};

void testOrdering() {
  std::vector<int> sequence;
  std::promise<void> entered, release;
  auto barrier = release.get_future().share();
  auto first = std::make_shared<Producer>();
  auto second = std::make_shared<Producer>();
  auto aborted = std::make_shared<Producer>();
  auto overflow = std::make_shared<Producer>();
  auto payload = std::make_shared<int>(2);
  std::weak_ptr<int> weak = payload;
  CpuAsyncEmitter<Producer, 3> queue;
  first->emit = [&] {
    if (sequence.empty()) {
      entered.set_value();
      barrier.wait();
      sequence.push_back(1);
    } else {
      sequence.push_back(3);
    }
  };
  second->emit = [&, data = std::move(payload)] { sequence.push_back(*data); };
  aborted->emit = [] { throw std::runtime_error("late submit after close"); };
  check(queue.trySubmit(first), "cannot start");
  check(
      entered.get_future().wait_for(5s) == std::future_status::ready,
      "lost initial wake");
  check(queue.trySubmit(second), "cannot enqueue");
  second.reset();
  check(!weak.expired(), "queued payload released early");
  check(queue.trySubmit(aborted), "cannot enqueue aborted");
  {
    std::lock_guard<std::recursive_mutex> lock(aborted->processMutex_);
    aborted->closed = true;
  }
  // Model a completion racing the current process() call.
  check(
      !first->queued.exchange(true) && queue.trySubmit(first),
      "lost successor turn");
  check(
      !queue.trySubmit(overflow) && overflow->queued,
      "full queue stole dispatcher ownership");
  release.set_value();
  queue.stopAndDrain();
  queue.check();
  check(weak.expired(), "payload leaked");
  check(sequence == std::vector<int>({1, 2, 3}), "turns reordered");
  check(!queue.trySubmit(overflow), "accepted work after stop");
  queue.stopAndDrain();
}

void testFailure() {
  auto producer = std::make_shared<Producer>();
  producer->emit = [] { throw std::logic_error("post failed"); };
  CpuAsyncEmitter<Producer> queue;
  check(queue.trySubmit(producer), "cannot enqueue");
  queue.stopAndDrain();
  try {
    queue.check();
  } catch (const std::logic_error& error) {
    check(std::string(error.what()) == "post failed", "wrong error");
    return;
  }
  throw std::runtime_error("lost failure");
}

void raceStop(size_t round) {
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  // Distinct slots: the publishers write accepted, only the emitter
  // writes delivered. Read both after all joins.
  std::array<int, 32> accepted{}, delivered{};
  CpuAsyncEmitter<Producer, 4> queue;
  auto publish = [&](size_t start) {
    ++ready;
    while (!go.load()) {
      std::this_thread::yield();
    }
    for (size_t i = start; i < delivered.size(); i += 2) {
      auto p = std::make_shared<Producer>();
      p->emit = [&, i] { ++delivered[i]; };
      accepted[i] = queue.trySubmit(p);
    }
  };
  std::thread a(publish, 0);
  std::thread b(publish, 1);
  while (ready.load() < 2) {
    std::this_thread::yield();
  }
  go.store(true);
  for (size_t i = 0; i < round % 17; ++i) {
    std::this_thread::yield();
  }
  queue.stopAndDrain();
  a.join();
  b.join();
  queue.check();
  check(accepted == delivered, "lost, late or duplicate post during stop");
}
} // namespace

int main(int argc, char** argv) {
  const auto rounds = argc == 2 ? std::stoul(argv[1]) : 1000UL;
  check(rounds > 0, "need at least one round");
  testFailure();
  testOrdering();
  for (size_t i = 0; i < rounds; ++i) {
    raceStop(i);
  }
  std::cout
      << "PASS: producer ordering, saturation, close, failure, lifetime and "
      << rounds << " concurrent emitter shutdown rounds\n";
}
