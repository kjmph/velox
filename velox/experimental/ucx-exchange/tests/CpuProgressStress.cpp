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

#include "velox/experimental/ucx-exchange/CpuProgress.h"

#include <array>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <thread>

namespace {
using facebook::velox::ucx_exchange::CpuProgressLayout;
using facebook::velox::ucx_exchange::CpuProgressLifecycle;

void require(bool ok) {
  if (!ok) {
    throw std::logic_error("progress invariant failed");
  }
}

template <typename F>
void reject(F invalid) {
  try {
    invalid();
  } catch (const std::logic_error&) {
    return;
  }
  throw std::runtime_error("accepted invalid progress topology");
}

void routing() {
  const std::string peers =
      "10.0.0.1:18083,10.0.0.1:18087,10.0.0.2:18083,10.0.0.2:18087,"
      "10.0.0.3:18083,10.0.0.3:18087";
  const auto host = [](int i) { return "10.0.0." + std::to_string(1 + i / 2); };
  const auto port = [](int i) { return 18083 + 4 * (i % 2); };
  require(
      !CpuProgressLayout().enabled() && CpuProgressLayout().receipt(0) == 0);
  std::set<int> wire;
  for (size_t n : {1, 2, 4}) {
    std::vector<CpuProgressLayout> ranks;
    for (int i = 0; i < 6; ++i) {
      ranks.emplace_back(std::to_string(n), peers, host(i), port(i));
    }
    for (size_t lane = 0; lane < n; ++lane) {
      require(wire.insert(ranks[0].receipt(lane)).second);
    }
    for (int i = 0; i < 6; ++i) {
      std::array<size_t, 4> counts{};
      for (int j = 0; j < 6; ++j) {
        const auto f = ranks[i].route(host(j), port(j));
        const auto b = ranks[j].route(host(i), port(i));
        require(
            f.local < n && f.remote < n && f.local == b.remote &&
            f.remote == b.local);
        require(f.crossHost == (i / 2 != j / 2));
        if (f.crossHost) {
          ++counts.at(f.local);
        } else {
          require(!f.local && !f.remote);
        }
      }
      for (size_t lane = 0; lane < n; ++lane) {
        require(counts[lane] == 4 / n);
        require(ranks[i].lanePort(port(i), lane) == port(i) + 8 * lane);
      }
      reject([&] { ranks[i].route(host(0), 18080); });
      reject([&] { ranks[i].lanePort(65535, n); });
      reject([&] { ranks[i].receipt(n); });
    }
  }
  for (const auto* bad : {"", "3", "8", " 2", "01"}) {
    reject([&] { CpuProgressLayout(bad, peers, host(0), port(0)); });
  }
  for (const auto* bad :
       {",",
        ",1.2.3.4:65535",
        ",10.0.0.1:18091",
        ",999.0.0.1:17000",
        ",10.0.0.1:18083",
        ",foo:18083"}) {
    reject([&] { CpuProgressLayout("4", peers + bad, host(0), port(0)); });
  }
  reject([&] { CpuProgressLayout("2", peers, host(6), port(0)); });
  reject([&] {
    CpuProgressLayout("4", "1.2.3.4:18083,1.2.3.5:18083", "1.2.3.4", 18083);
  });
}

// A lane owns its own FIFO. No inline completion, no sleep-based ordering.
class Lane {
 public:
  Lane()
      : thread_([this] {
          for (;;) {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [&] { return ending_ || !queue_.empty(); });
            if (queue_.empty()) {
              return;
            }
            auto work = std::move(queue_.front());
            queue_.pop_front();
            lock.unlock();
            work();
          }
        }) {}
  void push(std::function<void()> work) {
    std::lock_guard lock(mutex_);
    require(!ending_);
    queue_.push_back(std::move(work));
    cv_.notify_one();
  }
  bool barrier() {
    auto p = std::make_shared<std::promise<void>>();
    auto done = p->get_future();
    push([p] { p->set_value(); });
    return done.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  }
  void finish() {
    {
      std::lock_guard lock(mutex_);
      require(!ending_);
      ending_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }
  std::thread::id id() const {
    return thread_.get_id();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool ending_{false};
  std::deque<std::function<void()>> queue_;
  std::thread thread_;
};

void startup() {
  for (size_t failure = 0; failure < 4; ++failure) {
    CpuProgressLifecycle life;
    require(life.begin());
    std::set<size_t> started;
    bool failed = false;
    try {
      life.startAll(
          4,
          [&](size_t i) {
            require(!life.published());
            started.insert(i);
            if (i == failure) {
              throw std::runtime_error("injected start failure");
            }
          },
          [&](size_t i) { started.erase(i); });
    } catch (const std::runtime_error&) {
      failed = true;
    }
    require(failed && started.empty() && !life.running() && !life.published());
    require(!life.whileOpen(0, [](size_t) { require(false); }));
  }
  CpuProgressLifecycle life;
  std::atomic<int> winners{0};
  std::vector<std::thread> launchers;
  for (int i = 0; i < 16; ++i) {
    launchers.emplace_back([&] {
      if (life.begin())
        ++winners;
    });
  }
  life.stop();
  for (auto& t : launchers)
    t.join();
  require(winners == 1 && !life.running());
  std::array<int, 4> barriers{};
  life.startAll(4, [](size_t) {}, [](size_t) {});
  require(!life.running());
  require(!life.drain(4, [&](size_t i) {
    ++barriers[i];
    return i != 1;
  }));
  require(
      barriers[0] == 2 && barriers[1] == 1 && barriers[2] == 2 &&
      barriers[3] == 2);
  life.finishAll(4, [](size_t) {});
}

void admission() {
  CpuProgressLifecycle life;
  require(life.begin());
  require(!life.acceptHandshake([] { require(false); }));
  life.startAll(4, [](size_t) {}, [](size_t) {});
  std::array<std::promise<void>, 4> entered;
  std::promise<void> release;
  auto go = release.get_future().share();
  std::atomic<int> callbacks{0};
  std::vector<std::thread> threads;
  for (size_t i = 0; i < 4; ++i) {
    threads.emplace_back([&, i] {
      require(life.acceptHandshake([&] {
        entered[i].set_value();
        go.wait();
        require(life.whileOpen(i, [&](size_t lane) {
          require(lane == i);
          ++callbacks;
        }));
      }));
    });
  }
  for (auto& e : entered)
    e.get_future().wait();
  std::thread drain([&] {
    life.quiesceHandshakes();
    require(callbacks == 4);
    life.closeIntake();
  });
  while (life.running())
    std::this_thread::yield();
  require(!life.acceptHandshake([] { require(false); }));
  release.set_value();
  for (auto& t : threads)
    t.join();
  drain.join();
  life.finishAll(4, [](size_t) {});
}

void stress(size_t n) {
  CpuProgressLifecycle life;
  require(life.begin());
  std::array<std::unique_ptr<Lane>, 4> workers;
  std::array<std::thread::id, 4> ids;
  std::array<std::atomic<int>, 4> completed{};
  std::array<std::atomic<int>, 4> accepted{};
  for (size_t i = 0; i < n; ++i) {
    completed[i] = 0;
    accepted[i] = 0;
  }
  auto finish = [&](size_t i) {
    if (workers[i])
      workers[i]->finish();
  };
  std::promise<void> gate;
  auto unblock = gate.get_future().share();
  life.startAll(
      n,
      [&](size_t i) {
        workers[i] = std::make_unique<Lane>();
        ids[i] = workers[i]->id();
        workers[i]->push([unblock] { unblock.wait(); });
      },
      finish);
  require(std::set<std::thread::id>(ids.begin(), ids.begin() + n).size() == n);
  std::atomic<int> rejected{0};
  std::atomic<int> live{0};
  const auto queue = [&](size_t lane) {
    auto request = std::shared_ptr<int>(new int(0), [&](int* p) {
      delete p;
      --live;
    });
    ++live;
    if (!life.whileOpen(lane, [&](size_t i) {
          require(i == lane);
          ++accepted[i];
          workers[i]->push([request] { require((*request)++ == 0); });
          workers[i]->push([&, i, request] {
            require(std::this_thread::get_id() == ids[i] && (*request)++ == 1);
            ++completed[i];
          });
        })) {
      ++rejected;
    }
  };
  std::vector<std::thread> clients;
  // Each lane has queued work before the race, and at least one
  // submission while holding the intake lock when shutdown is requested.
  for (size_t i = 0; i < n; ++i)
    queue(i);
  std::promise<void> held, stopRequested;
  auto ready = held.get_future();
  auto release = stopRequested.get_future().share();
  std::thread hold([&] {
    require(life.whileOpen(n - 1, [&](size_t i) {
      held.set_value();
      release.wait();
      ++accepted[i];
      workers[i]->push([&, i] { ++completed[i]; });
    }));
  });
  ready.wait();
  for (size_t k = 0; k < 8; ++k) {
    clients.emplace_back([&, k] {
      for (size_t j = 0; j < 128; ++j)
        queue((j + k) % n);
    });
  }
  std::array<int, 4> barriers{};
  std::thread shutdown([&] {
    life.stop();
    stopRequested.set_value();
    require(life.drain(n, [&](size_t i) {
      ++barriers[i];
      return workers[i]->barrier();
    }));
    for (size_t i = 0; i < n; ++i) {
      require(
          barriers[i] == 2 && accepted[i] > 0 && completed[i] == accepted[i]);
    }
    life.finishAll(n, finish);
  });
  hold.join();
  gate.set_value();
  for (auto& t : clients)
    t.join();
  shutdown.join();
  queue(0);
  int total = rejected;
  for (size_t i = 0; i < n; ++i)
    total += completed[i];
  require(!life.published() && !life.running() && live == 0 && rejected > 0);
  require(total == static_cast<int>(8 * 128 + n + 2));
}
} // namespace

int main() {
  routing();
  startup();
  admission();
  for (int round = 0; round < 32; ++round) {
    for (size_t n : {1, 2, 4})
      stress(n);
  }
  std::cout
      << "PASS: progress routing, rollback and 96 concurrent shutdown rounds\n";
}
