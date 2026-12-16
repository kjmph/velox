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
constexpr size_t kMax = CpuProgressLayout::kMaxWorkers;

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
  for (size_t n : {1, 2, 4, 5}) {
    const size_t first = n == 5 ? 1 : 0;
    const auto remote = n - first;
    std::vector<CpuProgressLayout> ranks;
    for (int i = 0; i < 6; ++i) {
      ranks.emplace_back(
          std::to_string(remote), peers, host(i), port(i), first ? "1" : "0");
      require(
          ranks.back().size() == n && ranks.back().dedicatedShm() == (n == 5));
    }
    for (size_t lane = 0; lane < n; ++lane) {
      require(wire.insert(ranks[0].receipt(lane)).second);
      require(ranks[0].acceptsPeer(lane, true) == (lane == 0));
      require(ranks[0].acceptsPeer(lane, false) == (lane >= first));
    }
    for (int i = 0; i < 6; ++i) {
      std::array<size_t, kMax> counts{};
      const CpuProgressLayout shared("4", peers, host(i), port(i));
      for (int j = 0; j < 6; ++j) {
        const auto f = ranks[i].route(host(j), port(j));
        const auto b = ranks[j].route(host(i), port(i));
        require(
            f.local < n && f.remote < n && f.local == b.remote &&
            f.remote == b.local);
        require(f.crossHost == (i / 2 != j / 2));
        require(ranks[i].acceptsPeer(f.local, !f.crossHost));
        require(ranks[j].acceptsPeer(f.remote, !f.crossHost));
        if (f.crossHost) {
          if (first) {
            const auto old = shared.route(host(j), port(j));
            require(f.local == old.local + 1 && f.remote == old.remote + 1);
          }
          ++counts.at(f.local);
        } else {
          require(!f.local && !f.remote);
        }
      }
      for (size_t lane = 0; lane < n; ++lane) {
        require(counts[lane] == (lane < first ? 0 : 4 / remote));
        require(ranks[i].lanePort(port(i), lane) == port(i) + 8 * lane);
      }
      reject([&] { ranks[i].route(host(0), 18080); });
      reject([&] { ranks[i].lanePort(65535, n); });
      reject([&] { ranks[i].receipt(n); });
    }
  }
  for (const auto* bad : {"", "2", "01", "false", " 1"}) {
    reject([&] { CpuProgressLayout("4", peers, host(0), port(0), bad); });
  }
  for (const auto* bad : {"1", "2", "5"}) {
    reject([&] { CpuProgressLayout(bad, peers, host(0), port(0), "1"); });
  }
  // Only the new fifth listener overlaps / exceeds the port range.
  for (const auto* tail : {",10.0.0.1:18115", ",10.0.0.5:65504"}) {
    require(CpuProgressLayout("4", peers + tail, host(0), port(0)).size() == 4);
    reject(
        [&] { CpuProgressLayout("4", peers + tail, host(0), port(0), "1"); });
  }
  // More peers do not allocate more progress workers.
  auto many = peers;
  for (int i = 6; i < 256; ++i) {
    many += "," + host(i) + ":" + std::to_string(port(i));
  }
  const CpuProgressLayout bounded("4", many, host(0), port(0), "1");
  for (int i = 2; i < 256; ++i) {
    auto r = bounded.route(host(i), port(i));
    require(
        bounded.size() == 5 && r.local == 1 + static_cast<size_t>(i - 2) % 4);
    require(r.crossHost && r.remote > 0 && r.remote < bounded.size());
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
  for (size_t failure = 0; failure < kMax; ++failure) {
    CpuProgressLifecycle life;
    require(life.begin());
    std::set<size_t> started;
    bool failed = false;
    try {
      life.startAll(
          kMax,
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
  std::array<int, kMax> barriers{};
  life.startAll(kMax, [](size_t) {}, [](size_t) {});
  require(!life.running());
  require(!life.drain(kMax, [&](size_t i) {
    ++barriers[i];
    return i != 1;
  }));
  require(
      barriers[0] == 2 && barriers[1] == 1 && barriers[2] == 2 &&
      barriers[3] == 2 && barriers[4] == 2);
  life.finishAll(kMax, [](size_t) {});
}

void admission() {
  CpuProgressLifecycle life;
  require(life.begin());
  require(!life.acceptHandshake([] { require(false); }));
  life.startAll(kMax, [](size_t) {}, [](size_t) {});
  std::array<std::promise<void>, kMax> entered;
  std::promise<void> release;
  auto go = release.get_future().share();
  std::atomic<size_t> callbacks{0};
  std::vector<std::thread> threads;
  for (size_t i = 0; i < kMax; ++i) {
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
    require(callbacks == kMax);
    life.closeIntake();
  });
  while (life.running())
    std::this_thread::yield();
  require(!life.acceptHandshake([] { require(false); }));
  release.set_value();
  for (auto& t : threads)
    t.join();
  drain.join();
  life.finishAll(kMax, [](size_t) {});
}

void stress(size_t n) {
  CpuProgressLifecycle life;
  require(life.begin());
  std::array<std::unique_ptr<Lane>, kMax> workers;
  std::array<std::thread::id, kMax> ids;
  std::array<std::atomic<int>, kMax> completed{};
  std::array<std::atomic<int>, kMax> accepted{};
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
  std::array<int, kMax> barriers{};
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

int main(int argc, char** argv) {
  unsigned rounds = 64;
  if (argc == 2) {
    const std::string_view arg(argv[1]);
    const auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, rounds);
    require(parsed.ec == std::errc{} && parsed.ptr == end && rounds > 0);
  } else {
    require(argc == 1);
  }
  routing();
  startup();
  admission();
  for (unsigned round = 0; round < rounds; ++round) {
    for (size_t n : {1, 2, 4, 5})
      stress(n);
  }
  std::cout << "PASS: progress routing, rollback and " << 4ULL * rounds
            << " concurrent shutdown rounds\n";
}
