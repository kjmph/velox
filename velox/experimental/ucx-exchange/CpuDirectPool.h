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
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <list>
#include <memory>
#include "velox/experimental/ucx-exchange/CpuGetProtocol.h"

namespace facebook::velox::ucx_exchange {

// Drivers serialize before a destination even has an endpoint. Register one
// worker-wide allocation on every context, and lease disjoint ranges of it.
// The tree stores the largest available block (in units) in each subtree.
// No allocation, copying, queue operations or callback under the pool mutex.
class CpuDirectPool : public std::enable_shared_from_this<CpuDirectPool> {
 public:
  static constexpr size_t kUnit = 16384;
  using Clock = std::chrono::steady_clock;
  static constexpr auto kDeadline = std::chrono::seconds(15);
  struct Stats {
    size_t used{0}, peak{0}, largest{0}, waiting{0};
    uint64_t waits{0}, grants{0}, cancelled{0}, timeouts{0};
    uint64_t fragmented{0}, waitUs{0}, longestUs{0};
  };

  explicit CpuDirectPool(size_t bytes = CpuGetTicket::kDirectBytes)
      : bytes_(checked(bytes)),
        free_(2 * bytes_ / kUnit),
        data_(static_cast<uint8_t*>(std::calloc(1, bytes_)), &std::free) {
    if (!data_) {
      throw std::bad_alloc();
    }
    for (size_t i = 1; i < free_.size(); i *= 2) {
      std::fill_n(free_.begin() + i, i, bytes_ / kUnit / i);
    }
  }

  uint8_t* data() const {
    return data_.get();
  }
  size_t size() const {
    return bytes_;
  }

  class Page {
   public:
    Page(const Page&) = delete;
    Page& operator=(const Page&) = delete;
    ~Page() {
      owner_->release(index_, units_);
    }
    uint8_t* data() const {
      return owner_->data() + offset_;
    }
    size_t capacity() const {
      return units_ * kUnit;
    }
    size_t offset(const CpuDirectPool& pool) const {
      if (owner_.get() != &pool) {
        throw std::invalid_argument(
            "CPU direct page belongs to a different pool");
      }
      return offset_;
    }

   private:
    friend class CpuDirectPool;
    explicit Page(std::shared_ptr<CpuDirectPool> owner)
        : owner_(std::move(owner)) {}
    std::shared_ptr<CpuDirectPool> owner_;
    size_t index_{0}, units_{0}, offset_{0};
  };

  std::shared_ptr<Page> reserve(size_t bytes) {
    const auto need = unitsFor(bytes);
    auto page = std::shared_ptr<Page>(new Page(shared_from_this()));
    std::lock_guard<std::mutex> guard(mutex_);
    if (stopped_ || !queue_.empty() || free_[1] < need) {
      return nullptr;
    }
    grant(*page, need);
    return page;
  }

  // Slow path only. Keep this page alive in the operator but do NOT access
  // it until wake signals the driver future. Dropping it cancels the request.
  // Queue even if a release raced the failed try: the dispatcher rechecks
  // available space and wakes outside queue, driver and pool locks.
  std::shared_ptr<Page> defer(size_t bytes, std::function<void()> wake) {
    const auto need = unitsFor(bytes);
    auto page = std::shared_ptr<Page>(new Page(shared_from_this()));
    std::list<Wait> pending;
    pending.push_back({need, Clock::now(), page, std::move(wake)});
    std::lock_guard<std::mutex> guard(mutex_);
    if (stopped_) {
      throw std::runtime_error("Direct GET pool stopped");
    }
    if (free_[1] < need && bytes_ - stats_.used >= need * kUnit) {
      ++stats_.fragmented;
    }
    ++stats_.waits;
    queue_.splice(queue_.end(), pending);
    ready_.store(true, std::memory_order_release);
    return page;
  }

  Stats stats() const {
    std::lock_guard<std::mutex> guard(mutex_);
    auto result = stats_;
    result.largest = free_[1] * kUnit;
    result.waiting = queue_.size();
    return result;
  }

  // Single dispatcher. No promise completions inside page destruction:
  // the last reference may be dropped under a task or UCXX lock. On the
  // normal path this costs a read of a separate, almost always cold flag.
  void dispatch(Clock::time_point now, bool heartbeat = false) {
    if (!heartbeat && !ready_.load(std::memory_order_acquire)) {
      return;
    }
    std::list<Wait> done;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      while (!queue_.empty() && done.size() < 32) {
        auto& w = queue_.front();
        const auto waited = std::max(now, w.since) - w.since;
        const bool timeout = waited >= kDeadline;
        if (!timeout && free_[1] < w.need && !w.page.expired()) {
          break;
        }
        done.splice(done.end(), queue_, queue_.begin());
        w.keep = w.page.lock();
        if (!w.keep) {
          ++stats_.cancelled;
        } else if (timeout) {
          ++stats_.timeouts;
        } else {
          grant(*w.keep, w.need);
          ++stats_.grants;
          const uint64_t us =
              std::chrono::duration_cast<std::chrono::microseconds>(waited)
                  .count();
          stats_.waitUs += us;
          stats_.longestUs = std::max(stats_.longestUs, us);
        }
      }
      ready_.store(
          !queue_.empty() && done.size() == 32, std::memory_order_release);
    }
    for (auto& w : done) {
      w.wake();
    }
  }

  void stop() {
    std::list<Wait> pending;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      stopped_ = true;
      stats_.cancelled += queue_.size();
      pending.swap(queue_);
    }
    for (auto& w : pending) {
      w.wake();
    }
  }

 private:
  struct Wait {
    size_t need;
    Clock::time_point since;
    std::weak_ptr<Page> page;
    std::function<void()> wake;
    std::shared_ptr<Page> keep{};
  };

  size_t unitsFor(size_t bytes) const {
    if (!bytes || bytes > CpuGetTicket::kCapacity || bytes > bytes_) {
      throw std::length_error("Invalid CPU direct page reservation");
    }
    return (bytes + kUnit - 1) / kUnit;
  }

  void grant(Page& page, size_t need) {
    size_t units = bytes_ / kUnit;
    size_t i = 1;
    while (units / 2 >= need) {
      i = 2 * i;
      if (free_[i] < need) {
        ++i;
      }
      units /= 2;
    }
    page.index_ = i;
    page.units_ = units;
    page.offset_ = i * units * kUnit - bytes_;
    stats_.used += units * kUnit;
    stats_.peak = std::max(stats_.peak, stats_.used);
    free_[i] = 0;
    while (i > 1) {
      i /= 2;
      free_[i] = std::max(free_[2 * i], free_[2 * i + 1]);
    }
  }

  static size_t checked(size_t n) {
    if (n < kUnit || n > CpuGetTicket::kDirectBytes || (n & (n - 1))) {
      throw std::invalid_argument("Invalid CPU direct pool size");
    }
    return n;
  }
  void release(size_t i, size_t units) noexcept {
    if (!i) {
      return;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    stats_.used -= units * kUnit;
    free_[i] = units;
    while (i > 1) {
      i /= 2;
      auto left = free_[2 * i];
      auto right = free_[2 * i + 1];
      free_[i] =
          left == units && right == units ? units * 2 : std::max(left, right);
      units *= 2;
    }
    if (!queue_.empty() && free_[1] >= queue_.front().need) {
      ready_.store(true, std::memory_order_release);
    }
  }

  const size_t bytes_;
  mutable std::mutex mutex_;
  std::vector<uint32_t> free_;
  std::unique_ptr<uint8_t[], decltype(&std::free)> data_;
  Stats stats_;
  std::list<Wait> queue_;
  bool stopped_{false};
  alignas(128) std::atomic<bool> ready_{false};
};

// The serializer writes and later backpatches the page header. Never permit
// holes or publication of slack left by a previous lease.
class CpuDirectWriter {
 public:
  explicit CpuDirectWriter(CpuDirectPool::Page& page) : page_(page) {}
  void append(const char* from, int64_t n) {
    if (n < 0 || static_cast<uint64_t>(n) > page_.capacity() - position_) {
      throw std::length_error("CPU direct page write out of bounds");
    }
    if (n) {
      std::memcpy(page_.data() + position_, from, n);
      position_ += n;
      end_ = std::max(end_, position_);
    }
  }
  void seek(int64_t pos) {
    if (pos < 0 || static_cast<uint64_t>(pos) > end_) {
      throw std::out_of_range("Invalid CPU direct page seek");
    }
    position_ = pos;
  }
  size_t position() const {
    return position_;
  }
  size_t finish() const {
    if (!end_ || position_ != end_) {
      throw std::logic_error("Incomplete CPU direct page");
    }
    return end_;
  }

 private:
  CpuDirectPool::Page& page_;
  size_t position_{0}, end_{0};
};
} // namespace facebook::velox::ucx_exchange
