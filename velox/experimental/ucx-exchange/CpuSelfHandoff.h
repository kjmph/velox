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

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
#include "velox/experimental/ucx-exchange/CpuDirectPool.h"
#include "velox/experimental/ucx-exchange/PartitionKey.h"

namespace facebook::velox::ucx_exchange {

// Bound producer memory retained by consumers, including allocator rounding.
// Do not block a progress thread behind a driver that may itself need TX space.
struct CpuSelfBudget {
  explicit CpuSelfBudget(size_t limitBytes, bool allowLate = false)
      : limit(limitBytes), latePage(allowLate) {}

  const size_t limit;
  const bool latePage;
  alignas(128) std::atomic<size_t> used{0};
  alignas(128) std::atomic<size_t> peak{0};
  std::atomic<uint64_t> published{0}, fallback{0};
  alignas(128) std::atomic<uint64_t> received{0};
  // Same-host sends use lane zero. Keep diagnostics off the RX cache line.
  alignas(128) std::atomic<uint64_t> lateChecks{0};
  std::atomic<uint64_t> lateHits{0}, lateBytes{0};

  bool charge(size_t size) {
    auto n = used.load(std::memory_order_relaxed);
    do {
      if (size > limit - n) {
        fallback.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    } while (
        !used.compare_exchange_weak(n, n + size, std::memory_order_relaxed));
    auto high = peak.load(std::memory_order_relaxed);
    while (high < n + size &&
           !peak.compare_exchange_weak(
               high, n + size, std::memory_order_relaxed)) {
    }
    return true;
  }
};

// Pull grants the next FETCH only after framesPosted() for the predecessor.
// One slot per stream therefore suffices even with four in-flight bundles.
// No callback, task reference, UCX request or wire address in a lease.
class CpuSelfStream {
 public:
  static constexpr int64_t kMarker = 0x53454c4601;
  static constexpr size_t kMaxPages = 65536; // 512 KiB of metadata
  struct Slice {
    std::shared_ptr<CpuDirectPool::Page> page;
    int64_t length;
  };
  enum class Result { Published, Fallback, Closed };

  explicit CpuSelfStream(std::shared_ptr<CpuSelfBudget> budget)
      : budget_(std::move(budget)) {}
  CpuSelfStream(const CpuSelfStream&) = delete;
  CpuSelfStream& operator=(const CpuSelfStream&) = delete;

  // At most one try, before publish. Like the ordinary drain, a whole
  // page can cross the soft target, but never the FETCH grant.
  template <typename Pop>
  auto tryLatePage(
      size_t pages,
      int64_t bytes,
      int64_t target,
      int64_t grant,
      Pop&& pop) const -> decltype(pop(grant)) {
    if (!budget_->latePage || !pages || pages >= kMaxPages || bytes <= 0 ||
        bytes >= target || bytes >= grant) {
      return nullptr;
    }
    auto extra = pop(grant - bytes);
    budget_->lateChecks.fetch_add(1, std::memory_order_relaxed);
    if (extra) {
      budget_->lateHits.fetch_add(1, std::memory_order_relaxed);
      budget_->lateBytes.fetch_add(extra->numBytes, std::memory_order_relaxed);
    }
    return extra;
  }

  Result publish(uint32_t sequence, std::vector<Slice> pages) {
    auto bundle = std::make_shared<Bundle>(budget_, sequence, std::move(pages));
    std::lock_guard<std::mutex> guard(mutex_);
    if (closed_) {
      return Result::Closed;
    }
    if (slot_ || sequence != next_) {
      throw std::logic_error("Duplicate or out-of-order self publication");
    }
    ++next_;
    if (!budget_->charge(bundle->capacity)) {
      return Result::Fallback;
    }
    bundle->charged = true;
    budget_->published.fetch_add(bundle->bytes, std::memory_order_relaxed);
    slot_ = std::move(bundle);
    return Result::Published;
  }

  std::vector<std::shared_ptr<uint8_t>> take(
      uint32_t sequence,
      const std::vector<int64_t>& lengths) {
    std::shared_ptr<Bundle> bundle;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      if (!slot_ || slot_->sequence != sequence ||
          slot_->pages.size() != lengths.size()) {
        throw std::logic_error("Missing or mismatched self bundle");
      }
      bundle = std::move(slot_);
    }
    std::vector<std::shared_ptr<uint8_t>> views;
    views.reserve(lengths.size());
    for (size_t i = 0; i < lengths.size(); ++i) {
      const auto& slice = bundle->pages[i];
      if (slice.length != lengths[i]) {
        throw std::logic_error("Self page length mismatch");
      }
      views.emplace_back(bundle, slice.page->data());
    }
    budget_->received.fetch_add(bundle->bytes, std::memory_order_relaxed);
    return views;
  }

  void close() {
    std::shared_ptr<Bundle> drop;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      closed_ = true;
      drop = std::move(slot_);
    }
  }

 private:
  struct Bundle {
    Bundle(
        std::shared_ptr<CpuSelfBudget> owner,
        uint32_t seq,
        std::vector<Slice> slices)
        : budget(std::move(owner)), sequence(seq), pages(std::move(slices)) {
      if (pages.empty() || pages.size() > kMaxPages) {
        throw std::invalid_argument("Invalid self bundle size");
      }
      for (const auto& slice : pages) {
        if (!slice.page || !slice.page->capacity() || slice.length <= 0 ||
            static_cast<size_t>(slice.length) > slice.page->capacity()) {
          throw std::invalid_argument("Invalid self page extent");
        }
        capacity += slice.page->capacity();
        bytes += slice.length;
      }
    }
    ~Bundle() {
      if (charged) {
        pages.clear();
        budget->used.fetch_sub(capacity, std::memory_order_relaxed);
      }
    }
    Bundle(const Bundle&) = delete;
    Bundle& operator=(const Bundle&) = delete;

    const std::shared_ptr<CpuSelfBudget> budget;
    const uint32_t sequence;
    std::vector<Slice> pages;
    size_t capacity{0}, bytes{0};
    bool charged{false};
  };

  const std::shared_ptr<CpuSelfBudget> budget_;
  std::mutex mutex_;
  bool closed_{false};
  uint32_t next_{0};
  std::shared_ptr<Bundle> slot_;
};

// Communicator scoped. The directory is only consulted during handshake
// and cleanup, never per page. The receiver owns the stream until it drains.
class CpuSelfHandoff {
 public:
  explicit CpuSelfHandoff(size_t capacity, bool latePage = false)
      : budget(std::make_shared<CpuSelfBudget>(capacity, latePage)) {}

  const std::shared_ptr<CpuSelfBudget> budget;

  std::shared_ptr<CpuSelfStream> open(const PartitionKey& key) {
    auto stream = std::make_shared<CpuSelfStream>(budget);
    std::lock_guard<std::mutex> guard(mutex_);
    auto& entry = waiting_[key];
    if (!entry.expired()) {
      throw std::logic_error("Duplicate CPU self source");
    }
    entry = stream;
    return stream;
  }

  std::shared_ptr<CpuSelfStream> find(const PartitionKey& key) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = waiting_.find(key);
    return it == waiting_.end() ? nullptr : it->second.lock();
  }

  void close(
      const PartitionKey& key,
      const std::shared_ptr<CpuSelfStream>& stream) {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      auto it = waiting_.find(key);
      if (it != waiting_.end() && it->second.lock() == stream) {
        waiting_.erase(it);
      }
    }
    stream->close();
  }

 private:
  std::mutex mutex_;
  std::map<PartitionKey, std::weak_ptr<CpuSelfStream>> waiting_;
};
} // namespace facebook::velox::ucx_exchange
