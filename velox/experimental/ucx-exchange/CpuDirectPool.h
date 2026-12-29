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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace facebook::velox::ucx_exchange {

// Fixed bound for registered host memory. The last page reference (possibly
// an outstanding transport operation) owns the allocation. Never wait for a
// page on a driver or progress thread: fall back to ordinary tagged buffers.
class CpuDirectPool : public std::enable_shared_from_this<CpuDirectPool> {
 public:
  // Operators run outside the transport. Publish the pool only after
  // a peer negotiated GET and withdraw it during communicator shutdown.
  static std::shared_ptr<CpuDirectPool> active() {
    return active_.load();
  }
  static void setActive(std::shared_ptr<CpuDirectPool> pool) {
    active_.store(std::move(pool));
  }
  static constexpr size_t kUnit = 16384;
  explicit CpuDirectPool(size_t bytes)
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
    if (free_[1] < need) {
      return nullptr;
    }
    grant(*page, need);
    return page;
  }

 private:
  size_t unitsFor(size_t bytes) const {
    if (!bytes || bytes > bytes_) {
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
    free_[i] = 0;
    while (i > 1) {
      i /= 2;
      free_[i] = std::max(free_[2 * i], free_[2 * i + 1]);
    }
  }

  static size_t checked(size_t n) {
    if (n < kUnit || n > (uint64_t{1} << 36) || (n & (n - 1))) {
      throw std::invalid_argument("Invalid CPU direct pool size");
    }
    return n;
  }
  void release(size_t i, size_t units) noexcept {
    if (!i) {
      return;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    free_[i] = units;
    while (i > 1) {
      i /= 2;
      auto left = free_[2 * i];
      auto right = free_[2 * i + 1];
      free_[i] =
          left == units && right == units ? units * 2 : std::max(left, right);
      units *= 2;
    }
  }

  inline static std::atomic<std::shared_ptr<CpuDirectPool>> active_;
  const size_t bytes_;
  mutable std::mutex mutex_;
  std::vector<uint32_t> free_;
  std::unique_ptr<uint8_t[], decltype(&std::free)> data_;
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
