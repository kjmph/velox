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

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace facebook::velox::ucx_exchange {

// Process-local CPU wire storage. Never cache requests, pages, or UCX handles.
// A bin owns only idle arrays. An outstanding shared_ptr is the sole lease;
// its last owner may be a progress callback, a driver releasing an IOBuf,
// or cancellation cleanup long after the communicator has gone away.
class CpuFramePool {
 public:
  static constexpr size_t kMinBytes = 64UL << 10;
  static constexpr size_t kBinBytes = 256UL << 20;
  enum class Kind { Receive, PackedSend };

  struct Stats {
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t bypasses{0};
    uint64_t ownedBytes{0};
    uint64_t idleBytes{0};
  };

  // Ten receive bins (64 KiB..32 MiB), six packed-send bins (..2 MiB).
  // 16 * 256 MiB = 4 GiB of payload capacity including checked-out
  // buffers. No reservation of payload memory at startup. A full bin
  // falls back to an ordinary exact-size allocation, never a credit wait.
  explicit CpuFramePool(bool enabled = false, size_t binBytes = kBinBytes)
      : enabled_(enabled) {
    if (binBytes > kBinBytes) {
      throw std::invalid_argument("Excessive CPU frame bin size");
    }
    if (enabled_) {
      init(receive_, binBytes);
      init(send_, binBytes);
    }
  }

  bool enabled() const {
    return enabled_;
  }

  // Only the caller's original length may be posted on the wire or
  // exposed to the serializer. Storage is uninitialized, just as for new[].
  std::shared_ptr<uint8_t> acquire(Kind kind, size_t length) {
    if (enabled_) {
      auto& side = kind == Kind::Receive ? receive_ : send_;
      if (length >= kMinBytes) {
        for (const auto& bin : side.bins) {
          if (!bin || length > bin->capacity) {
            continue;
          }
          if (auto* data = bin->take()) {
            // shared_ptr also invokes the deleter on control-block failure.
            return {
                data, [weak = std::weak_ptr<Bin>(bin)](uint8_t* ptr) noexcept {
                  if (auto owner = weak.lock()) {
                    owner->giveBack(ptr);
                  } else {
                    delete[] ptr;
                  }
                }};
          }
          break;
        }
      }
      side.bypasses.fetch_add(1, std::memory_order_relaxed);
    }
    return {new uint8_t[length], [](uint8_t* ptr) { delete[] ptr; }};
  }

  Stats stats(Kind kind) const {
    const auto& side = kind == Kind::Receive ? receive_ : send_;
    Stats result;
    result.bypasses = side.bypasses.load(std::memory_order_relaxed);
    for (const auto& bin : side.bins) {
      if (bin) {
        bin->addStats(result);
      }
    }
    return result;
  }

 private:
  // The fast path touches only this size class and direction. The free
  // stack is pre-sized so recycling on a UCXX callback cannot allocate.
  struct alignas(128) Bin {
    const size_t capacity;

    Bin(size_t bytes, size_t limit)
        : capacity(bytes),
          slots_(limit / bytes),
          free_(std::make_unique<std::unique_ptr<uint8_t[]>[]>(slots_)) {}

    uint8_t* take() {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (idle_) {
          ++hits_;
          return free_[--idle_].release();
        }
        if (owned_ == slots_) {
          return nullptr;
        }
        ++owned_;
        ++misses_;
      }
      // Never hold the bin lock across allocator calls or UCX memory hooks.
      try {
        return new uint8_t[capacity];
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        --owned_;
        --misses_;
        throw;
      }
    }

    void giveBack(uint8_t* ptr) noexcept {
      std::lock_guard<std::mutex> lock(mutex_);
      free_[idle_++].reset(ptr);
    }

    void addStats(Stats& result) {
      std::lock_guard<std::mutex> lock(mutex_);
      result.hits += hits_;
      result.misses += misses_;
      result.ownedBytes += owned_ * capacity;
      result.idleBytes += idle_ * capacity;
    }

   private:
    const size_t slots_;
    std::unique_ptr<std::unique_ptr<uint8_t[]>[]> free_;
    std::mutex mutex_;
    size_t owned_{0};
    size_t idle_{0};
    uint64_t hits_{0};
    uint64_t misses_{0};
  };

  struct alignas(128) Side {
    std::array<std::shared_ptr<Bin>, 10> bins;
    std::atomic<uint64_t> bypasses{0};
  };

  void init(Side& side, size_t limit) {
    const size_t count = &side == &receive_ ? side.bins.size() : 6;
    for (size_t i = 0; i < count; ++i) {
      side.bins[i] = std::make_shared<Bin>(kMinBytes << i, limit);
    }
  }

  const bool enabled_;
  Side receive_;
  Side send_;
};

} // namespace facebook::velox::ucx_exchange
