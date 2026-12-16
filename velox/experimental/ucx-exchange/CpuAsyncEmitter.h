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
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace facebook::velox::ucx_exchange {

// A ready producer, not a FETCH credit or a payload, owns a slot. Keep its
// existing markQueued() bit across the handoff. Callbacks before clearQueued()
// join this turn; callbacks after it can schedule exactly one successor.
template <typename Producer, size_t Capacity = 128>
class CpuAsyncEmitter {
  static_assert(Capacity > 0);

 public:
  CpuAsyncEmitter() : thread_([this] { run(); }) {}

  ~CpuAsyncEmitter() {
    stopAndDrain();
  }

  // Never wait for capacity. On false, the dispatcher retains the turn.
  bool trySubmit(const std::shared_ptr<Producer>& producer) {
    bool wake;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!producer || stopping_ || size_ == Capacity) {
        return false;
      }
      wake = size_ == 0;
      slots_[(head_ + size_) % Capacity] = producer;
      ++size_;
    }
    if (wake) {
      ready_.notify_one();
    }
    return true;
  }

  // Only the dispatch owner joins. No element, endpoint or queue lock held.
  void stopAndDrain() {
    if (!thread_.joinable()) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    thread_.join();
  }

  void check() const {
    if (failed_.load(std::memory_order_acquire)) {
      std::rethrow_exception(error_);
    }
  }

 private:
  void run() noexcept {
    try {
      for (;;) {
        std::shared_ptr<Producer> producer;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          ready_.wait(lock, [&] { return stopping_ || size_; });
          if (!size_) {
            return;
          }
          producer = std::move(slots_[head_]);
          head_ = (head_ + 1) % Capacity;
          --size_;
        }
        // close() and endpoint cleanup still serialize on the same lock.
        std::lock_guard<std::recursive_mutex> lock(producer->processMutex_);
        producer->clearQueued();
        producer->process();
      }
    } catch (...) {
      // Preserve the original dispatcher's exception policy. Do not let
      // failures terminate std::thread or silently lose a partition.
      error_ = std::current_exception();
      failed_.store(true, std::memory_order_release);
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::array<std::shared_ptr<Producer>, Capacity> slots_{};
  size_t head_{0};
  size_t size_{0};
  bool stopping_{false};
  std::exception_ptr error_;
  std::atomic<bool> failed_{false};
  std::thread thread_;
};

} // namespace facebook::velox::ucx_exchange
