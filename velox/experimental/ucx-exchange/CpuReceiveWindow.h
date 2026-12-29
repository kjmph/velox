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
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace facebook::velox::ucx_exchange {

// One FIFO per exchange queue. Only a source with actual DATA may wait;
// never reserve a worst-case frame while waiting for metadata from a slow
// producer. Credit covers posted reads, reordered completions and queue
// residence. A cancelled wait removes itself, even if no more data arrives.
class CpuReceiveWindow : public std::enable_shared_from_this<CpuReceiveWindow> {
  struct Waiter {
    size_t bytes_;
    std::function<void()> wake_;
    bool granted_{false};
    bool listed_{false};
  };

 public:
  class Credit {
   public:
    ~Credit() {
      owner_->release(&waiter_);
    }
    Credit(const Credit&) = delete;
    Credit& operator=(const Credit&) = delete;
    bool ready() const {
      std::lock_guard lock(owner_->mutex_);
      return waiter_.granted_;
    }

   private:
    friend class CpuReceiveWindow;
    Credit(
        std::shared_ptr<CpuReceiveWindow> owner,
        size_t bytes,
        std::function<void()> wake)
        : owner_(std::move(owner)), waiter_{bytes, std::move(wake)} {}
    const std::shared_ptr<CpuReceiveWindow> owner_;
    // Keep the waiter alive throughout ~Credit(), including while another
    // thread holds the window lock and transfers a grant to this waiter.
    Waiter waiter_;
  };

  std::shared_ptr<Credit>
  request(size_t bytes, size_t limit, std::function<void()> wake) {
    if (!bytes || !limit || !wake)
      throw std::invalid_argument("Invalid CPU receive window");
    auto credit = std::shared_ptr<Credit>(
        new Credit(shared_from_this(), bytes, std::move(wake)));
    std::lock_guard lock(mutex_);
    if (limit_ && limit_ != limit)
      throw std::invalid_argument("Inconsistent CPU receive window");
    limit_ = limit;
    if (waiters_.empty() && fits(bytes)) {
      credit->waiter_.granted_ = true;
      used_ += bytes;
    } else {
      waiters_.push_back(&credit->waiter_);
      credit->waiter_.listed_ = true;
    }
    return credit;
  }

 private:
  bool fits(size_t bytes) const {
    // An indivisible oversized tagged page may run alone.
    return !used_ || (used_ < limit_ && bytes <= limit_ - used_);
  }
  void release(Waiter* credit) noexcept {
    std::unique_lock lock(mutex_);
    if (credit->granted_)
      used_ -= credit->bytes_;
    if (credit->listed_)
      waiters_.remove(credit);
    while (!waiters_.empty() && fits(waiters_.front()->bytes_)) {
      auto* next = waiters_.front();
      waiters_.pop_front();
      next->listed_ = false;
      next->granted_ = true;
      used_ += next->bytes_;
      auto wake = std::move(next->wake_);
      lock.unlock();
      wake();
      lock.lock();
    }
  }
  std::mutex mutex_;
  size_t limit_{0}, used_{0};
  std::list<Waiter*> waiters_;
};
} // namespace facebook::velox::ucx_exchange
