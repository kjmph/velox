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
#include <list>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

template <typename T, bool WithReadyTime = false>
class WorkQueue {
  struct Stamped {
    std::shared_ptr<T> item;
    uint64_t readyNs;
  };
  using Entry = std::conditional_t<WithReadyTime, Stamped, std::shared_ptr<T>>;
  static std::shared_ptr<T>& pointer(Entry& entry) {
    if constexpr (WithReadyTime) {
      return entry.item;
    } else {
      return entry;
    }
  }

 public:
  WorkQueue() = default;
  ~WorkQueue() = default;

  // non-copyable
  WorkQueue(const WorkQueue&) = delete;
  WorkQueue& operator=(const WorkQueue&) = delete;

  // push never blocks. Returns false after stopAccepting() has closed intake.
  bool push(
      std::shared_ptr<T> item,
      uint64_t originalReady = 0,
      uint64_t (*stampNow)() = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!accepting_) {
      return false;
    }
    if constexpr (WithReadyTime) {
      auto& entry =
          queue_.emplace_back(Stamped{std::move(item), originalReady});
      // Published under the same mutex as the FIFO entry. A try-lock requeue
      // carries its original time; coalesced submissions never touch it.
      if (stampNow) {
        entry.readyNs = stampNow();
      }
    } else {
      queue_.emplace_back(std::move(item));
    }
    return true;
  }

  // Serializes queue shutdown with in-flight producers. Once this returns, a
  // producer that has not already enqueued an item can no longer do so.
  void stopAccepting() {
    std::lock_guard<std::mutex> lock(mutex_);
    accepting_ = false;
  }

  // pop never blocks; returns nullptr if empty
  std::shared_ptr<T> pop(uint64_t* readyNs = nullptr, size_t* depth = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.empty()) {
      return nullptr;
    }

    if constexpr (WithReadyTime) {
      if (readyNs) {
        *readyNs = queue_.front().readyNs;
      }
      if (depth) {
        *depth = queue_.size();
      }
    }
    auto item = std::move(pointer(queue_.front()));
    queue_.pop_front();
    return item;
  }

  // remove an element from the queue.
  bool erase(std::shared_ptr<T> item) {
    bool erased = false;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = queue_.begin(); it != queue_.end();) {
      if (pointer(*it) != item) {
        ++it;
        continue;
      }
      it = queue_.erase(it);
      erased = true;
    }
    return erased;
  }

  // helpers
  bool empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.empty();
  }

  size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
  }

 private:
  mutable std::mutex mutex_;
  std::list<Entry> queue_;
  bool accepting_{true};
};
