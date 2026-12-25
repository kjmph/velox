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
#include <cinttypes>
#include <functional>
#include <memory>
#include "velox/common/base/Exceptions.h"
#include "velox/common/future/VeloxPromise.h"
#include "velox/experimental/ucx-exchange/CpuRowFetch.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowQueues.h"

/// CPU RowVector mirror of UcxExchangeQueue. Same promise/dequeue
/// plumbing, but the queue element is `std::unique_ptr<UcxCpuRowPayload>`
/// - the IOBuf-chain payload type is reused on both producer and
/// consumer sides since PrestoSerializer-produced bytes are a single
/// self-describing chunk.

namespace facebook::velox::ucx_exchange {

using UcxCpuRowReceivedPtr = std::unique_ptr<UcxCpuRowPayload>;

class UcxCpuRowExchangeQueue {
 public:
  enum class WakePolicy { kBacklog, kOne };
  static WakePolicy configuredWakePolicy();

  explicit UcxCpuRowExchangeQueue(
      int32_t numberOfConsumers,
      bool traceWait = false,
      WakePolicy wakePolicy = configuredWakePolicy(),
      std::string_view clientTags = {})
      : numberOfConsumers_{numberOfConsumers},
        traceWait_(traceWait),
        wakePolicy_(wakePolicy),
        taggedWindow_(cpuRowTaggedWindow(clientTags)) {
    VELOX_CHECK_GE(numberOfConsumers, 1);
  }

  ~UcxCpuRowExchangeQueue() {
    clearAllPromises();
  }

  std::mutex& mutex() {
    return mutex_;
  }

  bool empty() const {
    return queue_.empty();
  }

  /// Enqueues `data`. If `data` is nullptr, signals one source completed;
  /// when the last source finishes, all waiting consumer promises are
  /// returned in `promises`. For data, kBacklog selects waiters only for
  /// unassigned bundles; kOne selects one parked consumer per arrival.
  /// The caller fulfills the returned promises after releasing the mutex.
  void enqueueLocked(
      UcxCpuRowReceivedPtr&& data,
      std::vector<ContinuePromise>& promises,
      CpuRowSlotTrace::Row* traceRow = nullptr);

  /// Mark the queue as errored. All pending promises are returned and
  /// the next dequeue throws.
  void setError(std::string_view error);

  bool isInError() {
    return !error_.empty();
  }

  /// Pulls one chunk off the queue. Returns nullptr when blocked (sets
  /// `future`) or when at end (sets `*atEnd = true`). If a stale promise
  /// for this consumer existed, it is returned in `stalePromise` so the
  /// caller can fulfill it outside the lock.
  UcxCpuRowReceivedPtr dequeueLocked(
      int consumerId,
      bool* atEnd,
      ContinueFuture* future,
      ContinuePromise* stalePromise);

  int32_t size() const {
    return queue_.size();
  }

  /// Registers a source that stopped posting receives because this queue is
  /// above 'highWaterMark'. Returns false without registering if the queue has
  /// already drained. Caller must hold mutex().
  bool registerBackpressuredSourceLocked(
      const void* source,
      int32_t highWaterMark,
      std::function<void()> resume);

  /// Removes and returns callbacks for all currently backpressured sources once
  /// the queue reaches 'lowWaterMark'. Caller must hold mutex(); callbacks must
  /// be invoked only after releasing it.
  std::vector<std::function<void()>> takeBackpressuredSourcesLocked(
      int32_t lowWaterMark);

  // Called under mutex(). Callbacks schedule work only after unlocking.
  CpuRowFetchBudget fetchBudget;
  folly::F14FastMap<const void*, std::function<void()>> fetchWaiters;
  void eraseFetchWaiterLocked(const void* source) {
    if (fetchWaiters.erase(source) && fetchWaiters.empty() &&
        fetchBudget.byteWait.since) {
      fetchBudget.byteWait.wake(CpuRowSlotTrace::now());
    }
  }
  std::vector<std::function<void()>> takeFetchWakesLocked();

  void addSourceLocked(
      std::string_view producer,
      std::string_view consumer,
      CpuRowWatermarks inherited) {
    VELOX_CHECK(!noMoreSources_, "addSource called after noMoreSources");
    const auto& window = cpuRowWindowForEdge(taggedWindow_, producer, consumer);
    fetchBudget.bind(window, producer, consumer, numSources_ == 0, inherited);
    if (cpuRowFetchMode() != CpuRowFetchMode::Legacy) {
      VELOX_CHECK_LT(
          static_cast<uint64_t>(numSources_),
          CpuRowFetchBudget::kLimit / CpuRowFetchBudget::kGrant /
              cpuRowFetchDepth(),
          "CPU FETCH diagnostic source count exceeds its reservation budget");
    }
    numSources_++;
  }

  void noMoreSources();

  void close();

 private:
  std::vector<ContinuePromise> closeLocked() {
    queue_.clear();
    fetchBudget.queued = 0;
    fetchWaiters.clear();
    backpressuredSources_.clear();
    return clearAllPromisesLocked();
  }

  std::vector<ContinuePromise> checkCompleteLocked() {
    if (noMoreSources_ && numCompleted_ == numSources_) {
      atEnd_ = true;
      return clearAllPromisesLocked();
    }
    return {};
  }

  void addPromiseLocked(
      int consumerId,
      ContinueFuture* future,
      ContinuePromise* stalePromise);

  void clearAllPromises() {
    std::vector<ContinuePromise> promises;
    {
      std::lock_guard<std::mutex> l(mutex_);
      promises = clearAllPromisesLocked();
    }
    clearPromises(promises);
  }

  std::vector<ContinuePromise> clearAllPromisesLocked() {
    std::vector<ContinuePromise> promises;
    promises.reserve(promises_.size());
    auto it = promises_.begin();
    while (it != promises_.end()) {
      promises.push_back(std::move(it->second));
      it = promises_.erase(it);
    }
    VELOX_CHECK(promises_.empty());
    return promises;
  }

  static void clearPromises(std::vector<ContinuePromise>& promises) {
    for (auto& promise : promises) {
      promise.setValue();
    }
  }

  const int32_t numberOfConsumers_;
  const bool traceWait_;
  const WakePolicy wakePolicy_;
  // Immutable, static lifetime. Never retain the query's clientTags view.
  const CpuRowFetchWindow* const taggedWindow_;
  int64_t emptyWaitSince_{0}; // protected by mutex_; excludes EOS-only tail
  void observeEmptyWaitLocked() {
    if (traceWait_ && emptyWaitSince_ == 0 && queue_.empty() &&
        !promises_.empty()) {
      emptyWaitSince_ = CpuRowSlotTrace::now();
    }
  }

  int numCompleted_{0};
  int numSources_{0};
  bool noMoreSources_{false};
  bool atEnd_{false};

  std::mutex mutex_;
  std::deque<UcxCpuRowReceivedPtr> queue_;
  // Map from consumer id to the waiting promise.
  folly::F14FastMap<int, ContinuePromise> promises_;
  folly::F14FastMap<const void*, std::function<void()>> backpressuredSources_;

  std::string error_;
};

} // namespace facebook::velox::ucx_exchange
