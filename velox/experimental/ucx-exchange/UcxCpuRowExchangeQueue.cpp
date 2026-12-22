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
#include "velox/experimental/ucx-exchange/UcxCpuRowExchangeQueue.h"

#include <cstdlib>
#include <string_view>

#include <glog/logging.h>

namespace facebook::velox::ucx_exchange {

UcxCpuRowExchangeQueue::WakePolicy
UcxCpuRowExchangeQueue::configuredWakePolicy() {
  static const auto policy = [] {
    const char* value = std::getenv("VELOX_UCX_CPU_WAKE_POLICY");
    if (value == nullptr) {
      return WakePolicy::kBacklog;
    }
    std::string_view name(value);
    constexpr std::string_view whitespace = " \t\n\r\f\v";
    const auto first = name.find_first_not_of(whitespace);
    VELOX_USER_CHECK(first != name.npos, "Empty VELOX_UCX_CPU_WAKE_POLICY");
    name = name.substr(first, name.find_last_not_of(whitespace) - first + 1);
    VELOX_USER_CHECK(
        name == "backlog" || name == "one",
        "Expected VELOX_UCX_CPU_WAKE_POLICY=backlog or one");
    LOG(INFO) << "UCX_CPU_ROW_WAKE_POLICY " << name;
    return name == "one" ? WakePolicy::kOne : WakePolicy::kBacklog;
  }();
  return policy;
}

void UcxCpuRowExchangeQueue::noMoreSources() {
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> l(mutex_);
    noMoreSources_ = true;
    promises = checkCompleteLocked();
  }
  clearPromises(promises);
}

void UcxCpuRowExchangeQueue::close() {
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> l(mutex_);
    promises = closeLocked();
  }
  clearPromises(promises);
}

void UcxCpuRowExchangeQueue::enqueueLocked(
    UcxCpuRowReceivedPtr&& data,
    std::vector<ContinuePromise>& promises,
    CpuRowSlotTrace::Row* traceRow) {
  if (data == nullptr) {
    ++numCompleted_;
    auto completedPromises = checkCompleteLocked();
    promises.reserve(promises.size() + completedPromises.size());
    for (auto& promise : completedPromises) {
      promises.push_back(std::move(promise));
    }
    return;
  }

  auto* observation =
      traceWait_ && traceRow ? data->observation.get() : nullptr;
  if (traceWait_) {
    if (traceRow != nullptr) {
      (*traceRow)[3] = emptyWaitSince_;
      (*traceRow)[4] = CpuRowSlotTrace::now();
      if (observation) {
        auto& h = observation->handoff;
        h.enqueueNs = (*traceRow)[4];
        h.consumers = numberOfConsumers_;
        h.waiters = promises_.size();
        h.queuedBefore = queue_.size();
      }
    }
    emptyWaitSince_ = 0;
  }
  queue_.push_back(std::move(data));
  if (queue_.size() > fetchBudget.peakBundles) {
    fetchBudget.peakBundles = queue_.size();
  }

  while (!promises_.empty()) {
    VELOX_CHECK_LE(promises_.size(), numberOfConsumers_);
    if (wakePolicy_ == WakePolicy::kBacklog) {
      const int32_t unblockedConsumers = numberOfConsumers_ - promises_.size();
      if (static_cast<int64_t>(queue_.size()) <= unblockedConsumers) {
        break;
      }
    }
    auto it = promises_.begin();
    promises.push_back(std::move(it->second));
    promises_.erase(it);
    if (wakePolicy_ == WakePolicy::kOne) {
      break;
    }
  }
  if (observation) {
    auto& h = observation->handoff;
    h.selected = h.waiters - static_cast<int64_t>(promises_.size());
  }
}

void UcxCpuRowExchangeQueue::addPromiseLocked(
    int consumerId,
    ContinueFuture* future,
    ContinuePromise* stalePromise) {
  ContinuePromise promise{"UcxCpuRowExchangeQueue::dequeue"};
  *future = promise.getSemiFuture();
  auto it = promises_.find(consumerId);
  if (it != promises_.end()) {
    *stalePromise = std::move(it->second);
    it->second = std::move(promise);
  } else {
    promises_[consumerId] = std::move(promise);
  }
  VELOX_CHECK_LE(promises_.size(), numberOfConsumers_);
}

bool UcxCpuRowExchangeQueue::registerBackpressuredSourceLocked(
    const void* source,
    int32_t highWaterMark,
    std::function<void()> resume) {
  VELOX_CHECK_NOT_NULL(source);
  VELOX_CHECK_GE(highWaterMark, 0);
  VELOX_CHECK(resume, "Backpressured source resume callback is empty");
  if (queue_.size() <= highWaterMark) {
    return false;
  }
  const bool inserted =
      backpressuredSources_.emplace(source, std::move(resume)).second;
  VELOX_CHECK(inserted, "Source registered for backpressure more than once");
  if (!cpuRowFetchWindow().from.empty()) {
    fetchBudget.countWait.park(CpuRowSlotTrace::now());
  }
  return true;
}

std::vector<std::function<void()>>
UcxCpuRowExchangeQueue::takeFetchWakesLocked() {
  std::vector<std::function<void()>> result;
  if (!fetchWaiters.empty() && fetchBudget.room()) {
    for (auto& entry : fetchWaiters) {
      result.push_back(std::move(entry.second));
    }
    fetchWaiters.clear();
    if (fetchBudget.byteWait.since) {
      fetchBudget.byteWait.wake(CpuRowSlotTrace::now());
    }
  }
  return result;
}

std::vector<std::function<void()>>
UcxCpuRowExchangeQueue::takeBackpressuredSourcesLocked(int32_t lowWaterMark) {
  VELOX_CHECK_GE(lowWaterMark, 0);
  auto callbacks = takeFetchWakesLocked();
  if (queue_.size() > lowWaterMark || backpressuredSources_.empty()) {
    return callbacks;
  }
  callbacks.reserve(backpressuredSources_.size());
  for (auto& entry : backpressuredSources_) {
    callbacks.push_back(std::move(entry.second));
  }
  backpressuredSources_.clear();
  if (fetchBudget.countWait.since) {
    fetchBudget.countWait.wake(CpuRowSlotTrace::now());
  }
  return callbacks;
}

UcxCpuRowReceivedPtr UcxCpuRowExchangeQueue::dequeueLocked(
    int consumerId,
    bool* atEnd,
    ContinueFuture* future,
    ContinuePromise* stalePromise) {
  VELOX_CHECK_NOT_NULL(future);
  if (!error_.empty()) {
    *atEnd = true;
    VELOX_FAIL(error_);
  }

  *atEnd = false;

  UcxCpuRowReceivedPtr data = nullptr;
  if (queue_.empty()) {
    if (atEnd_) {
      *atEnd = true;
    } else {
      addPromiseLocked(consumerId, future, stalePromise);
      observeEmptyWaitLocked();
    }
    return data;
  }

  data = std::move(queue_.front());
  queue_.pop_front();
  if (data->observation && data->observation->handoff.enqueueNs) {
    data->observation->handoff.dequeueNs = CpuRowBundleObservation::now();
  }
  if (cpuRowFetchMode() != CpuRowFetchMode::Legacy) {
    VELOX_CHECK_GE(fetchBudget.queued, static_cast<uint64_t>(data->numBytes));
    fetchBudget.queued -= data->numBytes;
  }
  observeEmptyWaitLocked();

  return data;
}

void UcxCpuRowExchangeQueue::setError(std::string_view error) {
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (!error_.empty()) {
      return;
    }
    error_ = error;
    atEnd_ = true;
    queue_.clear();
    fetchBudget.queued = 0;
    fetchWaiters.clear();
    promises = clearAllPromisesLocked();
  }
  clearPromises(promises);
}

} // namespace facebook::velox::ucx_exchange
