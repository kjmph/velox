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
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::ucx_exchange {
inline size_t cpuSetting(
    const char* name,
    size_t fallback,
    size_t maximum,
    size_t minimum = 1) {
  const char* raw = std::getenv(name);
  if (!raw)
    return fallback;
  std::string_view value(raw);
  size_t number = 0;
  const auto result = std::from_chars(raw, raw + value.size(), number);
  if (result.ec != std::errc{} || result.ptr != raw + value.size() ||
      number < minimum || number > maximum) {
    throw std::invalid_argument(std::string("Invalid setting: ") + name);
  }
  return number;
}

inline size_t cpuResumePercent() {
  static const auto pct = cpuSetting("VELOX_UCX_CPU_RESUME_PCT", 50, 99);
  return pct;
}
struct CpuExchangeSettings {
  size_t txBytes = poolBytes("VELOX_UCX_CPU_TX_MIB", 256);
  size_t rxBytes = poolBytes("VELOX_UCX_CPU_RX_MIB", 256);
  size_t bundleBytes = cpuSetting("VELOX_UCX_CPU_BUNDLE_TARGET_MIB", 8, 64)
      << 20;
  size_t depth = cpuSetting("VELOX_UCX_CPU_GET_DEPTH", 4, 16);
  size_t windowBytes = cpuSetting("VELOX_UCX_CPU_RECEIVE_MIB", 2048, 65536, 64)
      << 20;

 private:
  static size_t poolBytes(const char* name, size_t def) {
    auto mib = cpuSetting(name, def, 65536, 0);
    if (mib & (mib - 1))
      throw std::invalid_argument(
          std::string(name) + " must be zero or a power of two");
    return mib << 20;
  }
};

// A bounded set of independent progress workers. A single connection owns
// both of its lanes for its lifetime. No cluster inventory or per-peer threads.
class CpuProgressLayout {
 public:
  static constexpr size_t kMaxWorkers = 8;
  CpuProgressLayout() = default;
  explicit CpuProgressLayout(size_t width) : size_(width) {
    if (!width || width > kMaxWorkers)
      throw std::invalid_argument("Invalid CPU progress worker count");
  }
  static CpuProgressLayout fromEnvironment() {
    return CpuProgressLayout(
        cpuSetting("VELOX_UCX_CPU_PROGRESS_WORKERS", 1, kMaxWorkers));
  }
  size_t size() const {
    return size_;
  }
  bool enabled() const {
    return size_ > 1;
  }
  size_t laneForConnection(uint64_t number) const {
    return number % size_;
  }

 private:
  size_t size_{1};
};

// Serialize shutdown against listener callbacks and delayed cancellations.
class CpuProgressLifecycle {
 public:
  bool begin() {
    return !started_.exchange(true);
  }
  void stop() {
    stopping_.store(true);
  }
  bool running() const {
    return !stopping_.load();
  }
  bool published() const {
    return published_.load(std::memory_order_acquire);
  }

  template <typename Accept>
  bool acceptHandshake(Accept accept) {
    if (!running() || !published()) {
      return false;
    }
    std::shared_lock lock(handshakes_);
    if (!running()) {
      return false;
    }
    accept();
    return true;
  }

  void quiesceHandshakes() {
    stop();
    // Wait without holding registration or cancellation locks. An AM
    // already admitted may still be posting READY/abort receives.
    std::unique_lock lock(handshakes_);
  }

  template <typename Start, typename Finish>
  void startAll(size_t size, Start start, Finish finish) {
    try {
      for (size_t i = 0; i < size; ++i) {
        start(i);
      }
      published_.store(true, std::memory_order_release);
    } catch (...) {
      stop();
      closeIntake();
      finishAll(size, finish);
      throw;
    }
  }

  template <typename Submit>
  bool whileOpen(size_t lane, Submit submit) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_ || !published()) {
      return false;
    }
    submit(lane);
    return true;
  }

  void closeIntake() {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
  }

  template <typename Barrier>
  bool drain(size_t size, Barrier barrier) {
    closeIntake();
    bool ok = true;
    for (size_t i = 0; i < size; ++i) {
      if (!barrier(i) || !barrier(i)) {
        ok = false; // Still drain every other lane.
      }
    }
    return ok;
  }

  template <typename Finish>
  void finishAll(size_t size, Finish finish) {
    quiesceHandshakes();
    closeIntake();
    published_.store(false, std::memory_order_release);
    for (size_t i = size; i > 0; --i) {
      finish(i - 1);
    }
  }

 private:
  std::shared_mutex handshakes_;
  std::atomic<bool> started_{false};
  std::atomic<bool> stopping_{false};
  std::atomic<bool> published_{false};
  std::mutex mutex_;
  bool closed_{false};
};

} // namespace facebook::velox::ucx_exchange
