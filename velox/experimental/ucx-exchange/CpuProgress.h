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

#include <arpa/inet.h>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::ucx_exchange {

// CPU-only diagnostic. Use the same ordered list of logical UCX endpoints on
// every rank. Exclude local peers before numbering remote peers. Both ends
// compute the same lane pair, with source and destination interchanged.
// Local peers keep the original listener + worker-address/SHM path.
class CpuProgressLayout {
 public:
  // Optional fifth owner: local worker-address traffic stays on lane 0,
  // while the same four remote assignments move from 0..3 to 1..4.
  static constexpr size_t kMaxWorkers = 5;
  static constexpr unsigned kStride = 8;
  struct Route {
    size_t local{0};
    size_t remote{0};
    bool crossHost{false};
  };

  CpuProgressLayout() = default;

  CpuProgressLayout(
      std::string_view width,
      std::string_view hosts,
      std::string_view localHost,
      uint16_t port,
      std::string_view dedicatedShm = "0") {
    if (width != "1" && width != "2" && width != "4") {
      throw std::invalid_argument(
          "CPU progress worker count must be 1, 2 or 4");
    }
    if (dedicatedShm != "0" && !(dedicatedShm == "1" && width == "4")) {
      throw std::invalid_argument(
          "Dedicated SHM requires four remote workers and a 0/1 switch");
    }
    firstRemote_ = dedicatedShm == "1" ? 1 : 0;
    remoteCount_ = width[0] - '0';
    std::set<std::pair<std::string, uint16_t>> listeners;
    size_t here = 0;
    size_t remote = 0;
    while (true) {
      const auto comma = hosts.find(',');
      const auto entry = hosts.substr(0, comma);
      const auto colon = entry.find(':');
      if (colon == 0 || colon == entry.npos ||
          entry.substr(0, colon).find_first_not_of("0123456789.") !=
              entry.npos) {
        throw std::invalid_argument(
            "Expected a numeric IPv4:port progress peer");
      }
      const auto number = entry.substr(colon + 1);
      uint16_t base = 0;
      const auto parsed =
          std::from_chars(number.data(), number.data() + number.size(), base);
      if (parsed.ec != std::errc{} ||
          parsed.ptr != number.data() + number.size() || base < 1024 ||
          peers_.size() >= 256) {
        throw std::invalid_argument("Invalid progress peer or base port");
      }
      Peer peer{std::string(entry.substr(0, colon)), base};
      in_addr address{};
      if (inet_pton(AF_INET, peer.host.c_str(), &address) != 1) {
        throw std::invalid_argument("Invalid CPU progress IPv4 address");
      }
      for (size_t lane = 0; lane < size(); ++lane) {
        if (!listeners.emplace(peer.host, lanePort(base, lane)).second) {
          throw std::invalid_argument("Overlapping CPU progress listeners");
        }
      }
      if (peer.host == localHost && base == port) {
        self_ = peers_.size();
        ++here;
      }
      remote += peer.host != localHost;
      peers_.push_back(std::move(peer));
      if (comma == hosts.npos) {
        break;
      }
      hosts.remove_prefix(comma + 1);
    }
    if (here != 1 || remote < remoteCount_) {
      throw std::invalid_argument(
          "Missing local rank or insufficient remote CPU peers");
    }
  }

  static CpuProgressLayout fromEnvironment(uint16_t port) {
    const auto* count = std::getenv("VELOX_UCX_CPU_PROGRESS_WORKERS");
    const auto* split = std::getenv("VELOX_UCX_CPU_DEDICATED_SHM");
    if (!count) {
      if (split && std::string_view(split) != "0") {
        throw std::invalid_argument("Dedicated SHM requires progress workers");
      }
      return {};
    }
    const auto* host = std::getenv("VELOX_UCX_CPU_PROGRESS_HOST");
    const auto* peers = std::getenv("VELOX_UCX_CPU_PROGRESS_PEERS");
    return CpuProgressLayout(
        count, peers ? peers : "", host ? host : "", port, split ? split : "0");
  }

  size_t size() const {
    return firstRemote_ + remoteCount_;
  }
  bool dedicatedShm() const {
    return firstRemote_ != 0;
  }
  bool acceptsPeer(size_t lane, bool sameHost) const {
    return lane < size() && (sameHost ? lane == 0 : lane >= firstRemote_);
  }
  bool enabled() const {
    return !peers_.empty();
  }
  // Zero preserves the original, unsharded wire protocol.
  uint8_t receipt(size_t index) const {
    if (index >= size()) {
      throw std::out_of_range("Invalid CPU progress owner");
    }
    return enabled() ? static_cast<uint8_t>((size() << 4) | index) : 0;
  }

  uint16_t lanePort(uint16_t base, size_t lane) const {
    if (lane >= size() ||
        base + lane * kStride > std::numeric_limits<uint16_t>::max()) {
      throw std::out_of_range("Invalid CPU progress lane port");
    }
    return static_cast<uint16_t>(base + lane * kStride);
  }

  Route route(std::string_view host, uint16_t port) const {
    if (!enabled()) {
      return {};
    }
    for (size_t i = 0; i < peers_.size(); ++i) {
      if (host == peers_[i].host && port == peers_[i].port) {
        if (host == peers_[self_].host) {
          return {};
        }
        return {laneFor(self_, i), laneFor(i, self_), true};
      }
    }
    throw std::invalid_argument(
        "Unknown CPU progress peer; refusing lane-zero fallback");
  }

 private:
  struct Peer {
    std::string host;
    uint16_t port;
  };
  size_t laneFor(size_t from, size_t to) const {
    size_t ordinal = 0;
    for (size_t i = 0; i < to; ++i) {
      ordinal += peers_[i].host != peers_[from].host;
    }
    return firstRemote_ + ordinal % remoteCount_;
  }
  std::vector<Peer> peers_;
  size_t remoteCount_{1};
  size_t firstRemote_{0};
  size_t self_{0};
};

// The dispatcher is still single-owner. A stop racing run() must never be
// overwritten by startup. Publish all lanes before admitting CPU handshakes.
// Never stop a lane until *all* cancellation FIFOs
// have crossed the two UCXX snapshot barriers.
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
