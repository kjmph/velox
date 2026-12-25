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
/*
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
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include "velox/experimental/ucx-exchange/CpuGetProtocol.h"

namespace facebook::velox::ucx_exchange {

// Diagnostic only: unset is the original, wire-compatible single-flight path.
enum class CpuRowFetchMode : uint8_t { Legacy = 0, Push = 1, Pull = 2 };

inline CpuRowFetchMode cpuRowFetchMode() {
  static const auto mode = [] {
    const auto* raw = std::getenv("VELOX_UCX_CPU_FETCH_MODE");
    if (!raw) {
      return CpuRowFetchMode::Legacy;
    }
    std::string_view s(raw);
    constexpr std::string_view ws = " \t\r\n\v\f";
    const auto i = s.find_first_not_of(ws);
    if (i != s.npos) {
      s = s.substr(i, s.find_last_not_of(ws) - i + 1);
    }
    if (s == "push") {
      return CpuRowFetchMode::Push;
    }
    if (s == "pull") {
      return CpuRowFetchMode::Pull;
    }
    throw std::invalid_argument(
        "VELOX_UCX_CPU_FETCH_MODE must be push or pull");
  }();
  return mode;
}

// Default/legacy and push remain single-flight. The wire byte is echoed by
// both endpoints so a worker with a different depth cannot silently accept.
inline uint32_t parseCpuRowFetchDepth(const char* raw, CpuRowFetchMode mode) {
  if (!raw) {
    return 1;
  }
  constexpr std::string_view ws = " \t\r\n\v\f";
  std::string_view s(raw);
  const auto i = s.find_first_not_of(ws);
  if (i != s.npos) {
    s = s.substr(i, s.find_last_not_of(ws) - i + 1);
  }
  if (s == "1") {
    return 1;
  }
  if (mode == CpuRowFetchMode::Pull && (s == "2" || s == "4")) {
    return s == "2" ? 2 : 4;
  }
  throw std::invalid_argument(
      "VELOX_UCX_CPU_MAX_IN_FLIGHT_BUNDLES: use 1, or 2/4 with pull");
}

inline uint32_t cpuRowFetchDepth() {
  static const auto depth = parseCpuRowFetchDepth(
      std::getenv("VELOX_UCX_CPU_MAX_IN_FLIGHT_BUNDLES"), cpuRowFetchMode());
  return depth;
}

inline uint8_t cpuRowFetchWireMode(bool remote = false) {
  if (remote && cpuGetMode() != CpuGetMode::Off) {
    if (cpuRowFetchMode() != CpuRowFetchMode::Pull || cpuRowFetchDepth() != 4) {
      throw std::invalid_argument("CPU mapped mode requires pull/4");
    }
    if (cpuGetMode() == CpuGetMode::Direct) {
      return cpuDirectLayout().wireMode;
    }
    if (cpuReceiveArena(cpuGetMode())) {
      return (cpuGetMode() == CpuGetMode::Put ? 0xc0 : 0xb0) |
          (cpuDirectLayout().wireMode & 0xf);
    }
    return 0xa0 | static_cast<uint8_t>(cpuGetMode());
  }
  return static_cast<uint8_t>(cpuRowFetchMode()) + cpuRowFetchDepth() - 1;
}

// Permit a successor only once its predecessor is known to be DATA and all
// its frame receives have been posted. Never grant past an unknown EOS.
// Issued minus delivered includes completed but not yet enqueued bundles.
struct CpuRowPullWindow {
  uint32_t postedData{0};
  bool mayGrant(uint32_t issued, uint32_t delivered, uint32_t depth) const {
    return issued == postedData && delivered <= issued &&
        issued - delivered < depth;
  }
  void framesPosted(uint32_t seq) {
    if (seq != postedData) {
      throw std::logic_error("out-of-order CPU FETCH metadata");
    }
    ++postedData;
  }
};

// Called in enqueue (sequence) order, using receive-side monotonic times
// already captured by the optional bundle observer. An outstanding FETCH or
// unconsumed completed data alone does not count as overlapping payloads.
struct CpuRowFrameWindows {
  int64_t prevPost{0}, latestDone{0};
  uint32_t seen{0}, overlapped{0};
  void observe(int64_t post, int64_t done) {
    if (post <= 0 || post < prevPost || done < post) {
      throw std::logic_error("invalid receive frame timestamps");
    }
    ++seen;
    overlapped += post < latestDone && post < done;
    prevPost = post;
    if (done > latestDone) {
      latestDone = done;
    }
  }
};

struct CpuRowWatermarks {
  int32_t high;
  int32_t low;
};

// Optional diagnostic: producer-stage:consumer-stage:GiB[:high:low].
// Other edges keep the process watermarks and the 2 GiB byte budget.
struct CpuRowFetchWindow {
  std::string from, to;
  uint64_t gib{2};
  std::optional<CpuRowWatermarks> marks;

  static CpuRowFetchWindow parse(const char* raw, CpuRowFetchMode mode) {
    if (!raw) {
      return {};
    }
    constexpr std::string_view ws = " \t\r\n\v\f";
    std::string_view s(raw);
    const auto i = s.find_first_not_of(ws);
    if (i != s.npos) {
      s = s.substr(i, s.find_last_not_of(ws) - i + 1);
    }
    std::optional<CpuRowWatermarks> marks;
    const auto a = s.find(':');
    const auto b = a == s.npos ? s.npos : s.find(':', a + 1);
    const auto third = b == s.npos ? s.npos : s.find(':', b + 1);
    if (third != s.npos) {
      auto suffix = s.substr(third + 1);
      const auto sep = suffix.find(':');
      const auto number = [](std::string_view field) -> int32_t {
        uint32_t value = 0;
        const auto end = field.data() + field.size();
        auto result = std::from_chars(field.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end || value > 16384) {
          throw std::invalid_argument("Invalid FETCH bundle watermark");
        }
        return static_cast<int32_t>(value);
      };
      if (sep == suffix.npos) {
        throw std::invalid_argument("Expected both FETCH bundle watermarks");
      }
      marks = CpuRowWatermarks{
          number(suffix.substr(0, sep)), number(suffix.substr(sep + 1))};
      if (!marks->high || marks->low > marks->high) {
        throw std::invalid_argument("Expected 0 <= low <= high and high > 0");
      }
      s = s.substr(0, third);
    }
    const auto valid = [](std::string_view id) {
      return !id.empty() && id.find_first_not_of("0123456789") == id.npos;
    };
    const auto gib = b == s.npos ? std::string_view{} : s.substr(b + 1);
    if (mode != CpuRowFetchMode::Pull || b == s.npos ||
        !valid(s.substr(0, a)) || !valid(s.substr(a + 1, b - a - 1)) ||
        (gib != "2" && gib != "4" && gib != "8")) {
      throw std::invalid_argument(
          "VELOX_UCX_CPU_FETCH_WINDOW: use FROM:TO:GiB[:high:low] with pull (2, 4 or 8 GiB)");
    }
    return {
        std::string(s.substr(0, a)),
        std::string(s.substr(a + 1, b - a - 1)),
        static_cast<uint64_t>(gib.front() - '0'),
        marks};
  }

  bool matches(std::string_view producer, std::string_view consumer) const {
    const auto stage = [](std::string_view task) {
      const auto dot = task.find('.');
      return dot == task.npos
          ? std::string_view{}
          : task.substr(dot + 1, task.find('.', dot + 1) - dot - 1);
    };
    return !from.empty() && stage(producer) == from && stage(consumer) == to;
  }
};

inline const CpuRowFetchWindow& cpuRowFetchWindow() {
  static const auto window = CpuRowFetchWindow::parse(
      std::getenv("VELOX_UCX_CPU_FETCH_WINDOW"), cpuRowFetchMode());
  return window;
}

// Stage numbers repeat across queries. Only an exact client tag opts into
// the second edge, and only the worker specifies its limits.
struct CpuRowTaggedWindow {
  std::string tag;
  CpuRowFetchWindow edge;

  static CpuRowTaggedWindow
  parse(const char* raw, CpuRowFetchMode mode, const CpuRowFetchWindow& base) {
    if (!raw) {
      return {};
    }
    constexpr std::string_view ws = " \t\r\n\v\f";
    std::string_view s(raw);
    const auto start = s.find_first_not_of(ws);
    if (start != s.npos) {
      s.remove_prefix(start);
    }
    const auto eq = s.find('=');
    const auto tag = s.substr(0, eq);
    if (base.from.empty() || eq == s.npos || tag.empty() ||
        tag.find_first_of(ws) != tag.npos || tag.find(',') != tag.npos) {
      throw std::invalid_argument(
          "VELOX_UCX_CPU_TAGGED_FETCH_WINDOW requires a base window and TAG=FROM:TO:GiB[:high:low]");
    }
    return {
        std::string(tag), CpuRowFetchWindow::parse(s.data() + eq + 1, mode)};
  }

  bool matches(std::string_view tags) const {
    while (!tag.empty() && !tags.empty()) {
      const auto comma = tags.find(',');
      if (tags.substr(0, comma) == tag) {
        return true;
      }
      if (comma == tags.npos) {
        break;
      }
      tags.remove_prefix(comma + 1);
    }
    return false;
  }
};

inline const CpuRowFetchWindow* cpuRowTaggedWindow(std::string_view tags) {
  static const auto policy = CpuRowTaggedWindow::parse(
      std::getenv("VELOX_UCX_CPU_TAGGED_FETCH_WINDOW"),
      cpuRowFetchMode(),
      cpuRowFetchWindow());
  return policy.matches(tags) ? &policy.edge : nullptr;
}

inline const CpuRowFetchWindow& cpuRowWindowForEdge(
    const CpuRowFetchWindow* tagged,
    std::string_view producer,
    std::string_view consumer) {
  return tagged && tagged->matches(producer, consumer) ? *tagged
                                                       : cpuRowFetchWindow();
}

// Time the union of wait-list intervals within one queue, not the sum
// over sources. No per-bundle timestamp or cross-host clock comparison.
struct CpuRowFetchWait {
  int64_t since{0}, nanos{0};
  uint64_t parks{0};

  void park(int64_t now) {
    if (!since) {
      since = now;
    }
    ++parks;
  }

  void wake(int64_t now) {
    if (since) {
      nanos += now - since;
      since = 0;
    }
  }
};

// Operated under the receiving ExchangeQueue lock.
// The reservation is conservative, NOT the sender's (unchanged) bundle target.
// Leave the original source-count guard in place even in the wide arm.
struct CpuRowFetchBudget {
  static constexpr uint64_t kGrant = uint64_t{64} << 20;
  static constexpr uint64_t kLimit = uint64_t{2} << 30;
  uint64_t queued{0}, reserved{0}, peak{0};
  uint64_t limit{kLimit}, peakQueued{0}, peakBundles{0};
  CpuRowFetchWait byteWait, countWait;
  CpuRowWatermarks marks{};
  bool selected{false};

  void bind(
      const CpuRowFetchWindow& window,
      std::string_view producer,
      std::string_view consumer,
      bool first,
      CpuRowWatermarks inherited) {
    const bool match = window.matches(producer, consumer);
    const auto effective = match ? window.marks.value_or(inherited) : inherited;
    const auto bytes = match ? window.gib << 30 : kLimit;
    if (first) {
      selected = match;
      limit = bytes;
      marks = effective;
    } else if (
        match != selected || bytes != limit || marks.high != effective.high ||
        marks.low != effective.low) {
      throw std::logic_error("Mixed FETCH window policies on one queue");
    }
  }

  bool room() const {
    return queued + reserved <= limit - kGrant;
  }
  bool acquire() {
    if (!room()) {
      return false;
    }
    reserved += kGrant;
    if (peak < queued + reserved) {
      peak = queued + reserved;
    }
    return true;
  }
  void settle(uint64_t bytes) {
    if (reserved < kGrant || bytes > kGrant) {
      throw std::logic_error("invalid CPU exchange receive credit settlement");
    }
    reserved -= kGrant;
    queued += bytes;
    if (queued > peakQueued) {
      peakQueued = queued;
    }
  }
};

// Per-source ownership of reservations in the shared receive queue. A frame
// completing out of order keeps its credit until its ordered enqueue.
struct CpuRowReservations {
  std::array<std::optional<uint32_t>, 4> slots{};
  uint32_t count{0};
  bool acquire(uint32_t seq, CpuRowFetchBudget& budget) {
    auto& slot = slots[seq % slots.size()];
    if (slot.has_value()) {
      throw std::logic_error("CPU FETCH reservation collision");
    }
    if (!budget.acquire()) {
      return false;
    }
    slot = seq;
    ++count;
    return true;
  }
  void settle(uint32_t seq, uint64_t bytes, CpuRowFetchBudget& budget) {
    auto& slot = slots[seq % slots.size()];
    if (!slot || *slot != seq) {
      throw std::logic_error("missing CPU FETCH reservation");
    }
    budget.settle(bytes);
    slot.reset();
    --count;
  }
  void releaseAll(CpuRowFetchBudget& budget) {
    for (auto& slot : slots) {
      if (slot) {
        settle(*slot, 0, budget);
      }
    }
  }
};

struct CpuRowFetchGrant {
  uint32_t magic{0x43504631}; // "CPF1"
  uint32_t sequence{0};
  uint64_t maxBytes{CpuRowFetchBudget::kGrant};
  bool valid(uint32_t expected) const {
    return magic == 0x43504631 && sequence == expected &&
        maxBytes == CpuRowFetchBudget::kGrant;
  }
};
static_assert(sizeof(CpuRowFetchGrant) == 16);

// Owned by the producer's serialized state machine; local send completion
// does not replenish a credit. Terminal metadata normally consumes a FETCH
// as well; the explicit abort/drain terminal is exempt.
struct CpuRowFetchGate {
  uint64_t accepted{0};
  bool ready{false};
  bool accept(const CpuRowFetchGrant& grant, uint32_t expected) {
    if (ready || expected != accepted || !grant.valid(expected)) {
      return false;
    }
    ++accepted;
    ready = true;
    return true;
  }
  bool consume() {
    const bool result = ready;
    ready = false;
    return result;
  }
};

} // namespace facebook::velox::ucx_exchange
