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

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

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

// Operated under the receiving ExchangeQueue lock, identical in both arms.
// The reservation is conservative, NOT the sender's (unchanged) bundle target.
// At most 32 sources for this bounded experiment; when the queue is empty
// every source can hold one reservation, even if other producers have no data.
struct CpuRowFetchBudget {
  static constexpr uint64_t kGrant = uint64_t{64} << 20;
  static constexpr uint64_t kLimit = uint64_t{2} << 30;
  uint64_t queued{0}, reserved{0}, peak{0};

  bool room() const {
    return queued + reserved <= kLimit - kGrant;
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
