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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ostream>

namespace facebook::velox::ucx_exchange {

// Written only by the Velox dispatch thread. These are ready elements, not
// wire frames, UCXX progress calls, nor a count of the coalesced callbacks.
struct CpuDispatchProbe {
  static uint64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  static constexpr std::array<uint64_t, 11> kWaitNs{
      1000,
      4000,
      16000,
      64000,
      256000,
      1000000,
      4000000,
      16000000,
      64000000,
      256000000,
      1000000000};
  uint64_t empty{0}, productive{0}, retryOnly{0}, retries{0}, capped{0};
  uint64_t popped{0}, behind{0}, maxDepth{0}, processed{0}, invalid{0};
  uint64_t waitSum{0}, waitMax{0}, serviceNs{0};
  std::array<uint64_t, kWaitNs.size() + 1> waits{};

  void pop(uint64_t depth) {
    ++popped;
    behind += depth > 1;
    maxDepth = std::max(maxDepth, depth);
  }

  void process(uint64_t ready, uint64_t start, uint64_t end) {
    ++processed;
    if (!ready || start < ready || end < start) {
      ++invalid;
      return;
    }
    const auto wait = start - ready;
    waitSum += wait;
    waitMax = std::max(wait, waitMax);
    serviceNs += end - start;
    ++waits
        [std::lower_bound(kWaitNs.begin(), kWaitNs.end(), wait) -
         kWaitNs.begin()];
  }

  void drain(unsigned items, unsigned deferred, unsigned budget) {
    retries += deferred;
    capped += items == budget;
    if (!items) {
      ++empty;
    } else if (deferred == items) {
      ++retryOnly;
    } else {
      ++productive;
    }
  }

  void write(std::ostream& out) const {
    out << empty << ' ' << productive << ' ' << retryOnly << ' ' << retries
        << ' ' << capped << ' ' << popped << ' ' << behind << ' ' << maxDepth
        << ' ' << processed << ' ' << invalid << ' ' << waitSum << ' '
        << waitMax << ' ' << serviceNs;
    for (auto n : waits) {
      out << ' ' << n;
    }
  }
};
} // namespace facebook::velox::ucx_exchange
