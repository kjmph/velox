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
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace facebook::velox::ucx_exchange {
// Receiver only; never serialized or used in the transport state machine.
struct CpuRowBundleObservation {
  std::string peer;
  int64_t frames;
  int64_t metadataNs;
  int64_t postNs;
  int64_t lastFrameNs;
  int64_t firstTouchNs{0};
  // Only populated when the existing Q18 slot and bundle probes are both on.
  // This object follows the payload through the local queue; never on the wire.
  struct Handoff {
    int64_t enqueueNs{0};
    int64_t dequeueNs{0};
    int64_t consumers{0};
    int64_t waiters{0};
    int64_t selected{0};
    int64_t queuedBefore{0};
  } handoff{};

  static bool enabled() {
    static const bool enabled = [] {
      const char* p = std::getenv("VELOX_UCX_CPU_Q18_BUNDLE_STATS");
      return p && std::string_view(p) == "1";
    }();
    return enabled;
  }

  static int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  static const char* sizeBin(int64_t n) {
    if (n <= (1LL << 20))
      return "le1m";
    if (n <= (4LL << 20))
      return "le4m";
    if (n <= (16LL << 20))
      return "le16m";
    if (n <= (32LL << 20))
      return "le32m";
    if (n <= (64LL << 20))
      return "le64m";
    return "gt64m";
  }
};
} // namespace facebook::velox::ucx_exchange
