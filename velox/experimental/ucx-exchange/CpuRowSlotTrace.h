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

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::ucx_exchange {
// Observation only. No wire fields, queue decisions, or peer clocks.
struct CpuRowSlotTrace {
  using Row = std::array<int64_t, 6>;
  explicit CpuRowSlotTrace(bool on) : on(on) {}

  static bool stage(std::string_view task, std::string_view wanted) {
    static const bool enabled = [] {
      const auto* raw = std::getenv("VELOX_UCX_CPU_SLOT_TRACE");
      std::string_view v(raw ? raw : "");
      constexpr std::string_view ws{" \t\r\n\v\f"};
      auto pos = v.find_first_not_of(ws);
      return pos != v.npos &&
          v.substr(pos, v.find_last_not_of(ws) - pos + 1) == "1";
    }();
    if (!enabled) {
      return false;
    }
    auto dot = task.find('.');
    return dot != task.npos && task.substr(dot + 1, wanted.size()) == wanted;
  }
  static int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  void add(Row row) {
    if (rows.size() < 4096) {
      rows.push_back(row);
    } else {
      overflow = true;
    }
  }
  // Emit compact, bounded lines at natural EOS, not inside queue locks or
  // per-frame callbacks. Missing EOS, overflow or lost log chunks fail
  // analysis.
  template <typename Emit>
  void finish(uint32_t eos, Emit emit) {
    if (!on || finished) {
      return;
    }
    finished = true;
    std::string line;
    for (const auto& r : rows) {
      if (!line.empty()) {
        line += ';';
      }
      for (size_t i = 0; i < r.size(); ++i) {
        if (i != 0) {
          line += ',';
        }
        line += std::to_string(r[i]);
      }
      if (line.size() >= 1800) {
        emit(line);
        line.clear();
      }
    }
    if (!line.empty()) {
      emit(line);
    }
    emit(
        "END," + std::to_string(eos) + "," + std::to_string(rows.size()) + "," +
        std::to_string(overflow));
  }
  const bool on;

 private:
  std::vector<Row> rows;
  bool overflow{false};
  bool finished{false};
};
} // namespace facebook::velox::ucx_exchange
