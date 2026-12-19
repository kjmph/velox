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

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::ucx_exchange {

// Only affects cross-host CPU streams. v1 uses pull depth four and reserves
// separate handshake bytes outside the existing 0..5 FETCH encodings.
enum class CpuGetMode : uint8_t {
  Off = 0,
  RegisteredTag = 1,
  Get = 2,
  Direct = 3,
  ReceiveGet = 4,
  Put = 5
};

inline bool cpuReceiveArena(CpuGetMode mode) {
  return mode == CpuGetMode::ReceiveGet || mode == CpuGetMode::Put;
}

inline bool cpuDirectPages(CpuGetMode mode) {
  return mode == CpuGetMode::Direct || cpuReceiveArena(mode);
}

inline bool cpuReadsRemote(CpuGetMode mode) {
  return mode == CpuGetMode::Get || mode == CpuGetMode::Direct ||
      mode == CpuGetMode::ReceiveGet;
}

inline bool cpuPublishesReady(CpuGetMode mode) {
  return cpuReadsRemote(mode) || mode == CpuGetMode::Put;
}

inline CpuGetMode cpuGetMode() {
  static const auto mode = [] {
    const auto* raw = std::getenv("VELOX_UCX_CPU_REMOTE_V1");
    if (!raw) {
      return CpuGetMode::Off;
    }
    std::string_view text(raw);
    constexpr auto ws = " \t\r\n\v\f";
    const auto i = text.find_first_not_of(ws);
    if (i != text.npos) {
      text = text.substr(i, text.find_last_not_of(ws) - i + 1);
    }
    if (text == "tag") {
      return CpuGetMode::Off;
    }
    if (text == "mapped") {
      return CpuGetMode::RegisteredTag;
    }
    if (text == "get") {
      return CpuGetMode::Get;
    }
    if (text == "direct") {
      return CpuGetMode::Direct;
    }
    if (text == "rxget") {
      return CpuGetMode::ReceiveGet;
    }
    if (text == "put") {
      return CpuGetMode::Put;
    }
    throw std::invalid_argument(
        "Expected CPU remote mode tag, mapped, get, direct, rxget or put");
  }();
  return mode;
}

// Both peers in this experiment are 64-bit, same-endian, same build.
// The release tag selects a stream and sequence; the body also binds it to
// one specific publication. Never accept a short (zero-filled) release.
struct CpuGetTicket {
  uint32_t sequence{0};
  uint32_t slot{0};
  uint64_t generation{0};
  uint64_t bytes{0};
  uint64_t seal{0};

  static constexpr uint64_t kSeal = 0x7652413147455431ULL;
  static constexpr uint64_t kCapacity = 64ULL << 20;
  static constexpr uint32_t kCount = 32;
  static constexpr uint32_t kMaxSequence = 0x00ffffff;
  static constexpr uint64_t kArena = kCount * kCapacity;
  static constexpr size_t kMaxRanges = 256;

  uint64_t offset() const {
    return slot * kCapacity;
  }
  bool valid(uint32_t seq, uint64_t size) const {
    return seal == kSeal && sequence == seq && seq < kMaxSequence &&
        slot < kCount && generation && generation <= INT64_MAX && bytes > 0 &&
        bytes <= kCapacity && bytes == size;
  }
  bool matches(const CpuGetTicket& other) const {
    return other.valid(sequence, bytes) && slot == other.slot &&
        generation == other.generation && seal == kSeal;
  }
  uint64_t tag(uint32_t hash) const {
    return (static_cast<uint64_t>(hash) << 32) | 0x0a000000ULL | sequence;
  }
};
static_assert(sizeof(CpuGetTicket) == 32);

// Direct pages share one pool across all four contexts. Keep the staged
// slot layout fixed. Both peers must echo the same FETCH mode before a
// READY can be used, so the range checks below know the remote extent.
struct CpuDirectLayout {
  uint64_t bytes;
  uint8_t wireMode;
};

inline CpuDirectLayout parseCpuDirectLayout(const char* raw) {
  constexpr std::string_view ws = " \t\r\n\v\f";
  std::string_view s(raw ? raw : "8");
  const auto i = s.find_first_not_of(ws);
  if (i != s.npos) {
    s = s.substr(i, s.find_last_not_of(ws) - i + 1);
  }
  if (s == "8") {
    return {8ULL << 30, 0xa3}; // Original direct handshake.
  }
  if (s == "16") {
    return {16ULL << 30, 0xa4};
  }
  if (s == "32") {
    return {32ULL << 30, 0xa5};
  }
  if (s == "64") {
    return {64ULL << 30, 0xa6};
  }
  throw std::invalid_argument(
      "VELOX_UCX_CPU_DIRECT_POOL_GIB must be 8, 16, 32 or 64");
}

inline const CpuDirectLayout& cpuDirectLayout() {
  static const auto layout =
      parseCpuDirectLayout(std::getenv("VELOX_UCX_CPU_DIRECT_POOL_GIB"));
  return layout;
}

// A fixed pool per progress lane, not per peer or SQL task. Reserve before
// writing and retire only after validated RELEASE (or local tagged completion).
// Exhaustion fails the experiment, never falls back or recycles live bytes.
class CpuGetSlots {
 public:
  std::optional<CpuGetTicket> reserve(uint32_t seq, uint64_t bytes) {
    std::lock_guard<std::mutex> guard(mutex_);
    for (uint32_t i = 0; i < slots_.size(); ++i) {
      if (!slots_[i].generation) {
        CpuGetTicket ticket{seq, i, next_, bytes, CpuGetTicket::kSeal};
        if (!ticket.valid(seq, bytes)) {
          throw std::invalid_argument("Invalid CPU publication");
        }
        ++next_;
        slots_[i] = ticket;
        ++active_;
        return ticket;
      }
    }
    return std::nullopt;
  }
  bool retire(const CpuGetTicket& ticket) {
    return retire(ticket, []() noexcept {});
  }
  // Detach the old generation's ownership before a concurrent reserve can
  // reuse the slot. Destruction of any leases happens outside this lock.
  template <typename Detach>
  bool retire(const CpuGetTicket& ticket, Detach detach) {
    static_assert(noexcept(detach()));
    std::lock_guard<std::mutex> guard(mutex_);
    if (ticket.slot >= slots_.size() || !slots_[ticket.slot].matches(ticket)) {
      return false;
    }
    detach();
    slots_[ticket.slot] = {};
    --active_;
    return true;
  }
  uint32_t active() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return active_;
  }

 private:
  mutable std::mutex mutex_;
  std::array<CpuGetTicket, CpuGetTicket::kCount> slots_{};
  uint64_t next_{1};
  uint32_t active_{0};
};

// The previously empty data-only remainingBytes field carries the descriptor.
// Each stream sends the packed key/base on its first nonempty READY only.
struct CpuGetReady {
  CpuGetTicket ticket;
  uint64_t base{0};
  std::string key;
  // Direct modes only. The matching lengths are the metadata frame sizes.
  std::vector<int64_t> offsets{};

  static constexpr size_t kMaxKey = 8192;
  std::vector<int64_t> encode() const {
    if (key.size() > kMaxKey || base > INT64_MAX) {
      throw std::invalid_argument("Invalid CPU arena address/key size");
    }
    std::vector<int64_t> words{
        static_cast<int64_t>(ticket.seal),
        ticket.sequence,
        ticket.slot,
        static_cast<int64_t>(ticket.generation),
        static_cast<int64_t>(ticket.bytes),
        static_cast<int64_t>(base),
        static_cast<int64_t>(key.size())};
    if (!key.empty()) {
      const auto bytes = static_cast<uint32_t>(key.size());
      words.resize(7 + (bytes + 7) / 8);
      std::memcpy(words.data() + 7, key.data(), bytes);
    }
    if (offsets.size() > CpuGetTicket::kMaxRanges) {
      throw std::length_error("Too many direct CPU ranges");
    }
    words.insert(words.end(), offsets.begin(), offsets.end());
    return words;
  }
  static CpuGetReady decode(
      const std::vector<int64_t>& words,
      uint32_t seq,
      int64_t size,
      const std::vector<int64_t>& lengths = {}) {
    if (words.size() < 7 ||
        words[0] != static_cast<int64_t>(CpuGetTicket::kSeal) ||
        words[1] != seq || seq >= CpuGetTicket::kMaxSequence || words[2] < 0 ||
        words[2] >= CpuGetTicket::kCount || words[3] <= 0 || words[4] != size ||
        size <= 0 || size > static_cast<int64_t>(CpuGetTicket::kCapacity) ||
        words[5] < 0 || words[6] < 0 ||
        words[6] > static_cast<int64_t>(kMaxKey) ||
        lengths.size() > CpuGetTicket::kMaxRanges ||
        words.size() !=
            7 + (static_cast<size_t>(words[6]) + 7) / 8 + lengths.size() ||
        (seq == 0 ? (!words[5] || !words[6]) : (words[5] || words[6]))) {
      throw std::invalid_argument("Malformed CPU READY");
    }
    auto start = words.end() - lengths.size();
    auto left = size;
    for (size_t i = 0; i < lengths.size(); ++i) {
      if (lengths[i] <= 0 || lengths[i] > left || start[i] < 0 ||
          static_cast<uint64_t>(start[i]) >
              cpuDirectLayout().bytes - lengths[i]) {
        throw std::invalid_argument("Invalid direct CPU range");
      }
      left -= lengths[i];
    }
    if (!lengths.empty() && left) {
      throw std::invalid_argument("Incomplete CPU range list");
    }
    return {
        {seq,
         static_cast<uint32_t>(words[2]),
         static_cast<uint64_t>(words[3]),
         static_cast<uint64_t>(size),
         CpuGetTicket::kSeal},
        static_cast<uint64_t>(words[5]),
        std::string(
            reinterpret_cast<const char*>(words.data() + 7),
            static_cast<size_t>(words[6])),
        std::vector<int64_t>(start, words.end())};
  }
};

// A PUT offer carries no producer address/key.
struct CpuPutOffer {
  static std::vector<int64_t> encode(const CpuGetTicket& t) {
    return {
        static_cast<int64_t>(t.seal),
        t.sequence,
        t.slot,
        static_cast<int64_t>(t.generation),
        static_cast<int64_t>(t.bytes)};
  }
  static CpuGetTicket
  decode(const std::vector<int64_t>& w, uint32_t seq, uint64_t bytes) {
    if (w.size() != 5 || w[0] != static_cast<int64_t>(CpuGetTicket::kSeal) ||
        w[1] != seq || w[2] < 0 || w[2] >= CpuGetTicket::kCount || w[3] <= 0 ||
        bytes > CpuGetTicket::kCapacity ||
        w[4] != static_cast<int64_t>(bytes)) {
      throw std::invalid_argument("Malformed CPU PUT offer");
    }
    CpuGetTicket t{
        seq,
        static_cast<uint32_t>(w[2]),
        static_cast<uint64_t>(w[3]),
        bytes,
        CpuGetTicket::kSeal};
    if (!t.valid(seq, bytes)) {
      throw std::invalid_argument("Invalid CPU PUT sequence or length");
    }
    return t;
  }
};
struct CpuPutDone {
  CpuGetTicket source;
  CpuGetTicket target;
  bool matches(const CpuPutDone& expected) const {
    return expected.source.matches(source) && expected.target.matches(target);
  }
};
static_assert(sizeof(CpuPutDone) == 64);

// Reject truncated grants: require a nonzero trailer in the zeroed receive.
struct CpuPutGrant {
  static constexpr uint64_t kReceiveBytes = 8ULL << 30;
  CpuPutDone done;
  uint64_t base{0}, offset{0}, keyBytes{0};
  std::array<uint8_t, CpuGetReady::kMaxKey + 1> key{};
  size_t wireSize() const {
    if (!keyBytes || keyBytes > CpuGetReady::kMaxKey || key[keyBytes] != 0xad) {
      throw std::invalid_argument("Invalid CPU PUT key length or trailer");
    }
    return offsetof(CpuPutGrant, key) + keyBytes + 1;
  }
  void validate(const CpuGetTicket& expected) const {
    wireSize();
    if (!expected.matches(done.source) ||
        !done.target.valid(expected.sequence, expected.bytes) || !base ||
        base > UINT64_MAX - kReceiveBytes ||
        offset > kReceiveBytes - expected.bytes) {
      throw std::invalid_argument("Invalid or stale CPU PUT grant");
    }
  }
};
} // namespace facebook::velox::ucx_exchange
