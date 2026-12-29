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
#include <boost/crc.hpp>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace facebook::velox::ucx_exchange {

// Optional GET extension within the CPU v2 handshake.
// Select the smaller window, not a deployment-wide assumption about depth.
inline constexpr uint8_t kCpuDirectGetV1 = 0xd1;
inline constexpr size_t kCpuGetPrefix = 2 + sizeof(uint64_t);

// Each receiver allocates its own tag namespace. Never recycle IDs:
// a late message can outlive both the partition and its endpoint. Bit 31
// keeps CPU traffic distinct from the GPU hash-based protocol.
inline uint32_t nextCpuStream() {
  static std::atomic<uint64_t> streams{0};
  const auto id = ++streams;
  if (id > UINT32_MAX) {
    throw std::overflow_error(
        "CPU exchange stream IDs exhausted; restart worker");
  }
  return static_cast<uint32_t>(id);
}

inline uint64_t cpuTag(uint64_t original) {
  return original | 0x80000000ULL;
}

// A tag grant is scoped to one producer stream and one sequence. Unlike
// rendezvous payloads it can be safely declined before any data is posted.
struct CpuTaggedGrant {
  enum : uint8_t { kReceive = 1, kDiscard = 2 };

  static uint64_t tag(uint32_t stream, uint32_t sequence) {
    if (!stream || sequence >= 0x00ffffff) {
      throw std::invalid_argument("Invalid CPU tagged grant");
    }
    return cpuTag((uint64_t{stream} << 32) | 0x0c000000ULL | sequence);
  }
};

inline uint64_t nextCpuGetCookie(uint64_t workerId) {
  static std::atomic<uint64_t> counter{0};
  uint64_t cookie;
  do {
    cookie = (workerId ^ ++counter) & INT64_MAX;
  } while (!cookie);
  return cookie;
}

struct CpuGetTicket {
  uint32_t sequence{0};
  uint32_t stream{0};
  uint64_t generation{0};
  uint64_t bytes{0};
  uint64_t seal{0};

  static constexpr uint64_t kSeal = 0x4350554745543031ULL;
  static constexpr uint64_t kCapacity = 64ULL << 20;
  static constexpr uint32_t kMaxSequence = 0x00ffffff;
  static constexpr size_t kMaxRanges = 256;
  bool matches(const CpuGetTicket& reply) const {
    return generation && seal == kSeal && reply.seal == seal &&
        stream == reply.stream && generation == reply.generation &&
        bytes == reply.bytes && sequence == reply.sequence;
  }
  uint64_t tag() const {
    return cpuTag((uint64_t{stream} << 32) | 0x0a000000ULL | sequence);
  }
};
static_assert(sizeof(CpuGetTicket) == 32);

// In GET mode remainingBytes carries this bounded extension. An empty
// extension still describes ordinary tagged data. There is exactly one
// range for each serialized page; only the first READY carries the rkey.
struct CpuGetReady {
  static constexpr size_t kMaxKey = 8192;
  CpuGetTicket ticket;
  uint64_t base;
  uint64_t extent;
  std::string key;
  std::vector<int64_t> offsets;
  // Check the opaque key and ranges before passing them to UCX. This
  // catches stale or corrupt descriptors, it is not peer authentication.
  static int64_t checksum(const std::vector<int64_t>& w, size_t count) {
    boost::crc_32_type crc;
    crc.process_bytes(w.data(), count * sizeof(int64_t));
    return (int64_t{1} << 32) | crc.checksum();
  }
  std::vector<int64_t> encode(uint64_t cookie) const {
    if (!cookie || cookie > INT64_MAX || ticket.seal != CpuGetTicket::kSeal ||
        key.size() > kMaxKey || base > INT64_MAX ||
        offsets.size() > CpuGetTicket::kMaxRanges) {
      throw std::invalid_argument("Invalid CPU GET descriptor");
    }
    std::vector<int64_t> w{
        static_cast<int64_t>(cookie),
        ticket.sequence,
        ticket.stream,
        static_cast<int64_t>(ticket.generation),
        static_cast<int64_t>(ticket.bytes),
        static_cast<int64_t>(base),
        static_cast<int64_t>(extent),
        static_cast<int64_t>(key.size())};
    if (!key.empty()) {
      w.resize(8 + (key.size() + 7) / 8);
      std::memcpy(w.data() + 8, key.data(), key.size());
    }
    w.insert(w.end(), offsets.begin(), offsets.end());
    // A nonzero terminator also catches a short tag receive into a zeroed
    // buffer.
    w.push_back(checksum(w, w.size()));
    return w;
  }

  static CpuGetReady decode(
      const std::vector<int64_t>& w,
      uint32_t seq,
      uint32_t stream,
      int64_t bytes,
      const std::vector<int64_t>& sizes,
      uint64_t knownExtent,
      uint64_t cookie) {
    if (w.size() < 9 || !cookie || w[0] != static_cast<int64_t>(cookie) ||
        w.back() != checksum(w, w.size() - 1) || w[1] != seq ||
        seq >= CpuGetTicket::kMaxSequence || w[2] != stream || w[3] <= 0 ||
        bytes <= 0 || bytes > static_cast<int64_t>(CpuGetTicket::kCapacity) ||
        w[4] != bytes || w[5] < 0 || w[6] <= 0 || w[6] > (1LL << 36) ||
        w[7] < 0 || w[7] > static_cast<int64_t>(kMaxKey) || sizes.empty() ||
        sizes.size() > CpuGetTicket::kMaxRanges ||
        w.size() != 9 + (static_cast<size_t>(w[7]) + 7) / 8 + sizes.size() ||
        (knownExtent
             ? (w[5] || w[7] || knownExtent != static_cast<uint64_t>(w[6]))
             : (!w[5] || !w[7]))) {
      throw std::invalid_argument("Malformed CPU GET descriptor");
    }
    auto pos = w.end() - 1 - sizes.size();
    int64_t left = bytes;
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (sizes[i] <= 0 || sizes[i] > left || pos[i] < 0 ||
          pos[i] > w[6] - sizes[i]) {
        throw std::invalid_argument("Invalid CPU GET range");
      }
      left -= sizes[i];
    }
    if (left)
      throw std::invalid_argument("Incomplete CPU GET ranges");
    return {
        {seq,
         stream,
         static_cast<uint64_t>(w[3]),
         static_cast<uint64_t>(bytes),
         CpuGetTicket::kSeal},
        static_cast<uint64_t>(w[5]),
        static_cast<uint64_t>(w[6]),
        std::string(
            reinterpret_cast<const char*>(w.data() + 8),
            static_cast<size_t>(w[7])),
        {pos, w.end() - 1}};
  }
};
} // namespace facebook::velox::ucx_exchange
