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

#include <ucxx/api.h>
#include <ucxx/request_mem_builder.h>
#include <array>
#include <atomic>
#include <memory>
#include <string_view>
#include <unordered_map>
#include "velox/experimental/ucx-exchange/CpuDirectPool.h"
#include "velox/experimental/ucx-exchange/CpuGetProtocol.h"

namespace facebook::velox::ucx_exchange {

inline void cpuCheckRma(ucs_status_t status) {
  if (status != UCS_OK) {
    throw std::runtime_error(
        std::string("CPU RMA: ") + ucs_status_string(status));
  }
}

// Only positively identified native RC endpoints may publish a remote key.
// Unknown, mixed and software transports keep the ordinary tag path.
inline bool cpuNativeRcLanes(
    const ucp_transport_entry_t* entries,
    size_t count) {
  bool rc = false;
  for (size_t i = 0; i < count; ++i) {
    const auto& e = entries[i];
    if (!e.transport_name || !e.device_name)
      return false;
    std::string_view tl(e.transport_name);
    // CM entries do not carry payload, even when TCP establishes RC.
    if (!*e.device_name) {
      if (tl == "tcp" || tl == "rdmacm")
        continue;
      return false;
    }
    if (tl == "rc_mlx5" || tl == "rc_verbs")
      rc = true;
    else if (tl != "ud_mlx5" && tl != "ud_verbs")
      return false;
  }
  return rc;
}
inline bool cpuNativeRc(ucp_ep_h handle) {
  if (!handle)
    return false;
  std::array<ucp_transport_entry_t, 32> entries{};
  ucp_ep_attr_t attr{};
  attr.field_mask = UCP_EP_ATTR_FIELD_TRANSPORTS;
  attr.transports.entries = entries.data();
  attr.transports.entry_size = sizeof(ucp_transport_entry_t);
  attr.transports.num_entries = entries.size();
  if (ucp_ep_query(handle, &attr) != UCS_OK ||
      attr.transports.num_entries >= entries.size())
    return false;
  return cpuNativeRcLanes(entries.data(), attr.transports.num_entries);
}

// A peer that disappears must never cause page reuse while a read is
// possible. Unreleased publications remain pinned in this lane until unmap.
// Exhaustion degrades to tags; it cannot grow the fixed pool.

class CpuGetArena {
  struct Mapping {
    std::shared_ptr<ucxx::Context> context;
    ucp_mem_h handle{nullptr};
    std::string key;
    std::shared_ptr<CpuDirectPool> direct;

    ~Mapping() {
      if (handle) {
        ucp_mem_unmap(context->getHandle(), handle);
      }
    }
  };

 public:
  static std::shared_ptr<CpuGetArena> tryMap(
      const std::shared_ptr<ucxx::Context>& context,
      const std::shared_ptr<CpuDirectPool>& pool,
      bool readable) {
    try {
      return std::make_shared<CpuGetArena>(context, pool, readable);
    } catch (const std::runtime_error&) {
      return nullptr;
    }
  }

  CpuGetArena(
      const std::shared_ptr<ucxx::Context>& context,
      std::shared_ptr<CpuDirectPool> pool,
      bool readable)
      : mapping_(std::make_unique<Mapping>()) {
    auto& m = *mapping_;
    m.context = context;
    m.direct = std::move(pool);
    ucp_mem_map_params_t params{};
    params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
        UCP_MEM_MAP_PARAM_FIELD_LENGTH | UCP_MEM_MAP_PARAM_FIELD_PROT |
        UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE;
    params.address = m.direct->data();
    params.length = m.direct->size();
    params.memory_type = UCS_MEMORY_TYPE_HOST;
    params.prot = UCP_MEM_MAP_PROT_LOCAL_READ | UCP_MEM_MAP_PROT_LOCAL_WRITE |
        (readable ? UCP_MEM_MAP_PROT_REMOTE_READ : 0);
    ucp_mem_h handle = nullptr;
    cpuCheckRma(ucp_mem_map(context->getHandle(), &params, &handle));
    m.handle = handle;
    if (!readable)
      return;
    void* buffer = nullptr;
    size_t length = 0;
    cpuCheckRma(
        ucp_rkey_pack(context->getHandle(), m.handle, &buffer, &length));
    std::unique_ptr<void, decltype(&ucp_rkey_buffer_release)> packed(
        buffer, &ucp_rkey_buffer_release);
    if (!length || length > CpuGetReady::kMaxKey) {
      throw std::runtime_error("Invalid CPU packed key size");
    }
    m.key.assign(static_cast<const char*>(buffer), length);
  }

  using Pages = std::vector<std::shared_ptr<CpuDirectPool::Page>>;
  CpuGetReady publish(
      uint32_t seq,
      uint32_t stream,
      uint64_t bytes,
      Pages pages,
      bool sendKey) {
    auto& m = *mapping_;
    if (m.key.empty() || !bytes || bytes > CpuGetTicket::kCapacity ||
        pages.empty() || pages.size() > CpuGetTicket::kMaxRanges ||
        seq >= CpuGetTicket::kMaxSequence)
      throw std::invalid_argument("Invalid CPU GET publication");
    CpuGetReady desc{
        {seq, stream, 0, bytes, CpuGetTicket::kSeal},
        sendKey ? reinterpret_cast<uint64_t>(m.direct->data()) : 0,
        m.direct->size(),
        sendKey ? m.key : std::string{},
        {}};
    for (auto& page : pages)
      desc.offsets.push_back(page->offset(*m.direct));
    std::lock_guard lock(mutex_);
    if (next_ > INT64_MAX)
      throw std::overflow_error("Exhausted CPU GET generations");
    desc.ticket.generation = next_++;
    pins_.emplace(desc.ticket.generation, std::move(pages));
    return desc;
  }
  bool retire(const CpuGetTicket& expected, const CpuGetTicket& reply) {
    if (!expected.matches(reply))
      return false;
    Pages pages;
    {
      std::lock_guard lock(mutex_);
      auto it = pins_.find(expected.generation);
      if (it == pins_.end())
        return false;
      pages.swap(it->second);
      pins_.erase(it);
    }
    return true;
  }

 private:
  std::mutex mutex_;
  uint64_t next_{1};
  std::unordered_map<uint64_t, Pages> pins_;
  // Unmap before releasing any outstanding pins.
  std::unique_ptr<Mapping> mapping_;
};

class CpuGetRemote {
 public:
  CpuGetRemote(
      std::shared_ptr<ucxx::Endpoint> ep,
      const CpuGetReady& first,
      std::shared_ptr<std::atomic<size_t>> liveKeys)
      : endpoint_(std::move(ep)),
        liveKeys_(std::move(liveKeys)),
        base_(first.base),
        extent_(first.extent) {
    if (!liveKeys_ || !base_ || base_ > UINT64_MAX - extent_ ||
        first.key.empty()) {
      throw std::invalid_argument("Expected first CPU READY with base/key");
    }
    cpuCheckRma(
        ucp_ep_rkey_unpack(endpoint_->getHandle(), first.key.data(), &key_));
    ++*liveKeys_;
  }
  CpuGetRemote(const CpuGetRemote&) = delete;
  CpuGetRemote& operator=(const CpuGetRemote&) = delete;
  ~CpuGetRemote() {
    ucp_rkey_destroy(key_);
    --*liveKeys_;
  }
  uint64_t extent() const {
    return extent_;
  }
  auto readDirect(uint8_t* buffer, uint64_t offset, uint64_t bytes) const {
    if (!bytes || bytes > CpuGetTicket::kCapacity || bytes > extent_ ||
        offset > extent_ - bytes) {
      throw std::invalid_argument("Invalid CPU direct GET range");
    }
    return endpoint_->memGetBuilder(buffer, bytes, base_ + offset, key_);
  }

 private:
  std::shared_ptr<ucxx::Endpoint> endpoint_;
  const std::shared_ptr<std::atomic<size_t>> liveKeys_;
  uint64_t base_;
  const uint64_t extent_;
  ucp_rkey_h key_{nullptr};
};

} // namespace facebook::velox::ucx_exchange
