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
#include <atomic>
#include <memory>
#include "velox/experimental/ucx-exchange/CpuDirectPool.h"

namespace facebook::velox::ucx_exchange {

inline void cpuCheckRma(ucs_status_t status) {
  if (status != UCS_OK) {
    throw std::runtime_error(
        std::string("CPU RMA: ") + ucs_status_string(status));
  }
}

// One persistent mapping per progress context. Only CPU RX is permitted to
// read this arena remotely. Never map an allocator heap containing other data.
class CpuGetArena {
  struct Mapping {
    std::shared_ptr<ucxx::Context> context;
    std::unique_ptr<uint8_t[], decltype(&std::free)> storage{
        nullptr,
        &std::free};
    ucp_mem_h handle{nullptr};
    std::string key;
    std::shared_ptr<CpuDirectPool> direct;
    // Kept on the mapping, NOT the request: cancelling a RELEASE receive
    // cannot make pages reusable while a reader might still be active.
    std::array<
        std::vector<std::shared_ptr<CpuDirectPool::Page>>,
        CpuGetTicket::kCount>
        pins;
    uint8_t* base() const {
      return direct ? direct->data() : storage.get();
    }

    ~Mapping() {
      if (handle) {
        ucp_mem_unmap(context->getHandle(), handle);
      }
    }
  };

 public:
  explicit CpuGetArena(
      const std::shared_ptr<ucxx::Context>& context,
      std::shared_ptr<CpuDirectPool> pool = nullptr,
      bool writableTarget = false)
      : mapping_(std::make_unique<Mapping>()) {
    auto& m = *mapping_;
    m.context = context;
    m.direct = std::move(pool);
    if (writableTarget) {
      if (!m.direct || m.direct->size() != CpuPutGrant::kReceiveBytes) {
        throw std::invalid_argument("Invalid CPU receive pool");
      }
    } else if (!m.direct) {
      m.storage.reset(
          static_cast<uint8_t*>(std::calloc(1, CpuGetTicket::kArena)));
      if (!m.storage) {
        throw std::bad_alloc();
      }
    } else if (m.direct->size() != cpuDirectLayout().bytes) {
      throw std::invalid_argument("Unexpected CPU direct arena capacity");
    }
    ucp_mem_map_params_t params{};
    params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
        UCP_MEM_MAP_PARAM_FIELD_LENGTH | UCP_MEM_MAP_PARAM_FIELD_PROT |
        UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE;
    params.address = m.base();
    params.length = m.direct ? m.direct->size() : CpuGetTicket::kArena;
    params.memory_type = UCS_MEMORY_TYPE_HOST;
    params.prot = UCP_MEM_MAP_PROT_LOCAL_READ | UCP_MEM_MAP_PROT_LOCAL_WRITE |
        (writableTarget ? UCP_MEM_MAP_PROT_REMOTE_WRITE
                        : UCP_MEM_MAP_PROT_REMOTE_READ);
    ucp_mem_h handle = nullptr;
    cpuCheckRma(ucp_mem_map(context->getHandle(), &params, &handle));
    m.handle = handle;
    void* buffer = nullptr;
    size_t length = 0;
    cpuCheckRma(
        ucp_rkey_pack(context->getHandle(), m.handle, &buffer, &length));
    std::unique_ptr<void, decltype(&ucp_rkey_buffer_release)> packed(
        buffer, &ucp_rkey_buffer_release);
    if (!length || length > CpuGetReady::kMaxKey) {
      throw std::length_error("Invalid CPU packed key size");
    }
    m.key.assign(static_cast<const char*>(buffer), length);
  }

  ~CpuGetArena() {
    if (slots.active()) {
      // Forced teardown is not an RDMA fence. Quarantine this single
      // mapping and its context until process exit, never reuse its bytes.
      (void)mapping_.release();
    }
  }

  uint8_t* data(const CpuGetTicket& ticket) const {
    if (mapping_->direct) {
      throw std::logic_error("Direct GET cannot stage payloads");
    }
    return mapping_->storage.get() + ticket.offset();
  }

  const std::shared_ptr<CpuDirectPool>& pool() const {
    return mapping_->direct;
  }

  // Dispatch owns publication and retirement. Other threads only allocate
  // pages or read atomic statistics.
  void pin(
      const CpuGetTicket& ticket,
      const std::shared_ptr<CpuDirectPool::Page>& page) {
    if (!page || !pool()) {
      throw std::invalid_argument("Missing direct CPU page");
    }
    page->offset(*pool());
    mapping_->pins.at(ticket.slot).push_back(page);
  }

  bool retire(const CpuGetTicket& ticket) {
    std::vector<std::shared_ptr<CpuDirectPool::Page>> detached;
    return slots.retire(
        ticket, [&]() noexcept { detached.swap(mapping_->pins[ticket.slot]); });
  }

  CpuGetReady ready(const CpuGetTicket& ticket) const {
    return {
        ticket,
        ticket.sequence == 0 ? reinterpret_cast<uint64_t>(mapping_->base()) : 0,
        ticket.sequence == 0 ? mapping_->key : std::string{}};
  }

  CpuGetSlots slots;
  std::shared_ptr<CpuGetArena> receive;
  CpuPutGrant grant(
      const CpuGetTicket& source,
      const std::shared_ptr<CpuDirectPool::Page>& page) {
    if (!receive || !page || source.bytes > page->capacity() ||
        !source.valid(source.sequence, source.bytes)) {
      throw std::invalid_argument("Invalid CPU receive lease");
    }
    auto& m = *receive->mapping_;
    CpuPutGrant g;
    g.base = reinterpret_cast<uint64_t>(m.base());
    g.offset = page->offset(*m.direct);
    g.keyBytes = m.key.size();
    std::memcpy(g.key.data(), m.key.data(), g.keyBytes);
    g.key[g.keyBytes] = 0xad;
    auto dst = receive->slots.reserve(source.sequence, source.bytes);
    if (!dst) {
      ++errors;
      throw std::runtime_error("CPU PUT receive slots exhausted");
    }
    receive->pin(*dst, page);
    g.done = {source, *dst};
    g.validate(source);
    return g;
  }
  std::atomic<uint64_t> writes{0}, flushes{0}, grants{0}, done{0};
  // Updated by serialized exchange dispatch, not the progress callbacks.
  std::atomic<uint64_t> published{0}, retired{0}, received{0}, bytes{0},
      errors{0};
  std::atomic<uint64_t> directBytes{0}, stagedBytes{0}, reads{0}, streams{0};

 private:
  std::unique_ptr<Mapping> mapping_;
};

// Unpack on the actual endpoint doing the read. Keep both this object and
// the receive buffer in the UCXX callback context until the GET completes.
class CpuGetRemote {
 public:
  CpuGetRemote(std::shared_ptr<ucxx::Endpoint> ep, const CpuGetReady& first)
      : endpoint_(std::move(ep)),
        base_(first.base),
        extent_(
            first.offsets.empty() ? CpuGetTicket::kArena
                                  : cpuDirectLayout().bytes) {
    if (!base_ || base_ > UINT64_MAX - extent_ || first.key.empty() ||
        first.ticket.sequence) {
      throw std::invalid_argument("Expected first CPU READY with base/key");
    }
    cpuCheckRma(
        ucp_ep_rkey_unpack(endpoint_->getHandle(), first.key.data(), &key_));
  }
  CpuGetRemote(const CpuGetRemote&) = delete;
  CpuGetRemote(
      std::shared_ptr<ucxx::Endpoint> ep,
      const CpuPutGrant& grant,
      const CpuGetTicket& expected)
      : endpoint_(std::move(ep)),
        base_(grant.base),
        extent_(CpuPutGrant::kReceiveBytes),
        put_(true) {
    grant.validate(expected);
    packed_.assign(
        reinterpret_cast<const char*>(grant.key.data()), grant.keyBytes);
    cpuCheckRma(
        ucp_ep_rkey_unpack(endpoint_->getHandle(), packed_.data(), &key_));
  }
  void checkTarget(const CpuPutGrant& grant, const CpuGetTicket& expected)
      const {
    grant.validate(expected);
    if (!put_ || grant.base != base_ || grant.keyBytes != packed_.size() ||
        std::memcmp(packed_.data(), grant.key.data(), packed_.size())) {
      throw std::invalid_argument("CPU PUT target changed within stream");
    }
  }
  auto writeDirect(
      const void* data,
      const CpuPutGrant& grant,
      uint64_t pos,
      uint64_t length) const {
    const auto bytes = grant.done.source.bytes;
    if (!put_ || !data || !length || bytes > CpuGetTicket::kCapacity ||
        grant.offset > extent_ - bytes || pos > bytes || length > bytes - pos) {
      throw std::invalid_argument("CPU PUT outside granted range");
    }
    return endpoint_->memPutBuilder(
        data, length, base_ + grant.offset + pos, key_);
  }
  CpuGetRemote& operator=(const CpuGetRemote&) = delete;
  ~CpuGetRemote() {
    ucp_rkey_destroy(key_);
  }
  // The worker logs also contain transient TCP connection-manager configs.
  // Inspect the established endpoint that delivered the first READY, before
  // issuing a read. An empty device denotes the connection manager, not a
  // network lane. UD keepalive is allowed alongside RC.
  void requireRc() const {
    std::array<ucp_transport_entry_t, 32> entries{};
    ucp_ep_attr_t attr{};
    attr.field_mask = UCP_EP_ATTR_FIELD_TRANSPORTS;
    attr.transports.entries = entries.data();
    attr.transports.entry_size = sizeof(ucp_transport_entry_t);
    attr.transports.num_entries = entries.size();
    auto* handle = endpoint_->getHandle();
    if (!handle) {
      throw std::runtime_error("Closed CPU GET endpoint");
    }
    cpuCheckRma(ucp_ep_query(handle, &attr));
    bool rc = false;
    std::string lanes;
    for (unsigned i = 0; i < attr.transports.num_entries && i < entries.size();
         ++i) {
      auto& e = entries[i];
      const std::string_view tl(e.transport_name ? e.transport_name : "");
      const std::string_view device(e.device_name ? e.device_name : "");
      lanes.append(" ").append(tl).append("/").append(device);
      if (!device.empty() && tl == "rc_mlx5") {
        rc = true;
      } else if (!device.empty() && tl != "ud_mlx5") {
        throw std::runtime_error(
            "Unexpected CPU GET endpoint data transport:" + lanes);
      }
    }
    if (!rc || attr.transports.num_entries >= entries.size()) {
      throw std::runtime_error("Missing native RC GET endpoint:" + lanes);
    }
  }
  auto read(uint8_t* buffer, const CpuGetTicket& ticket) const {
    if (extent_ != CpuGetTicket::kArena ||
        !ticket.valid(ticket.sequence, ticket.bytes)) {
      throw std::invalid_argument("Invalid CPU GET range");
    }
    return endpoint_->memGetBuilder(
        buffer, ticket.bytes, base_ + ticket.offset(), key_);
  }
  auto readDirect(uint8_t* buffer, uint64_t offset, uint64_t bytes) const {
    if (put_ || extent_ == CpuGetTicket::kArena || !bytes ||
        bytes > CpuGetTicket::kCapacity || offset > extent_ - bytes) {
      throw std::invalid_argument("Invalid CPU direct GET range");
    }
    return endpoint_->memGetBuilder(buffer, bytes, base_ + offset, key_);
  }

 private:
  std::shared_ptr<ucxx::Endpoint> endpoint_;
  uint64_t base_;
  const uint64_t extent_;
  ucp_rkey_h key_{nullptr};
  const bool put_{false};
  std::string packed_;
};

} // namespace facebook::velox::ucx_exchange
