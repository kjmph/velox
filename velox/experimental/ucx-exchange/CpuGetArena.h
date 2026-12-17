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
#include "velox/experimental/ucx-exchange/CpuGetProtocol.h"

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

    ~Mapping() {
      if (handle) {
        ucp_mem_unmap(context->getHandle(), handle);
      }
    }
  };

 public:
  explicit CpuGetArena(const std::shared_ptr<ucxx::Context>& context)
      : mapping_(std::make_unique<Mapping>()) {
    auto& m = *mapping_;
    m.context = context;
    m.storage.reset(
        static_cast<uint8_t*>(std::calloc(1, CpuGetTicket::kArena)));
    if (!m.storage) {
      throw std::bad_alloc();
    }
    ucp_mem_map_params_t params{};
    params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
        UCP_MEM_MAP_PARAM_FIELD_LENGTH | UCP_MEM_MAP_PARAM_FIELD_PROT |
        UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE;
    params.address = m.storage.get();
    params.length = CpuGetTicket::kArena;
    params.memory_type = UCS_MEMORY_TYPE_HOST;
    params.prot = UCP_MEM_MAP_PROT_LOCAL_READ | UCP_MEM_MAP_PROT_LOCAL_WRITE |
        UCP_MEM_MAP_PROT_REMOTE_READ;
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
    return mapping_->storage.get() + ticket.offset();
  }

  CpuGetReady ready(const CpuGetTicket& ticket) const {
    return {
        ticket,
        ticket.sequence == 0
            ? reinterpret_cast<uint64_t>(mapping_->storage.get())
            : 0,
        ticket.sequence == 0 ? mapping_->key : std::string{}};
  }

  CpuGetSlots slots;
  // Updated by serialized exchange dispatch, not the progress callbacks.
  std::atomic<uint64_t> published{0}, retired{0}, received{0}, bytes{0},
      errors{0};

 private:
  std::unique_ptr<Mapping> mapping_;
};

// Unpack on the actual endpoint doing the read. Keep both this object and
// the receive buffer in the UCXX callback context until the GET completes.
class CpuGetRemote {
 public:
  CpuGetRemote(std::shared_ptr<ucxx::Endpoint> ep, const CpuGetReady& first)
      : endpoint_(std::move(ep)), base_(first.base) {
    if (!base_ || base_ > UINT64_MAX - CpuGetTicket::kArena ||
        first.key.empty() || first.ticket.sequence) {
      throw std::invalid_argument("Expected first CPU READY with base/key");
    }
    cpuCheckRma(
        ucp_ep_rkey_unpack(endpoint_->getHandle(), first.key.data(), &key_));
  }
  CpuGetRemote(const CpuGetRemote&) = delete;
  CpuGetRemote& operator=(const CpuGetRemote&) = delete;
  ~CpuGetRemote() {
    ucp_rkey_destroy(key_);
  }
  auto read(uint8_t* buffer, const CpuGetTicket& ticket) const {
    if (!ticket.valid(ticket.sequence, ticket.bytes)) {
      throw std::invalid_argument("Invalid CPU GET range");
    }
    return endpoint_->memGetBuilder(
        buffer, ticket.bytes, base_ + ticket.offset(), key_);
  }

 private:
  std::shared_ptr<ucxx::Endpoint> endpoint_;
  uint64_t base_;
  ucp_rkey_h key_{nullptr};
};

} // namespace facebook::velox::ucx_exchange
