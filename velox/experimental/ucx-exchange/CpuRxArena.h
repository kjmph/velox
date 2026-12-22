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

#include <ucxx/context.h>
#include <atomic>
#include "velox/experimental/ucx-exchange/CpuDirectPool.h"

namespace facebook::velox::ucx_exchange {

inline bool cpuRxEnabled(
    const char* raw,
    const char* name = "VELOX_UCX_CPU_RX_ARENA") {
  if (!raw) {
    return false;
  }
  constexpr auto ws = " \t\n\r\v\f";
  std::string_view s(raw);
  const auto first = s.find_first_not_of(ws);
  if (first == s.npos || first != s.find_last_not_of(ws) ||
      (s[first] != '0' && s[first] != '1')) {
    throw std::invalid_argument(std::string("Expected ") + name + " 0 or 1");
  }
  return s[first] == '1';
}

// One private pool shared by all lanes; one local-only mapping per context.
// No rkey, no remote grant. UCX looks up ordinary tagRecv and memGet buffers
// via the registration cache. Keep both the mapping and storage alive even
// when the final frame outlives its communicator.
class CpuRxArena : public std::enable_shared_from_this<CpuRxArena> {
  struct Lease {
    std::shared_ptr<CpuRxArena> arena;
    std::shared_ptr<CpuDirectPool::Page> page;
  };

 public:
  CpuRxArena(
      std::shared_ptr<ucxx::Context> context,
      std::shared_ptr<CpuDirectPool> pool)
      : context_(std::move(context)), pool_(std::move(pool)) {
    if (!context_ || !pool_) {
      throw std::invalid_argument("Missing CPU RX context or pool");
    }
    ucp_mem_map_params_t p{};
    p.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
        UCP_MEM_MAP_PARAM_FIELD_LENGTH | UCP_MEM_MAP_PARAM_FIELD_PROT |
        UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE;
    p.address = pool_->data();
    p.length = pool_->size();
    p.memory_type = UCS_MEMORY_TYPE_HOST;
    p.prot = UCP_MEM_MAP_PROT_LOCAL_READ | UCP_MEM_MAP_PROT_LOCAL_WRITE;
    auto status = ucp_mem_map(context_->getHandle(), &p, &handle_);
    if (status != UCS_OK) {
      throw std::runtime_error(
          std::string("CPU RX map: ") + ucs_status_string(status));
    }
    ucp_mem_attr_t attr{};
    attr.field_mask = UCP_MEM_ATTR_FIELD_ADDRESS | UCP_MEM_ATTR_FIELD_LENGTH |
        UCP_MEM_ATTR_FIELD_MEM_TYPE;
    status = ucp_mem_query(handle_, &attr);
    if (status != UCS_OK || attr.address != p.address ||
        attr.length != p.length || attr.mem_type != p.memory_type) {
      ucp_mem_unmap(context_->getHandle(), handle_);
      throw std::runtime_error("CPU RX mapping did not match the host pool");
    }
  }

  ~CpuRxArena() {
    ucp_mem_unmap(context_->getHandle(), handle_);
  }
  CpuRxArena(const CpuRxArena&) = delete;
  CpuRxArena& operator=(const CpuRxArena&) = delete;

  enum class Path { Peer, Self, Get };

  std::shared_ptr<CpuDirectPool::Page> acquire(size_t bytes, Path path) {
    auto page = pool_->reserve(bytes);
    if (!page) {
      // Never block dispatch behind pages owned by the consumer. The caller
      // falls back to normal frame allocation; discard this timing comparison.
      misses.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    auto* ptr = page.get();
    auto lease =
        std::make_shared<Lease>(Lease{shared_from_this(), std::move(page)});
    auto& counter = path == Path::Get ? getBytes
        : path == Path::Self          ? selfBytes
                                      : peerBytes;
    counter.fetch_add(bytes, std::memory_order_relaxed);
    return std::shared_ptr<CpuDirectPool::Page>(lease, ptr);
  }

  // One accounting update per bundle, not per frame or progress poll.
  alignas(128) std::atomic<uint64_t> peerBytes{0};
  std::atomic<uint64_t> selfBytes{0}, getBytes{0}, misses{0};

 private:
  const std::shared_ptr<ucxx::Context> context_;
  const std::shared_ptr<CpuDirectPool> pool_;
  ucp_mem_h handle_{nullptr};
};
} // namespace facebook::velox::ucx_exchange
