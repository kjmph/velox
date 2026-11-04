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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/buffer/Buffer.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/common/process/StackTrace.h"
#include "velox/vector/TypeAliases.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_stream.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/traits.hpp>

#include <exception>

namespace facebook::velox::cudf_velox {
namespace {

// Rebinds every buffer in 'table' to 'stream' for deallocation.
void rebindTable(std::unique_ptr<cudf::table>& table, cuda::stream_ref stream) {
  auto columns = table->release();
  for (auto& column : columns) {
    column = cudf::rebind_stream(std::move(*column), stream);
  }
  table = std::make_unique<cudf::table>(std::move(columns));
}

uint64_t estimateColumnSize(cudf::column_view column) {
  uint64_t bytes = 0;
  if (cudf::is_fixed_width(column.type())) {
    bytes +=
        static_cast<uint64_t>(column.size()) * cudf::size_of(column.type());
  }
  if (column.nullable()) {
    bytes += cudf::bitmask_allocation_size_bytes(column.size());
  }
  for (auto child = column.child_begin(); child != column.child_end();
       ++child) {
    bytes += estimateColumnSize(*child);
  }
  return bytes;
}

uint64_t estimateTableSize(cudf::table_view table) {
  uint64_t totalBytes = 0;
  for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
    totalBytes += estimateColumnSize(table.column(i));
  }
  return totalBytes;
}

void logDefaultStreamIfNeeded(
    cuda::stream_ref stream,
    const char* constructorName) {
  if (stream != cuda::stream_ref{cudaStream_t{cudaStreamDefault}}) {
    return;
  }
  LOG(WARNING) << constructorName
               << " constructed with default CUDA stream. Backtrace:\n"
               << process::StackTrace().toString();
}

// Returns false once release() has taken the storage.
template <typename TableStorage>
bool hasStorage(const TableStorage& storage) {
  return std::visit(
      [](const auto& table) { return table != nullptr; }, storage);
}

} // namespace

CudfVector::CudfVector(
    velox::memory::MemoryPool* pool,
    TypePtr type,
    vector_size_t size,
    std::unique_ptr<cudf::table>&& table,
    cuda::stream_ref stream)
    : RowVector(
          pool,
          std::move(type),
          BufferPtr(nullptr),
          size,
          std::vector<VectorPtr>(),
          std::nullopt),
      tableStorage_{std::move(table)},
      stream_{stream} {
  logDefaultStreamIfNeeded(stream_, "CudfVector(table)");
  auto& tablePtr = std::get<std::unique_ptr<cudf::table>>(tableStorage_);
  rebindTable(tablePtr, stream_);
  tabView_ = tablePtr->view();
  flatSize_ = estimateTableSize(tabView_);
}

CudfVector::CudfVector(
    velox::memory::MemoryPool* pool,
    TypePtr type,
    vector_size_t size,
    std::unique_ptr<cudf::packed_table>&& packedTable,
    cuda::stream_ref stream,
    ReleaseCallback releaseCallback)
    : RowVector(
          pool,
          std::move(type),
          BufferPtr(nullptr),
          size,
          std::vector<VectorPtr>(),
          std::nullopt),
      tableStorage_{std::move(packedTable)},
      stream_{stream},
      releaseCallback_{std::move(releaseCallback)} {
  logDefaultStreamIfNeeded(stream_, "CudfVector(packed_table)");
  auto& packedPtr =
      std::get<std::unique_ptr<cudf::packed_table>>(tableStorage_);
  packedPtr->data.gpu_data->set_stream(stream_);
  tabView_ = packedPtr->table;
  // For packed table, flatSize is the size of the GPU data buffer
  flatSize_ = packedPtr->data.gpu_data->size();
}

cudf::table_view CudfVector::getTableView() const {
  VELOX_CHECK(hasStorage(tableStorage_), "CudfVector was already released");
  return tabView_;
}

CudfVector::CudfVector(
    velox::memory::MemoryPool* pool,
    TypePtr type,
    vector_size_t size,
    cudf::table_view tableView,
    ViewOwner owner,
    cuda::stream_ref stream,
    std::optional<uint64_t> flatSize)
    : RowVector(
          pool,
          std::move(type),
          BufferPtr(nullptr),
          size,
          std::vector<VectorPtr>(),
          std::nullopt),
      tableStorage_{std::move(owner)},
      tabView_{tableView},
      stream_{stream},
      flatSize_{
          flatSize.has_value() ? flatSize.value()
                               : estimateTableSize(tableView)} {
  VELOX_CHECK_NOT_NULL(std::get<ViewOwner>(tableStorage_));
  VELOX_CHECK_EQ(tabView_.num_rows(), size);
}

CudfVector::CudfVector(
    velox::memory::MemoryPool* pool,
    TypePtr type,
    vector_size_t size,
    cudf::table_view tableView,
    std::shared_ptr<cudf::table> owner,
    cuda::stream_ref stream,
    uint64_t flatSize)
    : CudfVector(
          pool,
          std::move(type),
          size,
          tableView,
          ViewOwner{std::move(owner)},
          stream,
          flatSize) {}

CudfVector::~CudfVector() {
  // Release the GPU allocation first. device_buffer deallocation is ordered on
  // its associated stream; runReleaseCallback() synchronizes that stream before
  // reporting the bytes as available to exchange flow control.
  if (auto* packedPtr =
          std::get_if<std::unique_ptr<cudf::packed_table>>(&tableStorage_);
      packedPtr && *packedPtr) {
    // The logical stream can differ from the original packing stream even if
    // the vector is dropped before its first rebindStream().
    (*packedPtr)->data.gpu_data->set_stream(stream_);
    packedPtr->reset();
  }
  runReleaseCallback();
}

void CudfVector::runReleaseCallback(
    bool synchronizeStream,
    std::exception_ptr synchronizeError) noexcept {
  ReleaseCallback callback;
  callback.swap(releaseCallback_);
  if (!callback) {
    return;
  }

  // rebindStream() may move ownership to a downstream operator's stream. Use
  // stream_ at release time rather than capturing the receive stream when the
  // callback is installed.
  if (synchronizeStream) {
    try {
      stream_.sync();
    } catch (const std::exception& e) {
      synchronizeError = std::current_exception();
      LOG(ERROR) << "Failed to synchronize CudfVector release stream: "
                 << e.what();
    } catch (...) {
      synchronizeError = std::current_exception();
      LOG(ERROR) << "Failed to synchronize CudfVector release stream";
    }
  }

  try {
    callback(std::move(synchronizeError));
  } catch (const std::exception& e) {
    LOG(ERROR) << "CudfVector release callback failed: " << e.what();
  } catch (...) {
    LOG(ERROR) << "CudfVector release callback failed";
  }
}

std::unique_ptr<cudf::table> CudfVector::release() {
  VELOX_CHECK(hasStorage(tableStorage_), "CudfVector was already released");
  if (auto* tablePtr =
          std::get_if<std::unique_ptr<cudf::table>>(&tableStorage_)) {
    flatSize_ = 0;
    return std::move(*tablePtr);
  }
  if (auto* packedPtr =
          std::get_if<std::unique_ptr<cudf::packed_table>>(&tableStorage_)) {
    // Materialize on the same stream that releases the packed allocation.
    auto mr = (*packedPtr)->data.gpu_data->memory_resource();
    (*packedPtr)->data.gpu_data->set_stream(stream_);
    auto materializedTable =
        std::make_unique<cudf::table>(tabView_, stream_, withTempMr(mr));
    // Wait for both the copy and stream-ordered free before returning credit.
    packedPtr->reset();
    flatSize_ = 0;
    try {
      stream_.sync();
    } catch (...) {
      auto error = std::current_exception();
      runReleaseCallback(/*synchronizeStream=*/false, error);
      std::rethrow_exception(error);
    }
    runReleaseCallback(/*synchronizeStream=*/false);
    return materializedTable;
  }

  if (auto* ownerPtr = std::get_if<ViewOwner>(&tableStorage_)) {
    auto materializedTable = std::make_unique<cudf::table>(
        tabView_, stream_, withTempMr(get_output_mr()));
    stream_.sync();
    ownerPtr->reset();
    flatSize_ = 0;
    runReleaseCallback();
    return materializedTable;
  }
  VELOX_UNREACHABLE();
}

bool CudfVector::rebindStream(cuda::stream_ref stream) {
  if (!hasStorage(tableStorage_)) {
    return false;
  }

  if (auto* tablePtr =
          std::get_if<std::unique_ptr<cudf::table>>(&tableStorage_)) {
    // The constructor and every rebind bind the buffers to 'stream_', so they
    // already free on 'stream'.
    if (stream_.get() == stream.get()) {
      return true;
    }

    rebindTable(*tablePtr, stream);
    tabView_ = (*tablePtr)->view();
    stream_ = stream;
    return true;
  }

  if (auto* packedPtr =
          std::get_if<std::unique_ptr<cudf::packed_table>>(&tableStorage_)) {
    if (!*packedPtr) {
      return false;
    }

    (*packedPtr)->data.gpu_data->set_stream(stream);
    stream_ = stream;
    return true;
  }

  if (auto* ownerPtr = std::get_if<ViewOwner>(&tableStorage_)) {
    return *ownerPtr != nullptr && stream_.get() == stream.get();
  }

  return false;
}

uint64_t CudfVector::estimateFlatSize() const {
  return flatSize_;
}

uint64_t CudfVector::retainedSizeImpl(
    uint64_t& /*totalStringBufferSize*/) const {
  return flatSize_;
}

void orderCudfVectorDeallocationsAfterStream(
    std::span<const CudfVectorPtr> vectors,
    cuda::stream_ref stream) {
  // Rebind every input before checking, so a released one does not leave the
  // rest freeing on their producer streams while 'stream' may still read them.
  bool allRebound = true;
  for (const auto& vector : vectors) {
    VELOX_CHECK_NOT_NULL(vector);
    if (vector->hasViewOwner()) {
      // An opaque owner cannot be rebound. Order its original deallocation
      // stream after the last read, without synchronizing the host.
      if (vector->stream().get() != stream.get()) {
        cudf::detail::join_streams(std::span(&stream, 1), vector->stream());
      }
    } else {
      allRebound &= vector->rebindStream(stream);
    }
  }
  VELOX_CHECK(allRebound, "Cannot rebind a released CudfVector");
}

} // namespace facebook::velox::cudf_velox
