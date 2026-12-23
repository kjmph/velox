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
#include "velox/experimental/ucx-exchange/UcxCpuRowExchange.h"
#include <fmt/format.h>
#include <glog/logging.h>
#include "velox/common/Casts.h"
#include "velox/exec/OperatorUtils.h"

#include <algorithm>
#include <cstdlib>
#include <string_view>

using facebook::velox::exec::PrestoSerializedPage;
using facebook::velox::exec::RemoteConnectorSplit;

namespace facebook::velox::ucx_exchange {

namespace {
// Unset: original path. Explicit 0: unsliced control with the same bundle
// counter as both treatments. Cache and acknowledge once per worker.
vector_size_t configuredMaxOutputRows() {
  static const vector_size_t limit = []() -> vector_size_t {
    const char* raw = std::getenv("VELOX_UCX_CPU_OUTPUT_ROWS");
    if (!raw) {
      return -1;
    }
    std::string_view value(raw);
    constexpr std::string_view whitespace = " \t\n\r\f\v";
    const auto first = value.find_first_not_of(whitespace);
    VELOX_USER_CHECK(first != value.npos, "Empty VELOX_UCX_CPU_OUTPUT_ROWS");
    value = value.substr(first, value.find_last_not_of(whitespace) - first + 1);
    VELOX_USER_CHECK(
        value == "0" || value == "32768" || value == "65536",
        "Expected VELOX_UCX_CPU_OUTPUT_ROWS=0, 32768 or 65536");
    LOG(INFO) << "UCX_CPU_ROW_OUTPUT_LIMIT " << value;
    return value == "0" ? 0 : (value == "32768" ? 32768 : 65536);
  }();
  return limit;
}
} // namespace

UcxCpuRowExchange::UcxCpuRowExchange(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const std::shared_ptr<const core::PlanNode>& planNode,
    std::shared_ptr<UcxCpuRowExchangeClient> exchangeClient,
    std::string_view operatorType)
    : SourceOperator(
          driverCtx,
          planNode->outputType(),
          operatorId,
          planNode->id(),
          operatorType),
      preferredOutputBatchBytes_{
          driverCtx->queryConfig().preferredOutputBatchBytes()},
      serdeOptions_{exec::getVectorSerdeOptions(
          common::stringToCompressionKind(operatorCtx_->driverCtx()
                                              ->queryConfig()
                                              .shuffleCompressionKind()),
          // The CPU UCX exchange currently sends Presto-serde pages.
          // Keep the receive side aligned with the producer-side check.
          VectorSerde::kindName(VectorSerde::Kind::kPresto),
          /*minCompressionRatio=*/std::nullopt,
          operatorCtx_->driverCtx()
              ->queryConfig()
              .minShuffleCompressionPageSizeBytes())},
      driverId_{driverCtx->driverId},
      maxOutputRows_{configuredMaxOutputRows()} {
  VELOX_CHECK_NOT_NULL(exchangeClient, "CPU UCX requires a Task-owned client");
  exchangeClient_ = std::move(exchangeClient);
  // Task forwards remote producers to the shared client. One operator per
  // pipeline still consumes splits for accounting.
  processSplits_ = exchangeClient_->claimSplitProcessor();
}

UcxCpuRowExchange::~UcxCpuRowExchange() {
  close();
}

void UcxCpuRowExchange::getSplits(ContinueFuture* future) {
  if (!processSplits_) {
    return;
  }
  if (noMoreSplits_) {
    return;
  }
  for (;;) {
    exec::Split split;
    auto reason = operatorCtx_->task()->getSplitOrFuture(
        operatorCtx_->driverCtx()->driverId,
        operatorCtx_->driverCtx()->splitGroupId,
        planNodeId(),
        /*maxPreloadSplits=*/0,
        /*preload=*/nullptr,
        split,
        *future);
    if (reason != BlockingReason::kNotBlocked) {
      return;
    }

    if (split.hasConnectorSplit()) {
      auto remoteSplit =
          std::dynamic_pointer_cast<RemoteConnectorSplit>(split.connectorSplit);
      VELOX_CHECK_NOT_NULL(remoteSplit, "Wrong type of split");
      ++stats_.wlock()->numSplits;
      continue;
    }

    noMoreSplits_ = true;
    return;
  }
}

BlockingReason UcxCpuRowExchange::isBlocked(ContinueFuture* future) {
  if (slices_.pending() || currentReceived_ || atEnd_) {
    return BlockingReason::kNotBlocked;
  }

  if (!splitFuture_.valid()) {
    getSplits(&splitFuture_);
  }

  ContinueFuture dataFuture = ContinueFuture::makeEmpty();
  currentReceived_ = exchangeClient_->next(driverId_, &atEnd_, &dataFuture);
  if (currentReceived_ || atEnd_) {
    // A single split processor owns the receipt for this shared queue.
    // Snapshot at EOF; never hold the queue and stats locks together.
    if (atEnd_ && processSplits_ && !cpuRowFetchWindow().from.empty()) {
      const auto budget = [&] {
        const auto& queue = exchangeClient_->queue();
        std::lock_guard<std::mutex> l(queue->mutex());
        return queue->fetchBudget;
      }();
      auto s = stats_.wlock();
      using Unit = RuntimeCounter::Unit;
      auto add = [&](const char* name, int64_t value, Unit unit) {
        s->addRuntimeStat(name, RuntimeCounter(value, unit));
      };
      add("veraFetchSelected", budget.selected, Unit::kNone);
      add("veraFetchLimit", budget.limit, Unit::kBytes);
      add("veraFetchCountHigh", budget.marks.high, Unit::kNone);
      add("veraFetchCountLow", budget.marks.low, Unit::kNone);
      add("veraFetchPeak", budget.peak, Unit::kBytes);
      add("veraFetchQueuedPeak", budget.peakQueued, Unit::kBytes);
      add("veraFetchBundlePeak", budget.peakBundles, Unit::kNone);
      add("veraFetchByteParks", budget.byteWait.parks, Unit::kNone);
      add("veraFetchByteWait", budget.byteWait.nanos, Unit::kNanos);
      add("veraFetchCountParks", budget.countWait.parks, Unit::kNone);
      add("veraFetchCountWait", budget.countWait.nanos, Unit::kNanos);
    }
    if (atEnd_ && !noMoreSplits_) {
      // Task records the final split before signaling the client. Drain the
      // remaining bookkeeping splits before reporting completion.
      splitFuture_ = ContinueFuture::makeEmpty();
      getSplits(&splitFuture_);
    }
    if (atEnd_ && noMoreSplits_) {
      operatorCtx_->task()->splitsFinished(
          planNodeId(), *operatorCtx_->driverCtx());
    }
    return BlockingReason::kNotBlocked;
  }

  if (splitFuture_.valid()) {
    std::vector<ContinueFuture> futures;
    futures.push_back(std::move(splitFuture_));
    futures.push_back(std::move(dataFuture));
    *future = folly::collectAny(futures).unit();
    return BlockingReason::kWaitForSplit;
  }

  *future = std::move(dataFuture);
  return BlockingReason::kWaitForProducer;
}

bool UcxCpuRowExchange::isFinished() {
  return atEnd_ && !currentReceived_ && !slices_.pending();
}

RowVectorPtr UcxCpuRowExchange::getOutput() {
  if (slices_.pending()) {
    return slices_.next();
  }
  if (!currentReceived_) {
    return nullptr;
  }

  // Convert the received chunk into a PrestoSerializedPage on first
  // touch. The page owns the IOBuf chain and `currentStream_` is a view
  // into it; both stay alive until the stream is fully drained, which
  // may take many getOutput() calls when the bundle contains many
  // serialized vectors.
  if (!currentPage_) {
    if (currentReceived_->observation && planNodeId() == "1837") {
      currentReceived_->observation->firstTouchNs =
          CpuRowBundleObservation::now();
    }
    currentPage_ = std::make_unique<PrestoSerializedPage>(
        std::move(currentReceived_->data),
        /*onDestructionCb=*/nullptr,
        /*numRows=*/std::nullopt);
    currentStream_ = currentPage_->prepareStreamForDeserialize();
    // Charge the page bytes once, when it arrives, regardless of how
    // many getOutput() calls it spans.
    currentPageBytesPending_ = currentPage_->size();
  }

  auto* serde =
      getNamedVectorSerde(VectorSerde::kindName(VectorSerde::Kind::kPresto));

  // Cap per-call output at ~preferredOutputBatchBytes worth of rows.
  // Mirrors standard Velox Exchange::getOutputFromColumnarPages: a
  // 64 MB UCX bundle can hold hundreds of thousands of rows, and
  // returning all of them as one RowVector causes downstream operators
  // to thrash on cache and lose pipelining benefits. The first call
  // uses kInitialOutputRows; subsequent calls use the running estimate.
  const auto numRows = estimatedRowSize_.has_value()
      ? std::max(
            (preferredOutputBatchBytes_ / estimatedRowSize_.value()),
            static_cast<uint64_t>(kInitialOutputRows))
      : static_cast<uint64_t>(kInitialOutputRows);

  vector_size_t resultOffset = 0;
  while (!currentStream_->atEnd() &&
         resultOffset < static_cast<vector_size_t>(numRows)) {
    serde->deserialize(
        currentStream_.get(),
        pool(),
        outputType_,
        &result_,
        resultOffset,
        serdeOptions_.get());
    resultOffset = result_->size();
  }

  RowVectorPtr out;
  std::swap(out, result_);
  VELOX_CHECK_NOT_NULL(out, "Deserialize must produce a result");
  if (currentReceived_->observation &&
      currentReceived_->observation->firstTouchNs && out->size() > 0) {
    // Sample immediately after the first nonempty vector, before publishing
    // stats. Move out the marker: later vectors from this bundle must not
    // count.
    const auto first = CpuRowBundleObservation::now();
    auto t = std::move(currentReceived_->observation);
    const auto bytes = currentReceived_->numBytes;
    const auto prefix =
        fmt::format("veraBundleV1.{}.{}.", t->peer, t->sizeBin(bytes));
    auto s = stats_.wlock();
    using Unit = RuntimeCounter::Unit;
    auto add = [&](const char* name, int64_t value, Unit unit) {
      s->addRuntimeStat(prefix + name, RuntimeCounter(value, unit));
    };
    add("bytes", bytes, Unit::kBytes);
    add("frames", t->frames, Unit::kNone);
    add("metaToPost", t->postNs - t->metadataNs, Unit::kNanos);
    add("postToLast", t->lastFrameNs - t->postNs, Unit::kNanos);
    add("metaToLast", t->lastFrameNs - t->metadataNs, Unit::kNanos);
    add("lastToTouch", t->firstTouchNs - t->lastFrameNs, Unit::kNanos);
    add("touchToFirst", first - t->firstTouchNs, Unit::kNanos);
    add("lastToFirst", first - t->lastFrameNs, Unit::kNanos);
    const auto& h = t->handoff;
    if (h.enqueueNs) {
      // Classification belongs to this enqueue, not to the driver that later
      // took the payload. Selecting a promise is not an OS thread wakeup.
      const auto key = fmt::format(
          "veraHandoffV1.{}.{}.{}.",
          t->peer,
          h.waiters == 0 ? "noWaiter" : (h.selected == 0 ? "noWake" : "wake"),
          h.queuedBefore == 0 ? "empty" : "buffered");
      const auto put = [&](const char* name, int64_t value, Unit unit) {
        s->addRuntimeStat(key + name, RuntimeCounter(value, unit));
      };
      put("bytes", bytes, Unit::kBytes);
      put("consumers", h.consumers, Unit::kNone);
      put("waiters", h.waiters, Unit::kNone);
      put("selected", h.selected, Unit::kNone);
      put("queuedBefore", h.queuedBefore, Unit::kNone);
      put("frameToEnqueue", h.enqueueNs - t->lastFrameNs, Unit::kNanos);
      put("enqueueToDequeue", h.dequeueNs - h.enqueueNs, Unit::kNanos);
      put("dequeueToTouch", t->firstTouchNs - h.dequeueNs, Unit::kNanos);
      put("inQueueOver1ms", h.dequeueNs - h.enqueueNs > 1000000, Unit::kNone);
    }
  }

  // Update the running row-size estimate so subsequent batches size
  // correctly relative to preferredOutputBatchBytes.
  estimatedRowSize_ = std::max<uint64_t>(
      out->estimateFlatSize() / std::max<vector_size_t>(out->size(), 1),
      estimatedRowSize_.value_or(1));

  // Charge the bundle's bytes to stats only once, on the call that
  // first touches it. Later calls drain more rows from the same bundle
  // for free.
  const uint64_t bytesToCharge = currentPageBytesPending_;
  if (bytesToCharge && currentReceived_->remoteProgressLane >= 0) {
    stats_.wlock()->addRuntimeStat(
        fmt::format(
            "veraProgressLane{}Bytes", currentReceived_->remoteProgressLane),
        RuntimeCounter(bytesToCharge, RuntimeCounter::Unit::kBytes));
  }
  currentPageBytesPending_ = 0;

  // If the stream is exhausted, drop the bundle so isBlocked() can pull
  // the next chunk. Otherwise keep state for the next call to resume
  // where we left off.
  if (currentStream_->atEnd()) {
    currentStream_.reset();
    currentPage_.reset();
    currentReceived_.reset();
  }

  if (bytesToCharge > 0) {
    recordInputStats(bytesToCharge, out);
  } else {
    auto lockedStats = stats_.wlock();
    lockedStats->rawInputPositions += out->size();
    lockedStats->addInputVector(out->estimateFlatSize(), out->size());
  }
  // Keep the original deserialize loop, row-size estimate and input counters.
  // Driver counts output vectors separately, once for each returned slice.
  return slices_.start(std::move(out), maxOutputRows_);
}

void UcxCpuRowExchange::recordInputStats(
    uint64_t rawInputBytes,
    const RowVectorPtr& result) {
  auto lockedStats = stats_.wlock();
  if (maxOutputRows_ >= 0) {
    // Called exactly once per nonempty received bundle, not per slice.
    lockedStats->addRuntimeStat(
        "veraVectorBundles", RuntimeCounter(1, RuntimeCounter::Unit::kNone));
  }
  lockedStats->rawInputBytes += rawInputBytes;
  lockedStats->rawInputPositions += result->size();
  lockedStats->addInputVector(result->estimateFlatSize(), result->size());
}

void UcxCpuRowExchange::close() {
  if (closed_) {
    return;
  }
  closed_ = true;
  slices_.clear();
  SourceOperator::close();
  currentStream_.reset();
  currentPage_.reset();
  currentReceived_.reset();
  // Task owns this shared client and closes it on task termination. An
  // individual driver must not close the client used by sibling drivers.
  exchangeClient_ = nullptr;
}

} // namespace facebook::velox::ucx_exchange
