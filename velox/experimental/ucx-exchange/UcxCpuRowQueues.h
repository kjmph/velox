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

#include <folly/io/IOBuf.h>
#include <folly/stop_watch.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "velox/core/PlanNode.h"
#include "velox/exec/OutputBuffer.h" // for the Stats structure
#include "velox/exec/Task.h"
#include "velox/experimental/ucx-exchange/CpuDirectPool.h"
#include "velox/experimental/ucx-exchange/CpuRowBundleObservation.h"
#include "velox/experimental/ucx-exchange/CpuRowSlotTrace.h"

/// CPU RowVector mirror of UcxQueues.h. Structure intentionally tracks
/// the cudf version closely so future merging/templating is mechanical.
/// Differences vs cudf:
///   - Payload type is std::shared_ptr<UcxCpuRowPayload> (IOBuf chain plus
///     row/byte counters) instead of std::shared_ptr<cudf::packed_columns>.
///   - No GPU stream / RMM concerns.

namespace facebook::velox::ucx_exchange {

/// One serialized RowVector chunk plus enough metadata for the queue to
/// report stats and apply backpressure without walking the IOBuf chain.
///
/// `data` holds the bytes produced by PrestoVectorSerde::flush(); typically
/// a multi-buffer IOBuf chain. `numBytes` is the total chain length cached at
/// enqueue time.
/// `numRows` is the row count of the original RowVector before serialization.
struct UcxCpuRowPayload {
  std::unique_ptr<folly::IOBuf> data;
  int32_t numRows{0};
  int64_t numBytes{0};
  std::unique_ptr<CpuRowBundleObservation> observation;
  // Local only: producer FIFO insertion or receiver metadata observation.
  int64_t slotTraceNs{0};
  int remoteProgressLane{-1};
  // Producer-side only; the IOBuf is a read-only view of the sealed bytes.
  std::shared_ptr<CpuDirectPool::Page> directPage{};
};

/// Callback fired when data becomes available on a destination queue. A
/// nullptr `data` indicates end-of-stream. The CPU-row exchange does not
/// use the cudf `remainingBytes` prefetch contract, so the vector is empty.
using UcxCpuRowDataAvailableCallback = std::function<void(
    std::shared_ptr<UcxCpuRowPayload> data,
    std::vector<int64_t> remainingBytes)>;

struct UcxCpuRowDataAvailable {
  UcxCpuRowDataAvailableCallback callback{nullptr};
  std::shared_ptr<UcxCpuRowPayload> data;
  std::vector<int64_t> remainingBytes;

  void notify() {
    if (callback) {
      callback(std::move(data), std::move(remainingBytes));
    }
  }
};

/// Per-destination FIFO of serialized RowVector chunks for one source
/// task. Producers (UcxCpuRowPartitionedOutput) call enqueueBack;
/// consumers (UcxCpuRowExchangeServer) call getData. Mirrors
/// UcxDestinationQueue.
class UcxCpuRowDestinationQueue {
 public:
  struct Stats {
    void recordEnqueue(const UcxCpuRowPayload* payload);
    void recordDequeue(const UcxCpuRowPayload* payload);

    exec::DestinationBuffer::Stats toOutputBufferStats() const;

    bool finished{false};

    int64_t bytesQueued{0};
    int64_t rowsQueued{0};
    int64_t payloadsQueued{0};

    int64_t bytesSent{0};
    int64_t rowsSent{0};
    int64_t payloadsSent{0};
  };

  /// Enqueues at the back. The data field is `std::shared_ptr` so that
  /// the same payload can be referenced from multiple destination queues
  /// in broadcast mode without copying.
  void enqueueBack(std::shared_ptr<UcxCpuRowPayload> data);

  struct Data {
    std::shared_ptr<UcxCpuRowPayload> data;
    std::vector<int64_t> remainingBytes;
    /// True when the result is delivered synchronously via the return
    /// value rather than the notify callback.
    bool immediate{false};
  };

  /// Pulls the head of the queue. If empty, installs `notify` to fire
  /// when data arrives and returns Data{nullptr, {}, false}.
  [[nodiscard]] Data getData(UcxCpuRowDataAvailableCallback notify);

  /// Drops every queued payload. Used when the query is aborted.
  void deleteResults();

  /// Synchronous, no-callback variant of getData. Returns the head of
  /// the queue if a payload is immediately available; nullptr if the
  /// queue is empty OR the next entry is the end-of-stream marker
  /// (caller must consume the marker via the regular getData path).
  /// Caller must hold the parent UcxCpuRowOutputQueue's mutex.
  std::shared_ptr<UcxCpuRowPayload> tryDequeueLocked(
      std::optional<int64_t> maxBytes = std::nullopt);

  /// Returns and clears the pending notify callback (if any), packaged
  /// alongside the data that should be passed to it.
  UcxCpuRowDataAvailable getAndClearNotify();

  /// Marks this destination as drained; used to populate finishing
  /// stats reported up to the OutputBuffer view.
  void finish();

  Stats stats() const;

  std::string toString();

 private:
  void clearNotify();

  std::deque<std::shared_ptr<UcxCpuRowPayload>> queue_;
  UcxCpuRowDataAvailableCallback notify_{nullptr};
  Stats stats_;
};

/// Top-level queue for one source task. Owns one
/// UcxCpuRowDestinationQueue per partition (or one shared list of
/// destinations for broadcast).
class UcxCpuRowOutputQueue
    : public std::enable_shared_from_this<UcxCpuRowOutputQueue> {
 public:
  UcxCpuRowOutputQueue(
      std::shared_ptr<exec::Task> task,
      uint32_t numDestinations,
      uint32_t numDrivers,
      core::PartitionedOutputNode::Kind kind =
          core::PartitionedOutputNode::Kind::kPartitioned);

  /// Late-initialization variant. Mirrors UcxOutputQueue::initialize:
  /// supports the case where a downstream getData() arrives before the
  /// producing task has registered. The queue manager creates a
  /// placeholder UcxCpuRowOutputQueue, stores the callback, and calls
  /// initialize() once the source task starts.
  bool initialize(
      std::shared_ptr<exec::Task> task,
      uint32_t numDestinations,
      uint32_t numDrivers,
      core::PartitionedOutputNode::Kind kind =
          core::PartitionedOutputNode::Kind::kPartitioned);

  core::PartitionedOutputNode::Kind kind() const {
    return kind_;
  }

  /// Acquire-load read of `initialized_`, paired with the release-store
  /// at the end of initialize(). Lock-free read so other queries can
  /// quickly check whether the queue is ready.
  bool isInitialized() const {
    return initialized_.load(std::memory_order_acquire);
  }

  /// For grouped execution, the producing driver count is finalized
  /// after splits arrive. This lets the queue manager update it.
  void updateNumDrivers(uint32_t newNumDrivers);

  /// Append the payload to `destination`'s FIFO. Caller transfers ownership.
  void enqueue(
      int destination,
      std::unique_ptr<UcxCpuRowPayload> data,
      int32_t numRows);

  /// After a flush, returns true (and populates `future`) if total
  /// queued bytes have crossed the high-water mark and producers should
  /// block until the consumer drains.
  bool checkBlocked(ContinueFuture* future);

  /// Async pop from `destination`. If a payload is available, `notify`
  /// is invoked synchronously (and `getData` returns). Otherwise the
  /// callback is installed and fires when data arrives.
  void getData(int destination, UcxCpuRowDataAvailableCallback notify);

  /// Non-blocking pop from `destination`. Returns the next payload if
  /// one is immediately available; nullptr otherwise. Used for
  /// server-side bundling; after the first chunk arrives via getData()
  /// the server drains additional chunks via tryGetData() until either
  /// the bundle target is hit or the queue is empty. Does NOT register
  /// a notify callback when the queue is empty.
  /// A late-page limit also makes mutex acquisition opportunistic. Leave
  /// the FIFO untouched if contended or if the head exceeds the limit.
  std::shared_ptr<UcxCpuRowPayload> tryGetData(
      int destination,
      std::optional<int64_t> latePageLimit = std::nullopt);

  /// Indicates that one driver finished producing. The queue closes
  /// once all drivers report and all queued data has drained.
  void noMoreData();

  /// Used by broadcast mode to add new destinations after start. New
  /// destinations are backfilled with previously-seen broadcast
  /// payloads.
  void updateOutputBuffers(int numBuffers, bool noMoreBuffers);

  bool isFinished();
  bool isFinishedLocked();

  /// Returns the current state of the producing task, or nullopt for a
  /// pre-initialization placeholder. The queue mutex is released before
  /// acquiring the Task mutex.
  std::optional<exec::TaskState> taskState();

  /// Drops all queued payloads for `destination` and makes subsequent
  /// getData() calls return immediately with empty data.
  void deleteResults(int destination);

  /// Wakes up any waiting producers. Used when the task is aborted.
  void terminate();

  std::string toString();

  double getUtilization();

  bool isOverutilized();

  /// Shoehorns UcxCpuRowOutputQueue stats into the standard Velox
  /// OutputBuffer::Stats so the existing Presto stat-reporting plumbing
  /// works without modification.
  exec::OutputBuffer::Stats stats();

 private:
  // Backpressure: UCX drains large bundles, so waking all producers at 90%
  // leaves too little headroom and causes immediate re-blocking. Resume at
  // half full to keep the pipe fed without a producer herd.
  static constexpr int32_t kContinuePct = 50;

  // Called once a real task and its output kind are known (also for
  // placeholders).
  void initializeBufferLimits();

  /// Grows queues_ to numBuffers during construction or while holding mutex_.
  /// For broadcast output, each new destination receives all retained payloads
  /// before a possible end-of-stream marker.
  void addOutputBuffersLocked(int numBuffers);

  void updateStatsWithEnqueuedLocked(int64_t bytes, int64_t rows);
  void updateStatsWithFreedLocked(
      int64_t bytes,
      int64_t numPayloads,
      std::vector<ContinuePromise>& promises);
  void recordDirectHandoffLocked(const UcxCpuRowDataAvailable& notification);
  void acknowledgeDirectHandoffLocked(int64_t bytes, int64_t numPayloads);
  void clearArbitraryBufferLocked(std::vector<ContinuePromise>& promises);
  void maybeUnblockProducersLocked(std::vector<ContinuePromise>& promises);
  void updateTotalQueuedBytesMsLocked();
  int64_t getAverageQueueTimeMsLocked() const;
  int64_t backpressureFanoutLocked() const;
  int64_t highWaterMarkLocked() const;
  int64_t lowWaterMarkLocked() const;

  void noMoreDrivers();
  void checkIfDone(bool oneDriverFinished);

  bool enqueuePartitionedOutputLocked(
      int destination,
      std::shared_ptr<UcxCpuRowPayload> data,
      std::vector<UcxCpuRowDataAvailable>& dataAvailableCbs);

  void enqueueBroadcastOutputLocked(
      std::shared_ptr<UcxCpuRowPayload> data,
      std::vector<UcxCpuRowDataAvailable>& dataAvailableCbs);

  void enqueueArbitraryOutputLocked(
      std::shared_ptr<UcxCpuRowPayload> data,
      std::vector<UcxCpuRowDataAvailable>& dataAvailableCbs);

  std::shared_ptr<exec::Task> task_{nullptr};

  core::PartitionedOutputNode::Kind kind_{
      core::PartitionedOutputNode::Kind::kPartitioned};

  std::atomic<bool> initialized_{false};
  bool slotTrace_{false};

  // For broadcast: payloads kept around so late-arriving destinations
  // can be backfilled. Cleared once noMoreQueues_ is set.
  std::vector<std::shared_ptr<UcxCpuRowPayload>> dataToBroadcast_;

  // For arbitrary: shared pool of payloads that any consumer can pull from.
  std::deque<std::shared_ptr<UcxCpuRowPayload>> arbitraryBuffer_;

  // For arbitrary: round-robin index for distributing payloads to waiting
  // consumers.
  int32_t nextArbitraryLoadIndex_{0};

  uint64_t maxSize_{0};
  uint64_t continueSize_{0};

  uint32_t numDrivers_{0};

  bool noMoreQueues_{false};

  std::mutex mutex_;

  std::vector<std::unique_ptr<UcxCpuRowDestinationQueue>> queues_;
  std::vector<exec::DestinationBuffer::Stats> finishedBufferStats_;

  uint32_t numFinished_{0};

  bool atEnd_ = false;

  std::vector<ContinuePromise> promises_;

  int64_t queuedBytes_{0};
  int64_t queuedPayloads_{0};
  int64_t pendingDirectHandoffBytes_{0};
  int64_t pendingDirectHandoffPayloads_{0};

  int64_t totalBytesSent_{0};
  int64_t totalRowsSent_{0};
  int64_t totalPayloadsSent_{0};

  folly::stop_watch<std::chrono::milliseconds> queueWatch_;
  double totalQueuedBytesMs_{0};
};

} // namespace facebook::velox::ucx_exchange
