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

#include <cudf/contiguous_split.hpp>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "velox/exec/OutputBufferManager.h"
#include "velox/exec/Task.h"
#include "velox/experimental/ucx-exchange/PartitionKey.h"
#include "velox/experimental/ucx-exchange/UcxQueues.h"

namespace facebook::velox::ucx_exchange {

using UcxManagedDataAvailableCallback = std::function<void(
    std::shared_ptr<UcxOutputQueue> outputQueue,
    std::shared_ptr<cudf::packed_columns> data,
    vector_size_t numRows,
    std::vector<int64_t> remainingBytes)>;

/// Minimal lifecycle surface used to stop producer-side GPU exchange sends
/// when their task terminates abnormally. Keeping this independent of UCX
/// endpoints makes admission and task-removal races independently testable.
class UcxExchangeServerLifecycle {
 public:
  virtual ~UcxExchangeServerLifecycle() = default;

  virtual const PartitionKey& getPartitionKey() const = 0;

  /// Requests asynchronous, idempotent shutdown on the communicator thread.
  virtual void requestAbort() = 0;

  /// Enables communicator processing after registry admission. Returns false
  /// if shutdown won the race.
  virtual bool activate() = 0;

  /// Lock-free lifecycle check used to close registration/shutdown races.
  virtual bool isClosed() const = 0;
};

class UcxOutputQueueManager : public exec::OutputBufferManager {
 public:
  enum class ExchangeServerAdmission {
    kAccepted,
    kTaskRemoved,
    kDuplicateServer,
    kServerUnavailable,
  };

  /// Returns the process-wide output queue manager used by producers and
  /// servers.
  static const std::shared_ptr<UcxOutputQueueManager>& getInstanceRef();

  // Public to match DefaultOutputBufferManager and support direct unit tests.
  // Production UcxPartitionedOutput operators require getInstanceRef().
  UcxOutputQueueManager() = default;
  // no copy constructor.
  UcxOutputQueueManager(const UcxOutputQueueManager&) = delete;
  // no copy assignment.
  UcxOutputQueueManager& operator=(const UcxOutputQueueManager&) = delete;

  /// @brief Initializes a task and creates the corresponding output queues that
  /// are associated with this task.
  /// @param task The task.
  /// @param kind The output mode (partitioned, broadcast, etc.)
  /// @param numDestinations The number of queues (destinations or partitions)
  /// associated with this task.
  /// @param numDrivers The number of drivers that contribute data to these
  /// queues. Used to recognize when the queues are complete.
  /// @param transportOptions Opaque per-node transport configuration carried on
  /// the PartitionedOutputNode. Unused: UCX takes its settings from CudfConfig
  /// and the communicator, so there is nothing node-scoped to apply yet.
  void initializeTask(
      std::shared_ptr<exec::Task> task,
      core::PartitionedOutputNode::Kind kind,
      int numDestinations,
      int numDrivers,
      const std::string& transportOptions = "") override;

  /// @brief Updates the number of destination buffers for a task.
  /// For broadcast mode, new destinations are backfilled with previously
  /// broadcast data.
  bool updateOutputBuffers(
      const std::string& taskId,
      int numBuffers,
      bool noMoreBuffers) override;

  /// @brief Enqueues a cudf packed column into the queue.
  /// @param taskId The unique task Id.
  /// @param destination The destination (partition, queue number) into which
  /// the data is queued.
  /// @param txData The data to enqueue.
  /// @param numRows The number of rows in the data. Supplied by the producer
  /// rather than read back from 'txData', which cannot report a row count once
  /// it has no columns.
  /// @param transferReservationBytes Optional producer-owned reservation. Set
  /// to zero at commit or cancellation, before callbacks run. On exception the
  /// producer must release only the remaining value.
  void enqueue(
      std::string_view taskId,
      int destination,
      std::unique_ptr<cudf::packed_columns> txData,
      vector_size_t numRows,
      uint64_t* transferReservationBytes = nullptr);

  /// @brief Checks if the queue for a task is over capacity.
  /// Should be called after enqueueing all partitions for a batch.
  /// @param taskId The unique task Id.
  /// @param future Output parameter - populated with a future if blocked.
  /// @return True if blocked (queue over capacity), false otherwise.
  bool checkBlocked(std::string_view taskId, ContinueFuture* future);

  bool checkTransferCapacity(
      std::string_view taskId,
      int destination,
      int64_t maxBytes,
      ContinueFuture* future);

  bool waitForAnyTransferCapacity(
      std::string_view taskId,
      const std::vector<UcxOutputQueue::TransferCapacityRequest>& requests,
      ContinueFuture* future);

  bool reserveTransferBytes(
      std::string_view taskId,
      int destination,
      int64_t bytes,
      int64_t maxBytes,
      ContinueFuture* future);

  bool reserveFullTransferBytes(
      std::string_view taskId,
      int destination,
      int64_t bytes,
      ContinueFuture* future);

  bool waitForFullTransferCapacity(
      std::string_view taskId,
      int64_t bytes,
      ContinueFuture* future);

  void releaseTransferReservation(
      std::string_view taskId,
      int destination,
      int64_t bytes);

  int64_t transferWindowBytes(
      std::string_view taskId,
      int destination,
      int64_t baseBytes,
      int64_t normalBytes,
      int64_t maxBytes);

  void recordTransferCongestion(
      std::string_view taskId,
      int destination,
      int64_t baseBytes);

  void recordTransferDemand(
      std::string_view taskId,
      int destination,
      int64_t targetBytes,
      int64_t baseBytes,
      int64_t maxBytes);

  void recordFullTransferCongestion(std::string_view taskId);

  void releaseInFlightBytes(
      std::string_view taskId,
      int destination,
      int64_t bytes,
      int64_t numPackedColumns);

  /// @brief Indicates that no more data will be coming for this task.
  void noMoreData(std::string_view taskId);

  /// @returns true if noMoreData has been called and all the accumulated data
  /// have been fetched and acknowledged.
  bool isFinished(std::string_view taskId);

  /// @brief
  void deleteResults(std::string_view taskId, int destination);

  /// @brief Asynchronously returns data through 'notify', immediately if
  /// available. Keeps unpublished readers pending until task initialization or
  /// a buffer update publishes their destination. Published broadcast readers
  /// receive earlier data and the end marker. Invokes 'notify' with nullptr
  /// when the final destination count excludes the reader, results have been
  /// deleted, or the task has terminated. Negative destinations also receive
  /// nullptr.
  /// @param taskId The unique taskId.
  /// @param destination The destination.
  /// @param notify The callback function.
  /// Returns a stable queue reference so the server can finish exact
  /// in-flight accounting after removeTask() removes the manager entry.
  std::shared_ptr<UcxOutputQueue> getData(
      std::string_view taskId,
      int destination,
      UcxDataAvailableCallback notify);

  /// Server-facing variant that supplies the exact stable queue to the
  /// callback, including when getData() invokes the callback synchronously.
  /// This prevents completion accounting from falling through a task-ID
  /// lookup after removeTask() or task-ID reuse.
  std::shared_ptr<UcxOutputQueue> getDataWithQueue(
      std::string_view taskId,
      int destination,
      UcxManagedDataAvailableCallback notify);
  /// Registers a producer-side server for task lifecycle cleanup. Exact
  /// partition keys remain claimed for the task lifetime so sequence zero
  /// cannot be restarted against a partially consumed stream.
  ExchangeServerAdmission registerExchangeServer(
      const std::shared_ptr<UcxExchangeServerLifecycle>& server);

  /// Removes a server from lifecycle tracking. Safe to call repeatedly.
  void unregisterExchangeServer(
      const std::shared_ptr<UcxExchangeServerLifecycle>& server);

  /// Returns true if the given task can use intra-node transfer.
  /// Returns false if the task is not yet initialized (placeholder queue
  /// from early sink connections) or if the task uses broadcast mode
  /// (broadcast shares packed_columns across destinations — the intra-node
  /// source's destructive move would corrupt data for other servers).
  bool canUseIntraNode(std::string_view taskId);

  /// @brief Removes the queue for the given task from the queue manager.
  /// Calls "terminate" on the queue to awake waiting producers.
  void removeTask(const std::string& taskId) override;

  /// @brief Returns the queue statistics of the queue associated with the given
  /// task. Returns nullopt when the specified output queue doesn't exist.
  std::optional<exec::OutputBuffer::Stats> stats(
      const std::string& taskId) override;

  bool updateNumDrivers(const std::string& taskId, uint32_t newNumDrivers)
      override;

  std::optional<double> getUtilization(const std::string& taskId) override;

  std::optional<bool> isOverutilized(const std::string& taskId) override;

  std::string toString(const std::string& taskId) override;

 private:
  // Retrieves the queue for a task if it exists.
  // Returns NULL if task not found.
  std::shared_ptr<UcxOutputQueue> getQueueIfExists(std::string_view taskId);

  // Returns null only for a task known to have been removed; unknown IDs are
  // programming errors.
  std::shared_ptr<UcxOutputQueue> getQueueIfActive(std::string_view taskId);

  // Throws an exception if queue doesn't exist.
  std::shared_ptr<UcxOutputQueue> getQueue(std::string_view taskId);

  enum class TaskRemovalKind {
    kFinished,
    kAborted,
  };

  using ServerWeakPtr = std::weak_ptr<UcxExchangeServerLifecycle>;

  struct State {
    std::unordered_map<std::string, std::shared_ptr<UcxOutputQueue>> queues;
    // UCX tags carry no generation. Task tombstones therefore persist and
    // prevent late handshakes from recreating a zombie placeholder queue.
    std::unordered_map<std::string, TaskRemovalKind> removedTasks;
    // A closed server leaves an empty exact-key claim until task removal. A
    // replacement cannot safely restart sequence zero on the old stream.
    std::map<PartitionKey, ServerWeakPtr> activeServers;
  };

  folly::Synchronized<State, std::mutex> state_;
};

} // namespace facebook::velox::ucx_exchange
