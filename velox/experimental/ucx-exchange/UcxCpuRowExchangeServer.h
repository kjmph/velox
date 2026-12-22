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

#include <folly/Synchronized.h>
#include <folly/io/IOBuf.h>
#include <ucxx/api.h>
#include <ucxx/utils/ucx.h>
#include <velox/exec/Task.h>
#include <memory>
#include "velox/common/EnumDeclare.h"
#include "velox/experimental/ucx-exchange/CommElement.h"
#include "velox/experimental/ucx-exchange/CpuRowFetch.h"
#include "velox/experimental/ucx-exchange/CpuRowSlotTrace.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include "velox/experimental/ucx-exchange/PartitionKey.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowOutputQueueManager.h"

/// CPU RowVector mirror of UcxExchangeServer. Pulls serialized
/// PrestoVectorSerde payloads (UcxCpuRowPayload) from the producer-side
/// queue and ships them to a UcxCpuRowExchangeSource via UCX.

namespace facebook::velox::ucx_exchange {

class CpuGetRemote;
class CpuSelfStream;

class UcxCpuRowExchangeServer
    : public CommElement,
      public UcxCpuRowExchangeServerLifecycle,
      public std::enable_shared_from_this<UcxCpuRowExchangeServer> {
 public:
  // Public for logging and the VELOX_DEFINE_EMBEDDED_ENUM_NAME names map.
  enum class ServerState : uint32_t {
    Created,
    WaitingForDataEndpointAck,
    ReadyToTransfer,
    WaitingForDataFromQueue,
    DataReady,
    WaitingForSendComplete,
    WaitingForFinalMetadataComplete,
    Done,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(ServerState);

  /// Factory for UcxCpuRowExchangeServer.
  ///   communicator: the shared Communicator instance.
  ///   endpointRef: UCX endpoint for the connected source.
  ///   key: identifies the (taskId, destination) tuple this server feeds.
  static std::shared_ptr<UcxCpuRowExchangeServer> create(
      const std::shared_ptr<Communicator> communicator,
      std::shared_ptr<EndpointRef> endpointRef,
      const PartitionKey& key,
      bool waitForDataEndpointAck = false,
      bool remote = false,
      std::shared_ptr<CpuSelfStream> selfStream = nullptr);

  void process() override;

  bool isCpuRowProducer() const override {
    return true;
  }

  void close() override;

  bool supportsCommunicatorShutdownDrain() const override {
    return true;
  }

  void beginCommunicatorShutdownDrain() override {
    requestAbort();
  }

  void requestAbort() override;

  bool activate() override;

  bool isClosed() const override {
    return closed_.load(std::memory_order_acquire);
  }

  std::string toString();

  const PartitionKey& getPartitionKey() const override {
    return partitionKey_;
  }

  /// Posts the data-endpoint ACK receive before the handshake response is sent.
  void postDataEndpointAckReceive();

  /// Posts the per-partition abort receive before admission. A closing source
  /// can therefore stop this server without closing the shared peer endpoint.
  void postAbortReceive();

 private:
  enum class AdmissionState : uint8_t {
    Pending,
    Accepted,
    Rejected,
  };

  explicit UcxCpuRowExchangeServer(
      const std::shared_ptr<Communicator> communicator,
      std::shared_ptr<EndpointRef> endpointRef,
      const PartitionKey& key,
      bool waitForDataEndpointAck,
      bool remote);

  std::shared_ptr<UcxCpuRowExchangeServer> getSelfPtr();

  /// Sends metadata then payload bytes for one chunk to the source.
  void sendData(std::shared_ptr<UcxCpuRowPayload> firstChunk);

  /// Pulls producer queue data while the bounded UCX send window has room.
  void fillSendWindow();
  void receiveFetch();

  /// Installs one async queue waiter when no payload is immediately available.
  void requestData();

  /// Handles the producer queue callback.
  void onDataAvailable(std::shared_ptr<UcxCpuRowPayload> data);

  /// Sends the end-of-stream metadata record.
  void sendFinalMetadata(int64_t oversizeBytes = 0);

  /// UCX completion handler for the data send.
  void sendComplete(ucs_status_t status, std::shared_ptr<void> arg);
  void putGranted(ucs_status_t status, std::shared_ptr<void> arg);
  void putLocal(ucs_status_t status, std::shared_ptr<void> arg);
  void putFlushed(ucs_status_t status, std::shared_ptr<void> arg);
  std::shared_ptr<CpuGetRemote> putKey_;

  /// UCX completion handler for the final metadata send.
  void finalMetadataComplete(ucs_status_t status);

  /// UCX completion handler for the data-endpoint ACK.
  void onDataEndpointAck(ucs_status_t status, std::shared_ptr<void> arg);

  /// UCX completion handler for the per-partition abort request.
  void onAbortRequest(ucs_status_t status, std::shared_ptr<void> arg);

  /// Stops new queue pulls, drains the one send window, and publishes the
  /// sequenced final metadata marker before closing.
  void processAbort();

  void maybeFinish();

  /// Sequentially-consistent state set.
  void setState(ServerState newState);

  ServerState getState() {
    return state_.load(std::memory_order_seq_cst);
  }

  const PartitionKey partitionKey_;
  // Hash of the partition-key string, used to derive UCX message tags.
  // See UcxExchangeProtocol.h for the tag layout.
  const uint32_t partitionKeyHash_;
  CpuRowSlotTrace slotTrace_{
      CpuRowSlotTrace::stage(partitionKey_.taskId, "4.")};
  uint32_t peakSends_{0};

  std::atomic<ServerState> state_;
  std::atomic<bool> closed_{false};
  std::atomic<bool> abortRequested_{false};
  std::atomic<bool> activated_{false};
  std::atomic<AdmissionState> admissionState_{AdmissionState::Pending};

  uint32_t sequenceNumber_{0};
  uint32_t inFlightSends_{0};
  bool waitingForData_{false};
  bool waitForDataEndpointAck_{false};
  bool dataEndpointAckReceived_{false};
  CpuRowFetchGate fetchGate_;
  const CpuGetMode remoteMode_;
  std::shared_ptr<CpuSelfStream> selfStream_;
  std::vector<std::shared_ptr<ucxx::Request>> releases_;
  int64_t readySinceNs_{0}, grantWaitNs_{0};
  std::shared_ptr<ucxx::Request> fetchReceive_;
  bool hasPendingData_{false};
  bool finalMetadataSent_{false};
  bool finalMetadataCompleted_{false};

  std::shared_ptr<UcxCpuRowPayload> pendingData_;

  // Requests own their callback closures and are kept for the server lifetime.
  // Completion callbacks release their large payload contexts promptly.
  std::vector<std::shared_ptr<ucxx::Request>> metaRequests_;
  std::vector<std::shared_ptr<ucxx::Request>> dataRequests_;
  std::shared_ptr<ucxx::Request> dataEndpointAckRequest_{nullptr};
  std::shared_ptr<ucxx::Request> abortRequest_{nullptr};

  std::shared_ptr<UcxCpuRowOutputQueueManager> queueMgr_;
  // The manager creates early placeholder queues in place and never reuses a
  // removed task ID. Cache the exact queue after the first request instead of
  // rebuilding the task key and taking the manager lock for every page.
  std::shared_ptr<UcxCpuRowOutputQueue> outputQueue_;
};

} // namespace facebook::velox::ucx_exchange
