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
#include "velox/experimental/ucx-exchange/UcxCpuRowExchangeServer.h"
#include <glog/logging.h>
#if defined(__linux__) && !defined(VELOX_ENABLE_CUDF)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <ucxx/request_flush.h>
#include <ucxx/request_flush_builder.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include "velox/common/EnumDefine.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/CpuGetArena.h"
#include "velox/experimental/ucx-exchange/CpuRowFrameCompletionTracker.h"
#include "velox/experimental/ucx-exchange/CpuRowPayloadCopy.h"
#include "velox/experimental/ucx-exchange/CpuSelfHandoff.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowMetadataMsg.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"

namespace facebook::velox::ucx_exchange {

namespace {
const folly::F14FastMap<UcxCpuRowExchangeServer::ServerState, std::string_view>&
serverStateNames() {
  static const folly::
      F14FastMap<UcxCpuRowExchangeServer::ServerState, std::string_view>
          kNames = {
              {UcxCpuRowExchangeServer::ServerState::Created, "Created"},
              {UcxCpuRowExchangeServer::ServerState::WaitingForDataEndpointAck,
               "WaitingForDataEndpointAck"},
              {UcxCpuRowExchangeServer::ServerState::ReadyToTransfer,
               "ReadyToTransfer"},
              {UcxCpuRowExchangeServer::ServerState::WaitingForDataFromQueue,
               "WaitingForDataFromQueue"},
              {UcxCpuRowExchangeServer::ServerState::DataReady, "DataReady"},
              {UcxCpuRowExchangeServer::ServerState::WaitingForSendComplete,
               "WaitingForSendComplete"},
              {UcxCpuRowExchangeServer::ServerState::
                   WaitingForFinalMetadataComplete,
               "WaitingForFinalMetadataComplete"},
              {UcxCpuRowExchangeServer::ServerState::Done, "Done"},
          };
  return kNames;
}

} // namespace

VELOX_DEFINE_EMBEDDED_ENUM_NAME(
    UcxCpuRowExchangeServer,
    ServerState,
    serverStateNames)

// Decouples ucxx::Request lifetime from buffer lifetime. The Request's
// callbackData is a shared_ptr<context>; the context holds the buffer and the
// completion callback moves it out as soon as DMA completes. The now-empty
// context shell can remain pinned to the longer-lived Request cheaply.
struct CpuRowMetaSendContext {
  std::shared_ptr<uint8_t> metadata;
  CpuRowCallbackOnce callbackOnce;
};

// One on-the-wire frame. Large chunks ship standalone when already
// contiguous enough for UCX to read directly; smaller chunks are packed
// into heap buffers to keep frame count and per-frame UCX overhead bounded.
struct CpuRowSendFrame {
  void* ptr{nullptr};
  size_t len{0};
  std::shared_ptr<UcxCpuRowPayload> standaloneChunk;
  std::shared_ptr<uint8_t> packedBuf;
};

// Shared state across the N per-frame tagSend callbacks of one bundle.
// The indexed tracker counts each frame exactly once and the last unique
// completion invokes sendComplete. `frames` keeps every byte UCX is reading
// from alive across the whole bundle's DMA.
struct CpuRowMultiSendState {
  std::shared_ptr<CpuGetArena> arena;
  CpuGetTicket ticket;
  CpuGetTicket release;
  std::unique_ptr<CpuPutGrant> grant;
  CpuPutDone done;
  std::shared_ptr<CpuGetRemote> writer;
  CpuRowSlotTrace::Row trace{};
  std::vector<CpuRowSendFrame> frames;
  std::unique_ptr<CpuRowFrameCompletionTracker> completion;
};

// Target packed-frame size on the wire. Small chunks are accumulated into a
// coalesced heap buffer of roughly this size. Larger chunks ship standalone
// to avoid copying bytes the producer already serialized contiguously.
constexpr int64_t kFrameTargetBytes = 1L << 20; // 1 MiB
constexpr int64_t kStandaloneFrameMinBytes = 512L << 10; // 512 KiB

// Direct READY: seven words, a padded key on the first grant, and
// (length, offset) for each range. Local tags instead send one length
// per frame. Each short pack precedes a standalone frame or is the tail.
static_assert(kFrameTargetBytes >= kStandaloneFrameMinBytes);
static_assert(
    UcxCpuRowMetadataMsg::kFixedBytes +
        (7 + (CpuGetReady::kMaxKey + 7) / 8 + CpuGetTicket::kMaxRanges) *
            sizeof(WireRemainingElementType) +
        CpuGetTicket::kMaxRanges * sizeof(WireDataSizeType) <=
    UcxCpuRowMetadataMsg::kCompactBytes);
static_assert(
    UcxCpuRowMetadataMsg::kFixedBytes +
        (2 * (CpuRowFetchBudget::kGrant / kStandaloneFrameMinBytes) + 1) *
            sizeof(WireDataSizeType) <=
    UcxCpuRowMetadataMsg::kCompactBytes);

// Bundle target. Multiple small queue chunks are coalesced up to this
// many bytes per UCX send. We drain hard; modern boxes with hundreds
// of GB of RAM can comfortably absorb tens of MB in flight per
// destination, and the per-send overhead (tag-matching, callback
// dispatch, single-threaded Communicator progress) dominates over the
// memory cost. Tail sends (queue contents below this target) ship as
// whatever is queued.
// Diagnostic only: read once per process. The unset path is the original
// 64 MiB target. This is not a strict maximum: the last whole chunk may
// cross the target. No changes to how producers enqueue or are woken.
static int64_t cpuRowBundleTargetBytes() {
  static const int64_t bytes = []() -> int64_t {
    const auto* raw = std::getenv("VELOX_UCX_CPU_BUNDLE_TARGET_MIB");
    if (raw == nullptr) {
      return 64LL << 20;
    }
    std::string_view value(raw);
    constexpr std::string_view kWhitespace{" \t\r\n\v\f"};
    const auto begin = value.find_first_not_of(kWhitespace);
    if (begin != std::string_view::npos) {
      value =
          value.substr(begin, value.find_last_not_of(kWhitespace) - begin + 1);
    }
    VELOX_CHECK(
        value == "8" || value == "64",
        "VELOX_UCX_CPU_BUNDLE_TARGET_MIB must be 8 or 64");
    const int64_t target = (value == "8" ? 8LL : 64LL) << 20;
    LOG(INFO) << "VERA_Q18_CPU_BUNDLE_TARGET_BYTES=" << target;
    return target;
  }();
  return bytes;
}

void UcxCpuRowExchangeServer::setState(ServerState newState) {
  state_.store(newState, std::memory_order_seq_cst);
}

UcxCpuRowExchangeServer::UcxCpuRowExchangeServer(
    const std::shared_ptr<Communicator> communicator,
    std::shared_ptr<EndpointRef> endpointRef,
    const PartitionKey& key,
    bool waitForDataEndpointAck,
    bool remote)
    : CommElement(communicator, endpointRef, true),
      partitionKey_(key),
      partitionKeyHash_(fnv1a_32(partitionKey_.toString())),
      waitForDataEndpointAck_(waitForDataEndpointAck),
      remoteMode_(remote ? cpuGetMode() : CpuGetMode::Off),
      queueMgr_(UcxCpuRowOutputQueueManager::getInstanceRef()) {
  setState(ServerState::Created);
}

// static
std::shared_ptr<UcxCpuRowExchangeServer> UcxCpuRowExchangeServer::create(
    const std::shared_ptr<Communicator> communicator,
    std::shared_ptr<EndpointRef> endpointRef,
    const PartitionKey& key,
    bool waitForDataEndpointAck,
    bool remote,
    std::shared_ptr<CpuSelfStream> selfStream) {
  VELOX_CHECK(
      !selfStream || (!remote && cpuRowFetchMode() == CpuRowFetchMode::Pull));
  auto server =
      std::shared_ptr<UcxCpuRowExchangeServer>(new UcxCpuRowExchangeServer(
          communicator, endpointRef, key, waitForDataEndpointAck, remote));
  server->selfStream_ = std::move(selfStream);
  return server;
}

void UcxCpuRowExchangeServer::process() {
  while (true) {
    drainStateEvents();
    if (abortRequested_.load(std::memory_order_acquire)) {
      processAbort();
      return;
    }
    if (!activated_.load(std::memory_order_acquire)) {
      return;
    }
    if (closed_.load(std::memory_order_acquire)) {
      return;
    }

    switch (state_) {
      case ServerState::Created:
        if (waitForDataEndpointAck_ && !dataEndpointAckReceived_) {
          setState(ServerState::WaitingForDataEndpointAck);
          return;
        }
        setState(ServerState::ReadyToTransfer);
        continue;
      case ServerState::WaitingForDataEndpointAck:
        return;
      case ServerState::ReadyToTransfer:
      case ServerState::WaitingForDataFromQueue:
      case ServerState::DataReady:
      case ServerState::WaitingForSendComplete:
        fillSendWindow();
        if (getState() == ServerState::Done) {
          continue;
        }
        return;
      case ServerState::WaitingForFinalMetadataComplete:
        maybeFinish();
        if (getState() == ServerState::Done) {
          continue;
        }
        return;
      case ServerState::Done:
        close();
        return;
    };
  }
}

bool UcxCpuRowExchangeServer::activate() {
  AdmissionState expected = AdmissionState::Pending;
  if (!admissionState_.compare_exchange_strong(
          expected, AdmissionState::Accepted, std::memory_order_acq_rel)) {
    return false;
  }

  bool expectedActivation = false;
  if (activated_.compare_exchange_strong(
          expectedActivation, true, std::memory_order_acq_rel)) {
    communicator_->addToWorkQueue(getSelfPtr());
  }
  return true;
}

void UcxCpuRowExchangeServer::requestAbort() {
  AdmissionState pending = AdmissionState::Pending;
  admissionState_.compare_exchange_strong(
      pending, AdmissionState::Rejected, std::memory_order_acq_rel);

  bool expected = false;
  if (!abortRequested_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    return;
  }
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxCpuRowExchangeServer::close() {
  std::lock_guard<std::recursive_mutex> processLock(processMutex_);
  AdmissionState pending = AdmissionState::Pending;
  admissionState_.compare_exchange_strong(
      pending, AdmissionState::Rejected, std::memory_order_acq_rel);

  bool expected = false;
  if (!closed_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    return;
  }
  pendingData_.reset();
  hasPendingData_ = false;
  outputQueue_.reset();
  selfStream_.reset();

  if (communicator_) {
    // UCP request cancellation is defined for tag receives, not tag sends.
    // Graceful aborts reach this point only after every payload send completed
    // and the terminal metadata marker was published. Hard-failure cleanup
    // retains any incomplete send request instead of pretending to cancel it.
    for (auto& req : metaRequests_) {
      if (req) {
        communicator_->deferRequestCleanup(std::move(req));
      }
    }
    metaRequests_.clear();
    for (auto& req : dataRequests_) {
      if (req) {
        communicator_->deferRequestCleanup(std::move(req));
      }
    }
    dataRequests_.clear();

    std::vector<std::shared_ptr<ucxx::Request>> receiveRequests;
    // Only RELEASE tag receives are cancellable. Live exports without
    // successful retirements stay quarantined in the lane.
    receiveRequests.swap(releases_);
    if (fetchReceive_) {
      receiveRequests.push_back(std::move(fetchReceive_));
    }
    receiveRequests.reserve(
        (dataEndpointAckRequest_ ? 1 : 0) + (abortRequest_ ? 1 : 0));
    if (dataEndpointAckRequest_) {
      receiveRequests.push_back(std::move(dataEndpointAckRequest_));
    }
    if (abortRequest_) {
      receiveRequests.push_back(std::move(abortRequest_));
    }
    communicator_->deferTagReceiveCancellation(
        std::move(receiveRequests),
        endpointRef_ ? endpointRef_->progressLane : 0);
  }

  auto self = getSelfPtr();
  queueMgr_->unregisterExchangeServer(self);
  if (endpointRef_) {
    auto endpointRef = std::move(endpointRef_);
    endpointRef->removeCommElem(self);
  }
  if (communicator_) {
    communicator_->unregister(std::move(self));
  }
}

std::string UcxCpuRowExchangeServer::toString() {
  std::stringstream out;
  out << "[ExSrv-CPU " << partitionKey_.toString() << " - " << sequenceNumber_
      << "]";
  return out.str();
}

// ------ private methods ---------

std::shared_ptr<UcxCpuRowExchangeServer> UcxCpuRowExchangeServer::getSelfPtr() {
  return shared_from_this();
}

void UcxCpuRowExchangeServer::postDataEndpointAckReceive() {
  if (!waitForDataEndpointAck_ || dataEndpointAckRequest_) {
    return;
  }

  auto ack = std::make_shared<CpuRowHandshakeAckHeader>();
  uint64_t ackTag = getHandshakeAckTag(partitionKeyHash_);

  std::weak_ptr<UcxCpuRowExchangeServer> weak = weak_from_this();
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  dataEndpointAckRequest_ =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              ack.get(), sizeof(*ack), ucxx::Tag{ackTag}, ucxx::TagMaskFull)
          .pythonFuture(false)
          .callbackFunction([weak, callbackOnce](
                                ucs_status_t status,
                                std::shared_ptr<void> arg) {
            if (!callbackOnce->tryClaim()) {
              return;
            }
            if (auto self = weak.lock()) {
              self->enqueueStateEvent(
                  self,
                  [raw = self.get(), status, arg = std::move(arg)]() mutable {
                    raw->onDataEndpointAck(status, std::move(arg));
                  });
            }
          })
          .callbackData(ack)
          .build();
}

void UcxCpuRowExchangeServer::postAbortReceive() {
  if (abortRequest_) {
    return;
  }

  auto abort = std::make_shared<CpuRowAbortHeader>();
  const uint64_t abortTag = getCpuRowAbortTag(partitionKeyHash_);

  std::weak_ptr<UcxCpuRowExchangeServer> weak = weak_from_this();
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  abortRequest_ =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              abort.get(),
              sizeof(*abort),
              ucxx::Tag{abortTag},
              ucxx::TagMaskFull)
          .pythonFuture(false)
          .callbackFunction([weak, callbackOnce](
                                ucs_status_t status,
                                std::shared_ptr<void> arg) {
            if (!callbackOnce->tryClaim()) {
              return;
            }
            if (auto self = weak.lock()) {
              self->enqueueStateEvent(
                  self,
                  [raw = self.get(), status, arg = std::move(arg)]() mutable {
                    raw->onAbortRequest(status, std::move(arg));
                  });
            }
          })
          .callbackData(abort)
          .build();
}

void UcxCpuRowExchangeServer::onAbortRequest(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load(std::memory_order_acquire) || status == UCS_ERR_CANCELED) {
    return;
  }
  if (status != UCS_OK) {
    LOG(ERROR) << "[ExSrv-CPU " << partitionKey_.toString()
               << "] failed to receive abort control: "
               << ucs_status_string(status);
    requestAbort();
    return;
  }

  auto abort = std::static_pointer_cast<CpuRowAbortHeader>(arg);
  if (abort->magic != kCpuRowAbortMagic ||
      abort->version != kCpuRowAbortVersion ||
      abort->headerSize != sizeof(CpuRowAbortHeader)) {
    LOG(ERROR) << "[ExSrv-CPU " << partitionKey_.toString()
               << "] invalid abort control";
    abortRequest_.reset();
    postAbortReceive();
    return;
  }
  requestAbort();
}

void UcxCpuRowExchangeServer::processAbort() {
  pendingData_.reset();
  hasPendingData_ = false;
  waitingForData_ = false;

  // Rejected or shutdown-raced servers have no accepted source waiting for a
  // terminal marker. Their only outstanding requests are cancellable receives.
  if (admissionState_.load(std::memory_order_acquire) !=
      AdmissionState::Accepted) {
    close();
    return;
  }

  // The source keeps the current metadata/data receives alive while draining.
  // Do not publish the final marker until the bounded send window is empty.
  if (inFlightSends_ != 0) {
    return;
  }

  if (!finalMetadataSent_) {
    sendFinalMetadata();
    return;
  }

  if (!finalMetadataCompleted_) {
    return;
  }

  close();
}

void UcxCpuRowExchangeServer::onDataEndpointAck(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load(std::memory_order_acquire)) {
    return;
  }

  if (status != UCS_OK) {
    LOG(ERROR) << "[ExSrv-CPU " << partitionKey_.toString()
               << "] failed to receive data endpoint ACK: "
               << ucs_status_string(status);
    setState(ServerState::Done);
    return;
  }

  auto ack = std::static_pointer_cast<CpuRowHandshakeAckHeader>(arg);
  if (ack->magic != kCpuRowHandshakeAckMagic ||
      ack->version != kCpuRowHandshakeAckVersion ||
      ack->headerSize != sizeof(CpuRowHandshakeAckHeader)) {
    LOG(ERROR) << "[ExSrv-CPU " << partitionKey_.toString()
               << "] invalid CPU data endpoint ACK";
    setState(ServerState::Done);
    return;
  }

  dataEndpointAckReceived_ = true;
  setState(ServerState::ReadyToTransfer);
}

void UcxCpuRowExchangeServer::receiveFetch() {
  auto grant = std::make_shared<CpuRowFetchGrant>();
  grant->magic = 0; // a short/invalid record cannot look like a default grant
  grant->maxBytes = 0;
  auto once = std::make_shared<CpuRowCallbackOnce>();
  auto weak = weak_from_this();
  fetchReceive_ =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              grant.get(),
              sizeof(*grant),
              ucxx::Tag{getCpuRowFetchTag(partitionKeyHash_)},
              ucxx::TagMaskFull)
          .pythonFuture(false)
          .callbackFunction([weak, once](
                                ucs_status_t status,
                                std::shared_ptr<void> arg) {
            if (!once->tryClaim()) {
              return;
            }
            if (auto self = weak.lock()) {
              self->enqueueStateEvent(
                  self, [raw = self.get(), status, arg = std::move(arg)] {
                    if (raw->closed_.load() || raw->abortRequested_.load()) {
                      return;
                    }
                    auto grant =
                        std::static_pointer_cast<CpuRowFetchGrant>(arg);
                    if (status != UCS_OK ||
                        !raw->fetchGate_.accept(*grant, raw->sequenceNumber_)) {
                      LOG(ERROR) << "Invalid CPU FETCH for "
                                 << raw->partitionKey_.toString();
                      // Communicate a terminal protocol error, not a successful
                      // empty result.
                      raw->sendFinalMetadata(-1);
                      return;
                    }
                    raw->fetchReceive_.reset();
                    if (raw->readySinceNs_ != 0) {
                      raw->grantWaitNs_ +=
                          CpuRowSlotTrace::now() - raw->readySinceNs_;
                      raw->readySinceNs_ = 0;
                    }
                  });
            }
          })
          .callbackData(grant)
          .build();
}

void UcxCpuRowExchangeServer::fillSendWindow() {
  if (closed_.load(std::memory_order_acquire) ||
      abortRequested_.load(std::memory_order_acquire) || finalMetadataSent_) {
    return;
  }

  while (inFlightSends_ < cpuRowFetchDepth()) {
    if (abortRequested_.load(std::memory_order_acquire) || finalMetadataSent_) {
      return;
    }
    const bool pull = cpuRowFetchMode() == CpuRowFetchMode::Pull;
    const bool needsGrant = pull && !cpuPublishesReady(remoteMode_);
    if (needsGrant && !fetchGate_.ready && !fetchReceive_) {
      receiveFetch();
    }
    if (pull && !hasPendingData_ && !waitingForData_) {
      // Observe producer readiness independently of the receiver. Keep at
      // most one first chunk; do not block the producer on a network grant.
      if (auto next = outputQueue_
              ? outputQueue_->tryGetData(partitionKey_.destination)
              : nullptr) {
        pendingData_ = std::move(next);
        hasPendingData_ = true;
      } else {
        requestData();
        return;
      }
    }
    if (pull && (!hasPendingData_ || (needsGrant && !fetchGate_.ready))) {
      if (slotTrace_.on && hasPendingData_ && pendingData_ && !readySinceNs_) {
        readySinceNs_ = CpuRowSlotTrace::now();
      }
      return;
    }
    if (hasPendingData_) {
      if (!pendingData_ && inFlightSends_ != 0) {
        // Publish natural EOS (and its terminal trace) only after every
        // committed send completes. Keep the EOS grant until then.
        return;
      }
      if (needsGrant) {
        const bool hadGrant = fetchGate_.consume();
        VELOX_CHECK(hadGrant, "CPU response without a FETCH");
      }
      auto data = std::move(pendingData_);
      hasPendingData_ = false;
      if (!data) {
        sendFinalMetadata();
        return;
      }
      sendData(std::move(data));
      if (getState() == ServerState::Done) {
        return;
      }
      continue;
    }

    auto data = outputQueue_
        ? outputQueue_->tryGetData(partitionKey_.destination)
        : nullptr;
    if (data) {
      sendData(std::move(data));
      continue;
    }

    if (!waitingForData_) {
      requestData();
    }
    return;
  }
}

void UcxCpuRowExchangeServer::requestData() {
  waitingForData_ = true;
  setState(ServerState::WaitingForDataFromQueue);

  std::weak_ptr<UcxCpuRowExchangeServer> weakSelf = weak_from_this();
  auto notify = [weakSelf](
                    std::shared_ptr<UcxCpuRowPayload> data,
                    std::vector<int64_t> /*remainingBytes*/) {
    auto self = weakSelf.lock();
    if (!self) {
      return;
    }
    self->enqueueStateEvent(
        self, [raw = self.get(), data = std::move(data)]() mutable {
          raw->onDataAvailable(std::move(data));
        });
  };
  if (outputQueue_) {
    outputQueue_->getData(partitionKey_.destination, std::move(notify));
  } else {
    outputQueue_ = queueMgr_->getData(
        partitionKey_.taskId, partitionKey_.destination, std::move(notify));
  }
}

void UcxCpuRowExchangeServer::onDataAvailable(
    std::shared_ptr<UcxCpuRowPayload> data) {
  waitingForData_ = false;
  if (closed_.load(std::memory_order_acquire)) {
    return;
  }
  if (abortRequested_.load(std::memory_order_acquire) || finalMetadataSent_) {
    return;
  }

  VELOX_CHECK(
      !hasPendingData_, "CPU row exchange queue callback overlap detected");
  pendingData_ = std::move(data);
  hasPendingData_ = true;
  setState(ServerState::DataReady);
}

void UcxCpuRowExchangeServer::sendData(
    std::shared_ptr<UcxCpuRowPayload> firstChunk) {
  if (abortRequested_.load(std::memory_order_acquire)) {
    return;
  }
  // Drain the queue up to the byte target. The collected chunks are
  // then packed into ~kFrameTargetBytes frames before the metadata is
  // built; the receiver allocates one buffer per frame and we must
  // advertise the post-pack sizes, not the per-chunk sizes.
  std::vector<std::shared_ptr<UcxCpuRowPayload>> chunks;
  auto multiState = std::make_shared<CpuRowMultiSendState>();
  int64_t combinedBytes = 0;
  if (firstChunk) {
    if (slotTrace_.on) {
      multiState->trace[2] = firstChunk->slotTraceNs;
    }
    combinedBytes = firstChunk->numBytes;
    chunks.push_back(std::move(firstChunk));
    const auto targetBytes = cpuRowBundleTargetBytes();
    while (combinedBytes < targetBytes &&
           (!selfStream_ || chunks.size() < CpuSelfStream::kMaxPages) &&
           (!cpuDirectPages(remoteMode_) ||
            chunks.size() < CpuGetTicket::kMaxRanges)) {
      VELOX_CHECK_NOT_NULL(
          outputQueue_, "CPU row output queue is missing while bundling");
      auto extra = outputQueue_->tryGetData(partitionKey_.destination);
      if (!extra) {
        break;
      }
      combinedBytes += extra->numBytes;
      chunks.push_back(std::move(extra));
    }
  }
  VELOX_CHECK_GT(chunks.size(), 0, "sendData requires a non-empty data bundle");
  if (cpuRowFetchMode() != CpuRowFetchMode::Legacy &&
      static_cast<uint64_t>(combinedBytes) > CpuRowFetchBudget::kGrant) {
    // Never split, truncate or silently time a different bundle distribution.
    // Both experimental arms fail before sending an oversized payload.
    sendFinalMetadata(combinedBytes);
    return;
  }
  std::vector<int64_t> offsets;
  UcxCpuRowMetadataMsg metadataMsg;
  bool handedOff = false;
  if (selfStream_) {
    // Do not coalesce small pages or move out of a shared broadcast chunk.
    // The inbox owns the leases before the metadata can become visible.
    std::vector<CpuSelfStream::Slice> pages;
    pages.reserve(chunks.size());
    auto appendPage = [&](const auto& chunk) {
      VELOX_CHECK_NOT_NULL(chunk->directPage);
      VELOX_CHECK_EQ(
          chunk->data->length(), static_cast<size_t>(chunk->numBytes));
      VELOX_CHECK(chunk->data->data() == chunk->directPage->data());
      pages.push_back({chunk->directPage, chunk->numBytes});
    };
    for (const auto& chunk : chunks) {
      appendPage(chunk);
    }
    if (auto extra = selfStream_->tryLatePage(
            pages.size(),
            combinedBytes,
            cpuRowBundleTargetBytes(),
            CpuRowFetchBudget::kGrant,
            [&](int64_t limit) {
              return outputQueue_->tryGetData(partitionKey_.destination, limit);
            })) {
      appendPage(extra);
      combinedBytes += extra->numBytes;
      // Keep both representations in sync: publish can fall back to tags.
      chunks.push_back(std::move(extra));
    }
    const auto result = selfStream_->publish(sequenceNumber_, std::move(pages));
    if (result == CpuSelfStream::Result::Closed) {
      setState(ServerState::Done);
      return;
    }
    if (result == CpuSelfStream::Result::Published) {
      handedOff = true;
      metadataMsg.frameSizes.reserve(chunks.size());
      for (const auto& chunk : chunks) {
        metadataMsg.frameSizes.push_back(chunk->numBytes);
      }
      chunks.clear();
    }
  } else if (remoteMode_ != CpuGetMode::Off) {
    auto arena = communicator_->cpuGetArena(endpointRef_->progressLane);
    VELOX_CHECK_NOT_NULL(arena);
    auto ticket = arena->slots.reserve(sequenceNumber_, combinedBytes);
    if (!ticket) {
      ++arena->errors;
      sendFinalMetadata(-1);
      return;
    }
    multiState->arena = arena;
    multiState->ticket = *ticket;
    if (cpuDirectPages(remoteMode_)) {
      offsets.reserve(chunks.size());
      for (const auto& chunk : chunks) {
        const auto& page = chunk->directPage;
        VELOX_CHECK_NOT_NULL(page);
        VELOX_CHECK_GT(chunk->numBytes, 0);
        const auto length = static_cast<size_t>(chunk->numBytes);
        VELOX_CHECK_LE(length, page->capacity());
        VELOX_CHECK_EQ(length, chunk->data->length());
        VELOX_CHECK(chunk->data->data() == page->data());
        arena->pin(*ticket, page);
        offsets.push_back(page->offset(*arena->pool()));
        multiState->frames.push_back(
            CpuRowSendFrame{page->data(), length, nullptr, nullptr});
      }
      arena->directBytes += ticket->bytes;
    } else {
      std::vector<const folly::IOBuf*> payloads;
      for (const auto& chunk : chunks) {
        payloads.push_back(chunk->data.get());
      }
      auto* bytes = arena->data(*ticket);
      copyCpuRowPayloads(payloads, std::span<uint8_t>(bytes, ticket->bytes));
      multiState->frames.push_back(
          CpuRowSendFrame{bytes, ticket->bytes, nullptr, nullptr});
      arena->stagedBytes += ticket->bytes;
    }
    chunks.clear();
    ++arena->published;
  }
  const uint32_t sequenceNumber = sequenceNumber_++;

  // Pack chunks into ~kFrameTargetBytes frames:
  //   - A chunk >= kStandaloneFrameMinBytes ships standalone
  //     (single-segment IOBuf coalesce is a no-op on the send side).
  //   - Smaller chunks are accumulated into a packed heap buffer and
  //     flushed when the running total hits the target.
  // Goal: keep UCX request overhead bounded without copying pages that are
  // already large enough to stand alone.
  if (!chunks.empty()) {
    std::vector<std::shared_ptr<UcxCpuRowPayload>> pendingChunks;
    int64_t pendingBytes = 0;

    auto flushPending = [this, &pendingChunks, &pendingBytes, &multiState]() {
      if (pendingChunks.empty()) {
        return;
      }
      VELOX_CHECK_GT(
          pendingBytes, 0, "Packed CPU row frame size must be positive");
      const auto packedSize = static_cast<size_t>(pendingBytes);
      VELOX_CHECK_EQ(
          static_cast<int64_t>(packedSize),
          pendingBytes,
          "Packed CPU row frame size exceeds size_t");
      auto buf = communicator_->cpuFramePool().acquire(
          CpuFramePool::Kind::PackedSend, packedSize);
      std::vector<const folly::IOBuf*> payloads;
      payloads.reserve(pendingChunks.size());
      for (const auto& chunk : pendingChunks) {
        VELOX_CHECK_NOT_NULL(chunk);
        VELOX_CHECK_NOT_NULL(chunk->data);
        payloads.push_back(chunk->data.get());
      }
      copyCpuRowPayloads(payloads, std::span<uint8_t>(buf.get(), packedSize));
      CpuRowSendFrame f;
      f.ptr = buf.get();
      f.len = packedSize;
      f.packedBuf = std::move(buf);
      multiState->frames.push_back(std::move(f));
      pendingChunks.clear();
      pendingBytes = 0;
    };

    for (auto& chunk : chunks) {
      const int64_t chunkBytes = chunk->numBytes;
      if (chunkBytes >= kStandaloneFrameMinBytes) {
        flushPending();
        auto byteRange = chunk->data->coalesce();
        VELOX_CHECK_EQ(
            static_cast<int64_t>(byteRange.size()),
            chunkBytes,
            "Coalesced chunk size mismatch");
        CpuRowSendFrame f;
        f.ptr = const_cast<uint8_t*>(byteRange.data());
        f.len = byteRange.size();
        f.standaloneChunk = std::move(chunk);
        multiState->frames.push_back(std::move(f));
      } else {
        pendingChunks.push_back(std::move(chunk));
        pendingBytes += chunkBytes;
        if (pendingBytes >= kFrameTargetBytes) {
          flushPending();
        }
      }
    }
    flushPending();
    chunks.clear();
  }
  // For self, lengths already describe the original, uncoalesced pages.
  metadataMsg.dataSizeBytes = combinedBytes;
  if (!handedOff) {
    metadataMsg.frameSizes.reserve(multiState->frames.size());
    for (const auto& f : multiState->frames) {
      metadataMsg.frameSizes.push_back(static_cast<WireDataSizeType>(f.len));
    }
  }
  const size_t numFrames = metadataMsg.frameSizes.size();
  VELOX_CHECK_GT(numFrames, 0, "sendData requires a non-empty data bundle");
  if (handedOff) {
    metadataMsg.remainingBytes = {CpuSelfStream::kMarker, sequenceNumber};
  } else if (remoteMode_ == CpuGetMode::Put) {
    metadataMsg.remainingBytes = CpuPutOffer::encode(multiState->ticket);
    multiState->grant = std::make_unique<CpuPutGrant>();
    auto weak = weak_from_this();
    auto once = std::make_shared<CpuRowCallbackOnce>();
    // Arm the reply before publishing the offer. The data tag is reserved
    // for the post-flush DONE, never used for payloads in this mode.
    auto request =
        endpointRef_->endpoint_
            ->tagRecvBuilder(
                multiState->grant.get(),
                sizeof(CpuPutGrant),
                ucxx::Tag{multiState->ticket.tag(partitionKeyHash_)},
                ucxx::TagMaskFull)
            .pythonFuture(false)
            .callbackFunction([weak, once](
                                  ucs_status_t status,
                                  std::shared_ptr<void> arg) {
              if (!once->tryClaim())
                return;
              if (auto self = weak.lock()) {
                self->enqueueStateEvent(
                    self,
                    [raw = self.get(), status, arg = std::move(arg)]() mutable {
                      raw->putGranted(status, std::move(arg));
                    });
              }
            })
            .callbackData(multiState)
            .build();
    releases_.push_back(std::move(request));
  } else if (cpuReadsRemote(remoteMode_)) {
    auto ready = multiState->arena->ready(multiState->ticket);
    ready.offsets = std::move(offsets);
    metadataMsg.remainingBytes = ready.encode();
    auto weak = weak_from_this();
    auto once = std::make_shared<CpuRowCallbackOnce>();
    // Install the reverse receive before READY can become visible. The
    // completion that replenishes a slot is RELEASE, never metadata send.
    auto receive =
        endpointRef_->endpoint_
            ->tagRecvBuilder(
                &multiState->release,
                sizeof(CpuGetTicket),
                ucxx::Tag{multiState->ticket.tag(partitionKeyHash_)},
                ucxx::TagMaskFull)
            .pythonFuture(false)
            .callbackFunction([weak, once](
                                  ucs_status_t status,
                                  std::shared_ptr<void> arg) {
              if (!once->tryClaim()) {
                return;
              }
              if (auto self = weak.lock()) {
                self->enqueueStateEvent(
                    self,
                    [raw = self.get(), status, arg = std::move(arg)]() mutable {
                      raw->sendComplete(status, std::move(arg));
                    });
              }
            })
            .callbackData(multiState)
            .build();
    releases_.push_back(std::move(receive));
  }
  metadataMsg.atEnd = false;

  auto [serializedMetadata, serMetaSize] = metadataMsg.serialize();

  // Send metadata.
  uint64_t metadataTag = getMetadataTag(partitionKeyHash_, sequenceNumber);
  std::weak_ptr<UcxCpuRowExchangeServer> weakMeta = weak_from_this();

  auto metaCtx = std::make_shared<CpuRowMetaSendContext>();
  metaCtx->metadata = serializedMetadata;

  if (slotTrace_.on) {
    multiState->trace[0] = sequenceNumber;
    multiState->trace[1] = combinedBytes;
    multiState->trace[3] =
        CpuRowSlotTrace::now(); // before metadata can be observed
  }
  auto metaRequest =
      endpointRef_->endpoint_
          ->tagSendBuilder(
              metaCtx->metadata.get(), serMetaSize, ucxx::Tag{metadataTag})
          .pythonFuture(false)
          .callbackFunction(
              [tid = partitionKey_.toString(), weakMeta](
                  ucs_status_t status, std::shared_ptr<void> arg) {
                auto ctx = std::static_pointer_cast<CpuRowMetaSendContext>(arg);
                if (!ctx->callbackOnce.tryClaim()) {
                  LOG(WARNING)
                      << "Ignoring duplicate CPU metadata send completion for "
                      << tid;
                  return;
                }
                auto metaHolder = std::move(ctx->metadata);

                auto self = weakMeta.lock();
                if (!self) {
                  return;
                }
                self->enqueueStateEvent(
                    self, [raw = self.get(), status, tid]() {
                      if (raw->closed_.load(std::memory_order_acquire)) {
                        return;
                      }
                      if (status != UCS_OK) {
                        LOG(ERROR)
                            << "@" << raw->partitionKey_.taskId
                            << " Error in sendData metadata: "
                            << ucs_status_string(status) << " task: " << tid;
                        raw->setState(ServerState::Done);
                      }
                    });
              })
          .callbackData(metaCtx)
          .build();
  metaRequests_.push_back(std::move(metaRequest));

  setState(ServerState::WaitingForSendComplete);
  uint64_t dataTagBase = getDataTag(partitionKeyHash_, sequenceNumber);

  if (!handedOff) {
    multiState->completion =
        std::make_unique<CpuRowFrameCompletionTracker>(numFrames);
  }
  ++inFlightSends_;
  if (slotTrace_.on) {
    multiState->trace[4] = CpuRowSlotTrace::now();
    peakSends_ = std::max(peakSends_, inFlightSends_);
  }

  if (handedOff) {
    // Publication completed synchronously. Keep the metadata send request
    // alive as usual. A successor still requires the receiver's next FETCH.
    sendComplete(UCS_OK, std::move(multiState));
    return;
  }
  std::weak_ptr<UcxCpuRowExchangeServer> weakData = weak_from_this();
  for (size_t frameIdx = 0;
       !cpuPublishesReady(remoteMode_) && frameIdx < numFrames;
       ++frameIdx) {
    auto& frame = multiState->frames[frameIdx];
    // Frames within one bundle share the same tag. UCX guarantees
    // FIFO order on a (sender, receiver, tag) triple, so the
    // receiver's N tagRecvs match in send order.
    auto req =
        endpointRef_->endpoint_
            ->tagSendBuilder(frame.ptr, frame.len, ucxx::Tag{dataTagBase})
            .pythonFuture(false)
            .callbackFunction([weakData,
                               frameIdx,
                               sequenceNumber,
                               task = partitionKey_.toString()](
                                  ucs_status_t status,
                                  std::shared_ptr<void> arg) {
              auto state = std::static_pointer_cast<CpuRowMultiSendState>(arg);
              const auto result = state->completion->complete(frameIdx, status);
              if (result.state ==
                  CpuRowFrameCompletionTracker::State::kDuplicate) {
                LOG(WARNING)
                    << "Ignoring duplicate CPU data send completion for "
                    << task << " sequence=" << sequenceNumber
                    << " frame=" << frameIdx
                    << " status=" << ucs_status_string(status);
                return;
              }
              if (result.state ==
                  CpuRowFrameCompletionTracker::State::kPending) {
                return;
              }
              state->frames.clear();
              if (auto self = weakData.lock()) {
                self->enqueueStateEvent(
                    self,
                    [raw = self.get(),
                     finalStatus = result.finalStatus,
                     arg = std::move(arg)]() mutable {
                      raw->sendComplete(finalStatus, std::move(arg));
                    });
              }
            })
            .callbackData(multiState)
            .build();
    dataRequests_.push_back(std::move(req));
  }
#if defined(__linux__) && !defined(VELOX_ENABLE_CUDF)
  // Only the first full bundle posted by each submitting thread. No shared
  // counters and no logging from UCXX callbacks or polling loops.
  static thread_local const bool recorded = [] {
    if (std::getenv("VELOX_UCX_CPU_ASYNC_EMITTER")) {
      LOG(INFO) << "VQ18_POST_V1 " << ::getpid() << " "
                << ::syscall(SYS_gettid);
    }
    return true;
  }();
  (void)recorded;
#endif
}

void UcxCpuRowExchangeServer::sendFinalMetadata(int64_t oversizeBytes) {
  if (finalMetadataSent_) {
    return;
  }

  finalMetadataSent_ = true;
  const uint32_t sequenceNumber = sequenceNumber_++;
  if (slotTrace_.on && cpuRowFetchMode() != CpuRowFetchMode::Legacy &&
      !abortRequested_.load() && !oversizeBytes) {
    LOG(INFO) << "VQ18_DEPTH1 TX " << partitionKey_.taskId << " "
              << partitionKey_.destination << " " << cpuRowFetchDepth() << " "
              << peakSends_;
    LOG(INFO) << "VQ18_FETCH1 TX " << partitionKey_.taskId << " "
              << partitionKey_.destination << " " << sequenceNumber << " "
              << fetchGate_.accepted << " " << grantWaitNs_;
  }
  slotTrace_.finish(sequenceNumber, [&](const std::string& line) {
    LOG(INFO) << "VQ18_SLOT1 TX " << partitionKey_.taskId << " "
              << partitionKey_.destination << " - " << line;
  });

  UcxCpuRowMetadataMsg metadataMsg;
  metadataMsg.dataSizeBytes = 0;
  metadataMsg.remainingBytes = {};
  metadataMsg.atEnd = true;
  if (oversizeBytes != 0) {
    metadataMsg.remainingBytes = {oversizeBytes > 0 ? oversizeBytes : 1};
  }

  auto [serializedMetadata, serMetaSize] = metadataMsg.serialize();
  uint64_t metadataTag = getMetadataTag(partitionKeyHash_, sequenceNumber);

  auto metaCtx = std::make_shared<CpuRowMetaSendContext>();
  metaCtx->metadata = serializedMetadata;
  std::weak_ptr<UcxCpuRowExchangeServer> weakMeta = weak_from_this();

  setState(ServerState::WaitingForFinalMetadataComplete);
  auto metaRequest =
      endpointRef_->endpoint_
          ->tagSendBuilder(
              metaCtx->metadata.get(), serMetaSize, ucxx::Tag{metadataTag})
          .pythonFuture(false)
          .callbackFunction(
              [weakMeta](ucs_status_t status, std::shared_ptr<void> arg) {
                auto ctx = std::static_pointer_cast<CpuRowMetaSendContext>(arg);
                if (!ctx->callbackOnce.tryClaim()) {
                  return;
                }
                auto metaHolder = std::move(ctx->metadata);
                if (auto self = weakMeta.lock()) {
                  self->enqueueStateEvent(self, [raw = self.get(), status]() {
                    raw->finalMetadataComplete(status);
                  });
                }
              })
          .callbackData(metaCtx)
          .build();
  metaRequests_.push_back(std::move(metaRequest));

  // The end marker has been handed to UCX and the request/context above keep
  // the metadata bytes alive until completion. Match the GPU UCX exchange
  // lifetime rule: producer output is consumed once the final marker is
  // published, not when the send completion callback eventually runs.
  if (!outputQueue_) {
    // An accepted source can abort before READY reaches requestData(). Create
    // or recover the stable placeholder queue now so deleting this destination
    // survives later producer-task initialization instead of becoming a no-op.
    outputQueue_ = queueMgr_->getData(
        partitionKey_.taskId,
        partitionKey_.destination,
        [](std::shared_ptr<UcxCpuRowPayload> /*data*/,
           std::vector<int64_t> /*remainingBytes*/) {});
  }
  if (outputQueue_) {
    outputQueue_->deleteResults(partitionKey_.destination);
  }
}

void UcxCpuRowExchangeServer::finalMetadataComplete(ucs_status_t status) {
  if (closed_.load(std::memory_order_acquire)) {
    return;
  }

  if (status == UCS_OK) {
    finalMetadataCompleted_ = true;
    maybeFinish();
  } else {
    LOG(ERROR) << "@" << partitionKey_.taskId
               << " Error in final metadata send: " << ucs_status_string(status)
               << " task: " << partitionKey_.toString();
    setState(ServerState::Done);
    // A failed terminal send cannot satisfy the graceful abort handshake.
    // Close locally; the source must observe the transport failure or use its
    // own bounded shutdown fallback.
    close();
  }
}

void UcxCpuRowExchangeServer::maybeFinish() {
  if (finalMetadataCompleted_ && inFlightSends_ == 0 &&
      getState() != ServerState::Done) {
    setState(ServerState::Done);
  }
}

// All three transitions run on the dispatch owner. A failed/abandoned PUT
// must not send DONE: its destination stays pinned until process exit.
void UcxCpuRowExchangeServer::putGranted(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load())
    return;
  if (status != UCS_OK) {
    sendComplete(status, std::move(arg));
    return;
  }
  auto s = std::static_pointer_cast<CpuRowMultiSendState>(arg);
  try {
    const auto& grant = *s->grant;
    if (!putKey_) {
      putKey_ = std::make_shared<CpuGetRemote>(
          endpointRef_->endpoint_, grant, s->ticket);
      putKey_->requireRc();
      ++s->arena->streams;
    }
    putKey_->checkTarget(grant, s->ticket);
    s->writer = putKey_;
    s->done = grant.done;
    auto weak = weak_from_this();
    uint64_t pos = 0;
    for (size_t i = 0; i < s->frames.size(); ++i) {
      const auto& f = s->frames[i];
      auto request =
          s->writer->writeDirect(f.ptr, grant, pos, f.len)
              .pythonFuture(false)
              .callbackFunction(
                  [weak, i](ucs_status_t rc, std::shared_ptr<void> ctx) {
                    auto batch =
                        std::static_pointer_cast<CpuRowMultiSendState>(ctx);
                    auto result = batch->completion->complete(i, rc);
                    if (result.state !=
                        CpuRowFrameCompletionTracker::State::kComplete)
                      return;
                    if (auto self = weak.lock()) {
                      self->enqueueStateEvent(
                          self,
                          [raw = self.get(),
                           rc = result.finalStatus,
                           ctx = std::move(ctx)]() mutable {
                            raw->putLocal(rc, std::move(ctx));
                          });
                    }
                  })
              .callbackData(s)
              .build();
      dataRequests_.push_back(std::move(request));
      pos += f.len;
      ++s->arena->writes;
    }
    VELOX_CHECK_EQ(pos, s->ticket.bytes);
    s->grant.reset();
  } catch (const std::exception& e) {
    LOG(ERROR) << "CPU PUT grant or submission failed: " << e.what();
    sendComplete(UCS_ERR_IO_ERROR, std::move(arg));
  }
}

void UcxCpuRowExchangeServer::putLocal(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load())
    return;
  if (status != UCS_OK) {
    sendComplete(status, std::move(arg));
    return;
  }
  // Local write completion alone does not make receiver bytes readable.
  try {
    auto weak = weak_from_this();
    auto once = std::make_shared<CpuRowCallbackOnce>();
    auto request =
        endpointRef_->endpoint_->flushBuilder()
            .pythonFuture(false)
            .callbackFunction(
                [weak, once](ucs_status_t rc, std::shared_ptr<void> ctx) {
                  if (!once->tryClaim())
                    return;
                  if (auto self = weak.lock()) {
                    self->enqueueStateEvent(
                        self,
                        [raw = self.get(), rc, ctx = std::move(ctx)]() mutable {
                          raw->putFlushed(rc, std::move(ctx));
                        });
                  }
                })
            .callbackData(arg)
            .build();
    dataRequests_.push_back(std::move(request));
  } catch (const std::exception& e) {
    LOG(ERROR) << "CPU PUT flush submission failed: " << e.what();
    sendComplete(UCS_ERR_IO_ERROR, std::move(arg));
  }
}

void UcxCpuRowExchangeServer::putFlushed(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load())
    return;
  if (status != UCS_OK) {
    sendComplete(status, std::move(arg));
    return;
  }
  auto s = std::static_pointer_cast<CpuRowMultiSendState>(arg);
  ++s->arena->flushes;
  try {
    auto weak = weak_from_this();
    auto once = std::make_shared<CpuRowCallbackOnce>();
    auto request =
        endpointRef_->endpoint_
            ->tagSendBuilder(
                &s->done,
                sizeof(s->done),
                ucxx::Tag{getDataTag(partitionKeyHash_, s->ticket.sequence)})
            .pythonFuture(false)
            .callbackFunction(
                [weak, once](ucs_status_t rc, std::shared_ptr<void> ctx) {
                  if (!once->tryClaim())
                    return;
                  if (auto self = weak.lock()) {
                    self->enqueueStateEvent(
                        self,
                        [raw = self.get(), rc, ctx = std::move(ctx)]() mutable {
                          raw->sendComplete(rc, std::move(ctx));
                        });
                  }
                })
            .callbackData(arg)
            .build();
    dataRequests_.push_back(std::move(request));
  } catch (const std::exception& e) {
    LOG(ERROR) << "CPU PUT completion submission failed: " << e.what();
    sendComplete(UCS_ERR_IO_ERROR, std::move(arg));
  }
}

void UcxCpuRowExchangeServer::sendComplete(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load(std::memory_order_acquire)) {
    return;
  }
  auto state = std::static_pointer_cast<CpuRowMultiSendState>(arg);
  if (state->arena) {
    if (status != UCS_OK ||
        (cpuReadsRemote(remoteMode_) &&
         !state->ticket.matches(state->release)) ||
        !state->arena->retire(state->ticket)) {
      ++state->arena->errors;
      sendFinalMetadata(-1);
      close();
      return;
    }
    ++state->arena->retired;
    state->arena.reset();
  }
  VELOX_CHECK_GT(inFlightSends_, 0, "sendComplete without in-flight send");
  --inFlightSends_;
  if (slotTrace_.on && status == UCS_OK) {
    state->trace[5] = CpuRowSlotTrace::now();
    slotTrace_.add(state->trace);
  }

  if (status == UCS_OK) {
    // Completed UCXX requests are retained for the server lifetime, but their
    // captured send state must not keep payload buffers alive.
    state->frames.clear();

    if (abortRequested_.load(std::memory_order_acquire)) {
      return;
    }
    if (!finalMetadataSent_) {
      setState(ServerState::ReadyToTransfer);
    } else {
      maybeFinish();
    }
  } else {
    LOG(ERROR) << "@" << partitionKey_.taskId
               << " Error in sendComplete: " << ucs_status_string(status);
    setState(ServerState::Done);
  }
}

} // namespace facebook::velox::ucx_exchange
