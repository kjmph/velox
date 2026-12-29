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
#include <algorithm>
#include <cstring>
#include "velox/common/EnumDefine.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/CpuGetArena.h"
#include "velox/experimental/ucx-exchange/CpuGetFailure.h"
#include "velox/experimental/ucx-exchange/CpuRowFrameCompletionTracker.h"
#include "velox/experimental/ucx-exchange/CpuRowPayloadCopy.h"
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
  std::vector<CpuRowSendFrame> frames;
  std::unique_ptr<CpuRowFrameCompletionTracker> completion;
};

// Target packed-frame size on the wire. Small chunks are accumulated into a
// coalesced heap buffer of roughly this size. Larger chunks ship standalone
// to avoid copying bytes the producer already serialized contiguously.
constexpr int64_t kFrameTargetBytes = 1L << 20; // 1 MiB
constexpr int64_t kStandaloneFrameMinBytes = 512L << 10; // 512 KiB

void UcxCpuRowExchangeServer::setState(ServerState newState) {
  state_.store(newState, std::memory_order_seq_cst);
}

UcxCpuRowExchangeServer::UcxCpuRowExchangeServer(
    const std::shared_ptr<Communicator> communicator,
    std::shared_ptr<EndpointRef> endpointRef,
    const PartitionKey& key,
    bool waitForDataEndpointAck,
    uint8_t getDepth)
    : CommElement(communicator, endpointRef, true),
      partitionKey_(key),
      producerStream_(nextCpuStream()),
      waitForDataEndpointAck_(waitForDataEndpointAck),
      getDepth_(getDepth),
      queueMgr_(UcxCpuRowOutputQueueManager::getInstanceRef()) {
  setState(ServerState::Created);
}

// static
std::shared_ptr<UcxCpuRowExchangeServer> UcxCpuRowExchangeServer::create(
    const std::shared_ptr<Communicator> communicator,
    std::shared_ptr<EndpointRef> endpointRef,
    const PartitionKey& key,
    bool waitForDataEndpointAck,
    uint8_t getDepth) {
  return std::shared_ptr<UcxCpuRowExchangeServer>(new UcxCpuRowExchangeServer(
      communicator, endpointRef, key, waitForDataEndpointAck, getDepth));
}

void UcxCpuRowExchangeServer::process() {
  try {
    while (true) {
      if (closed_.load())
        return;
      drainStateEvents();
      if (closed_.load())
        return;
      if (getState() == ServerState::Done) {
        close();
        return;
      }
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
  } catch (const std::exception& e) {
    LOG(ERROR) << "CPU exchange server failed: " << e.what();
    close();
  }
}

bool UcxCpuRowExchangeServer::activate() {
  std::lock_guard<std::recursive_mutex> processLock(processMutex_);
  AdmissionState expected = AdmissionState::Pending;
  if (!admissionState_.compare_exchange_strong(
          expected, AdmissionState::Accepted, std::memory_order_acq_rel)) {
    return false;
  }

  try {
    if (waitForDataEndpointAck_) {
      VELOX_CHECK(bootstrap_ && sourceStream_ && (!getDepth_ || cookie_));
      failure_ = std::make_shared<CpuGetFailure>(
          bootstrap_,
          producerStream_,
          sourceStream_,
          [weak = weak_from_this()] {
            if (auto self = weak.lock()) {
              self->notifyFailure();
            }
          });
      postDataEndpointAckReceive();
      postAbortReceive();
    }
    activated_.store(true, std::memory_order_release);
    communicator_->addToWorkQueue(getSelfPtr());
    return true;
  } catch (const std::exception& e) {
    LOG(ERROR) << "Could not activate CPU exchange: " << e.what();
    close();
    return false;
  }
}

void UcxCpuRowExchangeServer::notifyFailure() {
  enqueueStateEvent(getSelfPtr(), [this] { close(); });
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
  if (failure_) {
    failure_->finish(
        *communicator_, !finalMetadataCompleted_ && activated_.load());
    failure_.reset();
  }
  if (activated_.load() && !finalMetadataSent_) {
    // A bad destination can make the initial queue lookup throw. Do not
    // let a second exception here bypass request cleanup and unregister.
    try {
      finishDestination();
    } catch (const std::exception& e) {
      LOG(ERROR) << "Could not retire CPU exchange destination: " << e.what();
    }
  }
  outputQueue_.reset();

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
    receiveRequests.swap(releases_);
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
  if (bootstrap_) {
    bootstrap_->removeCommElem(self);
    bootstrap_.reset();
  }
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
  uint64_t ackTag = cpuTag(getHandshakeAckTag(producerStream_));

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
  finishCpuSubmission(endpointRef_->endpoint_, dataEndpointAckRequest_);
}

void UcxCpuRowExchangeServer::postAbortReceive() {
  if (abortRequest_) {
    return;
  }

  auto abort = std::make_shared<CpuRowAbortHeader>();
  const uint64_t abortTag = cpuTag(getCpuRowAbortTag(producerStream_));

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
  finishCpuSubmission(endpointRef_->endpoint_, abortRequest_);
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
  peerAborted_ = true;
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

  VELOX_CHECK(
      !ack->getDepth || ack->getDepth == getDepth_,
      "Invalid CPU GET acknowledgement");
  getDepth_ = ack->getDepth;
  if (getDepth_) {
    communicator_->enableDirectSerialization();
  }
  dataEndpointAckReceived_ = true;
  setState(ServerState::ReadyToTransfer);
}

void UcxCpuRowExchangeServer::fillSendWindow() {
  if (closed_.load(std::memory_order_acquire) ||
      abortRequested_.load(std::memory_order_acquire) || finalMetadataSent_) {
    return;
  }

  auto completed = [](const auto& req) { return req->isCompleted(); };
  std::erase_if(metaRequests_, completed);
  std::erase_if(dataRequests_, completed);
  std::erase_if(releases_, completed);
  while (!taggedInFlight_ &&
         inFlightSends_ < std::max<unsigned>(1, getDepth_) &&
         !finalMetadataSent_) {
    if (abortRequested_.load(std::memory_order_acquire)) {
      return;
    }
    if (hasPendingData_) {
      // Do not announce EOS while a receiver may still be reading.
      if (!pendingData_ && inFlightSends_)
        return;
      auto data = std::move(pendingData_);
      hasPendingData_ = false;
      if (!data) {
        sendFinalMetadata();
        return;
      }
      sendData(std::move(data));
      continue;
    }

    // A pending notification already owns the FIFO head, even if another
    // driver has since enqueued more data. Never let RELEASE overtake it.
    if (waitingForData_)
      return;
    auto data = outputQueue_
        ? outputQueue_->tryGetData(partitionKey_.destination)
        : nullptr;
    if (data) {
      sendData(std::move(data));
      continue;
    }

    requestData();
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
  VELOX_CHECK_LT(
      sequenceNumber_,
      CpuGetTicket::kMaxSequence,
      "CPU sequence would overflow UCX tag");
  const auto target =
      static_cast<int64_t>(communicator_->cpuSettings().bundleBytes);
  std::vector<std::shared_ptr<UcxCpuRowPayload>> chunks;
  int64_t combinedBytes = 0;
  if (firstChunk) {
    combinedBytes = firstChunk->numBytes;
    chunks.push_back(std::move(firstChunk));
    while (combinedBytes < target && chunks.size() < CpuGetTicket::kMaxRanges) {
      VELOX_CHECK_NOT_NULL(
          outputQueue_, "CPU row output queue is missing while bundling");
      auto extra = outputQueue_->tryGetData(
          partitionKey_.destination,
          static_cast<int64_t>(CpuGetTicket::kCapacity) - combinedBytes);
      if (!extra) {
        break;
      }
      combinedBytes += extra->numBytes;
      chunks.push_back(std::move(extra));
    }
  }
  VELOX_CHECK_GT(chunks.size(), 0, "sendData requires a non-empty data bundle");
  const uint32_t sequenceNumber = sequenceNumber_++;

  // Pack chunks into ~kFrameTargetBytes frames:
  //   - A chunk >= kStandaloneFrameMinBytes ships standalone
  //     (single-segment IOBuf coalesce is a no-op on the send side).
  //   - Smaller chunks are accumulated into a packed heap buffer and
  //     flushed when the running total hits the target.
  // Goal: keep UCX request overhead bounded without copying pages that are
  // already large enough to stand alone.
  auto multiState = std::make_shared<CpuRowMultiSendState>();

  std::optional<CpuGetReady> ready;
  if (getDepth_ &&
      combinedBytes <= static_cast<int64_t>(CpuGetTicket::kCapacity) &&
      std::all_of(chunks.begin(), chunks.end(), [](const auto& chunk) {
        return chunk->directPage != nullptr;
      })) {
    auto arena = communicator_->cpuGetArena(endpointRef_->progressLane);
    VELOX_CHECK_NOT_NULL(arena);
    CpuGetArena::Pages pages;
    pages.reserve(chunks.size());
    for (auto& chunk : chunks) {
      const auto& page = chunk->directPage;
      VELOX_CHECK_GT(chunk->numBytes, 0);
      const auto size = static_cast<size_t>(chunk->numBytes);
      VELOX_CHECK_LE(size, page->capacity());
      VELOX_CHECK_EQ(size, chunk->data->length());
      VELOX_CHECK(chunk->data->data() == page->data());
      pages.push_back(page);
      multiState->frames.push_back({page->data(), size, nullptr, nullptr});
    }
    ready = arena->publish(
        sequenceNumber,
        producerStream_,
        combinedBytes,
        std::move(pages),
        !sentKey_);
    sentKey_ = true;
    // Post RELEASE before publishing READY. Only a matching completion may
    // free these pages. A failed request leaves the registration quarantined.
    auto reply = std::make_shared<CpuGetTicket>();
    auto once = std::make_shared<CpuRowCallbackOnce>();
    auto weak = weak_from_this();
    auto req =
        endpointRef_->endpoint_
            ->tagRecvBuilder(
                reply.get(),
                sizeof(*reply),
                ucxx::Tag{ready->ticket.tag()},
                ucxx::TagMaskFull)
            .pythonFuture(false)
            .callbackFunction(
                [weak, arena, once, ticket = ready->ticket](
                    ucs_status_t status, std::shared_ptr<void> arg) {
                  if (!once->tryClaim())
                    return;
                  if (status == UCS_OK &&
                      !arena->retire(
                          ticket, *std::static_pointer_cast<CpuGetTicket>(arg)))
                    status = UCS_ERR_INVALID_PARAM;
                  if (auto self = weak.lock()) {
                    self->enqueueStateEvent(self, [raw = self.get(), status] {
                      if (status != UCS_OK) {
                        LOG(ERROR) << "CPU GET release failed: "
                                   << ucs_status_string(status);
                        raw->close();
                        return;
                      }
                      raw->sendComplete(status, nullptr);
                    });
                  }
                })
            .callbackData(reply)
            .build();
    finishCpuSubmission(endpointRef_->endpoint_, req);
    releases_.push_back(std::move(req));
  } else {
    std::vector<std::shared_ptr<UcxCpuRowPayload>> pendingChunks;
    int64_t pendingBytes = 0;

    auto flushPending = [&pendingChunks, &pendingBytes, &multiState]() {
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
      std::shared_ptr<uint8_t> buf(
          new uint8_t[packedSize], [](uint8_t* p) { delete[] p; });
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
  const size_t numFrames = multiState->frames.size();
  VELOX_CHECK_GT(numFrames, 0, "sendData requires a non-empty data bundle");

  // Build metadata reflecting the packed frame layout.
  UcxCpuRowMetadataMsg metadataMsg;
  metadataMsg.dataSizeBytes = combinedBytes;
  metadataMsg.frameSizes.reserve(numFrames);
  for (const auto& f : multiState->frames) {
    metadataMsg.frameSizes.push_back(static_cast<WireDataSizeType>(f.len));
  }
  if (ready)
    metadataMsg.remainingBytes = ready->encode(cookie_);
  metadataMsg.atEnd = false;

  auto [serializedMetadata, serMetaSize] = metadataMsg.serialize();

  if (!ready) {
    taggedInFlight_ = true;
    awaitTaggedGrant(sequenceNumber, multiState);
  }
  // Send metadata.
  uint64_t metadataTag = cpuTag(getMetadataTag(sourceStream_, sequenceNumber));
  std::weak_ptr<UcxCpuRowExchangeServer> weakMeta = weak_from_this();

  auto metaCtx = std::make_shared<CpuRowMetaSendContext>();
  metaCtx->metadata = serializedMetadata;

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
                        raw->close();
                      }
                    });
              })
          .callbackData(metaCtx)
          .build();
  finishCpuSubmission(endpointRef_->endpoint_, metaRequest);
  metaRequests_.push_back(std::move(metaRequest));

  setState(ServerState::WaitingForSendComplete);
  ++inFlightSends_;
}

void UcxCpuRowExchangeServer::awaitTaggedGrant(
    uint32_t sequence,
    std::shared_ptr<CpuRowMultiSendState> frames) {
  auto grant = std::make_shared<uint8_t>(0);
  auto once = std::make_shared<CpuRowCallbackOnce>();
  auto request =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              grant.get(),
              sizeof(*grant),
              ucxx::Tag{CpuTaggedGrant::tag(producerStream_, sequence)},
              ucxx::TagMaskFull)
          .pythonFuture(false)
          .callbackFunction([weak = weak_from_this(),
                             sequence,
                             once,
                             frames = std::move(frames)](
                                ucs_status_t status,
                                std::shared_ptr<void> arg) mutable {
            if (!once->tryClaim())
              return;
            if (auto self = weak.lock()) {
              self->enqueueStateEvent(
                  self,
                  [raw = self.get(),
                   status,
                   sequence,
                   action = *std::static_pointer_cast<uint8_t>(arg),
                   frames = std::move(frames)]() mutable {
                    if (raw->closed_.load())
                      return;
                    VELOX_CHECK(
                        status == UCS_OK, "Failed to receive CPU data grant");
                    if (action == CpuTaggedGrant::kDiscard) {
                      raw->sendComplete(UCS_OK, std::move(frames));
                      return;
                    }
                    VELOX_CHECK(
                        action == CpuTaggedGrant::kReceive,
                        "Invalid CPU data grant");
                    raw->sendTaggedFrames(sequence, std::move(frames));
                  });
            }
          })
          .callbackData(grant)
          .build();
  finishCpuSubmission(endpointRef_->endpoint_, request);
  releases_.push_back(std::move(request));
}

void UcxCpuRowExchangeServer::sendTaggedFrames(
    uint32_t sequenceNumber,
    std::shared_ptr<CpuRowMultiSendState> multiState) {
  const auto numFrames = multiState->frames.size();
  const auto dataTagBase = cpuTag(getDataTag(sourceStream_, sequenceNumber));
  multiState->completion =
      std::make_unique<CpuRowFrameCompletionTracker>(numFrames);

  std::weak_ptr<UcxCpuRowExchangeServer> weakData = weak_from_this();
  for (size_t frameIdx = 0; frameIdx < numFrames; ++frameIdx) {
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
    finishCpuSubmission(endpointRef_->endpoint_, req);
    dataRequests_.push_back(std::move(req));
  }
}

void UcxCpuRowExchangeServer::sendFinalMetadata() {
  if (finalMetadataSent_) {
    return;
  }

  const uint32_t sequenceNumber = sequenceNumber_++;

  UcxCpuRowMetadataMsg metadataMsg;
  metadataMsg.dataSizeBytes = 0;
  // Server shutdown or a cancelled producer is not a successful empty
  // suffix. Only the receiver can decide to abandon unconsumed rows.
  if (abortRequested_.load() && !peerAborted_) {
    metadataMsg.remainingBytes = {1};
  }
  metadataMsg.atEnd = true;

  auto [serializedMetadata, serMetaSize] = metadataMsg.serialize();
  uint64_t metadataTag = cpuTag(getMetadataTag(sourceStream_, sequenceNumber));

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
  finishCpuSubmission(endpointRef_->endpoint_, metaRequest);
  metaRequests_.push_back(std::move(metaRequest));

  finalMetadataSent_ = true;
  // The end marker has been handed to UCX and the request/context above keep
  // the metadata bytes alive until completion. Match the GPU UCX exchange
  // lifetime rule: producer output is consumed once the final marker is
  // published, not when the send completion callback eventually runs.
  finishDestination();
}
void UcxCpuRowExchangeServer::finishDestination() {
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

void UcxCpuRowExchangeServer::sendComplete(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load(std::memory_order_acquire)) {
    return;
  }
  auto state = std::static_pointer_cast<CpuRowMultiSendState>(arg);
  VELOX_CHECK_GT(inFlightSends_, 0, "sendComplete without in-flight send");
  --inFlightSends_;
  if (state)
    taggedInFlight_ = false;

  if (status == UCS_OK) {
    // Completed UCXX requests are retained for the server lifetime, but their
    // captured send state must not keep payload buffers alive.
    if (state)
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
    close();
  }
}

} // namespace facebook::velox::ucx_exchange
