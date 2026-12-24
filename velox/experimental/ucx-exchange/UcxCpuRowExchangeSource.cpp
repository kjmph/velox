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
#include "velox/experimental/ucx-exchange/UcxCpuRowExchangeSource.h"
#include <fmt/format.h>
#include <folly/String.h>
#include <folly/Uri.h>
#include <folly/io/IOBuf.h>
#include <glog/logging.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include "velox/common/EnumDefine.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/CpuGetArena.h"
#include "velox/experimental/ucx-exchange/CpuRxArena.h"
#include "velox/experimental/ucx-exchange/CpuSelfHandoff.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowMetadataMsg.h"

using namespace facebook::velox::exec;
namespace facebook::velox::ucx_exchange {

namespace {
const folly::
    F14FastMap<UcxCpuRowExchangeSource::ReceiverState, std::string_view>&
    receiverStateNames() {
  static const folly::F14FastMap<
      UcxCpuRowExchangeSource::ReceiverState,
      std::string_view>
      kNames = {
          {UcxCpuRowExchangeSource::ReceiverState::Created, "Created"},
          {UcxCpuRowExchangeSource::ReceiverState::WaitingForHandshakeComplete,
           "WaitingForHandshakeComplete"},
          {UcxCpuRowExchangeSource::ReceiverState::WaitingForHandshakeResponse,
           "WaitingForHandshakeResponse"},
          {UcxCpuRowExchangeSource::ReceiverState::ReadyToReceive,
           "ReadyToReceive"},
          {UcxCpuRowExchangeSource::ReceiverState::WaitingForMetadata,
           "WaitingForMetadata"},
          {UcxCpuRowExchangeSource::ReceiverState::WaitingForReceiveCredit,
           "WaitingForReceiveCredit"},
          {UcxCpuRowExchangeSource::ReceiverState::WaitingForData,
           "WaitingForData"},
          {UcxCpuRowExchangeSource::ReceiverState::DrainingAfterAbort,
           "DrainingAfterAbort"},
          {UcxCpuRowExchangeSource::ReceiverState::Done, "Done"},
      };
  return kNames;
}

int32_t readIntEnv(
    const char* name,
    int32_t defaultValue,
    int32_t minValue,
    int32_t maxValue) {
  const char* env = std::getenv(name);
  if (env == nullptr || *env == '\0') {
    return defaultValue;
  }

  char* end = nullptr;
  errno = 0;
  long value = std::strtol(env, &end, 10);
  if (end == env || *end != '\0' || errno != 0 || value < minValue ||
      value > maxValue) {
    LOG(WARNING) << "Ignoring invalid " << name << "=" << env << " (expected "
                 << minValue << ".." << maxValue << ")";
    return defaultValue;
  }
  return static_cast<int32_t>(value);
}

struct ParsedCpuHandshakeResponse {
  CpuRowDataEndpointMode dataEndpointMode{CpuRowDataEndpointMode::kBootstrap};
  CpuRowHandshakeResponseStatus status{
      CpuRowHandshakeResponseStatus::kAccepted};
  std::string_view serverWorkerAddress;
  uint32_t serverHostIdHash{0};
  uint8_t fetchMode{0};
  uint8_t progress{0};
};

std::string_view handshakeResponseStatusName(
    CpuRowHandshakeResponseStatus status) {
  switch (status) {
    case CpuRowHandshakeResponseStatus::kAccepted:
      return "accepted";
    case CpuRowHandshakeResponseStatus::kTaskRemoved:
      return "task removed";
    case CpuRowHandshakeResponseStatus::kDuplicateServer:
      return "duplicate exchange server";
    case CpuRowHandshakeResponseStatus::kServerUnavailable:
      return "exchange server unavailable";
  }
  return "unknown rejection";
}

struct CpuRowMetadataReceiveContext {
  explicit CpuRowMetadataReceiveContext(size_t size) : buffer(size) {}

  std::vector<uint8_t> buffer;
  CpuRowCallbackOnce callbackOnce;
  int64_t metadataNs{0};
};

ParsedCpuHandshakeResponse parseCpuHandshakeResponse(
    const std::vector<uint8_t>& response) {
  VELOX_CHECK_GE(
      response.size(),
      sizeof(CpuRowHandshakeResponseHeader),
      "CPU HandshakeResponse buffer size ({}) is smaller than header ({})",
      response.size(),
      sizeof(CpuRowHandshakeResponseHeader));

  CpuRowHandshakeResponseHeader header;
  std::memcpy(&header, response.data(), sizeof(header));
  VELOX_CHECK_EQ(
      header.magic,
      kCpuRowHandshakeResponseMagic,
      "CPU HandshakeResponse magic mismatch: {}",
      header.magic);
  VELOX_CHECK_EQ(
      header.version,
      kCpuRowHandshakeResponseVersion,
      "CPU HandshakeResponse unsupported version {}",
      header.version);
  VELOX_CHECK_GE(
      header.headerSize,
      sizeof(CpuRowHandshakeResponseHeader),
      "CPU HandshakeResponse invalid header size {}",
      header.headerSize);
  VELOX_CHECK_LE(
      header.headerSize,
      response.size(),
      "CPU HandshakeResponse header size {} exceeds buffer size {}",
      header.headerSize,
      response.size());
  VELOX_CHECK_LE(
      header.serverWorkerAddressBytes,
      kMaxCpuRowWorkerAddressBytes,
      "CPU HandshakeResponse worker address length {} exceeds limit {}",
      header.serverWorkerAddressBytes,
      kMaxCpuRowWorkerAddressBytes);
  VELOX_CHECK_LE(
      header.serverWorkerAddressBytes,
      response.size() - header.headerSize,
      "CPU HandshakeResponse worker address length {} exceeds remaining bytes {}",
      header.serverWorkerAddressBytes,
      response.size() - header.headerSize);

  const auto* address =
      reinterpret_cast<const char*>(response.data()) + header.headerSize;
  return {
      header.dataEndpointMode,
      header.status,
      std::string_view(address, header.serverWorkerAddressBytes),
      header.serverHostIdHash,
      header.reserved[0],
      header.reserved[1]};
}
} // namespace

VELOX_DEFINE_EMBEDDED_ENUM_NAME(
    UcxCpuRowExchangeSource,
    ReceiverState,
    receiverStateNames)

int32_t UcxCpuRowExchangeSource::backpressureHighWaterMark() {
  static const int32_t kHighWater = readIntEnv(
      "VELOX_UCX_CPU_RECV_QUEUE_HIGH_WATER",
      kDefaultBackpressureHighWaterMark,
      1,
      16384);
  return kHighWater;
}

int32_t UcxCpuRowExchangeSource::backpressureLowWaterMark() {
  static const int32_t kLowWater = [] {
    const int32_t highWater =
        UcxCpuRowExchangeSource::backpressureHighWaterMark();
    const int32_t defaultLowWater =
        std::min(kDefaultBackpressureLowWaterMark, highWater);
    return readIntEnv(
        "VELOX_UCX_CPU_RECV_QUEUE_LOW_WATER", defaultLowWater, 0, highWater);
  }();
  return kLowWater;
}

void UcxCpuRowExchangeSource::setState(ReceiverState newState) {
  state_.store(newState, std::memory_order_seq_cst);
}

UcxCpuRowExchangeSource::UcxCpuRowExchangeSource(
    const std::shared_ptr<Communicator> communicator,
    std::string_view taskId,
    std::string_view host,
    uint16_t port,
    const PartitionKey& partitionKey,
    const std::shared_ptr<UcxCpuRowExchangeQueue> queue)
    : CommElement(communicator, true),
      host_(host),
      port_(port),
      taskId_(taskId),
      partitionKey_(partitionKey),
      partitionKeyHash_(fnv1a_32(partitionKey_.toString())),
      queue_(std::move(queue)) {
  setState(ReceiverState::Created);
}

/* static */
std::shared_ptr<UcxCpuRowExchangeSource> UcxCpuRowExchangeSource::create(
    std::string_view taskId,
    std::string_view url,
    const std::shared_ptr<UcxCpuRowExchangeQueue>& queue) {
  folly::Uri uri(url);
  // The CPU UCX listener follows the cuDF exchange convention:
  // derive the UCX port from the Prestissimo HTTP task URL as HTTP+3.
  const std::string host = uri.host();
  const int httpPort = uri.port();
  VELOX_CHECK(
      !host.empty(),
      "CPU UCX remote split URL is missing host: {}",
      std::string(url));
  VELOX_CHECK_GT(
      httpPort,
      0,
      "CPU UCX remote split URL is missing HTTP port: {}",
      std::string(url));
  VELOX_CHECK_LE(
      httpPort,
      65532,
      "CPU UCX remote split HTTP port is too high to derive UCX port: {}",
      std::string(url));
  uint16_t port = static_cast<uint16_t>(httpPort + 3);
  std::shared_ptr<Communicator> communicator = Communicator::getInstance();
  auto key = extractTaskAndDestinationId(uri.path());
  auto source =
      std::shared_ptr<UcxCpuRowExchangeSource>(new UcxCpuRowExchangeSource(
          communicator, taskId, host, port, key, queue));
  return source;
}

void UcxCpuRowExchangeSource::start() {
  std::lock_guard<std::recursive_mutex> processLock(processMutex_);
  bool expected = false;
  VELOX_CHECK(
      started_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel),
      "UcxCpuRowExchangeSource::start called more than once");
  auto self = getSelfPtr();
  VELOX_CHECK_NOT_NULL(
      self, "UcxCpuRowExchangeSource must be owned by shared_ptr");
  communicator_->registerCommElement(std::move(self));
}

void UcxCpuRowExchangeSource::process() {
  while (true) {
    drainStateEvents();
    if (closed_.load(std::memory_order_acquire)) {
      return;
    }

    // Even a source closed before its first processing pass must handshake:
    // the producer needs the subsequent abort to release this destination.
    // Only communicator shutdown may force cleanup without that handshake.
    if (closeRequested_.load(std::memory_order_acquire) && handshakeAccepted_ &&
        getState() != ReceiverState::DrainingAfterAbort &&
        getState() != ReceiverState::Done) {
      startAbortDrain();
    }

    switch (state_) {
      case ReceiverState::Created: {
        HostPort hp{host_, port_};
        std::shared_ptr<UcxCpuRowExchangeSource> selfPtr = getSelfPtr();
        auto epRef = communicator_->assocEndpointRef(selfPtr, hp);
        if (epRef) {
          setEndpoint(epRef);
          setStateIf(
              ReceiverState::Created,
              ReceiverState::WaitingForHandshakeComplete);
          sendHandshake();
          return;
        }

        auto errorMsg = fmt::format(
            "Failed to connect CPU UCX exchange source to {}:{}, task {}. "
            "The remote split must point at a native worker exposing the CPU "
            "UCX listener; coordinator-routed or HTTP-only exchange edges "
            "cannot be consumed by UcxCpuRowExchange.",
            host_,
            port_,
            partitionKey_.toString());
        LOG(ERROR) << toString() << " " << errorMsg;
        queue_->setError(errorMsg);
        deliverEndMarker();
        setState(ReceiverState::Done);
        continue;
      }
      case ReceiverState::WaitingForHandshakeComplete:
        // Driven by the amSend completion callback (onHandshake).
        return;
      case ReceiverState::WaitingForHandshakeResponse:
        // Driven by the tagRecv completion callback (onHandshakeResponse).
        return;
      case ReceiverState::ReadyToReceive: {
        postReceiveWindow();
        if (dataEndpointAckNeeded_ && !inFlightSequences_.empty()) {
          dataEndpointAckNeeded_ = false;
          sendDataEndpointAck();
        }
        if (getState() == ReceiverState::Done) {
          continue;
        }
        return;
      }
      case ReceiverState::WaitingForMetadata:
        // Legacy state from the single-flight receiver. The pipelined
        // receiver stays ReadyToReceive while sequence-specific callbacks
        // advance individual bundles.
        return;
      case ReceiverState::WaitingForReceiveCredit: {
        if (!pendingDataReceive_) {
          setState(ReceiverState::ReadyToReceive);
          continue;
        }
        if (pauseForBackpressureIfNeeded()) {
          return;
        }
        auto pending = std::move(pendingDataReceive_);
        setState(ReceiverState::ReadyToReceive);
        startDataReceive(std::move(pending));
        continue; // May now authorize the successor; do not wait for data
                  // completion.
      }
      case ReceiverState::WaitingForData:
        // Legacy state from the single-flight receiver.
        return;
      case ReceiverState::DrainingAfterAbort:
        processAbortDrain();
        if (getState() == ReceiverState::Done) {
          continue;
        }
        return;
      case ReceiverState::Done:
        cleanUp();
        return;
    }
  }
}

void UcxCpuRowExchangeSource::cleanUp() {
  if (cleanupStarted_) {
    return;
  }
  cleanupStarted_ = true;
  closed_.store(true, std::memory_order_release);
  releaseFetch();
  if (selfStream_) {
    communicator_->cpuSelfHandoff()->close(partitionKey_, selfStream_);
    selfStream_.reset();
  }

  if (communicator_) {
    // UCP cancellation is supported for tag receives, not tag sends. Retain
    // source control sends until completion, and exact-cancel only receives
    // that provably have no matching producer send after the terminal cutoff.
    if (handshakeRequest_) {
      communicator_->deferRequestCleanup(std::move(handshakeRequest_));
    }
    if (dataEndpointAckRequest_) {
      communicator_->deferRequestCleanup(std::move(dataEndpointAckRequest_));
    }
    if (fetchSend_) {
      communicator_->deferRequestCleanup(std::move(fetchSend_));
    }
    // GETs and RELEASE sends are never passed to tag cancellation.
    for (auto& request : remoteRequests_) {
      communicator_->deferRequestCleanup(std::move(request));
    }
    remoteRequests_.clear();
    remoteKey_.reset();
    if (abortRequest_) {
      communicator_->deferRequestCleanup(std::move(abortRequest_));
    }

    std::vector<std::shared_ptr<ucxx::Request>> receiveRequests;
    receiveRequests.reserve(
        metadataRequests_.size() + dataRequests_.size() +
        (handshakeResponseRequest_ ? 1 : 0));
    if (handshakeResponseRequest_) {
      receiveRequests.push_back(std::move(handshakeResponseRequest_));
    }
    for (auto& req : metadataRequests_) {
      if (req) {
        receiveRequests.push_back(std::move(req));
      }
    }
    metadataRequests_.clear();
    for (auto& req : dataRequests_) {
      if (req) {
        receiveRequests.push_back(std::move(req));
      }
    }
    dataRequests_.clear();
    communicator_->deferTagReceiveCancellation(
        std::move(receiveRequests),
        endpointRef_ ? endpointRef_->progressLane : 0);
  }

  if (endpointRef_) {
    endpointRef_->removeCommElem(getSelfPtr());
    endpointRef_ = nullptr;
  }
  if (communicator_) {
    communicator_->unregister(getSelfPtr());
  }
}

void UcxCpuRowExchangeSource::close() {
  std::lock_guard<std::recursive_mutex> processLock(processMutex_);
  bool expected = false;
  if (!closeRequested_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    return;
  }
  deliverEndMarker();
  if (started_.load(std::memory_order_acquire)) {
    communicator_->addToWorkQueue(getSelfPtr());
  }
}

void UcxCpuRowExchangeSource::forceCloseForShutdown() {
  closeRequested_.store(true, std::memory_order_release);
  deliverEndMarker();
  setState(ReceiverState::Done);
  cleanUp();
}

void UcxCpuRowExchangeSource::resumeFromBackpressure() {
  // close() uses the same mutex. Therefore a callback removed from the
  // exchange queue before close either schedules this source first or observes
  // the close request; it cannot enqueue stale work after close has won.
  std::lock_guard<std::recursive_mutex> processLock(processMutex_);
  if (closeRequested_.load(std::memory_order_acquire) ||
      closed_.load(std::memory_order_acquire)) {
    backpressureActive_.store(false, std::memory_order_release);
    return;
  }
  bool expected = true;
  if (backpressureActive_.compare_exchange_strong(
          expected, false, std::memory_order_acq_rel)) {
    communicator_->addToWorkQueue(getSelfPtr());
  }
}

// ---- private methods ----

PartitionKey UcxCpuRowExchangeSource::extractTaskAndDestinationId(
    std::string_view path) {
  // Path: /v1/task/<taskId>/results/<destinationId>
  std::vector<folly::StringPiece> components;
  folly::split('/', path, components, true);

  VELOX_CHECK_EQ(
      components.size(),
      5,
      "Malformed CPU UCX remote split path: {}",
      std::string(path));
  VELOX_CHECK_EQ(
      components[0], "v1", "Malformed task URL path: {}", std::string(path));
  VELOX_CHECK_EQ(
      components[1], "task", "Malformed task URL path: {}", std::string(path));
  VELOX_CHECK(
      !components[2].empty(),
      "Task URL has empty task ID: {}",
      std::string(path));
  VELOX_CHECK_EQ(
      components[3],
      "results",
      "Malformed task URL path: {}",
      std::string(path));

  const auto destinationText = components[4].str();
  VELOX_CHECK(
      !destinationText.empty() &&
          std::all_of(
              destinationText.begin(),
              destinationText.end(),
              [](unsigned char c) { return std::isdigit(c); }),
      "Illegal destination in task URL: {}",
      std::string(path));

  uint64_t destinationId;
  try {
    destinationId = std::stoull(destinationText);
  } catch (const std::exception& e) {
    VELOX_UNSUPPORTED("Illegal destination in task URL: {}", std::string(path));
  }
  VELOX_CHECK_LE(
      destinationId,
      std::numeric_limits<uint32_t>::max(),
      "Destination in task URL exceeds uint32: {}",
      std::string(path));

  return PartitionKey{
      components[2].str(), static_cast<uint32_t>(destinationId)};
}

std::shared_ptr<UcxCpuRowExchangeSource> UcxCpuRowExchangeSource::getSelfPtr() {
  std::shared_ptr<UcxCpuRowExchangeSource> ptr;
  try {
    ptr = shared_from_this();
  } catch (std::bad_weak_ptr&) {
    ptr = nullptr;
  }
  return ptr;
}

void UcxCpuRowExchangeSource::enqueue(UcxCpuRowReceivedPtr data) {
  std::vector<velox::ContinuePromise> queuePromises;
  CpuRowSlotTrace::Row row{};
  const bool trace = slotTrace_.on && data != nullptr;
  if (trace) {
    row = {nextDeliverySequence_, data->numBytes, data->slotTraceNs, 0, 0, 0};
    if (data->observation) {
      frameWindows_.observe(
          data->observation->postNs, data->observation->lastFrameNs);
    }
  }
  std::vector<std::function<void()>> wakes;
  {
    std::lock_guard<std::mutex> l(queue_->mutex());
    if (data && cpuRowFetchMode() != CpuRowFetchMode::Legacy) {
      fetchReservations_.settle(
          nextDeliverySequence_, data->numBytes, queue_->fetchBudget);
      observedBytes_ += data->numBytes;
      wakes = queue_->takeFetchWakesLocked();
    }
    queue_->enqueueLocked(
        std::move(data), queuePromises, trace ? &row : nullptr);
  }
  if (trace) {
    if (row[3] != 0) {
      emptyWaitNs_ += row[4] - row[3];
    }
    slotTrace_.add(row);
  }
  for (auto& wake : wakes) {
    wake();
  }
  for (auto& promise : queuePromises) {
    promise.setValue();
  }
}

void UcxCpuRowExchangeSource::deliverEndMarker() {
  if (!registered_.load(std::memory_order_acquire)) {
    return;
  }
  bool expected = false;
  if (!endMarkerDelivered_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    return;
  }
  enqueue(nullptr);
}

void UcxCpuRowExchangeSource::setEndpoint(
    std::shared_ptr<EndpointRef> endpointRef) {
  endpointRef_ = std::move(endpointRef);
}

void UcxCpuRowExchangeSource::sendHandshake() {
  const auto& layout = communicator_->progressLayout();
  const auto target = layout.route(host_, port_);
  if (communicator_->cpuSelfHandoff() && !target.crossHost &&
      port_ == communicator_->getListenerPort()) {
    selfStream_ = communicator_->cpuSelfHandoff()->open(partitionKey_);
  }
  std::string workerAddress =
      communicator_->getWorkerAddress(!target.crossHost);
  VELOX_CHECK_LE(
      workerAddress.size(),
      std::numeric_limits<uint32_t>::max(),
      "UCX worker address is too large: {} bytes",
      workerAddress.size());

  CpuRowHandshakeHeader header{};
  const auto flow = cpuRowFetchWireMode(target.crossHost);
  if (layout.enabled()) {
    header.headerSize += 2;
  } else if (flow != 0) {
    ++header.headerSize;
  }
  auto handshakeReq = std::make_shared<std::vector<uint8_t>>(
      header.headerSize + workerAddress.size());
  if (layout.enabled()) {
    (*handshakeReq)[sizeof(header) + 1] = layout.receipt(target.remote);
  }
  if (flow != 0) {
    (*handshakeReq)[sizeof(header)] = flow;
  }
  header.sourceWorkerAddressBytes = static_cast<uint32_t>(workerAddress.size());
  header.sourceHostIdHash = communicator_->getHostIdHash();

  auto* handshake = &header.handshake;
  handshake->destination = partitionKey_.destination;
  strncpy(
      handshake->taskId,
      partitionKey_.taskId.c_str(),
      sizeof(handshake->taskId) - 1);
  handshake->taskId[sizeof(handshake->taskId) - 1] = '\0';
  handshake->workerId = communicator_->getWorkerId();

  std::memcpy(handshakeReq->data(), &header, sizeof(header));
  if (!workerAddress.empty()) {
    std::memcpy(
        handshakeReq->data() + header.headerSize,
        workerAddress.data(),
        workerAddress.size());
  }

  // Dispatch to the CPU-specific AM callback. This is the only piece
  // that diverges from the cudf source: same HandshakeMsg struct, but
  // a different callback id, so the cudf Acceptor never sees it.
  ucxx::AmReceiverCallbackInfo info(
      communicator_->kAmCallbackOwner, communicator_->kAmCpuCallbackId);
  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  handshakeRequest_ =
      endpointRef_->endpoint_
          ->amSendBuilder(
              handshakeReq->data(), handshakeReq->size(), UCS_MEMORY_TYPE_HOST)
          .receiverCallbackInfo(info)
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
                    raw->onHandshake(status, std::move(arg));
                  });
            }
          })
          .callbackData(handshakeReq)
          .build();
}

void UcxCpuRowExchangeSource::onHandshake(
    ucs_status_t status,
    std::shared_ptr<void> /*arg*/) {
  if (closed_.load(std::memory_order_acquire)) {
    deliverEndMarker();
    return;
  }
  if (getState() != ReceiverState::WaitingForHandshakeComplete) {
    return;
  }
  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to send CPU handshake to host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    LOG(ERROR) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
  } else {
    setStateIf(
        ReceiverState::WaitingForHandshakeComplete,
        ReceiverState::WaitingForHandshakeResponse);
    receiveHandshakeResponse();
  }
}

void UcxCpuRowExchangeSource::receiveHandshakeResponse() {
  auto responseBuffer = std::make_shared<std::vector<uint8_t>>(
      sizeof(CpuRowHandshakeResponseHeader) + kMaxCpuRowWorkerAddressBytes);
  uint64_t responseTag = getHandshakeResponseTag(partitionKeyHash_);

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  handshakeResponseRequest_ =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              responseBuffer->data(),
              responseBuffer->size(),
              ucxx::Tag{responseTag},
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
                    raw->onHandshakeResponse(status, std::move(arg));
                  });
            }
          })
          .callbackData(responseBuffer)
          .build();
}

void UcxCpuRowExchangeSource::onHandshakeResponse(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load(std::memory_order_acquire)) {
    deliverEndMarker();
    return;
  }
  if (getState() != ReceiverState::WaitingForHandshakeResponse) {
    return;
  }
  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to receive CPU HandshakeResponse from host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    LOG(ERROR) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }

  auto responseBuffer = std::static_pointer_cast<std::vector<uint8_t>>(arg);
  const auto response = parseCpuHandshakeResponse(*responseBuffer);

  if (response.status != CpuRowHandshakeResponseStatus::kAccepted ||
      response.dataEndpointMode == CpuRowDataEndpointMode::kRejected) {
    const auto rejectionReason =
        response.status == CpuRowHandshakeResponseStatus::kAccepted
        ? std::string_view{"rejected"}
        : handshakeResponseStatusName(response.status);
    std::string errorMsg = fmt::format(
        "CPU exchange producer rejected the handshake from host {}:{}, task "
        "{}: {} (status={})",
        host_,
        port_,
        partitionKey_.toString(),
        rejectionReason,
        static_cast<int>(response.status));
    LOG(ERROR) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }

  if (response.dataEndpointMode ==
      CpuRowDataEndpointMode::kSameHostWorkerAddress) {
    if (response.serverWorkerAddress.empty() ||
        !communicator_->hasSameHostTransportIdentity(
            response.serverHostIdHash)) {
      std::string errorMsg = fmt::format(
          "CPU HandshakeResponse selected same-host worker-address endpoint "
          "for task {}, but server address is unavailable or host identity "
          "does not match (serverHostIdHash={})",
          partitionKey_.toString(),
          response.serverHostIdHash);
      LOG(ERROR) << errorMsg;
      queue_->setError(errorMsg);
      deliverEndMarker();
      setState(ReceiverState::Done);
      return;
    }

    auto dataEpRef = communicator_->createSameHostEndpointRefFromWorkerAddress(
        response.serverWorkerAddress, host_, response.serverHostIdHash);
    if (!dataEpRef) {
      std::string errorMsg = fmt::format(
          "Failed to create CPU same-host data endpoint to host {}:{}, task {}",
          host_,
          port_,
          partitionKey_.toString());
      LOG(ERROR) << errorMsg;
      queue_->setError(errorMsg);
      deliverEndMarker();
      setState(ReceiverState::Done);
      return;
    }

    auto self = getSelfPtr();
    dataEpRef->addCommElem(self);
    if (endpointRef_ && endpointRef_ != dataEpRef) {
      endpointRef_->removeCommElem(self);
    }
    endpointRef_ = std::move(dataEpRef);
    dataEndpointPeerHostIdHash_ = response.serverHostIdHash;
  } else if (response.dataEndpointMode != CpuRowDataEndpointMode::kBootstrap) {
    std::string errorMsg = fmt::format(
        "CPU HandshakeResponse selected unsupported dataEndpointMode={} for "
        "task {}",
        static_cast<int>(response.dataEndpointMode),
        partitionKey_.toString());
    LOG(ERROR) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }

  handshakeAccepted_ = true;
  const auto& layout = communicator_->progressLayout();
  const auto target = layout.route(host_, port_);
  if (response.fetchMode != cpuRowFetchWireMode(target.crossHost) ||
      response.progress != layout.receipt(target.remote) ||
      endpointRef_->progressLane != target.local ||
      ((layout.dedicatedShm() || communicator_->requireLocalAddress()) &&
       !target.crossHost &&
       response.dataEndpointMode !=
           CpuRowDataEndpointMode::kSameHostWorkerAddress) ||
      (target.crossHost &&
       response.dataEndpointMode != CpuRowDataEndpointMode::kBootstrap)) {
    // An older producer ignored the extension. It is READY-gated: abort it
    // on the selected endpoint without ever starting normal data exchange.
    queue_->setError(
        "CPU FETCH mode or progress lane did not match the producer");
    closeRequested_.store(true);
    deliverEndMarker();
    startAbortDrain();
    return;
  }
  if (target.crossHost) {
    remoteProgressLane_ = static_cast<int>(endpointRef_->progressLane);
    remoteMode_ = cpuGetMode();
  }
  // Both the bootstrap and same-host data paths are READY-gated. Post the
  // first metadata receive before sending this ACK so the producer can never
  // run ahead into UCX's unexpected-message queue.
  dataEndpointAckNeeded_ = true;
  if (closeRequested_.load(std::memory_order_acquire)) {
    startAbortDrain();
  } else {
    setStateIf(
        ReceiverState::WaitingForHandshakeResponse,
        ReceiverState::ReadyToReceive);
  }
}

void UcxCpuRowExchangeSource::sendDataEndpointAck() {
  auto ack = std::make_shared<CpuRowHandshakeAckHeader>();
  uint64_t ackTag = getHandshakeAckTag(partitionKeyHash_);

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  dataEndpointAckRequest_ =
      endpointRef_->endpoint_
          ->tagSendBuilder(ack.get(), sizeof(*ack), ucxx::Tag{ackTag})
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

void UcxCpuRowExchangeSource::onDataEndpointAck(
    ucs_status_t status,
    std::shared_ptr<void> /*arg*/) {
  if (closed_.load(std::memory_order_acquire)) {
    return;
  }
  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to send CPU data endpoint ACK to host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    LOG(ERROR) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
  } else {
    communicator_->logUnexpectedSameHostEndpointTransport(
        endpointRef_, dataEndpointPeerHostIdHash_, port_);
  }
}

void UcxCpuRowExchangeSource::sendAbort() {
  if (abortSent_ || !handshakeAccepted_) {
    return;
  }
  abortSent_ = true;

  auto abort = std::make_shared<CpuRowAbortHeader>();
  const uint64_t abortTag = getCpuRowAbortTag(partitionKeyHash_);
  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  abortRequest_ =
      endpointRef_->endpoint_
          ->tagSendBuilder(abort.get(), sizeof(*abort), ucxx::Tag{abortTag})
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
                    raw->onAbortSent(status, std::move(arg));
                  });
            }
          })
          .callbackData(abort)
          .build();
}

void UcxCpuRowExchangeSource::onAbortSent(
    ucs_status_t status,
    std::shared_ptr<void> /*arg*/) {
  if (closed_.load(std::memory_order_acquire) || status == UCS_OK) {
    return;
  }

  const auto errorMsg = fmt::format(
      "Failed to send CPU abort control to host {}:{}, task {}: {}",
      host_,
      port_,
      partitionKey_.toString(),
      ucs_status_string(status));
  LOG(ERROR) << errorMsg;
  queue_->setError(errorMsg);
  setState(ReceiverState::Done);
}

void UcxCpuRowExchangeSource::startAbortDrain() {
  if (!handshakeAccepted_ || getState() == ReceiverState::Done) {
    return;
  }
  setState(ReceiverState::DrainingAfterAbort);
  backpressureActive_.store(false, std::memory_order_release);
  completedData_.clear();

  // Metadata may already be parked waiting for consumer credit. The producer
  // has committed the advertised frames, so receive and discard them even when
  // the consumer queue is above its high-water mark.
  if (pendingDataReceive_) {
    auto pending = std::move(pendingDataReceive_);
    startDataReceive(std::move(pending));
  }

  // The producer is READY-gated, so this receive is always posted before the
  // abort can make it publish its terminal metadata record.
  if (atEnd_) {
    processAbortDrain();
    return;
  }
  if (inFlightSequences_.empty()) {
    const auto sequenceNumber = nextMetadataSequence_++;
    inFlightSequences_.insert(sequenceNumber);
    getMetadata(sequenceNumber);
  }
  sendAbort();
}

void UcxCpuRowExchangeSource::processAbortDrain() {
  if (atEnd_) {
    if (inFlightSequences_.empty()) {
      deliverEndMarker();
      setState(ReceiverState::Done);
    }
    return;
  }
  if (pendingDataReceive_) {
    auto pending = std::move(pendingDataReceive_);
    startDataReceive(std::move(pending));
    return;
  }
  if (inFlightSequences_.empty()) {
    const auto sequenceNumber = nextMetadataSequence_++;
    inFlightSequences_.insert(sequenceNumber);
    getMetadata(sequenceNumber);
  }
  sendAbort();
}

bool UcxCpuRowExchangeSource::reserveFetch() {
  if (cpuRowFetchMode() == CpuRowFetchMode::Legacy) {
    return true;
  }
  std::lock_guard<std::mutex> l(queue_->mutex());
  if (fetchReservations_.acquire(nextMetadataSequence_, queue_->fetchBudget)) {
    queue_->eraseFetchWaiterLocked(this);
    return true;
  }
  auto weak = weak_from_this();
  if (queue_->fetchWaiters
          .emplace(
              this,
              [weak] {
                if (auto self = weak.lock()) {
                  self->communicator_->addToWorkQueue(self);
                }
              })
          .second) {
    ++budgetParks_;
    if (!cpuRowFetchWindow().from.empty()) {
      queue_->fetchBudget.byteWait.park(CpuRowSlotTrace::now());
    }
  }
  return false;
}

void UcxCpuRowExchangeSource::releaseFetch() {
  if (cpuRowFetchMode() == CpuRowFetchMode::Legacy) {
    return;
  }
  std::vector<std::function<void()>> wakes;
  {
    std::lock_guard<std::mutex> l(queue_->mutex());
    queue_->eraseFetchWaiterLocked(this);
    if (fetchReservations_.count) {
      fetchReservations_.releaseAll(queue_->fetchBudget);
      wakes = queue_->takeFetchWakesLocked();
    }
  }
  for (auto& wake : wakes) {
    wake();
  }
}

void UcxCpuRowExchangeSource::sendFetch(uint32_t sequence) {
  VELOX_CHECK(
      sequence == fetchesSent_ && fetchReservations_.count > 0 &&
          fetchReservations_.count <= cpuRowFetchDepth(),
      "CPU FETCH without sequential, bounded credit");
  if (slotTrace_.on) {
    peakCredits_ = std::max(peakCredits_, fetchReservations_.count);
    grantsAhead_ += sequence != nextDeliverySequence_;
  }
  if (fetchSend_ && !fetchSend_->isCompleted()) {
    communicator_->deferRequestCleanup(std::move(fetchSend_));
  }
  auto grant = std::make_shared<CpuRowFetchGrant>();
  grant->sequence = sequence;
  auto weak = weak_from_this();
  auto once = std::make_shared<CpuRowCallbackOnce>();
  fetchSend_ =
      endpointRef_->endpoint_
          ->tagSendBuilder(
              grant.get(),
              sizeof(*grant),
              ucxx::Tag{getCpuRowFetchTag(partitionKeyHash_)})
          .pythonFuture(false)
          .callbackFunction(
              [weak, once](ucs_status_t status, std::shared_ptr<void>) {
                if (once->tryClaim() && status != UCS_OK) {
                  if (auto self = weak.lock()) {
                    self->enqueueStateEvent(self, [raw = self.get(), status] {
                      if (!raw->closed_.load()) {
                        raw->queue_->setError(
                            fmt::format(
                                "CPU FETCH send failed: {}",
                                ucs_status_string(status)));
                        raw->close();
                      }
                    });
                  }
                }
              })
          .callbackData(grant)
          .build();
  ++fetchesSent_;
}

void UcxCpuRowExchangeSource::postReceiveWindow() {
  while (!atEnd_ && !closeRequested_.load(std::memory_order_acquire) &&
         !closed_.load(std::memory_order_acquire) &&
         (cpuRowFetchMode() == CpuRowFetchMode::Pull
              ? pullWindow_.mayGrant(
                    nextMetadataSequence_,
                    nextDeliverySequence_,
                    cpuRowFetchDepth())
              : inFlightSequences_.empty())) {
    if ((cpuRowFetchMode() != CpuRowFetchMode::Legacy ||
         !inFlightSequences_.empty()) &&
        pauseForBackpressureIfNeeded()) {
      break;
    }

    if (!reserveFetch()) {
      break;
    }
    auto sequenceNumber = nextMetadataSequence_++;
    inFlightSequences_.insert(sequenceNumber);
    getMetadata(sequenceNumber);
    if (cpuRowFetchMode() == CpuRowFetchMode::Pull &&
        !cpuPublishesReady(remoteMode_)) {
      sendFetch(sequenceNumber);
    }
  }
}

bool UcxCpuRowExchangeSource::pauseForBackpressureIfNeeded() {
  std::lock_guard<std::mutex> l(queue_->mutex());
  // A registered source stays parked until the low-water consumer path removes
  // its callback and clears this flag. Unrelated communicator events must not
  // resume it merely because the queue dipped below the high-water threshold.
  if (backpressureActive_.load(std::memory_order_acquire)) {
    return true;
  }
  const auto high = queue_->fetchBudget.marks.high;
  if (queue_->size() <= high) {
    return false;
  }

  bool expected = false;
  if (!backpressureActive_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    return true;
  }

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  const bool registered =
      queue_->registerBackpressuredSourceLocked(this, high, [weak]() {
        if (auto source = weak.lock()) {
          source->resumeFromBackpressure();
        }
      });
  VELOX_CHECK(
      registered,
      "CPU row source queue drained while holding its backpressure lock");
  return true;
}

void UcxCpuRowExchangeSource::getMetadata(uint32_t sequenceNumber) {
  // Bound only the tested direct FETCH protocol, including packed local
  // tags. The same-process inbox can describe many more uncoalesced pages.
  static const size_t capacity = []() -> size_t {
    const auto* raw = std::getenv("VELOX_UCX_CPU_COMPACT_METADATA");
    const bool compact = cpuRxEnabled(raw, "VELOX_UCX_CPU_COMPACT_METADATA") &&
        cpuGetMode() == CpuGetMode::Direct &&
        cpuRowFetchMode() == CpuRowFetchMode::Pull;
    const auto size =
        compact ? UcxCpuRowMetadataMsg::kCompactBytes : kMaxMetaBufSize;
    if (raw) {
      LOG(INFO) << "VERA_CPU_METADATA_RX_BYTES=" << size;
    }
    return size;
  }();
  const size_t bytes = selfStream_ ? kMaxMetaBufSize : capacity;
  auto metadataReq = std::make_shared<CpuRowMetadataReceiveContext>(bytes);
  uint64_t metadataTag = getMetadataTag(partitionKeyHash_, sequenceNumber);

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  auto request =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              reinterpret_cast<void*>(metadataReq->buffer.data()),
              metadataReq->buffer.size(),
              ucxx::Tag{metadataTag},
              ucxx::TagMaskFull)
          .pythonFuture(false)
          .callbackFunction([weak,
                             sequenceNumber,
                             task = partitionKey_.toString()](
                                ucs_status_t status,
                                std::shared_ptr<void> arg) {
            auto context =
                std::static_pointer_cast<CpuRowMetadataReceiveContext>(arg);
            if (!context->callbackOnce.tryClaim()) {
              LOG(WARNING)
                  << "Ignoring duplicate CPU metadata receive completion for "
                  << task << " sequence=" << sequenceNumber
                  << " status=" << ucs_status_string(status);
              return;
            }
            if (CpuRowBundleObservation::enabled() && status == UCS_OK) {
              context->metadataNs = CpuRowBundleObservation::now();
            }
            if (auto self = weak.lock()) {
              self->enqueueStateEvent(
                  self,
                  [raw = self.get(),
                   sequenceNumber,
                   status,
                   arg = std::move(arg)]() mutable {
                    raw->onMetadata(sequenceNumber, status, std::move(arg));
                  });
            }
          })
          .callbackData(metadataReq)
          .build();
  metadataRequests_.push_back(std::move(request));
}

void UcxCpuRowExchangeSource::onMetadata(
    uint32_t sequenceNumber,
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  VELOX_CHECK_NOT_NULL(arg, "Didn't get metadata receive context");
  auto metadataContext =
      std::static_pointer_cast<CpuRowMetadataReceiveContext>(arg);
  // The completed UCXX Request is retained for the source lifetime, but it
  // must not pin a 1 MiB receive buffer per bundle. Move the bytes into this
  // state-machine event so the context retained by the Request is empty.
  auto metadataBuffer = std::move(metadataContext->buffer);

  if (closed_.load(std::memory_order_acquire)) {
    deliverEndMarker();
    return;
  }
  if (getState() == ReceiverState::Done) {
    return;
  }
  if (!inFlightSequences_.count(sequenceNumber)) {
    return;
  }

  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to receive CPU metadata from host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    LOG(ERROR) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }

  VELOX_CHECK(!metadataBuffer.empty(), "CPU metadata receive buffer is empty");

  auto ptr = std::make_shared<DataAndMetadata>();
  ptr->metadataNs = metadataContext->metadataNs;
  ptr->sequenceNumber = sequenceNumber;
  if (slotTrace_.on) {
    ptr->slotMetadataNs =
        CpuRowSlotTrace::now(); // after successful metadata receive
  }
  ptr->metadata = UcxCpuRowMetadataMsg::deserialize(
      metadataBuffer.data(), metadataBuffer.size());

  if (ptr->metadata.atEnd) {
    if (cpuRowFetchMode() != CpuRowFetchMode::Legacy &&
        !ptr->metadata.remainingBytes.empty()) {
      queue_->setError(
          "CPU FETCH response exceeds grant or has invalid control; benchmark invalid");
    }
    atEnd_ = true;
    endSequence_ = sequenceNumber;
    inFlightSequences_.erase(sequenceNumber);
    if (getState() == ReceiverState::DrainingAfterAbort) {
      processAbortDrain();
    } else {
      drainCompletedData();
    }
    return;
  }

  if (getState() == ReceiverState::DrainingAfterAbort) {
    startDataReceive(std::move(ptr));
    return;
  }

  if (pauseForBackpressureIfNeeded()) {
    pendingDataReceive_ = std::move(ptr);
    setState(ReceiverState::WaitingForReceiveCredit);
    return;
  }

  startDataReceive(std::move(ptr));
}

void UcxCpuRowExchangeSource::startDataReceive(
    std::shared_ptr<DataAndMetadata> ptr) {
  VELOX_CHECK_NOT_NULL(ptr);
  if (cpuRowFetchMode() != CpuRowFetchMode::Legacy &&
      static_cast<uint64_t>(ptr->metadata.dataSizeBytes) >
          CpuRowFetchBudget::kGrant) {
    queue_->setError(
        "CPU FETCH producer advertised more than the response allowance");
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }
  const size_t numFrames = ptr->metadata.frameSizes.size();
  if (cpuDirectPages(remoteMode_) && numFrames > CpuGetTicket::kMaxRanges) {
    queue_->setError("Too many CPU direct GET ranges");
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }
  VELOX_CHECK_GT(
      numFrames, 0, "Non-end metadata must carry at least one frame");

  int64_t totalFrameBytes = 0;
  for (auto frameSize : ptr->metadata.frameSizes) {
    VELOX_CHECK_GT(frameSize, 0, "Frame size must be positive");
    VELOX_CHECK_LE(
        frameSize,
        ptr->metadata.dataSizeBytes - totalFrameBytes,
        "CPU row metadata frame bytes overflow total data size");
    totalFrameBytes += frameSize;
  }
  VELOX_CHECK_EQ(
      totalFrameBytes,
      ptr->metadata.dataSizeBytes,
      "CPU row metadata frame bytes do not match total data size");

  if (remoteMode_ == CpuGetMode::Off && !ptr->metadata.remainingBytes.empty()) {
    const auto sequence = ptr->sequenceNumber;
    const auto& marker = ptr->metadata.remainingBytes;
    try {
      if (!selfStream_ || marker.size() != 2 ||
          marker[0] != CpuSelfStream::kMarker || marker[1] != sequence) {
        throw std::logic_error("Unexpected CPU self descriptor");
      }
      if (ptr->metadataNs) {
        ptr->postNs = CpuRowBundleObservation::now();
      }
      ptr->frameBufs = selfStream_->take(sequence, ptr->metadata.frameSizes);
      if (ptr->metadataNs) {
        ptr->lastFrameNs = CpuRowBundleObservation::now();
      }
      if (getState() != ReceiverState::DrainingAfterAbort) {
        pullWindow_.framesPosted(sequence);
      }
    } catch (const std::exception& e) {
      queue_->setError(fmt::format("CPU self handoff failed: {}", e.what()));
      deliverEndMarker();
      setState(ReceiverState::Done);
      return;
    }
    // Use the normal credit settlement, FIFO, abort drain and IOBuf freeFn.
    // No RX arena allocation, payload request or completion callback.
    onData(sequence, UCS_OK, std::move(ptr));
    return;
  }

  // Allocate one buffer per frame. The receiver stitches them into an
  // IOBuf chain on the last completion; no coalesce, no extra
  // memcpy. PrestoSerializer's stream walks the chain natively.
  ptr->frameBufs.reserve(numFrames);
  std::shared_ptr<CpuDirectPool::Page> page;
  // Same-host streams keep remoteMode_ == Off. Select by the receiving
  // lane, not the wire mode, so tags and direct GETs use the same pool.
  if (const auto& rx = communicator_->cpuRxArena(endpointRef_->progressLane)) {
    using Path = CpuRxArena::Path;
    const auto path = cpuReadsRemote(remoteMode_)   ? Path::Get
        : port_ == communicator_->getListenerPort() ? Path::Self
                                                    : Path::Peer;
    page = rx->acquire(totalFrameBytes, path);
  } else if (cpuReceiveArena(remoteMode_)) {
    auto arena = communicator_->cpuGetArena(endpointRef_->progressLane);
    page = arena->receive->pool()->reserve(totalFrameBytes);
    if (!page) {
      ++arena->errors;
      queue_->setError(
          "CPU registered receive arena exhausted; no grant issued");
      deliverEndMarker();
      setState(ReceiverState::Done);
      return;
    }
  }
  size_t offset = 0;
  for (size_t i = 0; i < numFrames; ++i) {
    if (page) {
      // Aliasing shared_ptr: retain the exact same lease through Velox's last
      // IOBuf, even after DONE has returned the on-wire slot to the pool.
      ptr->frameBufs.emplace_back(page, page->data() + offset);
      offset += ptr->metadata.frameSizes[i];
    } else {
      ptr->frameBufs.push_back(communicator_->cpuFramePool().acquire(
          CpuFramePool::Kind::Receive, ptr->metadata.frameSizes[i]));
    }
  }
  ptr->completion = std::make_unique<CpuRowFrameCompletionTracker>(numFrames);

  const auto sequenceNumber = ptr->sequenceNumber;
  uint64_t dataTag = getDataTag(partitionKeyHash_, sequenceNumber);

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  // Post N tagRecvs all sharing the same dataTag. UCX guarantees FIFO
  // order on the (sender, receiver, tag) triple, so frames match the
  // sender's tagSend order and our frameBufs[i] receives the right
  // bytes. The indexed completion tracker ignores repeated callbacks for the
  // same frame; the last unique completion invokes onData with UCS_OK (or the
  // first error seen).
  if (ptr->metadataNs) {
    ptr->postNs = CpuRowBundleObservation::now();
  }
  if (remoteMode_ == CpuGetMode::Put) {
    auto arena = communicator_->cpuGetArena(endpointRef_->progressLane);
    try {
      ptr->ticket = CpuPutOffer::decode(
          ptr->metadata.remainingBytes, sequenceNumber, totalFrameBytes);
      ptr->metadata.remainingBytes.clear();
      auto grant =
          std::make_shared<CpuPutGrant>(arena->grant(ptr->ticket, page));
      ptr->expectedPut = grant->done;
      auto once = std::make_shared<CpuRowCallbackOnce>();
      auto receive =
          endpointRef_->endpoint_
              ->tagRecvBuilder(
                  &ptr->actualPut,
                  sizeof(ptr->actualPut),
                  ucxx::Tag{dataTag},
                  ucxx::TagMaskFull)
              .pythonFuture(false)
              .callbackFunction(
                  [weak, once, sequenceNumber](
                      ucs_status_t rc, std::shared_ptr<void> ctx) {
                    if (!once->tryClaim())
                      return;
                    if (auto self = weak.lock()) {
                      self->enqueueStateEvent(
                          self,
                          [raw = self.get(),
                           rc,
                           sequenceNumber,
                           ctx = std::move(ctx)]() mutable {
                            raw->onData(sequenceNumber, rc, std::move(ctx));
                          });
                    }
                  })
              .callbackData(ptr)
              .build();
      dataRequests_.push_back(std::move(receive));
      // A grant can complete immediately. Both the destination pin and DONE
      // receive are established before its bytes become visible to the peer.
      auto request =
          endpointRef_->endpoint_
              ->tagSendBuilder(
                  grant.get(),
                  grant->wireSize(),
                  ucxx::Tag{ptr->ticket.tag(partitionKeyHash_)})
              .pythonFuture(false)
              .callbackFunction(
                  [arena, weak](ucs_status_t rc, std::shared_ptr<void>) {
                    if (rc != UCS_OK) {
                      ++arena->errors;
                      if (auto self = weak.lock()) {
                        self->enqueueStateEvent(self, [raw = self.get()] {
                          if (!raw->closed_.load()) {
                            raw->queue_->setError("CPU PUT grant failed");
                            raw->deliverEndMarker();
                            raw->setState(ReceiverState::Done);
                          }
                        });
                      }
                    }
                  })
              .callbackData(grant)
              .build();
      remoteRequests_.push_back(std::move(request));
      ++arena->grants;
      if (getState() != ReceiverState::DrainingAfterAbort)
        pullWindow_.framesPosted(sequenceNumber);
    } catch (const std::exception& e) {
      ++arena->errors;
      queue_->setError(fmt::format("CPU PUT receive failed: {}", e.what()));
      deliverEndMarker();
      setState(ReceiverState::Done);
    }
    return;
  }
  if (cpuReadsRemote(remoteMode_)) {
    try {
      const bool direct = cpuDirectPages(remoteMode_);
      if (!direct) {
        VELOX_CHECK_EQ(numFrames, 1);
      }
      const std::vector<int64_t> noRanges;
      auto ready = CpuGetReady::decode(
          ptr->metadata.remainingBytes,
          sequenceNumber,
          totalFrameBytes,
          direct ? ptr->metadata.frameSizes : noRanges);
      if (sequenceNumber == 0) {
        remoteKey_ =
            std::make_shared<CpuGetRemote>(endpointRef_->endpoint_, ready);
        remoteKey_->requireRc();
        ++communicator_->cpuGetArena(endpointRef_->progressLane)->streams;
      }
      VELOX_CHECK_NOT_NULL(remoteKey_);
      ptr->ticket = ready.ticket;
      ptr->remote = remoteKey_;
      ptr->metadata.remainingBytes.clear();
      for (size_t i = 0; i < numFrames; ++i) {
        auto* dst = ptr->frameBufs[i].get();
        auto request =
            (direct ? ptr->remote->readDirect(
                          dst, ready.offsets.at(i), ptr->metadata.frameSizes[i])
                    : ptr->remote->read(dst, ptr->ticket))
                .pythonFuture(false)
                .callbackFunction([weak, sequenceNumber, i](
                                      ucs_status_t status,
                                      std::shared_ptr<void> arg) {
                  auto data = std::static_pointer_cast<DataAndMetadata>(arg);
                  const auto result = data->completion->complete(i, status);
                  if (result.state !=
                      CpuRowFrameCompletionTracker::State::kComplete) {
                    return;
                  }
                  if (data->metadataNs) {
                    data->lastFrameNs = CpuRowBundleObservation::now();
                  }
                  if (auto self = weak.lock()) {
                    self->enqueueStateEvent(
                        self,
                        [raw = self.get(),
                         sequenceNumber,
                         status = result.finalStatus,
                         arg = std::move(arg)]() mutable {
                          raw->onData(sequenceNumber, status, std::move(arg));
                        });
                  }
                })
                .callbackData(ptr)
                .build();
        remoteRequests_.push_back(std::move(request));
      }
      if (getState() != ReceiverState::DrainingAfterAbort) {
        pullWindow_.framesPosted(sequenceNumber);
      }
    } catch (const std::exception& e) {
      queue_->setError(fmt::format("CPU READY/GET failed: {}", e.what()));
      deliverEndMarker();
      setState(ReceiverState::Done);
    }
    return;
  }
  for (size_t i = 0; i < numFrames; ++i) {
    auto req =
        endpointRef_->endpoint_
            ->tagRecvBuilder(
                ptr->frameBufs[i].get(),
                ptr->metadata.frameSizes[i],
                ucxx::Tag{dataTag},
                ucxx::TagMaskFull)
            .pythonFuture(false)
            .callbackFunction(
                [weak, frameIndex = i, task = partitionKey_.toString()](
                    ucs_status_t status, std::shared_ptr<void> arg) {
                  auto state = std::static_pointer_cast<DataAndMetadata>(arg);
                  const auto result =
                      state->completion->complete(frameIndex, status);
                  if (result.state ==
                      CpuRowFrameCompletionTracker::State::kDuplicate) {
                    LOG(WARNING)
                        << "Ignoring duplicate CPU data receive completion for "
                        << task << " sequence=" << state->sequenceNumber
                        << " frame=" << frameIndex
                        << " status=" << ucs_status_string(status);
                    return;
                  }
                  if (result.state ==
                      CpuRowFrameCompletionTracker::State::kPending) {
                    return;
                  }
                  if (state->metadataNs) {
                    state->lastFrameNs = CpuRowBundleObservation::now();
                  }
                  if (auto self = weak.lock()) {
                    self->enqueueStateEvent(
                        self,
                        [raw = self.get(),
                         sequenceNumber = state->sequenceNumber,
                         finalStatus = result.finalStatus,
                         arg = std::move(arg)]() mutable {
                          raw->onData(
                              sequenceNumber, finalStatus, std::move(arg));
                        });
                  }
                })
            .callbackData(ptr)
            .build();
    dataRequests_.push_back(std::move(req));
  }
  if (cpuRowFetchMode() == CpuRowFetchMode::Pull &&
      getState() != ReceiverState::DrainingAfterAbort) {
    pullWindow_.framesPosted(sequenceNumber);
  }
}

void UcxCpuRowExchangeSource::onData(
    uint32_t sequenceNumber,
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (closed_.load(std::memory_order_acquire)) {
    deliverEndMarker();
    return;
  }
  if (getState() == ReceiverState::Done) {
    return;
  }
  if (!inFlightSequences_.count(sequenceNumber)) {
    return;
  }

  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to receive CPU data from host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    LOG(ERROR) << toString() << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
  } else {
    auto ptr = std::static_pointer_cast<DataAndMetadata>(arg);
    VELOX_CHECK_EQ(ptr->sequenceNumber, sequenceNumber);
    if (remoteMode_ != CpuGetMode::Off) {
      auto arena = communicator_->cpuGetArena(endpointRef_->progressLane);
      VELOX_CHECK_NOT_NULL(arena);
      if (remoteMode_ == CpuGetMode::Put) {
        if (!ptr->actualPut.matches(ptr->expectedPut) ||
            !arena->receive->retire(ptr->actualPut.target)) {
          ++arena->errors;
          queue_->setError(
              "Invalid CPU PUT completion; destination quarantined");
          deliverEndMarker();
          setState(ReceiverState::Done);
          return;
        }
        ++arena->done;
        if (ptr->metadataNs)
          ptr->lastFrameNs = CpuRowBundleObservation::now();
      }
      ++arena->received;
      arena->bytes += ptr->metadata.dataSizeBytes;
      if (cpuReadsRemote(remoteMode_)) {
        arena->reads += ptr->metadata.frameSizes.size();
        // Completed into receiver-owned storage, even during abort drain.
        auto release = std::make_shared<CpuGetTicket>(ptr->ticket);
        auto request = endpointRef_->endpoint_
                           ->tagSendBuilder(
                               release.get(),
                               sizeof(*release),
                               ucxx::Tag{release->tag(partitionKeyHash_)})
                           .pythonFuture(false)
                           .callbackFunction(
                               [arena](ucs_status_t rc, std::shared_ptr<void>) {
                                 if (rc != UCS_OK) {
                                   ++arena->errors;
                                 }
                               })
                           .callbackData(release)
                           .build();
        remoteRequests_.push_back(std::move(request));
      }
    }

    if (getState() == ReceiverState::DrainingAfterAbort) {
      // UCX has finished writing every advertised frame. Drop the payload,
      // advance to the producer's next sequenced metadata record, and keep the
      // request objects alive until terminal cleanup.
      ptr->frameBufs.clear();
      inFlightSequences_.erase(sequenceNumber);
      return;
    }

    // Stitch all per-frame buffers into one IOBuf chain. Each segment
    // wraps its frame buffer with a takeOwnership freeFn that releases
    // the shared_ptr<uint8_t> when the IOBuf is destroyed. No coalesce,
    // no inter-frame memcpy. PrestoSerializer's ByteInputStream walks
    // the chain natively across self-describing vector boundaries.
    std::unique_ptr<folly::IOBuf> chain;
    for (size_t i = 0; i < ptr->frameBufs.size(); ++i) {
      auto bufHolder = std::make_unique<std::shared_ptr<uint8_t>>(
          std::move(ptr->frameBufs[i]));
      auto* rawData = bufHolder->get();
      auto seg = folly::IOBuf::takeOwnership(
          rawData,
          ptr->metadata.frameSizes[i],
          [](void* /*buf*/, void* userData) {
            delete static_cast<std::shared_ptr<uint8_t>*>(userData);
          },
          bufHolder.release());
      if (!chain) {
        chain = std::move(seg);
      } else {
        chain->appendToChain(std::move(seg));
      }
    }
    ptr->frameBufs.clear();

    auto received = std::make_unique<UcxCpuRowPayload>();
    received->slotTraceNs = ptr->slotMetadataNs;
    received->remoteProgressLane = remoteProgressLane_;
    if (ptr->metadataNs) {
      received->observation =
          std::make_unique<CpuRowBundleObservation>(CpuRowBundleObservation{
              fmt::format("{}:{}", host_, port_),
              static_cast<int64_t>(ptr->metadata.frameSizes.size()),
              ptr->metadataNs,
              ptr->postNs,
              ptr->lastFrameNs});
    }
    received->data = std::move(chain);
    received->numBytes = ptr->metadata.dataSizeBytes;
    received->numRows = 0; // unknown until deserialization

    inFlightSequences_.erase(sequenceNumber);
    completedData_.emplace(sequenceNumber, std::move(received));
    drainCompletedData();
  }
}

void UcxCpuRowExchangeSource::drainCompletedData() {
  while (true) {
    if (atEnd_ && nextDeliverySequence_ == endSequence_) {
      if (slotTrace_.on && cpuRowFetchMode() != CpuRowFetchMode::Legacy) {
        std::lock_guard<std::mutex> l(queue_->mutex());
        VELOX_CHECK_EQ(
            fetchReservations_.count, 1, "Only the EOS credit may remain");
        LOG(INFO) << "VQ18_DEPTH1 RX " << partitionKey_.taskId << " "
                  << partitionKey_.destination << " " << taskId_ << " "
                  << cpuRowFetchDepth() << " " << peakCredits_ << " "
                  << grantsAhead_ << " " << frameWindows_.seen << " "
                  << frameWindows_.overlapped;
        LOG(INFO) << "VQ18_FETCH1 RX " << partitionKey_.taskId << " "
                  << partitionKey_.destination << " " << taskId_ << " "
                  << endSequence_ << " " << fetchesSent_ << " "
                  << observedBytes_ << " " << emptyWaitNs_ << " "
                  << queue_->fetchBudget.peak << " " << budgetParks_;
      }
      slotTrace_.finish(endSequence_, [&](const std::string& line) {
        LOG(INFO) << "VQ18_SLOT1 RX " << partitionKey_.taskId << " "
                  << partitionKey_.destination << " " << taskId_ << " " << line;
      });
      deliverEndMarker();
      setState(ReceiverState::Done);
      return;
    }

    auto it = completedData_.find(nextDeliverySequence_);
    if (it == completedData_.end()) {
      return;
    }

    enqueue(std::move(it->second));
    completedData_.erase(it);
    ++nextDeliverySequence_;
  }
}

bool UcxCpuRowExchangeSource::setStateIf(
    UcxCpuRowExchangeSource::ReceiverState expected,
    UcxCpuRowExchangeSource::ReceiverState desired) {
  ReceiverState exp = expected;
  while (!state_.compare_exchange_strong(
      exp, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    if (exp != expected) {
      return false;
    }
    exp = expected;
  }
  return true;
}

} // namespace facebook::velox::ucx_exchange
