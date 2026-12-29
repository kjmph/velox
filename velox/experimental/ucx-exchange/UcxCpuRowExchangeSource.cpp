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
#include "velox/experimental/ucx-exchange/CpuGetArena.h"
#include "velox/experimental/ucx-exchange/CpuGetFailure.h"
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
  uint8_t mode{0};
  uint8_t depth{0};
  uint32_t producerStream{0};
  uint32_t serverBootHash{0};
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
      header.reserved[1],
      header.producerStream,
      header.serverBootHash};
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
      sourceStream_(nextCpuStream()),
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
  try {
    while (true) {
      drainStateEvents();
      if (closed_.load(std::memory_order_acquire)) {
        return;
      }

      // Even a source closed before its first processing pass must handshake:
      // the producer needs the subsequent abort to release this destination.
      // Only communicator shutdown may force cleanup without that handshake.
      if (closeRequested_.load(std::memory_order_acquire) &&
          handshakeAccepted_ &&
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
          if (pauseForBackpressureIfNeeded(*pendingDataReceive_)) {
            return;
          }
          auto pending = std::move(pendingDataReceive_);
          setState(ReceiverState::ReadyToReceive);
          startDataReceive(std::move(pending));
          continue;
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
  } catch (const std::exception& e) {
    queue_->setError(fmt::format("CPU exchange receive failure: {}", e.what()));
    setState(ReceiverState::Done);
    cleanUp();
  }
}

void UcxCpuRowExchangeSource::cleanUp() {
  if (cleanupStarted_) {
    return;
  }
  cleanupStarted_ = true;
  closed_.store(true, std::memory_order_release);

  if (failure_) {
    failure_->finish(*communicator_, !atEnd_);
    failure_.reset();
  }
  // Clients retain completed sources. Only issued reads, not the source,
  // may extend a key's lifetime past terminal cleanup.
  remoteKey_.reset();
  pendingDataReceive_.reset();
  completedData_.clear();
  if (communicator_) {
    for (auto& req : remoteRequests_)
      communicator_->deferRequestCleanup(std::move(req));
    remoteRequests_.clear();
    // UCP cancellation is supported for tag receives, not tag sends. Retain
    // source control sends until completion, and exact-cancel only receives
    // that provably have no matching producer send after the terminal cutoff.
    if (handshakeRequest_) {
      communicator_->deferRequestCleanup(std::move(handshakeRequest_));
    }
    if (dataEndpointAckRequest_) {
      communicator_->deferRequestCleanup(std::move(dataEndpointAckRequest_));
    }
    if (abortRequest_) {
      communicator_->deferRequestCleanup(std::move(abortRequest_));
    }

    std::vector<std::shared_ptr<ucxx::Request>> receiveRequests;
    receiveRequests.reserve(
        metadataRequests_.size() + dataRequests_.size() +
        (handshakeResponseRequest_ ? 1 : 0));
    if (handshakeResponseRequest_) {
      communicator_->deferTagReceiveCancellation(
          {std::move(handshakeResponseRequest_)}, 0);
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

  if (bootstrap_) {
    bootstrap_->removeCommElem(getSelfPtr());
    bootstrap_.reset();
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
  if (!closed_.load() && !closeRequested_.load() &&
      !endMarkerDelivered_.load() && !communicator_->isShutdownDraining()) {
    queue_->setError("CPU exchange endpoint closed before end of stream");
  }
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
  {
    std::lock_guard<std::mutex> l(queue_->mutex());
    queue_->enqueueLocked(std::move(data), queuePromises);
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
  VELOX_CHECK_LT(partitionKey_.taskId.size(), sizeof(HandshakeMsg::taskId));
  std::string workerAddress = communicator_->getWorkerAddress();
  VELOX_CHECK_LE(
      workerAddress.size(),
      std::numeric_limits<uint32_t>::max(),
      "UCX worker address is too large: {} bytes",
      workerAddress.size());

  CpuRowHandshakeHeader header{};
  const auto lane = endpointRef_->dataLane;
  header.sourceStream = sourceStream_;
  header.sourceBootHash = communicator_->bootHash();
  const auto dataAddress =
      header.sourceBootHash && communicator_->cpuGetArena(lane)
      ? communicator_->getWorkerAddress(lane)
      : std::string{};
  if (!dataAddress.empty()) {
    VELOX_CHECK_LE(dataAddress.size(), kMaxCpuRowWorkerAddressBytes);
    header.headerSize += kCpuGetPrefix + dataAddress.size();
    cookie_ = nextCpuGetCookie(communicator_->getWorkerId());
  }
  auto handshakeReq = std::make_shared<std::vector<uint8_t>>(
      header.headerSize + workerAddress.size());
  if (header.headerSize > sizeof(header)) {
    (*handshakeReq)[sizeof(header)] = kCpuDirectGetV1;
    (*handshakeReq)[sizeof(header) + 1] = communicator_->cpuSettings().depth;
    std::memcpy(
        handshakeReq->data() + sizeof(header) + 2, &cookie_, sizeof(cookie_));
    std::memcpy(
        handshakeReq->data() + sizeof(header) + kCpuGetPrefix,
        dataAddress.data(),
        dataAddress.size());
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
  finishCpuSubmission(endpointRef_->endpoint_, handshakeRequest_);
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
  uint64_t responseTag = cpuTag(getHandshakeResponseTag(sourceStream_));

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
  finishCpuSubmission(endpointRef_->endpoint_, handshakeResponseRequest_);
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

  VELOX_CHECK_NE(response.producerStream, 0u);
  producerStream_ = response.producerStream;
  failure_ = std::make_shared<CpuGetFailure>(
      endpointRef_, sourceStream_, producerStream_, [weak = weak_from_this()] {
        if (auto self = weak.lock()) {
          self->enqueueStateEvent(self, [raw = self.get()] {
            if (!raw->closed_.load()) {
              raw->queue_->setError("Remote CPU exchange producer failed");
              raw->setState(ReceiverState::Done);
            }
          });
        }
      });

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
    VELOX_CHECK(
        dataEpRef->addCommElem(self),
        "CPU SHM endpoint closed during handshake");
    if (endpointRef_ && endpointRef_ != dataEpRef) {
      bootstrap_ = endpointRef_;
    }
    endpointRef_ = std::move(dataEpRef);
    dataEndpointPeerHostIdHash_ = response.serverHostIdHash;
  } else if (
      response.dataEndpointMode ==
      CpuRowDataEndpointMode::kRemoteWorkerAddress) {
    auto data = communicator_->createDataEndpoint(
        response.serverWorkerAddress, host_, endpointRef_->dataLane, true);
    VELOX_CHECK(
        data && data->addCommElem(getSelfPtr()),
        "Cannot connect CPU GET endpoint");
    // Keep endpoint-loss notifications on the control connection, too.
    bootstrap_ = std::move(endpointRef_);
    endpointRef_ = std::move(data);
    VELOX_CHECK_EQ(response.mode, kCpuDirectGetV1);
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
  if (response.mode || response.depth) {
    if (response.mode != kCpuDirectGetV1 || !response.depth ||
        response.depth > communicator_->cpuSettings().depth ||
        response.dataEndpointMode !=
            CpuRowDataEndpointMode::kRemoteWorkerAddress ||
        !response.serverHostIdHash ||
        communicator_->hasSameHostTransportIdentity(
            response.serverHostIdHash) ||
        !communicator_->isRemoteHost(response.serverBootHash) || !cookie_ ||
        !communicator_->cpuGetArena(endpointRef_->progressLane)) {
      VELOX_FAIL("Invalid CPU direct GET handshake");
    }
    // RC must also be selected on this end. Decline before the producer
    // publishes any pages when the reciprocal endpoint is asymmetric.
    getDepth_ = communicator_->isNativeRc(bootstrap_) &&
            communicator_->isNativeRc(endpointRef_)
        ? response.depth
        : 0;
  }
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
  ack->getDepth = getDepth_;
  uint64_t ackTag = cpuTag(getHandshakeAckTag(producerStream_));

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
  finishCpuSubmission(endpointRef_->endpoint_, dataEndpointAckRequest_);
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
        endpointRef_, dataEndpointPeerHostIdHash_);
  }
}

void UcxCpuRowExchangeSource::sendAbort() {
  if (abortSent_ || !handshakeAccepted_) {
    return;
  }
  abortSent_ = true;

  auto abort = std::make_shared<CpuRowAbortHeader>();
  const uint64_t abortTag = cpuTag(getCpuRowAbortTag(producerStream_));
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
  finishCpuSubmission(endpointRef_->endpoint_, abortRequest_);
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

void UcxCpuRowExchangeSource::releaseRead(const CpuGetTicket& ticket) {
  auto release = std::make_shared<CpuGetTicket>(ticket);
  auto request =
      endpointRef_->endpoint_
          ->tagSendBuilder(
              release.get(), sizeof(*release), ucxx::Tag{release->tag()})
          .pythonFuture(false)
          .callbackFunction([weak = weak_from_this()](
                                ucs_status_t status, std::shared_ptr<void>) {
            if (status != UCS_OK) {
              if (auto source = weak.lock())
                source->enqueueStateEvent(source, [raw = source.get()] {
                  raw->queue_->setError("Failed to acknowledge CPU GET");
                  raw->setState(ReceiverState::Done);
                });
            }
          })
          .callbackData(release)
          .build();
  finishCpuSubmission(endpointRef_->endpoint_, request);
  remoteRequests_.push_back(std::move(request));
}
void UcxCpuRowExchangeSource::grantTagged(uint32_t sequence, bool discard) {
  auto grant = std::make_shared<uint8_t>(
      discard ? CpuTaggedGrant::kDiscard : CpuTaggedGrant::kReceive);
  auto req =
      endpointRef_->endpoint_
          ->tagSendBuilder(
              grant.get(),
              sizeof(*grant),
              ucxx::Tag{CpuTaggedGrant::tag(producerStream_, sequence)})
          .pythonFuture(false)
          .callbackFunction([weak = weak_from_this()](
                                ucs_status_t status, std::shared_ptr<void>) {
            if (status != UCS_OK) {
              if (auto source = weak.lock())
                source->enqueueStateEvent(source, [raw = source.get()] {
                  raw->queue_->setError("Failed to grant CPU tagged transfer");
                  raw->setState(ReceiverState::Done);
                });
            }
          })
          .callbackData(grant)
          .build();
  finishCpuSubmission(endpointRef_->endpoint_, req);
  remoteRequests_.push_back(std::move(req));
}

void UcxCpuRowExchangeSource::drainDiscard(
    std::shared_ptr<DataAndMetadata> data) {
  if (data->remote) {
    // No GET has been submitted for parked DATA. Release without allocating,
    // or waiting for receiver credit. Already-posted reads retire in onData.
    releaseRead(data->ticket);
  } else {
    // No receives posted and no grant sent. Decline the whole bundle
    // instead of allocating buffers while the consumer is closing.
    grantTagged(data->sequenceNumber, true);
  }
  inFlightSequences_.erase(data->sequenceNumber);
}
void UcxCpuRowExchangeSource::startAbortDrain() {
  if (!handshakeAccepted_ || getState() == ReceiverState::Done) {
    return;
  }
  setState(ReceiverState::DrainingAfterAbort);
  backpressureActive_.store(false, std::memory_order_release);
  completedData_.clear();
  if (atEnd_) {
    processAbortDrain();
    return;
  }

  // Parked metadata has no active reads or granted frames. Decline
  // immediately even when the queue has exhausted its byte credits.
  if (pendingDataReceive_) {
    auto pending = std::move(pendingDataReceive_);
    drainDiscard(std::move(pending));
  }

  // The producer is READY-gated, so this receive is always posted before the
  // abort can make it publish its terminal metadata record.
  if (inFlightSequences_.empty()) {
    const auto sequenceNumber = nextMetadataSequence_++;
    inFlightSequences_.insert(sequenceNumber);
    getMetadata(sequenceNumber);
  }
  sendAbort();
}

void UcxCpuRowExchangeSource::processAbortDrain() {
  if (atEnd_) {
    // EOS can pass tagged DATA already in flight on another sequence.
    if (!inFlightSequences_.empty()) {
      return;
    }
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }
  if (pendingDataReceive_) {
    auto pending = std::move(pendingDataReceive_);
    drainDiscard(std::move(pending));
    return;
  }
  if (inFlightSequences_.empty()) {
    const auto sequenceNumber = nextMetadataSequence_++;
    inFlightSequences_.insert(sequenceNumber);
    getMetadata(sequenceNumber);
  }
  sendAbort();
}

void UcxCpuRowExchangeSource::postReceiveWindow() {
  // There is at most one metadata receive. Post its successor only after
  // all reads/receives for this DATA are committed. Never speculate past EOS.
  if (atEnd_ || taggedInFlight_ || metadataOutstanding_ ||
      pendingDataReceive_ || closeRequested_.load() || closed_.load() ||
      nextMetadataSequence_ - nextDeliverySequence_ >=
          std::max<unsigned>(1, getDepth_))
    return;
  auto seq = nextMetadataSequence_++;
  inFlightSequences_.insert(seq);
  getMetadata(seq);
}
bool UcxCpuRowExchangeSource::reserveReceive(DataAndMetadata& data) {
  if (!data.credit) {
    VELOX_CHECK_GT(data.metadata.dataSizeBytes, 0);
    data.credit = queue_->window->request(
        data.metadata.dataSizeBytes,
        communicator_->cpuSettings().windowBytes,
        [weak = weak_from_this()]() noexcept {
          if (auto self = weak.lock()) {
            self->enqueueStateEvent(self, [] {});
          }
        });
  }
  return data.credit->ready();
}
bool UcxCpuRowExchangeSource::pauseForBackpressureIfNeeded(
    DataAndMetadata& data) {
  // A failed GET must not orphan a later tagged rendezvous. Retire prior
  // reads first; don't post successor metadata until all frames complete.
  if (!data.remote && inFlightSequences_.size() != 1)
    return true;
  if (!reserveReceive(data))
    return true;
  std::lock_guard<std::mutex> l(queue_->mutex());
  // A registered source stays parked until the low-water consumer path removes
  // its callback and clears this flag. Unrelated communicator events must not
  // resume it merely because the queue dipped below the high-water threshold.
  if (backpressureActive_.load(std::memory_order_acquire)) {
    return true;
  }
  if (queue_->size() <= backpressureHighWaterMark()) {
    return false;
  }

  bool expected = false;
  if (!backpressureActive_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    return true;
  }

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  const bool registered = queue_->registerBackpressuredSourceLocked(
      this, backpressureHighWaterMark(), [weak]() {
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
  VELOX_CHECK_LE(sequenceNumber, CpuGetTicket::kMaxSequence);
  VELOX_CHECK(!metadataOutstanding_);
  metadataOutstanding_ = true;
  auto completed = [](const auto& req) { return req->isCompleted(); };
  std::erase_if(metadataRequests_, completed);
  std::erase_if(dataRequests_, completed);
  std::erase_if(remoteRequests_, completed);
  auto metadataReq =
      std::make_shared<CpuRowMetadataReceiveContext>(kMaxMetaBufSize);
  uint64_t metadataTag = cpuTag(getMetadataTag(sourceStream_, sequenceNumber));

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();
  auto request =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              reinterpret_cast<void*>(metadataReq->buffer.data()),
              kMaxMetaBufSize,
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
  finishCpuSubmission(endpointRef_->endpoint_, request);
  metadataRequests_.push_back(std::move(request));
}

void UcxCpuRowExchangeSource::onMetadata(
    uint32_t sequenceNumber,
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  metadataOutstanding_ = false;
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
  ptr->sequenceNumber = sequenceNumber;
  ptr->metadata = UcxCpuRowMetadataMsg::deserialize(metadataBuffer.data());

  if (ptr->metadata.atEnd) {
    VELOX_CHECK(
        ptr->metadata.frameSizes.empty() && ptr->metadata.dataSizeBytes == 0,
        "Malformed CPU EOS");
    VELOX_CHECK(
        ptr->metadata.remainingBytes.empty() || closeRequested_.load(),
        "CPU producer aborted before end of output");
    atEnd_ = true;
    endSequence_ = sequenceNumber;
    inFlightSequences_.erase(sequenceNumber);
    if (closeRequested_.load() ||
        getState() == ReceiverState::DrainingAfterAbort) {
      processAbortDrain();
    } else {
      drainCompletedData();
    }
    return;
  }

  if (!ptr->metadata.remainingBytes.empty()) {
    VELOX_CHECK(getDepth_, "Unnegotiated CPU GET");
    auto ready = CpuGetReady::decode(
        ptr->metadata.remainingBytes,
        sequenceNumber,
        producerStream_,
        ptr->metadata.dataSizeBytes,
        ptr->metadata.frameSizes,
        remoteKey_ ? remoteKey_->extent() : 0,
        cookie_);
    if (!remoteKey_)
      remoteKey_ = std::make_shared<CpuGetRemote>(
          endpointRef_->endpoint_, ready, endpointRef_->liveKeys);
    ptr->ticket = ready.ticket;
    ptr->remote = remoteKey_;
    ptr->metadata.remainingBytes.clear();
    ptr->offsets = std::move(ready.offsets);
  }
  if (closeRequested_.load() ||
      getState() == ReceiverState::DrainingAfterAbort) {
    drainDiscard(std::move(ptr));
    return;
  }

  if (pauseForBackpressureIfNeeded(*ptr)) {
    pendingDataReceive_ = std::move(ptr);
    setState(ReceiverState::WaitingForReceiveCredit);
    return;
  }

  startDataReceive(std::move(ptr));
}

void UcxCpuRowExchangeSource::startDataReceive(
    std::shared_ptr<DataAndMetadata> ptr) {
  VELOX_CHECK_NOT_NULL(ptr);
  const size_t numFrames = ptr->metadata.frameSizes.size();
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

  // Allocate one buffer per frame. The receiver stitches them into an
  // IOBuf chain on the last completion; no coalesce, no extra
  // memcpy. PrestoSerializer's stream walks the chain natively.
  auto pool = communicator_->cpuRxPool();
  ptr->frameBufs.reserve(numFrames);
  for (size_t i = 0; i < numFrames; ++i) {
    auto size = static_cast<size_t>(ptr->metadata.frameSizes[i]);
    if (pool && size <= pool->size()) {
      if (auto page = pool->reserve(size)) {
        ptr->frameBufs.emplace_back(page, page->data());
        continue;
      }
    }
    ptr->frameBufs.emplace_back(
        new uint8_t[ptr->metadata.frameSizes[i]],
        [](uint8_t* p) { delete[] p; });
  }
  ptr->completion = std::make_unique<CpuRowFrameCompletionTracker>(numFrames);

  const auto sequenceNumber = ptr->sequenceNumber;
  uint64_t dataTag = cpuTag(getDataTag(sourceStream_, sequenceNumber));

  std::weak_ptr<UcxCpuRowExchangeSource> weak = weak_from_this();

  if (ptr->remote) {
    for (size_t i = 0; i < numFrames; ++i) {
      auto request =
          ptr->remote
              ->readDirect(
                  ptr->frameBufs[i].get(),
                  ptr->offsets[i],
                  ptr->metadata.frameSizes[i])
              .pythonFuture(false)
              .callbackFunction(
                  [weak, sequenceNumber, i](
                      ucs_status_t status, std::shared_ptr<void> arg) {
                    auto data = std::static_pointer_cast<DataAndMetadata>(arg);
                    const auto result = data->completion->complete(i, status);
                    if (result.state !=
                        CpuRowFrameCompletionTracker::State::kComplete) {
                      return;
                    }
                    // A queued event need not retain the key. All reads in
                    // this bundle have finished, including on error.
                    data->remote.reset();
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
      finishCpuSubmission(endpointRef_->endpoint_, request);
      remoteRequests_.push_back(std::move(request));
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
    finishCpuSubmission(endpointRef_->endpoint_, req);
    dataRequests_.push_back(std::move(req));
  }
  taggedInFlight_ = true;
  grantTagged(ptr->sequenceNumber, false);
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
    if (ptr->ticket.generation) {
      releaseRead(ptr->ticket);
    } else {
      taggedInFlight_ = false;
    }
    if (closeRequested_.load() ||
        getState() == ReceiverState::DrainingAfterAbort) {
      // UCX has finished writing every advertised frame. Drop the payload,
      // advance to the producer's next sequenced metadata record, and keep the
      // request objects alive until terminal cleanup.
      ptr->frameBufs.clear();
      ptr->credit.reset();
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
    received->receiveCredit = std::move(ptr->credit);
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
