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
#include "velox/experimental/ucx-exchange/UcxCpuRowAcceptor.h"
#include <glog/logging.h>
#include <cstring>
#include <vector>
#include "velox/common/base/Exceptions.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/CpuGetFailure.h"
#include "velox/experimental/ucx-exchange/CpuGetProtocol.h"
#include "velox/experimental/ucx-exchange/CpuRowFrameCompletionTracker.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowExchangeServer.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"

namespace facebook::velox::ucx_exchange {

namespace {

struct ParsedCpuHandshake {
  HandshakeMsg handshake;
  std::string_view sourceWorkerAddress;
  uint32_t sourceHostIdHash{0};
  uint8_t getDepth{0};
  std::string_view dataAddress;
  uint64_t cookie{0};
  uint32_t sourceStream{0};
  uint32_t sourceBootHash{0};
};

ParsedCpuHandshake parseCpuHandshake(ucxx::Buffer& buffer) {
  const auto bufferSize = buffer.getSize();
  VELOX_CHECK_GE(bufferSize, sizeof(CpuRowHandshakeHeader));
  CpuRowHandshakeHeader header;
  std::memcpy(&header, buffer.data(), sizeof(header));
  VELOX_CHECK_EQ(header.magic, kCpuRowHandshakeMagic);
  VELOX_CHECK_NE(header.sourceStream, 0u);
  VELOX_CHECK_LE(header.sourceWorkerAddressBytes, kMaxCpuRowWorkerAddressBytes);
  VELOX_CHECK_EQ(
      header.version,
      kCpuRowHandshakeVersion,
      "CPU AMCallback: unsupported CpuRowHandshakeHeader version {}",
      header.version);
  VELOX_CHECK_GE(
      header.headerSize,
      sizeof(CpuRowHandshakeHeader),
      "CPU AMCallback: invalid CpuRowHandshakeHeader size {}",
      header.headerSize);
  VELOX_CHECK_LE(
      header.headerSize,
      bufferSize,
      "CPU AMCallback: CpuRowHandshakeHeader size {} exceeds buffer size {}",
      header.headerSize,
      bufferSize);
  VELOX_CHECK_LE(
      header.sourceWorkerAddressBytes,
      bufferSize - header.headerSize,
      "CPU AMCallback: source worker address length {} exceeds remaining "
      "handshake bytes {}",
      header.sourceWorkerAddressBytes,
      bufferSize - header.headerSize);

  const size_t extraBytes = header.headerSize - sizeof(header);
  const auto* extra =
      reinterpret_cast<const char*>(buffer.data()) + sizeof(header);
  uint8_t depth = 0;
  uint64_t cookie = 0;
  if (extraBytes && static_cast<uint8_t>(extra[0]) == kCpuDirectGetV1) {
    VELOX_CHECK_GT(extraBytes, kCpuGetPrefix);
    VELOX_CHECK_LE(extraBytes, kMaxCpuRowWorkerAddressBytes + kCpuGetPrefix);
    depth = static_cast<uint8_t>(extra[1]);
    std::memcpy(&cookie, extra + 2, sizeof(cookie));
    VELOX_CHECK(cookie && depth && depth <= 16, "Invalid CPU GET handshake");
  }
  const auto* address =
      reinterpret_cast<const char*>(buffer.data()) + header.headerSize;
  return {
      header.handshake,
      std::string_view(address, header.sourceWorkerAddressBytes),
      header.sourceHostIdHash,
      depth,
      depth
          ? std::string_view(extra + kCpuGetPrefix, extraBytes - kCpuGetPrefix)
          : std::string_view{},
      cookie,
      header.sourceStream,
      header.sourceBootHash};
}

std::shared_ptr<std::vector<uint8_t>> makeCpuHandshakeResponse(
    CpuRowHandshakeResponseStatus status,
    CpuRowDataEndpointMode dataEndpointMode,
    std::string_view serverWorkerAddress,
    uint32_t serverHostIdHash,
    uint8_t getDepth,
    uint32_t producerStream,
    uint32_t bootHash) {
  VELOX_CHECK_LE(
      serverWorkerAddress.size(),
      kMaxCpuRowWorkerAddressBytes,
      "CPU HandshakeResponse worker address length {} exceeds limit {}",
      serverWorkerAddress.size(),
      kMaxCpuRowWorkerAddressBytes);

  auto response = std::make_shared<std::vector<uint8_t>>(
      sizeof(CpuRowHandshakeResponseHeader) + serverWorkerAddress.size());
  CpuRowHandshakeResponseHeader header;
  if (getDepth) {
    header.reserved[0] = kCpuDirectGetV1;
    header.reserved[1] = getDepth;
  }
  header.status = status;
  header.producerStream = producerStream;
  header.serverBootHash = bootHash;
  header.dataEndpointMode = dataEndpointMode;
  header.serverWorkerAddressBytes =
      static_cast<uint32_t>(serverWorkerAddress.size());
  header.serverHostIdHash = serverHostIdHash;
  std::memcpy(response->data(), &header, sizeof(header));
  if (!serverWorkerAddress.empty()) {
    std::memcpy(
        response->data() + sizeof(CpuRowHandshakeResponseHeader),
        serverWorkerAddress.data(),
        serverWorkerAddress.size());
  }
  return response;
}

CpuRowHandshakeResponseStatus toHandshakeResponseStatus(
    UcxCpuRowOutputQueueManager::ExchangeServerAdmission admission) {
  switch (admission) {
    case UcxCpuRowOutputQueueManager::ExchangeServerAdmission::kAccepted:
      return CpuRowHandshakeResponseStatus::kAccepted;
    case UcxCpuRowOutputQueueManager::ExchangeServerAdmission::kTaskRemoved:
      return CpuRowHandshakeResponseStatus::kTaskRemoved;
    case UcxCpuRowOutputQueueManager::ExchangeServerAdmission::kDuplicateServer:
      return CpuRowHandshakeResponseStatus::kDuplicateServer;
    case UcxCpuRowOutputQueueManager::ExchangeServerAdmission::
        kServerUnavailable:
      return CpuRowHandshakeResponseStatus::kServerUnavailable;
  }
  VELOX_UNREACHABLE();
}

} // namespace

/* static */
void UcxCpuRowAcceptor::cStyleAMCallback(
    std::shared_ptr<ucxx::Request> request,
    ucp_ep_h ep) {
  VELOX_CHECK_NOT_NULL(request, "CPU AMCallback called with nullptr request");
  VELOX_CHECK(
      request->isCompleted(), "CPU AMCallback called with incomplete request");

  auto buffer =
      std::dynamic_pointer_cast<ucxx::Buffer>(request->getRecvBuffer());
  VELOX_CHECK_NOT_NULL(buffer, "CPU AMCallback: failed to get receive buffer");

  const auto parsedHandshake = parseCpuHandshake(*buffer);
  const auto* handshakePtr = &parsedHandshake.handshake;
  const auto taskIdLength =
      ::strnlen(handshakePtr->taskId, sizeof(handshakePtr->taskId));
  VELOX_CHECK_LT(
      taskIdLength,
      sizeof(handshakePtr->taskId),
      "CPU AMCallback: task ID in HandshakeMsg is not NUL-terminated");
  VELOX_CHECK_GT(
      taskIdLength, 0, "CPU AMCallback: task ID in HandshakeMsg is empty");

  std::shared_ptr<Communicator> communicator = Communicator::getInstance();
  auto bootstrapEpRef = communicator->findEndpointRefByHandle(ep);
  VELOX_CHECK_NOT_NULL(
      bootstrapEpRef, "CPU AMCallback: could not find endpoint ref");

  const PartitionKey key{
      std::string(handshakePtr->taskId, taskIdLength),
      handshakePtr->destination};

  auto dataEpRef = bootstrapEpRef;
  CpuRowDataEndpointMode dataEndpointMode = CpuRowDataEndpointMode::kBootstrap;
  std::string serverWorkerAddress;
  const bool hasWorkerAddress = !parsedHandshake.sourceWorkerAddress.empty();
  const bool sameHost = communicator->hasSameHostTransportIdentity(
      parsedHandshake.sourceHostIdHash);
  if (hasWorkerAddress && sameHost) {
    serverWorkerAddress = communicator->getWorkerAddress();
    if (serverWorkerAddress.empty() ||
        serverWorkerAddress.size() > kMaxCpuRowWorkerAddressBytes) {
      serverWorkerAddress.clear();
    } else if (
        auto sameHostDataEpRef =
            communicator->createSameHostEndpointRefFromWorkerAddress(
                parsedHandshake.sourceWorkerAddress,
                bootstrapEpRef->getPeerIp(),
                parsedHandshake.sourceHostIdHash)) {
      dataEpRef = std::move(sameHostDataEpRef);
      dataEndpointMode = CpuRowDataEndpointMode::kSameHostWorkerAddress;
    } else {
      serverWorkerAddress.clear();
    }
  }

  // The request advertises GET support, not permission to read. Select it
  // only for a different host with a native RC path and a valid registration.
  uint8_t depth = 0;
  if (communicator->isRemoteHost(parsedHandshake.sourceBootHash) && !sameHost &&
      parsedHandshake.sourceHostIdHash && communicator->getHostIdHash() &&
      parsedHandshake.getDepth && parsedHandshake.getDepth <= 16 &&
      communicator->cpuGetArena(bootstrapEpRef->dataLane) &&
      communicator->isNativeRc(bootstrapEpRef)) {
    const auto lane = bootstrapEpRef->dataLane;
    auto address = communicator->getWorkerAddress(lane);
    auto data = address.empty() ? nullptr
                                : communicator->createDataEndpoint(
                                      parsedHandshake.dataAddress,
                                      bootstrapEpRef->getPeerIp(),
                                      lane,
                                      true);
    if (communicator->isNativeRc(data)) {
      dataEpRef = std::move(data);
      serverWorkerAddress = std::move(address);
      dataEndpointMode = CpuRowDataEndpointMode::kRemoteWorkerAddress;

      depth = std::min<size_t>(
          communicator->cpuSettings().depth, parsedHandshake.getDepth);
    }
  }
  auto exchangeServer = UcxCpuRowExchangeServer::create(
      communicator, dataEpRef, key, true, depth);
  exchangeServer->setControl(
      bootstrapEpRef, parsedHandshake.sourceStream, parsedHandshake.cookie);

  if (!communicator->registerCommElement(exchangeServer)) {
    communicator->deferEndpointCleanup(bootstrapEpRef);
    return;
  }
  if (!dataEpRef->addCommElem(exchangeServer) ||
      (bootstrapEpRef != dataEpRef &&
       !bootstrapEpRef->addCommElem(exchangeServer))) {
    exchangeServer->requestAbort();
    VELOX_FAIL("CPU endpoint closed during handshake");
  }
  const auto admission =
      UcxCpuRowOutputQueueManager::getInstanceRef()->registerExchangeServer(
          exchangeServer);
  const auto responseStatus = toHandshakeResponseStatus(admission);
  if (admission !=
      UcxCpuRowOutputQueueManager::ExchangeServerAdmission::kAccepted) {
    // A rejected source must receive an explicit terminal response. The
    // bootstrap endpoint is shared, so closing it would disrupt unrelated
    // exchanges. The inactive server is aborted independently.
    dataEndpointMode = CpuRowDataEndpointMode::kRejected;
    serverWorkerAddress.clear();
    depth = 0;
  }

  auto response = makeCpuHandshakeResponse(
      responseStatus,
      dataEndpointMode,
      serverWorkerAddress,
      responseStatus == CpuRowHandshakeResponseStatus::kAccepted
          ? communicator->getHostIdHash()
          : 0,
      depth,
      exchangeServer->producerStream(),
      communicator->bootHash());

  uint64_t responseTag =
      cpuTag(getHandshakeResponseTag(parsedHandshake.sourceStream));
  // Keep the control-plane response on the listener endpoint that received the
  // AM. If same-host data is selected, this response carries the server worker
  // address so the source can create the reciprocal data endpoint before
  // posting metadata receives.
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  auto send =
      bootstrapEpRef->endpoint_
          ->tagSendBuilder(
              response->data(), response->size(), ucxx::Tag{responseTag})
          .pythonFuture(false)
          .callbackFunction([response,
                             callbackOnce,
                             keyStr = key.toString(),
                             weak = std::weak_ptr<UcxCpuRowExchangeServer>(
                                 exchangeServer)](
                                ucs_status_t status,
                                std::shared_ptr<void> /*arg*/) {
            if (!callbackOnce->tryClaim()) {
              LOG(WARNING)
                  << "Ignoring duplicate CPU HandshakeResponse send completion for "
                  << keyStr;
              return;
            }
            if (status != UCS_OK) {
              if (auto server = weak.lock()) {
                server->notifyFailure();
              }
              LOG(WARNING) << "Failed to send CPU HandshakeResponse to "
                           << keyStr << ": " << ucs_status_string(status);
            }
          })
          .callbackData(response)
          .build();
  finishCpuSubmission(bootstrapEpRef->endpoint_, send);
}

} // namespace facebook::velox::ucx_exchange
