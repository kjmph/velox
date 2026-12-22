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
#include "velox/experimental/ucx-exchange/CpuRowFrameCompletionTracker.h"
#include "velox/experimental/ucx-exchange/CpuSelfHandoff.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowExchangeServer.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"

namespace facebook::velox::ucx_exchange {

namespace {

struct ParsedCpuHandshake {
  HandshakeMsg handshake;
  std::string_view sourceWorkerAddress;
  uint32_t sourceHostIdHash{0};
  uint8_t fetchMode{0};
  uint8_t progress{0};
};

ParsedCpuHandshake parseCpuHandshake(ucxx::Buffer& buffer) {
  const auto bufferSize = buffer.getSize();
  VELOX_CHECK_GE(
      bufferSize,
      sizeof(HandshakeMsg),
      "CPU AMCallback: received buffer size ({}) is smaller than HandshakeMsg "
      "({}).",
      bufferSize,
      sizeof(HandshakeMsg));

  if (bufferSize < sizeof(CpuRowHandshakeHeader)) {
    ParsedCpuHandshake parsed;
    std::memcpy(&parsed.handshake, buffer.data(), sizeof(parsed.handshake));
    return parsed;
  }

  CpuRowHandshakeHeader header;
  std::memcpy(&header, buffer.data(), sizeof(header));
  if (header.magic != kCpuRowHandshakeMagic) {
    ParsedCpuHandshake parsed;
    std::memcpy(&parsed.handshake, buffer.data(), sizeof(parsed.handshake));
    return parsed;
  }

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

  const auto* address =
      reinterpret_cast<const char*>(buffer.data()) + header.headerSize;
  return {
      header.handshake,
      std::string_view(address, header.sourceWorkerAddressBytes),
      header.sourceHostIdHash,
      header.headerSize >= sizeof(header) + 1
          ? reinterpret_cast<const uint8_t*>(buffer.data())[sizeof(header)]
          : uint8_t{0},
      header.headerSize == sizeof(header) + 2
          ? reinterpret_cast<const uint8_t*>(buffer.data())[sizeof(header) + 1]
          : uint8_t{0}};
}

std::shared_ptr<std::vector<uint8_t>> makeCpuHandshakeResponse(
    CpuRowHandshakeResponseStatus status,
    CpuRowDataEndpointMode dataEndpointMode,
    std::string_view serverWorkerAddress,
    uint32_t serverHostIdHash,
    uint8_t progress,
    uint8_t flow) {
  VELOX_CHECK_LE(
      serverWorkerAddress.size(),
      kMaxCpuRowWorkerAddressBytes,
      "CPU HandshakeResponse worker address length {} exceeds limit {}",
      serverWorkerAddress.size(),
      kMaxCpuRowWorkerAddressBytes);

  auto response = std::make_shared<std::vector<uint8_t>>(
      sizeof(CpuRowHandshakeResponseHeader) + serverWorkerAddress.size());
  CpuRowHandshakeResponseHeader header;
  header.status = status;
  header.reserved[0] = flow;
  header.reserved[1] = progress;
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
  const auto& layout = communicator->progressLayout();
  const auto progress = layout.receipt(bootstrapEpRef->progressLane);
  const bool progressMatches = parsedHandshake.progress == progress &&
      layout.acceptsPeer(bootstrapEpRef->progressLane, sameHost);
  if (hasWorkerAddress && sameHost && progressMatches) {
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

  // READY-gate both endpoint modes. The source posts metadata receive zero
  // before sending this ACK. In pull mode a matching sequenced grant is
  // also required for every committed response, including natural EOS.
  auto responseStatus = CpuRowHandshakeResponseStatus::kServerUnavailable;
  // Neither experiment may silently benchmark the bootstrap endpoint.
  const bool dataPathMatches =
      !(layout.dedicatedShm() || communicator->requireLocalAddress()) ||
      !sameHost ||
      dataEndpointMode == CpuRowDataEndpointMode::kSameHostWorkerAddress;
  const auto flow = cpuRowFetchWireMode(!sameHost);
  // Same host alone is not enough. Match the communicator instance, its
  // packed UCP address and the receiver's exact local task/destination.
  const auto& handoff = communicator->cpuSelfHandoff();
  const bool self = handoff && sameHost &&
      handshakePtr->workerId == communicator->getWorkerId();
  auto stream = self && !serverWorkerAddress.empty() &&
          parsedHandshake.sourceWorkerAddress == serverWorkerAddress
      ? handoff->find(key)
      : nullptr;
  if (progressMatches && dataPathMatches && parsedHandshake.fetchMode == flow &&
      (!self || stream)) {
    auto exchangeServer = UcxCpuRowExchangeServer::create(
        communicator, dataEpRef, key, true, !sameHost, std::move(stream));
    exchangeServer->postDataEndpointAckReceive();
    exchangeServer->postAbortReceive();
    dataEpRef->addCommElem(exchangeServer);
    if (!communicator->registerCommElement(exchangeServer)) {
      return;
    }
    responseStatus = toHandshakeResponseStatus(
        UcxCpuRowOutputQueueManager::getInstanceRef()->registerExchangeServer(
            exchangeServer));
  } else {
    LOG(ERROR) << "CPU FETCH/worker handshake mismatch: " << key.toString()
               << " data path matched " << dataPathMatches
               << " expected lane receipt " << static_cast<int>(progress)
               << " received " << static_cast<int>(parsedHandshake.progress);
  }
  if (responseStatus != CpuRowHandshakeResponseStatus::kAccepted) {
    // A rejected source must receive an explicit terminal response. The
    // bootstrap endpoint is shared, so closing it would disrupt unrelated
    // exchanges. The inactive server is aborted independently.
    dataEndpointMode = CpuRowDataEndpointMode::kRejected;
    serverWorkerAddress.clear();
  }

  auto response = makeCpuHandshakeResponse(
      responseStatus,
      dataEndpointMode,
      serverWorkerAddress,
      responseStatus == CpuRowHandshakeResponseStatus::kAccepted
          ? communicator->getHostIdHash()
          : 0,
      progress,
      flow);

  uint64_t responseTag = getHandshakeResponseTag(fnv1a_32(key.toString()));
  // Keep the control-plane response on the listener endpoint that received the
  // AM. If same-host data is selected, this response carries the server worker
  // address so the source can create the reciprocal data endpoint before
  // posting metadata receives.
  auto callbackOnce = std::make_shared<CpuRowCallbackOnce>();
  bootstrapEpRef->endpoint_
      ->tagSendBuilder(
          response->data(), response->size(), ucxx::Tag{responseTag})
      .pythonFuture(false)
      .callbackFunction([response, callbackOnce, keyStr = key.toString()](
                            ucs_status_t status,
                            std::shared_ptr<void> /*arg*/) {
        if (!callbackOnce->tryClaim()) {
          LOG(WARNING)
              << "Ignoring duplicate CPU HandshakeResponse send completion for "
              << keyStr;
          return;
        }
        if (status != UCS_OK) {
          LOG(WARNING) << "Failed to send CPU HandshakeResponse to " << keyStr
                       << ": " << ucs_status_string(status);
        }
      })
      .callbackData(response)
      .build();
}

} // namespace facebook::velox::ucx_exchange
