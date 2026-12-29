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
#include <ucxx/api.h>
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/CpuGetProtocol.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"

namespace facebook::velox::ucx_exchange {

// UCXX can complete a delayed submission between checking isCompleted()
// and inserting the request into the endpoint's in-flight set. Remove such
// entries after build(), or they retain pages, rkeys and credits forever.
// Removal is idempotent and is normally done by UCXX's own completion.
inline void finishCpuSubmission(
    const std::shared_ptr<ucxx::Endpoint>& endpoint,
    const std::shared_ptr<ucxx::Request>& request) {
  if (request && request->isCompleted()) {
    endpoint->removeInflightRequest(request);
  }
}

// A terminal error is NOT a graceful abort. The latter drains all advertised
// reads and waits for RELEASE, which is impossible after a failed GET. Use the
// original listener endpoint so even a failed data endpoint can be reported.
class CpuGetFailure {
 public:
  CpuGetFailure(
      std::shared_ptr<EndpointRef> bootstrap,
      uint32_t localStream,
      uint32_t peerStream,
      std::function<void()> onFailure)
      : bootstrap_(std::move(bootstrap)),
        sendTag_(cpuTag((uint64_t{peerStream} << 32) | 0x0b000000)) {
    auto value = std::make_shared<uint8_t>(0);
    recv_ =
        bootstrap_->endpoint_
            ->tagRecvBuilder(
                value.get(),
                sizeof(*value),
                ucxx::Tag{cpuTag((uint64_t{localStream} << 32) | 0x0b000000)},
                ucxx::TagMaskFull)
            .pythonFuture(false)
            .callbackFunction([notified = notified_, cb = std::move(onFailure)](
                                  ucs_status_t status, std::shared_ptr<void>) {
              if (status != UCS_ERR_CANCELED && !notified->exchange(true)) {
                cb();
              }
            })
            .callbackData(value)
            .build();
    finishCpuSubmission(bootstrap_->endpoint_, recv_);
  }

  void finish(Communicator& comm, bool failed) {
    if (!recv_)
      return;
    comm.deferTagReceiveCancellation(
        {std::move(recv_)}, bootstrap_->progressLane);
    // The peer has already cancelled its receive on a terminal error. Never
    // echo it.
    if (!failed || comm.isShutdownDraining() || notified_->exchange(true))
      return;
    try {
      auto value = std::make_shared<uint8_t>(1);
      auto request =
          bootstrap_->endpoint_
              ->tagSendBuilder(value.get(), sizeof(*value), ucxx::Tag{sendTag_})
              .pythonFuture(false)
              .callbackFunction([](ucs_status_t, std::shared_ptr<void>) {})
              .callbackData(value)
              .build();
      finishCpuSubmission(bootstrap_->endpoint_, request);
      comm.deferRequestCleanup(std::move(request));
    } catch (const std::exception& ex) {
      LOG(ERROR) << "CPU exchange could not report failed transfer: "
                 << ex.what();
    }
  }

 private:
  std::shared_ptr<EndpointRef> bootstrap_;
  const uint64_t sendTag_;
  const std::shared_ptr<std::atomic<bool>> notified_ =
      std::make_shared<std::atomic<bool>>(false);
  std::shared_ptr<ucxx::Request> recv_;
};
} // namespace facebook::velox::ucx_exchange
