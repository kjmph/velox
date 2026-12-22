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
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include "velox/common/future/VeloxPromise.h"
#include "velox/experimental/ucx-exchange/Acceptor.h"
#include "velox/experimental/ucx-exchange/CommElement.h"
#include "velox/experimental/ucx-exchange/CpuAsyncEmitter.h"
#include "velox/experimental/ucx-exchange/CpuFramePool.h"
#include "velox/experimental/ucx-exchange/CpuProgress.h"
#include "velox/experimental/ucx-exchange/WorkQueue.h"

namespace facebook::velox::ucx_exchange {

struct CpuDispatchProbe;
class CpuGetArena;
class CpuRxArena;
class CpuSelfHandoff;

struct HostPort {
  std::string hostname;
  uint16_t port = 0;

  // Default and parameterized constructors
  HostPort() = default;
  HostPort(std::string h, uint16_t p) : hostname(std::move(h)), port(p) {}

  // Strict weak ordering for std::map
  bool operator<(HostPort const& other) const noexcept {
    if (hostname < other.hostname) {
      return true;
    }
    if (other.hostname < hostname) {
      return false;
    }
    return port < other.port;
  }
};

class Communicator {
 public:
  const ucxx::AmReceiverCallbackOwnerType kAmCallbackOwner = "velox";
  const ucxx::AmReceiverCallbackIdType kAmCallbackId = 123;
  // Separate callback id for the CPU-row exchange's handshake. Lets the
  // CPU-row Acceptor coexist with the cudf Acceptor on the same listener
  // without sharing dispatch state.
  const ucxx::AmReceiverCallbackIdType kAmCpuCallbackId = 124;

  /// @brief Method to initialize the communicator and get a reference to it.
  /// @param port The port to listen on.
  /// @param coordinatorURL The URL of the coordinator
  /// @param future An optional future that will be set when the communicator
  /// is running and ready to accept connections.
  [[nodiscard]] static std::shared_ptr<Communicator> initAndGet(
      uint16_t port,
      std::string_view coordinatorURL,
      ContinueFuture* future = nullptr);

  /// @brief Method to get the Communicator reference
  static std::shared_ptr<Communicator> getInstance();

  /// @brief Destructor.
  ~Communicator();

  /// @brief Starts the Communicator
  void run();

  /// @brief Stops the Communicator
  void stop();

  /// @brief Registers a communication element with the communicator.
  /// This also automatically puts the element into the work queue.
  /// @param comms The element to register.
  /// @return false if communicator shutdown has already begun. A rejected
  /// element is closed and processed before this method returns.
  bool registerCommElement(std::shared_ptr<CommElement> comms);

  /// @brief Adds an already registered communication element to the work queue
  /// such that "process" will be called on it.
  /// @param comms The element to be added to the work queue.
  /// Returns false if shutdown has closed work-queue intake.
  bool addToWorkQueue(std::shared_ptr<CommElement> comms);

  /// @brief Unregisters a communication element
  /// @brief comms The communication element.
  void unregister(std::shared_ptr<CommElement> comms);

  /// @brief Associates a CommElement with an endpoint that connects to the
  /// given host and port. If no endpoint exists, then a new connected endpoint
  /// is created.
  /// @param commElement The commElement that will be associated with the
  /// endpoint reference on success.
  /// @param hostPort Identifies and existing endpoint or is used to create a
  /// new endpoint if none exists for this host and port.
  /// @returns The endpoint reference or null if no connection was possible.
  [[nodiscard]] std::shared_ptr<EndpointRef> assocEndpointRef(
      std::shared_ptr<CommElement> commElement,
      HostPort hostPort);

  /// Returns true if the peer has the same non-zero transport identity.
  [[nodiscard]] bool hasSameHostTransportIdentity(
      uint32_t peerHostIdHash) const;

  /// Creates a same-host endpoint from a serialized UCX worker address. This
  /// avoids the listener/client-server connection-manager path for local data
  /// traffic, allowing UCX to select same-host transports (posix/sysv/cma).
  /// Cross-host or unknown peers should use the listener/bootstrap endpoint.
  [[nodiscard]] std::shared_ptr<EndpointRef>
  createSameHostEndpointRefFromWorkerAddress(
      std::string_view workerAddress,
      std::string peerIp = "",
      uint32_t peerHostIdHash = 0);

  /// Logs when a same-host worker-address endpoint selected no shared-memory
  /// transport. This is diagnostic only and does not change endpoint selection.
  void logUnexpectedSameHostEndpointTransport(
      const std::shared_ptr<EndpointRef>& endpointRef,
      uint32_t peerHostIdHash,
      uint16_t peerPort = 0) const;

  bool requireLocalAddress() const {
    return localAddressExperiment_;
  }

  /// Returns this process' cached serialized UCX worker address, or an empty
  /// string when worker-address endpoints are unavailable.
  [[nodiscard]] std::string getWorkerAddress(bool sameHost = true) const;

  /// Returns a stable same-host transport identity hash. Equal non-zero values
  /// mean two Communicators are expected to share the host/namespace setup
  /// needed by UCX same-host transports; zero means unknown.
  [[nodiscard]] uint32_t getHostIdHash() const {
    return hostIdHash_;
  }

  /// @brief Removes an endpoint from the communicator. This is required when
  /// the endpoint has become stale since the other side has disappeared.
  /// NOTE: This should NOT be called from within a UCX callback. Use
  /// deferEndpointCleanup() instead.
  void removeEndpointRef(std::shared_ptr<EndpointRef> ep);

  /// @brief Defers endpoint cleanup to the main progress loop.
  /// This MUST be used instead of removeEndpointRef when called from
  /// within a UCX callback, because UCX callbacks cannot call progress
  /// functions (which closeBlocking() does internally).
  /// @param ep The endpoint to be cleaned up later.
  void deferEndpointCleanup(std::shared_ptr<EndpointRef> ep);

  /// Defers cancellation of exact tag-receive requests to the progress thread.
  ///
  /// UCXX tag receives use delayed submission. Request::cancel() is a no-op
  /// before the progress thread publishes the underlying UCP request.
  /// Cancellation is therefore queued behind these receives on UCXX's own
  /// delayed-submission FIFO. This preserves endpoint sharing: unrelated
  /// requests on the same endpoint are never canceled.
  ///
  /// Do not pass tag sends or active-message sends. UCP only implements
  /// request cancellation for tag receives, and UCXX AM cancellation does not
  /// cancel the underlying wire operation.
  void deferTagReceiveCancellation(
      std::vector<std::shared_ptr<ucxx::Request>> requests,
      size_t progressLane = 0);

  const CpuProgressLayout& progressLayout() const {
    return progressLayout_;
  }
  CpuFramePool& cpuFramePool() {
    return framePool_;
  }
  std::shared_ptr<CpuGetArena> cpuGetArena(size_t lane) const {
    return lanes_.at(lane).arena;
  }
  const std::shared_ptr<CpuRxArena>& cpuRxArena(size_t lane) const {
    return lanes_.at(lane).rxArena;
  }
  const std::shared_ptr<CpuSelfHandoff>& cpuSelfHandoff() const {
    return selfHandoff_;
  }
  bool progressReady() const {
    return lifecycle_.published() && lifecycle_.running();
  }

  /// Returns true after run() has left its service loop and begun closing
  /// communication elements and draining request cancellation.
  bool isShutdownDraining() const {
    return shutdownDraining_.load(std::memory_order_acquire);
  }

  /// @brief Defers cleanup of a detached, incomplete UCXX request to the main
  /// loop. The request (and the buffers it references via its arg) will be
  /// held alive until UCX has completed it.
  /// Thread-safe: emergency callback cleanup may call this outside the
  /// Communicator thread.
  void deferRequestCleanup(std::shared_ptr<ucxx::Request> request);

  /// Returns the URL of the coordinator.
  [[nodiscard]] const std::string& getCoordinatorUrl();

  /// @brief Get the listener's bound IP address.
  /// Used for same-node detection in intra-node transfer optimization.
  /// @returns The IP address string from the UCXX listener, or empty if not
  /// initialized.
  [[nodiscard]] std::string getListenerIp() const;

  /// @brief Get the listener's bound port.
  /// Used for same-node detection in intra-node transfer optimization.
  /// @returns The port number from the UCXX listener.
  [[nodiscard]] uint16_t getListenerPort() const;

  /// @brief Get the unique worker ID for this Communicator instance.
  /// Used for intra-process detection: if two endpoints share the same
  /// workerId, they are in the same process and can use
  /// IntraNodeTransferRegistry instead of UCXX.
  uint64_t getWorkerId() const {
    return workerId_;
  }

  /// Looks up the EndpointRef associated with a raw UCP endpoint handle.
  /// Used by the Acceptor's active-message callback to resolve the endpoint
  /// that received a handshake request.
  /// @returns The EndpointRef or nullptr if no mapping exists for the handle.
  [[nodiscard]] std::shared_ptr<EndpointRef> findEndpointRefByHandle(
      ucp_ep_h handle);

 private:
  friend struct CpuProgressTestAccess;
  void runImpl();
  explicit Communicator(bool poolEnabled = false) : framePool_(poolEnabled) {}
  // delete some methods to make the Communicator a singleton.
  Communicator(const Communicator&) = delete; // Prevent copying
  Communicator& operator=(const Communicator&) = delete; // Prevent assignment

  // Invoked when a client connects to the listener.
  void listenerCallback(ucp_conn_request_h conn_request, size_t index);

  // Wrapper to map the C-style callback to the listener method.
  static void cStyleListenerCallback(
      ucp_conn_request_h conn_request,
      void* arg);

  static std::once_flag onceFlag; // Flag for thread-safe initialization
  static std::shared_ptr<Communicator> instancePtr_;

  struct ProgressLane {
    Communicator* owner{nullptr};
    size_t index{0};
    std::shared_ptr<ucxx::Context> context;
    std::shared_ptr<CpuGetArena> arena;
    std::shared_ptr<CpuRxArena> rxArena;
    std::shared_ptr<ucxx::Worker> worker;
    std::shared_ptr<ucxx::Listener> listener;
  };
  CpuProgressLayout progressLayout_;
  std::shared_ptr<CpuSelfHandoff> selfHandoff_;
  CpuFramePool framePool_;
  CpuProgressLifecycle lifecycle_;
  // Fixed storage: listener and thread callbacks retain addresses of lanes.
  std::array<ProgressLane, CpuProgressLayout::kMaxWorkers> lanes_;
  // The UCX worker address is immutable after worker creation. Cache it while
  // starting the communicator so every CPU exchange handshake does not have
  // to schedule another callback on the UCXX progress thread.
  mutable std::mutex workerAddressMutex_;
  std::string workerAddress_;
  // Immutable selection after startup. Never restrict bootstrap or remote RMA.
  bool localAddressExperiment_{false};
  bool localMemoryOnly_{false};
  std::string memoryAddress_;
  uint16_t port_;
  std::string coordinatorURL_;
  Acceptor acceptor_;
  ContinuePromise promise_{"Communicator::run"};

  // the set of elements known to the communicator.
  // The elements_ set makes sure that there exists a shared_ptr to
  // the senders and receivers as long as they are active and not unregistered.

  // Comparator that compares the stored raw pointers
  struct PtrAddressLess {
    bool operator()(
        std::shared_ptr<CommElement> const& a,
        std::shared_ptr<CommElement> const& b) const noexcept {
      return a.get() < b.get();
    }
  };
  // Comparison function is the raw pointer, not the shared pointer.
  std::set<std::shared_ptr<CommElement>, PtrAddressLess> elements_;
  // Serializes element admission with the shutdown snapshot and direct close
  // pass. Registrations are cold-path events, unlike work-queue submissions.
  std::mutex registrationMutex_;
  // protect elements_ by a mutex. Needs to be mutable if called from a const
  // function.
  std::mutex elemMutex_;

  // The work queue for communication elements that need to do things on
  // the communicator thread.
#if defined(__linux__) && !defined(VELOX_ENABLE_CUDF)
  WorkQueue<CommElement, true> workQueue_;
#else
  WorkQueue<CommElement> workQueue_;
#endif

  // Protects endpoints_ and workerAddressEndpoints_. Never hold this mutex
  // while waiting for UCXX progress: listener callbacks also update these
  // maps from the UCXX progress thread.
  std::mutex endpointsMutex_;

  // Shared endpoints keyed by remote host:port.
  std::map<HostPort, std::shared_ptr<EndpointRef>> endpoints_;

  // Same-host CPU data endpoints keyed by serialized UCX worker address.
  // Cross-host and unknown peers stay on endpoints_.
  std::map<std::string, std::shared_ptr<EndpointRef>> workerAddressEndpoints_;

  // Signals the UCXX worker to wake up from blocking progress mode.
  // Thread-safe. No-op outside the published lifetime or in polling mode.
  void signalWorker();

  // A random unique identifier for this Communicator instance (process).
  // Generated once at initialization. Used by the Acceptor to determine
  // if a connecting source is in the same process (intra-node transfer).
  uint64_t workerId_{0};

  // Stable same-host transport identity hash. This differs from workerId_:
  // all workers with the same host/namespace setup should have the same
  // hostIdHash_.
  uint32_t hostIdHash_{0};

  // Queue of endpoints that need cleanup, populated by callbacks.
  // UCX callbacks cannot block on endpoint cleanup or iterate communicator
  // state, so they defer cleanup to the main loop via this queue.
  WorkQueue<EndpointRef> deferredEndpointCleanup_;

  // UCXX requests detached from a communication element before completion.
  // Held alive until isCompleted() returns true, ensuring callback state and
  // any request-owned buffers are not freed prematurely.
  std::vector<std::shared_ptr<ucxx::Request>> deferredRequests_;
  std::mutex deferredRequestsMutex_;

  // Serializes exact-request cancellation registration with shutdown. Each
  // cancellation callback is queued behind its requests on UCXX's delayed
  // request-submission FIFO. Shutdown closes this intake before crossing the
  // final progress barriers.
  std::atomic<bool> shutdownDraining_{false};

  void sweepDeferredRequests();
  void drainRequestsForShutdown();

  // Primary-thread work dispatch.
  void drainWorkQueue(
      CpuDispatchProbe* probe = nullptr,
      CpuAsyncEmitter<CommElement>* emitter = nullptr);

  // Heartbeat state for diagnostic logging.
  std::chrono::steady_clock::time_point lastHeartbeat_{
      std::chrono::steady_clock::now()};
  // Atomic so heartbeat can reset with a single exchange().
  std::atomic<uint64_t> workItemsProcessed_{0};
};

} // namespace facebook::velox::ucx_exchange
