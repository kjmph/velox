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
#include "velox/experimental/ucx-exchange/Communicator.h"
#ifdef VELOX_ENABLE_CUDF
#include <cuda_runtime.h>
#endif
#include <gflags/gflags.h>
#include <sys/stat.h>
#if defined(__linux__) && !defined(VELOX_ENABLE_CUDF)
#include <sys/syscall.h>
#endif
#include <ucp/api/ucp.h>
#include <ucxx/api.h>
#include <ucxx/utils/ucx.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>
#include <vector>
#include "UcxExchangeModules.h"
#include "velox/common/base/Exceptions.h"
#include "velox/experimental/ucx-exchange/CommElement.h"
#include "velox/experimental/ucx-exchange/CpuDispatchProbe.h"
#include "velox/experimental/ucx-exchange/CpuGetArena.h"
#include "velox/experimental/ucx-exchange/CpuRowFetch.h"
#include "velox/experimental/ucx-exchange/CpuRxArena.h"
#include "velox/experimental/ucx-exchange/CpuSelfHandoff.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include "velox/experimental/ucx-exchange/UcxCpuRowAcceptor.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#ifdef VELOX_ENABLE_CUDF
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/ucx-exchange/UcxExchangeServer.h"
#include "velox/experimental/ucx-exchange/UcxExchangeSource.h"
#endif

#include <folly/ScopeGuard.h>
#include <folly/String.h>
#include <glog/logging.h>

// gflag for whether the UCX exchange is active.
DEFINE_bool(velox_ucx_exchange, true, "Enable UCX exchange");

namespace {

int readIntEnv(const char* name, int defaultValue, int minValue, int maxValue) {
  const char* env = std::getenv(name);
  if (env == nullptr || *env == '\0') {
    return defaultValue;
  }

  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(env, &end, 10);
  if (end == env || *end != '\0' || errno != 0) {
    LOG(WARNING) << "Ignoring invalid " << name << "=" << env;
    return defaultValue;
  }
  return static_cast<int>(
      std::clamp<long>(parsed, static_cast<long>(minValue), maxValue));
}

#ifndef VELOX_ENABLE_CUDF
bool readBoolEnv(const char* name, bool defaultValue) {
  const char* env = std::getenv(name);
  if (env == nullptr || *env == '\0') {
    return defaultValue;
  }
  if (env[0] == '0' && env[1] == '\0') {
    return false;
  }
  if (env[0] == '1' && env[1] == '\0') {
    return true;
  }
  LOG(WARNING) << "Ignoring invalid " << name << "=" << env
               << "; expected 0 or 1";
  return defaultValue;
}

bool readBoolEnv(
    const char* primaryName,
    const char* fallbackName,
    bool defaultValue) {
  if (const char* env = std::getenv(primaryName);
      env != nullptr && *env != '\0') {
    return readBoolEnv(primaryName, defaultValue);
  }
  return readBoolEnv(fallbackName, defaultValue);
}
#endif

int maxWorkItemsPerDrain() {
  static const int value =
      readIntEnv("VELOX_UCX_MAX_WORK_ITEMS_PER_DRAIN", 256, 1, 1 << 20);
  return value;
}

bool dispatchProbeEnabled() {
#if defined(__linux__) && !defined(VELOX_ENABLE_CUDF)
  static const bool enabled =
      readBoolEnv("VELOX_UCX_CPU_DISPATCH_PROBE", false);
  return enabled;
#else
  return false;
#endif
}

bool isSharedMemoryTransport(std::string_view transport) {
  return transport == "posix" || transport == "sysv" || transport == "cma" ||
      transport == "xpmem" || transport == "knem" || transport == "mm";
}

void logUnexpectedSameHostTransport(
    const std::shared_ptr<ucxx::Endpoint>& endpoint,
    const std::string& peerIp,
    uint32_t localHostIdHash,
    uint32_t peerHostIdHash) {
  auto* endpointHandle = endpoint->getHandle();
  if (endpointHandle == nullptr) {
    return;
  }

  constexpr unsigned kMaxTransports = 16;
  std::array<ucp_transport_entry_t, kMaxTransports> entries;
  ucp_ep_attr_t attrs{};
  attrs.field_mask = UCP_EP_ATTR_FIELD_TRANSPORTS;
  attrs.transports.entries = entries.data();
  attrs.transports.num_entries = entries.size();
  attrs.transports.entry_size = sizeof(ucp_transport_entry_t);

  const auto status = ucp_ep_query(endpointHandle, &attrs);
  if (status != UCS_OK) {
    VLOG(1) << "Failed to query CPU same-host UCX endpoint transports: "
            << ucs_status_string(status);
    return;
  }

  bool hasSharedMemory = false;
  std::vector<std::string> transports;
  transports.reserve(attrs.transports.num_entries);
  for (unsigned i = 0; i < attrs.transports.num_entries; ++i) {
    const char* transport = entries[i].transport_name;
    const char* device = entries[i].device_name;
    if (transport == nullptr) {
      continue;
    }
    std::string transportName{transport};
    if (device != nullptr && *device != '\0') {
      transportName.append("/").append(device);
    }
    transports.push_back(transportName);
    hasSharedMemory = hasSharedMemory || isSharedMemoryTransport(transport);
  }

  if (hasSharedMemory) {
    return;
  }

  LOG(WARNING) << "CPU same-host UCX worker-address endpoint selected no "
               << "shared-memory transport. peerIp=" << peerIp
               << " localHostIdHash=" << localHostIdHash
               << " peerHostIdHash=" << peerHostIdHash
               << " transports=" << folly::join(",", transports);
}
} // namespace

namespace facebook::velox::ucx_exchange {

namespace {
// Config knobs used by both the cudf and CPU-row exchange paths. cudf builds
// use CudfConfig so existing config.properties continue to control UCX
// exchange. CPU-only builds do not compile CudfConfig, so keep env overrides
// for low-level transport diagnostics there.
struct UcxConfigView {
#ifdef VELOX_ENABLE_CUDF
  static int exchangeLogLevel() {
    return cudf_velox::CudfConfig::getInstance().exchangeLogLevel;
  }
  static bool ucxxBlockingPolling() {
    return cudf_velox::CudfConfig::getInstance().ucxxBlockingPolling;
  }
  static bool ucxxErrorHandling() {
    return cudf_velox::CudfConfig::getInstance().ucxxErrorHandling;
  }
#else
  static int exchangeLogLevel() {
    return readIntEnv("VELOX_UCX_LOG_LEVEL", 0, 0, 10);
  }
  static bool ucxxBlockingPolling() {
    return readBoolEnv("VELOX_UCX_BLOCKING_POLLING", false);
  }
  static bool ucxxErrorHandling() {
    return readBoolEnv(
        "VELOX_UCX_ERROR_HANDLING", "VELOX_UCX_CPU_ERROR_HANDLING", true);
  }
#endif
};

std::string readLocalHostIdentity() {
  if (const char* env = std::getenv("VELOX_UCX_CPU_HOST_ID")) {
    if (*env != '\0') {
      return std::string{"env:"} + env;
    }
  }

  std::ifstream bootId("/proc/sys/kernel/random/boot_id");
  std::string value;
  if (bootId >> value && !value.empty()) {
    value = std::string{"boot:"} + value;
  }

  if (value.empty()) {
    std::array<char, 256> hostname{};
    if (::gethostname(hostname.data(), hostname.size() - 1) == 0 &&
        hostname[0] != '\0') {
      value = std::string{"host:"} + hostname.data();
    }
  }

  struct stat ipcNs{};
  struct stat pidNs{};
  if (value.empty() || ::stat("/proc/self/ns/ipc", &ipcNs) != 0 ||
      ::stat("/proc/self/ns/pid", &pidNs) != 0) {
    return "";
  }

  std::ostringstream out;
  out << value << "|ipc:" << ipcNs.st_dev << ":" << ipcNs.st_ino
      << "|pid:" << pidNs.st_dev << ":" << pidNs.st_ino;
  return out.str();
}

uint32_t getLocalHostIdHash() {
  const auto identity = readLocalHostIdentity();
  if (identity.empty()) {
    return 0;
  }
  return fnv1a_32(identity);
}

bool isSameKnownHost(uint32_t localHostIdHash, uint32_t peerHostIdHash) {
  return localHostIdHash != 0 && peerHostIdHash != 0 &&
      localHostIdHash == peerHostIdHash;
}
} // namespace

// static
std::once_flag Communicator::onceFlag;
std::shared_ptr<Communicator> Communicator::instancePtr_ = nullptr;

/* static */
std::shared_ptr<Communicator> Communicator::initAndGet(
    uint16_t port,
    std::string_view coordinatorURL,
    ContinueFuture* future) {
  if (!FLAGS_velox_ucx_exchange) {
    return nullptr;
  }
  std::call_once(onceFlag, [&] {
    bool poolEnabled = false;
#ifndef VELOX_ENABLE_CUDF
    const auto layout = CpuProgressLayout::fromEnvironment(port);
    const char* addressMode = std::getenv("VELOX_UCX_CPU_LOCAL_ADDRESS");
    if (addressMode) {
      const std::string_view mode(addressMode);
      VELOX_CHECK(
          layout.enabled() && (mode == "all" || mode == "memory"),
          "Expected CPU local address all or memory with explicit lanes");
    }
    if (const auto* value = std::getenv("VELOX_UCX_CPU_FRAME_POOL")) {
      const std::string_view mode(value);
      VELOX_CHECK(mode == "0" || mode == "1", "Expected CPU frame pool 0 or 1");
      poolEnabled = mode == "1";
      LOG(INFO) << "VQ18_POOL_V1 " << ::getpid() << " " << int(poolEnabled);
    }
#endif
    instancePtr_ = std::shared_ptr<Communicator>(new Communicator(poolEnabled));
#ifndef VELOX_ENABLE_CUDF
    instancePtr_->progressLayout_ = layout;
    instancePtr_->localAddressExperiment_ = addressMode != nullptr;
    instancePtr_->localMemoryOnly_ =
        addressMode && std::string_view(addressMode) == "memory";
#endif
    instancePtr_->port_ = port;
    instancePtr_->coordinatorURL_ = coordinatorURL;
    // Generate a random unique worker ID for same-process detection.
    // std::random_device reads from /dev/urandom on Linux (non-blocking).
    // A 64-bit random value has negligible collision probability.
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<uint64_t> dist;
    instancePtr_->workerId_ = dist(gen);
    LOG(INFO) << "Communicator workerId=" << instancePtr_->workerId_;
    instancePtr_->hostIdHash_ = getLocalHostIdHash();
    LOG(INFO) << "Communicator hostIdHash=" << instancePtr_->hostIdHash_;
    auto logLevel = UcxConfigView::exchangeLogLevel();
    LOG(INFO) << "ucx-exchange VLOG level set to " << logLevel;
    if (logLevel > 0) {
      // Set VLOG level for all ucx-exchange source files.
      // kUcxExchangeModules is auto-generated by CMake from the source list.
      for (const char* module : kUcxExchangeModules) {
        google::SetVLOGLevel(module, logLevel);
      }
    }
    if (future) {
      *future = instancePtr_->promise_.getSemiFuture();
    }
  });
  VELOX_CHECK_EQ(
      instancePtr_->port_,
      port,
      "Cannot initialize communicator again with different port");
  return instancePtr_;
}

/* static */
std::shared_ptr<Communicator> Communicator::getInstance() {
  VELOX_CHECK_NOT_NULL(
      instancePtr_, "Communicator not initialized. Call init(port) first.");
  return instancePtr_;
}

/* static */ void Communicator::cStyleListenerCallback(
    ucp_conn_request_h conn_request,
    void* arg) {
  auto* lane = static_cast<ProgressLane*>(arg);
  try {
    lane->owner->listenerCallback(conn_request, lane->index);
  } catch (const std::exception& e) {
    LOG(ERROR) << "UCX listener failed: " << e.what();
  } catch (...) {
    LOG(ERROR) << "UCX listener failed";
  }
}

Communicator::~Communicator() {
  for (auto& lane : lanes_) {
    lane.listener.reset();
  }
  // An exporter-side flush would not prove a peer has finished its GETs.
  // CpuGetArena quarantines any mapping still waiting for RELEASE.
  VLOG(3) << "Communicator destructed";
}

/// @brief Run doesn't return until stop() is called.
/// The thread that calls run owns communicator state dispatch. UCX worker
/// progress is owned by the dedicated progress thread started by run().
void Communicator::run() {
  if (!lifecycle_.begin()) {
    return;
  }
  try {
    runImpl();
  } catch (...) {
    if (!progressLayout_.enabled() || promise_.isFulfilled()) {
      throw;
    }
    // run() executes in a detached thread. Never leave the caller waiting
    // or advertise a partial start (e.g. later listener already in use).
    lifecycle_.stop();
    for (auto& lane : lanes_) {
      lane.listener.reset();
    }
    promise_.setException(folly::exception_wrapper{std::current_exception()});
  }
}

void Communicator::runImpl() {
  VLOG(3) << "Using error handling mode: " << UcxConfigView::ucxxErrorHandling()
          << std::endl;
  VLOG(3) << "Using blocking progress mode: "
          << UcxConfigView::ucxxBlockingPolling() << std::endl;

#ifdef VELOX_ENABLE_CUDF
  // Force CUDA context creation. CPU-only builds skip this entirely:
  // there is no GPU to initialize.
  auto cudaStatus = cudaFree(0);
  VELOX_CHECK(
      cudaStatus == cudaSuccess,
      "Failed to initialize CUDA context: {}",
      cudaGetErrorString(cudaStatus));
  int cudaDevice = 0;
  cudaStatus = cudaGetDevice(&cudaDevice);
  VELOX_CHECK(
      cudaStatus == cudaSuccess,
      "Failed to get CUDA device: {} ({})",
      static_cast<int>(cudaStatus),
      cudaGetErrorString(cudaStatus));
#endif

  const bool blockingMode = UcxConfigView::ucxxBlockingPolling();
  bool mapped = false;
  const char* rxTest = nullptr;
  const char* selfTest = nullptr;
  const char* lateTest = nullptr;
#ifndef VELOX_ENABLE_CUDF
  mapped = cpuGetMode() != CpuGetMode::Off;
  selfTest = std::getenv("VELOX_UCX_CPU_SELF_HANDOFF");
  lateTest = std::getenv("VELOX_UCX_CPU_SELF_LATE_PAGE");
  rxTest = std::getenv("VELOX_UCX_CPU_RX_ARENA");
  VELOX_CHECK(
      !rxTest || cpuGetMode() == CpuGetMode::Direct,
      "RX arena experiment requires CPU direct GET");
  if (mapped) {
    VELOX_CHECK(
        progressLayout_.enabled() && progressLayout_.size() == 4 &&
            !progressLayout_.dedicatedShm() && !blockingMode &&
            cpuRowFetchWireMode(true) >= 0xa1,
        "Mapped CPU tests require four polling lanes and pull/4");
  }
#endif
  const auto direct = mapped && cpuDirectPages(cpuGetMode())
      ? std::make_shared<CpuDirectPool>()
      : nullptr;
  // Keep remote-write access separate from serializer pages. Both comparison
  // arms use identical registered destination placement and capacity.
  const auto receive = mapped && cpuReceiveArena(cpuGetMode())
      ? std::make_shared<CpuDirectPool>(CpuPutGrant::kReceiveBytes)
      : nullptr;
  const auto rxPool =
      cpuRxEnabled(rxTest) ? std::make_shared<CpuDirectPool>() : nullptr;
  const bool latePage = cpuRxEnabled(lateTest, "VELOX_UCX_CPU_SELF_LATE_PAGE");
  if (selfTest) {
    VELOX_CHECK(
        direct && rxPool, "CPU self handoff requires direct GET with RX arena");
    if (cpuRxEnabled(selfTest, "VELOX_UCX_CPU_SELF_HANDOFF")) {
      selfHandoff_ =
          std::make_shared<CpuSelfHandoff>(direct->size() / 4, latePage);
    }
  }
  VELOX_CHECK(!latePage || selfHandoff_, "Late page requires CPU self handoff");
  if (rxPool) {
    // Fault in private writable pages here, before mapping and worker startup.
    std::memset(rxPool->data(), 0xa5, rxPool->size());
  }
  // Unlike the sender, the receiver must still accept in-flight frames
  // during drainRequestsForShutdown(). Stop only after progress has joined.
  auto stopRx = folly::makeGuard([&] {
    if (rxPool) {
      rxPool->stop();
    }
  });
  auto stopAdmissions = folly::makeGuard([&] {
    if (direct) {
      direct->stop();
    }
  });
  for (size_t i = 0; i < progressLayout_.size(); ++i) {
    auto& lane = lanes_[i];
    lane.owner = this;
    lane.index = i;
    // create the UCXX context, worker, listener-context etc.
    if (UcxConfigView::ucxxBlockingPolling()) {
      lane.context =
          ucxx::contextBuilder(ucxx::Context::defaultFeatureFlags).build();
    } else {
      // Keep wakeup enabled so external signals can interrupt a blocking worker
      // and so ucxx can wake the progress thread when needed.
      uint64_t features = UCP_FEATURE_TAG | UCP_FEATURE_AM | UCP_FEATURE_WAKEUP;
      if (mapped) {
        features |= UCP_FEATURE_RMA;
      }
      lane.context = ucxx::contextBuilder(features).build();
      if (mapped) {
        lane.arena = std::make_shared<CpuGetArena>(lane.context, direct);
        if (rxPool) {
          lane.rxArena = std::make_shared<CpuRxArena>(lane.context, rxPool);
        }
        if (receive) {
          lane.arena->receive =
              std::make_shared<CpuGetArena>(lane.context, receive, true);
        }
      }
    }

    // UCXX progress runs on a dedicated thread below, while exchange state
    // machines submit from dispatch or the CPU emitter. Delay request
    // submission onto the progress thread so RequestTag::request(),
    // publishRequest(), and process() cannot race a completion callback.
    lane.worker = lane.context->workerBuilder()
                      .delayedSubmission(true)
                      .pythonFuture(false)
                      .build();

    lane.listener =
        lane.worker
            ->listenerBuilder(
                port_ == 0 ? uint16_t{0} : progressLayout_.lanePort(port_, i),
                Communicator::cStyleListenerCallback,
                &lane)
            .build();

#ifdef VELOX_ENABLE_CUDF
    // Setup the active message callback that handles the
    // initial handshake and creates the senders for the cudf path.
    // CPU-only builds skip this: Acceptor.cpp / UcxExchangeServer.cpp
    // aren't compiled in.
    ucxx::AmReceiverCallbackInfo info(kAmCallbackOwner, kAmCallbackId);
    lane.worker->registerAmReceiverCallback(info, &Acceptor::cStyleAMCallback);
#endif

    // Parallel callback for the CPU-row exchange path. The CPU acceptor
    // creates a UcxCpuRowExchangeServer in response to its own handshakes.
    ucxx::AmReceiverCallbackInfo cpuInfo(kAmCallbackOwner, kAmCpuCallbackId);
    if (progressLayout_.enabled()) {
      lane.worker->registerAmReceiverCallback(
          cpuInfo, [](std::shared_ptr<ucxx::Request> request, ucp_ep_h ep) {
            try {
              auto c = Communicator::getInstance();
              c->lifecycle_.acceptHandshake([&] {
                UcxCpuRowAcceptor::cStyleAMCallback(std::move(request), ep);
              });
            } catch (const std::exception& e) {
              LOG(ERROR) << "CPU progress handshake failed: " << e.what();
            } catch (...) {
              LOG(ERROR) << "CPU progress handshake failed";
            }
          });
    } else {
      lane.worker->registerAmReceiverCallback(
          cpuInfo, &UcxCpuRowAcceptor::cStyleAMCallback);
    }

    // The thread that called run() dispatches elements, optionally handing
    // CPU producers to the emitter. UCXX owns worker progress and
    // callback execution. A single connection stays on its owning worker.
    LOG(INFO) << "Communicator starting one UCXX progress thread "
              << "(maxWorkItemsPerDrain=" << maxWorkItemsPerDrain() << ")";
#ifdef VELOX_ENABLE_CUDF
    lane.worker->setProgressThreadStartCallback(
        [](void* arg) {
          const int device = *static_cast<int*>(arg);
          auto cudaStatus = cudaSetDevice(device);
          VELOX_CHECK(
              cudaStatus == cudaSuccess,
              "Failed to set CUDA device on UCXX progress thread: {} ({})",
              static_cast<int>(cudaStatus),
              cudaGetErrorString(cudaStatus));
          cudaStatus = cudaFree(0);
          VELOX_CHECK(
              cudaStatus == cudaSuccess,
              "Failed to initialize CUDA context on UCXX progress thread: {} ({})",
              static_cast<int>(cudaStatus),
              cudaGetErrorString(cudaStatus));
        },
        &cudaDevice);
#elif defined(__linux__)
    // Qualification only. Identify the actual threads, not a guessed comm
    // name or whichever thread happens to be hottest. No per-poll logging.
    if (progressLayout_.enabled()) {
      lane.worker->setProgressThreadStartCallback(
          [](void* arg) {
            auto* l = static_cast<ProgressLane*>(arg);
            LOG(INFO) << "VQ18_PROGRESS_V1 " << ::getpid() << " "
                      << ::syscall(SYS_gettid) << " " << l->index << " "
                      << l->owner->progressLayout().size();
          },
          &lane);
    } else if (
        std::getenv("VELOX_UCX_CPU_MAX_IN_FLIGHT_BUNDLES") &&
        readBoolEnv("VELOX_UCX_CPU_SLOT_TRACE", false)) {
      LOG(INFO) << "VQ18_THREADS dispatch " << ::getpid() << " "
                << ::syscall(SYS_gettid) << " polling=" << int(!blockingMode);
      lane.worker->setProgressThreadStartCallback(
          [](void*) {
            LOG(INFO) << "VQ18_THREADS progress " << ::getpid() << " "
                      << ::syscall(SYS_gettid);
          },
          nullptr);
    }
#endif
  }

  // A worker address is immutable for the lifetime of its UCX worker. Read it
  // synchronously before the progress thread introduces concurrent worker
  // access. Fetching it from each CPU exchange source instead schedules work
  // on the single UCXX progress thread and can time out under a burst of
  // all-to-all handshakes.
  try {
    auto address = lanes_[0].worker->addressBuilder().build();
    if (address != nullptr) {
      const auto addressView = address->getStringView();
      if (!addressView.empty() &&
          addressView.size() <= kMaxCpuRowWorkerAddressBytes) {
        std::lock_guard<std::mutex> lock(workerAddressMutex_);
        workerAddress_.assign(addressView.data(), addressView.size());
      } else {
        LOG(WARNING) << "UCX worker address has unsupported size "
                     << addressView.size() << "; same-host CPU exchanges will "
                     << "use the listener endpoint";
      }
    } else {
      LOG(WARNING)
          << "UCX returned a null worker address; same-host CPU exchanges will "
             "use the listener endpoint";
    }
  } catch (const std::exception& error) {
    // The worker-address field is an optional same-host optimization in the
    // CPU handshake. An empty address keeps the listener endpoint as the data
    // path instead of aborting the worker during startup.
    LOG(WARNING) << "Could not cache UCX worker address: " << error.what()
                 << "; same-host CPU exchanges will use the listener endpoint";
  } catch (...) {
    LOG(WARNING)
        << "Could not cache UCX worker address: unknown error; same-host CPU "
           "exchanges will use the listener endpoint";
  }

  if (localAddressExperiment_) {
    VELOX_CHECK(!getWorkerAddress(false).empty(), "Missing CPU worker address");
    if (localMemoryOnly_) {
#if UCP_API_VERSION >= UCP_VERSION(1, 23)
      // Only this second address goes to local peers. The worker itself
      // still needs all devices for the remote progress lane it also owns.
      auto worker = lanes_[0].worker->getHandle();
      ucp_worker_attr_t attrs{};
      attrs.field_mask = UCP_WORKER_ATTR_FIELD_ADDRESS |
          UCP_WORKER_ATTR_FIELD_ADDRESS_DEVICE_NAME;
      attrs.address_device_name = "memory";
      const auto status = ucp_worker_query(worker, &attrs);
      VELOX_CHECK(
          status == UCS_OK,
          "Failed to pack memory address: {}",
          ucs_status_string(status));
      auto release = folly::makeGuard(
          [&] { ucp_worker_release_address(worker, attrs.address); });
      VELOX_CHECK(
          attrs.address && attrs.address_length &&
              attrs.address_length <= kMaxCpuRowWorkerAddressBytes,
          "Invalid memory address length {}",
          attrs.address_length);
      std::lock_guard<std::mutex> lock(workerAddressMutex_);
      memoryAddress_.assign(
          reinterpret_cast<const char*>(attrs.address), attrs.address_length);
      VELOX_CHECK(
          memoryAddress_ != workerAddress_, "UCX ignored the memory filter");
#else
      VELOX_FAIL("CPU memory-only worker addresses require UCX 1.23");
#endif
    }
    LOG(INFO) << "VERA_LOCAL_ADDR_V1 " << ::getpid() << " "
              << (localMemoryOnly_ ? "memory" : "all") << " " << port_;
  }

  auto finish = [this](size_t index) {
    auto& worker = lanes_[index].worker;
    if (worker && worker->isProgressThreadRunning()) {
      worker->stopProgressThread();
    }
  };
  lifecycle_.startAll(
      progressLayout_.size(),
      [this, blockingMode](size_t index) {
        lanes_[index].worker->startProgressThread(
            !blockingMode, blockingMode ? 0 : 1);
      },
      finish);
  auto join = folly::makeGuard([&] {
    lifecycle_.stop();
    lifecycle_.finishAll(progressLayout_.size(), finish);
  });

  // Local ownership is intentional. Join on every exit before the progress
  // thread guard runs, even when startup or a dispatch turn throws.
  std::unique_ptr<CpuAsyncEmitter<CommElement>> emitter;
#if defined(__linux__) && !defined(VELOX_ENABLE_CUDF)
  if (const auto* value = std::getenv("VELOX_UCX_CPU_ASYNC_EMITTER")) {
    const std::string_view mode(value);
    VELOX_CHECK(mode == "0" || mode == "1", "Expected CPU emitter 0 or 1");
    if (mode == "1") {
      VELOX_CHECK(
          progressLayout_.enabled() && !blockingMode &&
              cpuRowFetchMode() == CpuRowFetchMode::Pull &&
              !dispatchProbeEnabled(),
          "CPU emitter requires explicit polling lanes, pull and no dispatch probe");
      emitter = std::make_unique<CpuAsyncEmitter<CommElement>>();
    }
    LOG(INFO) << "VQ18_ASYNC_V1 " << ::getpid() << " " << ::syscall(SYS_gettid)
              << " " << int(emitter != nullptr);
  }
#endif
  promise_.setValue();

  VLOG(3) << "Communicator running.";
  CpuDispatchProbe counts;
  auto* probe = dispatchProbeEnabled() ? &counts : nullptr;
  uint64_t seq = 0;
  uint64_t binStart = probe ? CpuDispatchProbe::nowNs() : 0;
  auto poolTick = std::chrono::steady_clock::now();
  uint64_t poolSeq = 0;
  auto remoteTick = poolTick;
  uint64_t remoteSeq = 0;
  const bool remoteTest = std::getenv("VELOX_UCX_CPU_REMOTE_V1") != nullptr;
  if (remoteTest) {
    LOG(INFO) << "VERA_REMOTE_V2 " << ::getpid() << " "
              << static_cast<int>(cpuGetMode()) << " "
              << (mapped ? progressLayout_.size() : 0);
  }
#if defined(__linux__) && !defined(VELOX_ENABLE_CUDF)
  if (std::getenv("VELOX_UCX_CPU_DISPATCH_PROBE")) {
    LOG(INFO) << "VQ18_DISPATCH_V1 start " << ::getpid() << ' '
              << ::syscall(SYS_gettid) << ' ' << int(probe != nullptr) << ' '
              << int(!blockingMode) << ' ' << maxWorkItemsPerDrain();
  }
#endif
  while (lifecycle_.running()) {
    try {
      // Periodic heartbeat for diagnostic logging.
      auto now = std::chrono::steady_clock::now();
      if (direct) {
        direct->dispatch(now, now - remoteTick >= std::chrono::seconds(1));
      }
      if (mapped && now - remoteTick >= std::chrono::seconds(1)) {
        remoteTick = now;
        uint64_t pub = 0, rel = 0, rx = 0, bytes = 0, errors = 0, live = 0;
        uint64_t directBytes = 0, stagedBytes = 0, reads = 0, streams = 0;
        uint64_t writes = 0, flushes = 0, grants = 0, done = 0, targets = 0;
        uint64_t maps = 0, peerBytes = 0, selfBytes = 0, getBytes = 0,
                 misses = 0;
        for (size_t i = 0; i < progressLayout_.size(); ++i) {
          if (const auto& dest = lanes_[i].rxArena) {
            ++maps;
            peerBytes += dest->peerBytes.load(std::memory_order_relaxed);
            selfBytes += dest->selfBytes.load(std::memory_order_relaxed);
            getBytes += dest->getBytes.load(std::memory_order_relaxed);
            misses += dest->misses.load(std::memory_order_relaxed);
          }
          auto& arena = *lanes_[i].arena;
          pub += arena.published.load();
          rel += arena.retired.load();
          rx += arena.received.load();
          bytes += arena.bytes.load();
          errors += arena.errors.load();
          live += arena.slots.active();
          directBytes += arena.directBytes.load();
          stagedBytes += arena.stagedBytes.load();
          reads += arena.reads.load();
          streams += arena.streams.load();
          if (receive) {
            writes += arena.writes.load();
            flushes += arena.flushes.load();
            grants += arena.grants.load();
            done += arena.done.load();
            targets += arena.receive->slots.active();
          }
        }
        if (selfTest) {
          const auto* b = selfHandoff_ ? selfHandoff_->budget.get() : nullptr;
          LOG(INFO) << "VERA_SELF_HANDOFF_V1 " << ::getpid() << " "
                    << remoteSeq + 1 << " " << (b ? b->limit : 0) << " "
                    << (b ? b->used.load() : 0) << " "
                    << (b ? b->peak.load() : 0) << " "
                    << (b ? b->published.load() : 0) << " "
                    << (b ? b->received.load() : 0) << " "
                    << (b ? b->fallback.load() : 0);
          if (lateTest && b) {
            LOG(INFO) << "VERA_SELF_LATE_V1 " << ::getpid() << " "
                      << remoteSeq + 1 << " " << static_cast<int>(b->latePage)
                      << " " << b->lateChecks.load() << " "
                      << b->lateHits.load() << " " << b->lateBytes.load();
          }
        }
        if (rxTest) {
          const auto s = rxPool ? rxPool->stats() : CpuDirectPool::Stats{};
          LOG(INFO) << "VERA_RX_ARENA_V1 " << ::getpid() << " " << remoteSeq + 1
                    << " " << maps << " " << (rxPool ? rxPool->size() : 0)
                    << " " << s.used << " " << s.peak << " " << peerBytes << " "
                    << selfBytes << " " << getBytes << " " << misses;
        }
        if (receive) {
          const auto s = receive->stats();
          LOG(INFO) << "VERA_PUT_V1 " << ::getpid() << " " << remoteSeq + 1
                    << " " << receive->size() << " " << s.used << " " << s.peak
                    << " " << targets << " " << grants << " " << writes << " "
                    << flushes << " " << done;
        }
        if (direct) {
          const auto s = direct->stats();
          LOG(INFO) << "VERA_DIRECT_POOL_V2 " << ::getpid() << " "
                    << remoteSeq + 1 << " " << direct->size() << " " << s.used
                    << " " << s.peak << " " << s.largest << " " << s.waiting
                    << " " << s.waits << " " << s.grants << " " << s.cancelled
                    << " " << s.timeouts << " " << s.fragmented << " "
                    << s.waitUs << " " << s.longestUs;
        }
        LOG(INFO) << "VERA_RMA_COUNTS_V2 " << ::getpid() << " " << ++remoteSeq
                  << " " << pub << " " << rel << " " << rx << " " << bytes
                  << " " << directBytes << " " << stagedBytes << " " << reads
                  << " " << streams << " " << errors << " " << live;
      }
      if (framePool_.enabled() && now - poolTick >= std::chrono::seconds(1)) {
        poolTick = now;
        const auto rx = framePool_.stats(CpuFramePool::Kind::Receive);
        const auto tx = framePool_.stats(CpuFramePool::Kind::PackedSend);
        LOG(INFO) << "VQ18_POOL_COUNTS_V1 " << ::getpid() << " " << ++poolSeq
                  << " " << rx.hits << " " << rx.misses << " " << rx.bypasses
                  << " " << rx.ownedBytes << " " << rx.idleBytes << " "
                  << tx.hits << " " << tx.misses << " " << tx.bypasses << " "
                  << tx.ownedBytes << " " << tx.idleBytes;
      }
      if (probe) {
        const uint64_t end =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                now.time_since_epoch())
                .count();
        if (end - binStart >= 250000000) {
          std::ostringstream row;
          probe->write(row);
          LOG(INFO) << "VQ18_DISPATCH_V1 bin " << ::getpid() << ' ' << ++seq
                    << ' ' << binStart << ' ' << end << ' ' << row.str();
          counts = {};
          binStart = end;
        }
      }
      if (now - lastHeartbeat_ >= std::chrono::seconds(5)) {
        size_t numElements;

#ifdef VELOX_ENABLE_CUDF
        int numServers = 0;
        int numSources = 0;
#endif
        {
          std::lock_guard<std::mutex> lock(elemMutex_);
          numElements = elements_.size();
#ifdef VELOX_ENABLE_CUDF
          // Count ExSrv vs ExSrc elements (cudf path only; the CPU path
          // uses different CommElement subclasses and we don't have a
          // typed dynamic_cast hook here for them yet).
          for (const auto& elem : elements_) {
            if (dynamic_cast<UcxExchangeServer*>(elem.get())) {
              ++numServers;
            } else if (dynamic_cast<UcxExchangeSource*>(elem.get())) {
              ++numSources;
            }
          }
#endif
        }

#ifdef VELOX_ENABLE_CUDF
        // GPU memory usage via CUDA runtime.
        size_t gpuFree = 0, gpuTotal = 0;
        auto memStatus = cudaMemGetInfo(&gpuFree, &gpuTotal);
        if (memStatus != cudaSuccess) {
          LOG(WARNING) << "cudaMemGetInfo failed: "
                       << cudaGetErrorString(memStatus);
        }
        size_t gpuUsedMB = (gpuTotal - gpuFree) / (1024 * 1024);
        size_t gpuFreeMB = gpuFree / (1024 * 1024);
        size_t gpuTotalMB = gpuTotal / (1024 * 1024);
#endif

        size_t numEndpoints;
        size_t numWorkerAddressEndpoints;
        {
          std::lock_guard<std::mutex> lock(endpointsMutex_);
          numEndpoints = endpoints_.size();
          numWorkerAddressEndpoints = workerAddressEndpoints_.size();
        }
        size_t numDeferredRequests;
        {
          std::lock_guard<std::mutex> lock(deferredRequestsMutex_);
          numDeferredRequests = deferredRequests_.size();
        }
        VLOG(2) << "[COMM-HEARTBEAT] workQueue=" << workQueue_.size()
                << " elements=" << numElements
#ifdef VELOX_ENABLE_CUDF
                << " (servers=" << numServers << " sources=" << numSources
                << ")"
#endif
                << " endpoints=" << numEndpoints
                << " workerAddressEndpoints=" << numWorkerAddressEndpoints
                << " deferredCleanup=" << deferredEndpointCleanup_.size()
                << " deferredRequests=" << numDeferredRequests
                << " workItemsProcessed="
                << workItemsProcessed_.exchange(0, std::memory_order_relaxed)
#ifdef VELOX_ENABLE_CUDF
                << " GPU=" << gpuUsedMB << "/" << gpuTotalMB << "MB"
                << " (free=" << gpuFreeMB << "MB)"
#endif
            ;
        // workItemsProcessed_ was already reset by exchange() above.
        lastHeartbeat_ = now;
      }

      // Process deferred endpoint cleanups from callbacks.
      // UCX callbacks cannot call closeBlocking() (which progresses the
      // worker) or iterate communicators_, so they defer cleanup to
      // this main loop via deferEndpointCleanup().
      while (auto ep = deferredEndpointCleanup_.pop()) {
        VLOG(3) << "Processing deferred endpoint cleanup";
        // First, close all communicators associated with this endpoint.
        // This must happen before removeEndpointRef() which may destroy
        // the endpoint.
        ep->closeAndDrainCommunicators();
        removeEndpointRef(ep);
      }

      // Drain primary-thread work. The UCXX progress thread is the only
      // thread that progresses the worker.
      drainWorkQueue(probe, emitter.get());

      // Clean up deferred requests that UCX has fully processed.
      // These are cancelled requests whose GPU buffers needed to stay
      // alive until UCX finished any in-flight operations on them.
      // The communicator thread sweeps this list; UCX callbacks append to it
      // via deferRequestCleanup(), under the mutex.
      sweepDeferredRequests();
      std::this_thread::yield();
    } catch (ucxx::IOError& e) {
      LOG(ERROR) << "In Communicator main loop UCXX Exception: " << e.what();
      throw;
    }
  }
  VLOG(3) << "Communicator stopping.";
  if (direct) {
    direct->stop();
    stopAdmissions.dismiss();
  }

  if (emitter) {
    // Callback intake, delayed submission and UCXX progress are still live.
    // The graceful abort/drain below resumes single-owner inline dispatch.
    emitter->stopAndDrain();
    emitter->check();
    emitter.reset();
  }
  lifecycle_.quiesceHandshakes();
  drainRequestsForShutdown();
}

/// @brief Stops the communicator, called from an outside thread.
void Communicator::stop() {
  lifecycle_.stop();
  signalWorker();
  size_t elementsSize;
  {
    std::lock_guard<std::mutex> lock(elemMutex_);
    elementsSize = elements_.size();
  }
  // endpoints_ is only accessed from the Communicator thread, so reading it
  // here would be a data race.
  VLOG(3) << "In Communicator::stop "
          << " elements_.size(): " << elementsSize
          << " workQueue_.size(): " << workQueue_.size();
}

bool Communicator::registerCommElement(std::shared_ptr<CommElement> comms) {
  VELOX_CHECK_NOT_NULL(comms);

  // Registration is infrequent and may race process shutdown. Holding this
  // mutex through admission ensures the shutdown snapshot cannot miss an
  // element that was accepted but has not reached the work queue yet.
  std::lock_guard<std::mutex> registrationLock(registrationMutex_);
  if (shutdownDraining_.load(std::memory_order_acquire)) {
    if (comms->supportsCommunicatorShutdownDrain()) {
      std::lock_guard<std::recursive_mutex> processLock(comms->processMutex_);
      comms->forceCloseForShutdown();
      comms->process();
    }
    return false;
  }

  {
    std::lock_guard<std::mutex> lock(elemMutex_);
    auto ret = elements_.insert(comms);
    VELOX_CHECK(ret.second, "CommElement already registered!");
  }
  // Also put the comms element into the work queue.
  addToWorkQueue(std::move(comms));
  return true;
}

void Communicator::signalWorker() {
  if (UcxConfigView::ucxxBlockingPolling()) {
    lifecycle_.whileOpen(0, [this](size_t) {
      for (size_t i = 0; i < progressLayout_.size(); ++i) {
        lanes_[i].worker->signal();
      }
    });
  }
}

bool Communicator::addToWorkQueue(std::shared_ptr<CommElement> comms) {
  if (!comms) {
    return false;
  }
  if (shutdownDraining_.load(std::memory_order_acquire) &&
      !comms->supportsCommunicatorShutdownDrain()) {
    return false;
  }
  if (!comms->markQueued()) {
    return true;
  }
  try {
    if (!workQueue_.push(
            comms,
            0,
            dispatchProbeEnabled() ? &CpuDispatchProbe::nowNs : nullptr)) {
      comms->clearQueued();
      return false;
    }
  } catch (...) {
    // Failed insertion must permit a later callback to queue this element.
    comms->clearQueued();
    throw;
  }
  // Once insertion succeeds, do not report a failed handoff to callbacks:
  // they would discard a state event that is already scheduled for dispatch.
  try {
    signalWorker();
  } catch (...) {
  }
  return true;
}

void Communicator::unregister(std::shared_ptr<CommElement> comms) {
  std::lock_guard<std::mutex> lock(elemMutex_);
  if (!comms) {
    return;
  }
  workQueue_.erase(comms);
  comms->clearQueued();
  elements_.erase(comms);
}

std::shared_ptr<EndpointRef> Communicator::assocEndpointRef(
    std::shared_ptr<CommElement> comms,
    HostPort hostPort) {
  {
    std::lock_guard<std::mutex> lock(endpointsMutex_);
    auto it = endpoints_.find(hostPort);
    if (it != endpoints_.end()) {
      std::shared_ptr<EndpointRef> ep = it->second;
      ep->addCommElem(comms);
      return ep;
    }
  }

  // Endpoint doesn't exist; connect and register it. With error handling
  // enabled, UCXX reports connection failures through request callbacks
  // instead of leaving exchange sources waiting indefinitely.
  const bool errorHandling = UcxConfigView::ucxxErrorHandling();
  std::shared_ptr<ucxx::Endpoint> ep;
  CpuProgressLayout::Route route;
  try {
    route = progressLayout_.route(hostPort.hostname, hostPort.port);
    ep = lanes_[route.local]
             .worker
             ->endpointBuilder(
                 hostPort.hostname,
                 progressLayout_.lanePort(hostPort.port, route.remote))
             .endpointErrorHandling(errorHandling)
             .build();
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to create UCX endpoint to " << hostPort.hostname
                 << ":" << hostPort.port << ": " << e.what();
    return nullptr;
  }
  if (ep == nullptr) {
    return nullptr;
  }

  auto epRef = std::make_shared<EndpointRef>(ep, std::string{}, route.local);
  epRef->addCommElem(comms);
  if (errorHandling) {
    try {
      ep->setCloseCallback(EndpointRef::onClose, epRef);
    } catch (const std::exception& e) {
      LOG(WARNING) << "UCX endpoint to " << hostPort.hostname << ":"
                   << hostPort.port
                   << " closed before close callback registration: "
                   << e.what();
      return nullptr;
    }
  }

  {
    std::lock_guard<std::mutex> lock(endpointsMutex_);
    auto [it, inserted] = endpoints_.insert(std::pair{hostPort, epRef});
    if (!inserted) {
      std::shared_ptr<EndpointRef> existing = it->second;
      existing->addCommElem(comms);
      return existing;
    }
  }
  return epRef;
}

bool Communicator::hasSameHostTransportIdentity(uint32_t peerHostIdHash) const {
  return isSameKnownHost(hostIdHash_, peerHostIdHash);
}

std::shared_ptr<EndpointRef>
Communicator::createSameHostEndpointRefFromWorkerAddress(
    std::string_view workerAddress,
    std::string peerIp,
    uint32_t peerHostIdHash) {
  if (workerAddress.empty()) {
    return nullptr;
  }

  if (!hasSameHostTransportIdentity(peerHostIdHash)) {
    return nullptr;
  }

  std::string key{workerAddress};
  {
    std::lock_guard<std::mutex> lock(endpointsMutex_);
    auto it = workerAddressEndpoints_.find(key);
    if (it != workerAddressEndpoints_.end()) {
      return it->second;
    }
  }

  // This is a same-host worker-address data connection, not the listener
  // bootstrap connection. UCX shared-memory transports do not support peer
  // failure handling; enabling it forces TCP selection or makes sm-only
  // endpoint creation fail. The same-host predicate above includes IPC/PID
  // namespace identity, so keep error handling on cross-host/listener
  // connections and leave it off here to preserve the shared-memory path.
  constexpr bool kErrorHandling = false;
  std::shared_ptr<ucxx::Endpoint> ep;
  try {
    auto address = ucxx::AddressBuilder(key).build();
    ep = lanes_[0]
             .worker->endpointBuilder(address)
             .endpointErrorHandling(kErrorHandling)
             .build();
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to create UCX endpoint from worker address: "
                 << e.what();
    return nullptr;
  }
  if (ep == nullptr) {
    return nullptr;
  }

  auto epRef = std::make_shared<EndpointRef>(ep, std::move(peerIp));
  try {
    ep->setCloseCallback(EndpointRef::onClose, epRef);
  } catch (const std::exception& e) {
    LOG(WARNING) << "CPU same-host UCX endpoint closed before close callback "
                    "registration: "
                 << e.what();
    return nullptr;
  }

  {
    std::lock_guard<std::mutex> lock(endpointsMutex_);
    auto [it, inserted] = workerAddressEndpoints_.emplace(key, epRef);
    if (!inserted) {
      return it->second;
    }
  }
  return epRef;
}

void Communicator::logUnexpectedSameHostEndpointTransport(
    const std::shared_ptr<EndpointRef>& endpointRef,
    uint32_t peerHostIdHash,
    uint16_t peerPort) const {
  if (endpointRef == nullptr || endpointRef->endpoint_ == nullptr ||
      !hasSameHostTransportIdentity(peerHostIdHash)) {
    return;
  }
  if (localAddressExperiment_) {
    // The data ACK has completed. Inspect the actual endpoint, never a
    // listener's temporary TCP config or a protocol-selection estimate.
    std::call_once(endpointRef->localAddressReceipt, [&] {
      std::array<ucp_transport_entry_t, 32> entries{};
      ucp_ep_attr_t attrs{};
      attrs.field_mask = UCP_EP_ATTR_FIELD_TRANSPORTS;
      attrs.transports.entries = entries.data();
      attrs.transports.num_entries = entries.size();
      attrs.transports.entry_size = sizeof(ucp_transport_entry_t);
      auto* handle = endpointRef->endpoint_->getHandle();
      std::vector<std::string> lanes;
      if (handle && ucp_ep_query(handle, &attrs) == UCS_OK &&
          attrs.transports.num_entries < entries.size()) {
        for (unsigned i = 0; i < attrs.transports.num_entries; ++i) {
          const auto& entry = entries[i];
          lanes.emplace_back(
              std::string(entry.transport_name ? entry.transport_name : "?") +
              "/" + (entry.device_name ? entry.device_name : "?"));
        }
      }
      LOG(INFO) << "VERA_LOCAL_EP_V1 " << ::getpid() << " " << port_ << " "
                << peerPort << " "
                << (lanes.empty() ? "INVALID" : folly::join(",", lanes));
    });
    return;
  }
  logUnexpectedSameHostTransport(
      endpointRef->endpoint_,
      endpointRef->getPeerIp(),
      hostIdHash_,
      peerHostIdHash);
}

std::string Communicator::getWorkerAddress(bool sameHost) const {
  std::lock_guard<std::mutex> lock(workerAddressMutex_);
  return sameHost && localMemoryOnly_ ? memoryAddress_ : workerAddress_;
}

void Communicator::removeEndpointRef(std::shared_ptr<EndpointRef> ep) {
  VLOG(3) << "In Communicator::removeEndpointRef for Communicator with port = "
          << Communicator::getInstance()->port_;

  // Stop new users from finding this endpoint before closing it. Keep the
  // caller's shared_ptr alive so erasing the final map entry cannot destroy
  // the UCXX endpoint while the mutex is held.
  {
    std::lock_guard<std::mutex> lock(endpointsMutex_);
    for (auto it = endpoints_.begin(); it != endpoints_.end();) {
      if (it->second == ep) {
        it = endpoints_.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = workerAddressEndpoints_.begin();
         it != workerAddressEndpoints_.end();) {
      if (it->second == ep) {
        it = workerAddressEndpoints_.erase(it);
      } else {
        ++it;
      }
    }
  }

  if (progressLayout_.enabled()) {
    std::lock_guard<std::mutex> lock(acceptor_.mutex_);
    auto& refs = acceptor_.handleToEndpointRef_;
    for (auto it = refs.begin(); it != refs.end(); ++it) {
      if (it->second == ep) {
        refs.erase(it);
        break;
      }
    }
  }
  // UCXX closeBlocking() submits work to the UCXX progress thread and waits
  // for it. Listener callbacks run on that thread and also take
  // endpointsMutex_, so this call must remain outside the map lock.
  if (ep->endpoint_ && ep->endpoint_->isAlive()) {
    VLOG(3) << "In Communicator::removeEndpointRef call closeBlocking";
    ep->endpoint_->closeBlocking();
  }
  VLOG(3) << "- Communicator::removeEndpointRef";
}

void Communicator::deferEndpointCleanup(std::shared_ptr<EndpointRef> ep) {
  // This method is safe to call from UCX callbacks because it doesn't
  // call any blocking/progress functions. The actual cleanup happens
  // in the main run() loop.
  VLOG(3) << "Deferring endpoint cleanup to main loop";
  deferredEndpointCleanup_.push(ep);
  signalWorker();
}

void Communicator::deferRequestCleanup(std::shared_ptr<ucxx::Request> request) {
  if (!request) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(deferredRequestsMutex_);
    deferredRequests_.push_back(std::move(request));
  }
  // Insertion already succeeded, so a wake-up failure must not make the caller
  // retry and store the same request twice. The next worker event or shutdown
  // pass will still retire it.
  try {
    signalWorker();
  } catch (...) {
  }
}

void Communicator::deferTagReceiveCancellation(
    std::vector<std::shared_ptr<ucxx::Request>> requests,
    size_t progressLane) {
  auto batch = std::make_shared<std::vector<std::shared_ptr<ucxx::Request>>>();
  batch->reserve(requests.size());
  for (auto& request : requests) {
    if (request) {
      batch->push_back(std::move(request));
    }
  }
  if (batch->empty()) {
    return;
  }

  // The target requests registered their populateDelayedSubmission callbacks
  // before their constructors returned. Register this sentinel on the same
  // mutexed FIFO while shutdown intake is open. Whether it lands in the
  // current or next fixed snapshot, every target is published first.
  const bool registered =
      lifecycle_.whileOpen(progressLane, [this, &batch](size_t index) {
        lanes_.at(index).worker->registerDelayedSubmission(
            batch->front(), [this, batch]() {
              for (const auto& request : *batch) {
                if (!request->isCompleted()) {
                  request->cancel();
                }
              }
              std::lock_guard<std::mutex> lock(deferredRequestsMutex_);
              for (auto& request : *batch) {
                deferredRequests_.push_back(std::move(request));
              }
            });
      });

  if (registered) {
    signalWorker();
    return;
  }

  // Shutdown has already closed cancellation intake. Retain late requests
  // explicitly so delayed UCXX callbacks can never observe freed request
  // state. The worker is going away, so no new transfer may rely on these
  // callbacks completing.
  LOG(WARNING) << "Retaining " << batch->size()
               << " UCXX cancellation request(s) received during shutdown";
  std::lock_guard<std::mutex> lock(deferredRequestsMutex_);
  for (auto& request : *batch) {
    deferredRequests_.push_back(std::move(request));
  }
}

void Communicator::sweepDeferredRequests() {
  std::lock_guard<std::mutex> lock(deferredRequestsMutex_);
  if (deferredRequests_.empty()) {
    return;
  }
  deferredRequests_.erase(
      std::remove_if(
          deferredRequests_.begin(),
          deferredRequests_.end(),
          [](const auto& request) { return request->isCompleted(); }),
      deferredRequests_.end());
}

void Communicator::drainRequestsForShutdown() {
  // Serialize with admission so the snapshot contains every accepted element.
  // Publishing the shutdown flag under this lock rejects later registrations;
  // work-queue intake remains open for opted-in drain callbacks.
  std::unique_lock<std::mutex> registrationLock(registrationMutex_);
  std::vector<std::shared_ptr<CommElement>> elements;
  auto snapshotShutdownElements = [&]() {
    elements.clear();
    std::lock_guard<std::mutex> lock(elemMutex_);
    for (const auto& element : elements_) {
      if (element->supportsCommunicatorShutdownDrain()) {
        elements.push_back(element);
      }
    }
  };
  {
    std::lock_guard<std::mutex> lock(elemMutex_);
    shutdownDraining_.store(true, std::memory_order_release);
  }
  snapshotShutdownElements();
  registrationLock.unlock();

  // Begin graceful close while UCXX progress and work-queue intake remain
  // alive. CPU-row sources may need callbacks for one committed data bundle
  // and the producer's final metadata marker before they can unregister.
  for (auto& element : elements) {
    workQueue_.erase(element);
    element->clearQueued();
    std::lock_guard<std::recursive_mutex> processLock(element->processMutex_);
    element->beginCommunicatorShutdownDrain();
    element->process();
  }
  elements.clear();

  const auto elementDrainDeadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < elementDrainDeadline) {
    drainWorkQueue();
    sweepDeferredRequests();

    {
      snapshotShutdownElements();
      if (elements.empty()) {
        break;
      }
    }
    signalWorker();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // A failed endpoint or peer can make graceful drain impossible. Force the
  // remaining elements through their local cleanup before closing callback
  // intake. This fallback preserves request lifetimes but does not claim that
  // the peer observed a clean protocol termination.
  snapshotShutdownElements();
  for (auto& element : elements) {
    workQueue_.erase(element);
    element->clearQueued();
    std::lock_guard<std::recursive_mutex> processLock(element->processMutex_);
    element->forceCloseForShutdown();
    element->process();
  }
  elements.clear();

  // No new elements can be admitted after shutdownDraining_ was published.
  // Stop callback intake only after graceful and forced cleanup have run.
  workQueue_.stopAccepting();
  while (auto element = workQueue_.pop()) {
    element->clearQueued();
  }

  {
    snapshotShutdownElements();
    if (!elements.empty()) {
      LOG(WARNING) << "Communicator shutdown left " << elements.size()
                   << " opted-in communication element(s) after forced close";
    }
  }

  // The two independent UCXX snapshots (delayed submissions and generic
  // pre callbacks) require two ordered barriers on *each* progress thread.
  const bool secondBarrier =
      lifecycle_.drain(progressLayout_.size(), [this](size_t index) {
        auto& worker = lanes_[index].worker;
        return worker && worker->isProgressThreadRunning() &&
            worker->registerGenericPre([]() {}, 3'000'000'000ULL);
      });
  if (!secondBarrier) {
    LOG(WARNING)
        << "Timed out draining delayed UCXX cancellation submissions during "
           "communicator shutdown";
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < deadline) {
    sweepDeferredRequests();
    size_t pending;
    {
      std::lock_guard<std::mutex> lock(deferredRequestsMutex_);
      pending = deferredRequests_.size();
    }
    if (pending == 0) {
      return;
    }
    signalWorker();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  std::lock_guard<std::mutex> lock(deferredRequestsMutex_);
  LOG(WARNING) << "Communicator shutdown retained " << deferredRequests_.size()
               << " incomplete UCXX request(s) after the drain timeout";
}

void Communicator::drainWorkQueue(
    CpuDispatchProbe* probe,
    CpuAsyncEmitter<CommElement>* emitter) {
  if (emitter) {
    emitter->check();
  }
  // Primary-thread work dispatch. The UCXX progress thread does not run
  // CommElement::process(). Keep the try-lock path because close() can
  // still race from driver / endpoint-cleanup paths.
  std::vector<std::pair<std::shared_ptr<CommElement>, uint64_t>> deferred;
  bool anyProcessed = false;
  int poppedItems = 0;
  while (poppedItems < maxWorkItemsPerDrain()) {
    uint64_t ready = 0;
    size_t depth = 0;
    auto comms =
        workQueue_.pop(probe ? &ready : nullptr, probe ? &depth : nullptr);
    if (!comms) {
      break;
    }
    ++poppedItems;
    if (probe) {
      probe->pop(depth);
    }

    if (shutdownDraining_.load(std::memory_order_acquire) &&
        !comms->supportsCommunicatorShutdownDrain()) {
      comms->clearQueued();
      continue;
    }

    if (emitter && comms->isCpuRowProducer()) {
      // Do not clear the queued bit here. Transfer it with the turn or
      // requeue it behind other work on saturation, just like a busy lock.
      if (emitter->trySubmit(comms)) {
        anyProcessed = true;
      } else {
        deferred.emplace_back(std::move(comms), ready);
      }
      continue;
    }
    std::unique_lock<std::recursive_mutex> lock(
        comms->processMutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      deferred.emplace_back(std::move(comms), ready);
      continue;
    }
    comms->clearQueued();
    const auto start = probe ? CpuDispatchProbe::nowNs() : 0;
    comms->process();
    if (probe) {
      probe->process(ready, start, CpuDispatchProbe::nowNs());
    }
    workItemsProcessed_.fetch_add(1, std::memory_order_relaxed);
    anyProcessed = true;
  }
  if (probe) {
    probe->drain(poppedItems, deferred.size(), maxWorkItemsPerDrain());
  }
  for (auto& [c, ready] : deferred) {
    workQueue_.push(std::move(c), ready);
  }
  // If the only thing we did this round was push deferred items back,
  // yield rather than spin; the lock-holder's progress (or another
  // thread's progress) needs CPU time to make forward motion.
  if (!anyProcessed && !deferred.empty()) {
    std::this_thread::yield();
  }
}

std::shared_ptr<EndpointRef> Communicator::findEndpointRefByHandle(
    ucp_ep_h handle) {
  std::lock_guard<std::mutex> lock(acceptor_.mutex_);
  auto it = acceptor_.handleToEndpointRef_.find(handle);
  if (it != acceptor_.handleToEndpointRef_.end()) {
    return it->second;
  }
  return nullptr;
}

const std::string& Communicator::getCoordinatorUrl() {
  return coordinatorURL_;
}

std::string Communicator::getListenerIp() const {
  if (lifecycle_.published()) {
    return lanes_[0].listener->getIp();
  }
  return "";
}

uint16_t Communicator::getListenerPort() const {
  if (lifecycle_.published()) {
    return lanes_[0].listener->getPort();
  }
  return port_;
}

/// @brief The callback method that is invoked when a client connects.
void Communicator::listenerCallback(
    ucp_conn_request_h conn_request,
    size_t index) {
  char ip_str[INET6_ADDRSTRLEN];
  char port_str[INET6_ADDRSTRLEN];
  ucp_conn_request_attr_t attr{};

  attr.field_mask = UCP_CONN_REQUEST_ATTR_FIELD_CLIENT_ADDR;
  ucxx::utils::ucsErrorThrow(ucp_conn_request_query(conn_request, &attr));
  ucxx::utils::sockaddr_get_ip_port_str(
      &attr.client_address, ip_str, port_str, INET6_ADDRSTRLEN);
  VLOG(3)
      << "Communicator received a connection request from client at address "
      << ip_str << ":" << port_str;

  // incoming endpoints are not shared. Outgoing endpoints to the same node are
  // shared. This guarantees that between any two nodes, there will be at most 2
  // endpoints, one per direction. For compatibility reasons, both incoming and
  // outgoing endpoints are represented using the EndpointRef.
  auto endpoint = lanes_[index]
                      .listener->endpointBuilder(conn_request)
                      .endpointErrorHandling(UcxConfigView::ucxxErrorHandling())
                      .build();
  // Pass the peer's actual IP to EndpointRef for reliable intra-node detection.
  auto epRef =
      std::make_shared<EndpointRef>(endpoint, std::string(ip_str), index);
  // The same client port can be reused across distinct listeners. The
  // handle map owns incoming references; only outgoing peers use HostPort.
  if (progressLayout_.enabled()) {
    acceptor_.registerEndpointRef(epRef);
    if (UcxConfigView::ucxxErrorHandling()) {
      endpoint->setCloseCallback(EndpointRef::onClose, epRef);
    }
    return;
  }
  if (UcxConfigView::ucxxErrorHandling()) {
    endpoint->setCloseCallback(EndpointRef::onClose, epRef);
  }
  // Add this endpoint reference to the list of endpoints.
  // NOTE: This runs inside a UCX listener callback (during worker progress),
  // so we must not throw. Throwing from a UCX callback is undefined behavior.
  unsigned long val = std::strtoul(port_str, nullptr, 10);
  if (val > static_cast<unsigned long>(std::numeric_limits<uint16_t>::max())) {
    LOG(ERROR) << "listenerCallback: port out of range for uint16_t: " << val;
    return;
  }

  uint16_t port = static_cast<uint16_t>(val);
  HostPort hp(ip_str, port);
  {
    std::lock_guard<std::mutex> lock(endpointsMutex_);
    auto res = endpoints_.insert(std::pair{hp, epRef});
    if (!res.second) {
      LOG(ERROR) << "listenerCallback: endpoint already exists for " << ip_str
                 << ":" << port;
      return;
    }
  }
  acceptor_.registerEndpointRef(epRef);
}

} // namespace facebook::velox::ucx_exchange
