# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include_guard(GLOBAL)

# 4.3 is the minimum version required by cudf
cmake_minimum_required(VERSION 4.3)

include("${CMAKE_CURRENT_LIST_DIR}/rapids-cmake-source.cmake")

# rmm commit 6618fa6 from 2026-12-18 (main branch)
set(VELOX_rmm_VERSION 27.02)
set(VELOX_rmm_COMMIT 6618fa64c152afea299242ffc8a853d776b2fc6b)
set(
  VELOX_rmm_BUILD_SHA256_CHECKSUM
  2a4cef42b876bcafe8b40dbeffa182c6f830c2eec3dc2c0fe65c7e01ee80a682
)
set(VELOX_rmm_SOURCE_URL "https://github.com/rapidsai/rmm/archive/${VELOX_rmm_COMMIT}.tar.gz")
velox_resolve_dependency_url(rmm)

# kvikio commit e4bd3f9 from 2026-12-17 (main branch)
set(VELOX_kvikio_VERSION 27.02)
set(VELOX_kvikio_COMMIT e4bd3f9ddb3b946f998429ba704696a72be5d0dc)
set(
  VELOX_kvikio_BUILD_SHA256_CHECKSUM
  850cab26630a64e5d590f37c61f771b66ca2befed4c02bbf6018d95e13b2f886
)
set(
  VELOX_kvikio_SOURCE_URL
  "https://github.com/rapidsai/kvikio/archive/${VELOX_kvikio_COMMIT}.tar.gz"
)
velox_resolve_dependency_url(kvikio)

# cudf commit e92028c from 2026-12-29 (main branch)
set(VELOX_cudf_VERSION 27.02 CACHE STRING "cudf version")
set(VELOX_cudf_COMMIT e92028c8df0bbf4a56e70b0eff2ac42de1e9eeac)
set(
  VELOX_cudf_BUILD_SHA256_CHECKSUM
  fef16bccd5cdb190d905114739b633e21d354008bb77e75cbd09edf0c010d2b3
)
set(VELOX_cudf_SOURCE_URL "https://github.com/rapidsai/cudf/archive/${VELOX_cudf_COMMIT}.tar.gz")
velox_resolve_dependency_url(cudf)

# Probe for a system UCX, to pick the default for VELOX_ENABLE_UCX_EXCHANGE
# below and to fail the configure before cuDF is fetched when the option is on
# without UCX. It is the lookup ucxx and velox_ucx_exchange make later, for
# UCX's CMake package, so the probe succeeds exactly when they will. GLOBAL
# creates ucx::ucp as a global target here: ucxx reuses that target and would
# otherwise try to make it global from its own directory, which CMake rejects.
find_package(ucx QUIET GLOBAL)
if(ucx_FOUND)
  set(UCX_FOUND TRUE)
else()
  set(UCX_FOUND FALSE)
endif()

# Whether to build the experimental UCX GPU exchange transport
# (velox/experimental/ucx-exchange) and the cuDF-side registration that selects
# it. Defaults, on the first configure of a build directory, to whether a system
# UCX was found; the value is cached after that, so a UCX installed later needs
# -DVELOX_ENABLE_UCX_EXCHANGE=ON, and -DVELOX_ENABLE_UCX_EXCHANGE=OFF builds
# without it on a host that has UCX. Declared here, next to the ucxx fetch it
# controls, rather than with the other options. This file only runs for a
# bundled cuDF, so the option exists only then; cache variables are global, so
# every subdirectory sees it.
option(
  VELOX_ENABLE_UCX_EXCHANGE
  "Build the experimental UCX GPU exchange transport. Requires a system UCX with its CMake package."
  ${UCX_FOUND}
)

if(VELOX_ENABLE_UCX_EXCHANGE)
  if(NOT UCX_FOUND)
    message(
      FATAL_ERROR
      "VELOX_ENABLE_UCX_EXCHANGE=ON but no system UCX was found (need UCX's CMake package, ucx-config.cmake; set ucx_DIR to its directory if it is not on the search path). Install UCX or pass -DVELOX_ENABLE_UCX_EXCHANGE=OFF."
    )
  endif()
  message(
    STATUS
    "UCX exchange enabled with UCX ${ucx_VERSION} from ${ucx_DIR} -- ucxx will be fetched"
  )
  # ucxx commit 64646fb from 2026-12-16 (main branch)
  set(VELOX_ucxx_VERSION 0.54)
  set(VELOX_ucxx_COMMIT 64646fb3c54fadf8459709d46df0b4bda4607cc4)
  set(
    VELOX_ucxx_BUILD_SHA256_CHECKSUM
    2aa45712a20555d5f138fc2c664fb5b073b8dafa0c4549e2a30596b49ec268d1
  )
  set(VELOX_ucxx_SOURCE_URL "https://github.com/rapidsai/ucxx/archive/${VELOX_ucxx_COMMIT}.tar.gz")
  velox_resolve_dependency_url(ucxx)
else()
  if(UCX_FOUND)
    message(
      STATUS
      "UCX found, but VELOX_ENABLE_UCX_EXCHANGE is OFF -- pass -DVELOX_ENABLE_UCX_EXCHANGE=ON to build the UCX exchange"
    )
  endif()
  message(STATUS "UCX exchange disabled -- ucxx will not be fetched")
endif()

# Use block so we don't leak variables
block(SCOPE_FOR VARIABLES)
  # Setup libcudf build to not have testing components
  set(BUILD_TESTS OFF)
  set(CUDF_BUILD_TESTUTIL OFF)
  set(CUDF_BUILD_STREAMS_TEST_UTIL OFF)
  # Keep spdlog/nvcomp shared to avoid multiple copies of spdlog in the final binary.
  set(CUDF_BUILD_STATIC_DEPS OFF)
  set(BUILD_SHARED_LIBS ON)
  set(KvikIO_BUILD_NSYS_PLUGIN OFF)

  FetchContent_Declare(
    rmm
    URL ${VELOX_rmm_SOURCE_URL}
    URL_HASH ${VELOX_rmm_BUILD_SHA256_CHECKSUM}
    SOURCE_SUBDIR
    cpp
    UPDATE_DISCONNECTED 1
  )

  FetchContent_Declare(
    kvikio
    URL ${VELOX_kvikio_SOURCE_URL}
    URL_HASH ${VELOX_kvikio_BUILD_SHA256_CHECKSUM}
    SOURCE_SUBDIR
    cpp
    UPDATE_DISCONNECTED 1
  )

  FetchContent_Declare(
    cudf
    URL ${VELOX_cudf_SOURCE_URL}
    URL_HASH ${VELOX_cudf_BUILD_SHA256_CHECKSUM}
    SOURCE_SUBDIR
    cpp
    UPDATE_DISCONNECTED 1
  )

  FetchContent_MakeAvailable(cudf)

  # cuDF does not use ucxx, and ucxx takes rapids-cmake from the declaration
  # above, so ucxx is resolved on its own after cuDF.
  if(VELOX_ENABLE_UCX_EXCHANGE)
    FetchContent_Declare(
      ucxx
      URL ${VELOX_ucxx_SOURCE_URL}
      URL_HASH ${VELOX_ucxx_BUILD_SHA256_CHECKSUM}
      SOURCE_SUBDIR
      cpp
      UPDATE_DISCONNECTED 1
      PATCH_COMMAND
        git init -q COMMAND git apply "${CMAKE_CURRENT_LIST_DIR}/ucxx/control-plane-fairness.patch"
    )
    FetchContent_MakeAvailable(ucxx)
  endif()

  # cudf sets all warnings as errors, and therefore fails to compile with velox
  # expanded set of warnings. We selectively disable problematic warnings just for
  # cudf
  target_compile_options(
    cudf
    PRIVATE -Wno-non-virtual-dtor -Wno-missing-field-initializers -Wno-deprecated-copy -Wno-restrict
  )
  unset(BUILD_SHARED_LIBS)
  unset(BUILD_TESTING CACHE)
endblock()
