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

include("${CMAKE_CURRENT_LIST_DIR}/rapids-cmake-source.cmake")

set(VELOX_UCXX_VERSION 0.54)
set(VELOX_UCXX_COMMIT 64646fb3c54fadf8459709d46df0b4bda4607cc4)
set(
  VELOX_UCXX_BUILD_SHA256_CHECKSUM
  2aa45712a20555d5f138fc2c664fb5b073b8dafa0c4549e2a30596b49ec268d1
)
set(VELOX_UCXX_SOURCE_URL "https://github.com/rapidsai/ucxx/archive/${VELOX_UCXX_COMMIT}.tar.gz")

block(SCOPE_FOR VARIABLES)
  set(BUILD_TESTS OFF)
  set(BUILD_BENCHMARKS OFF)
  set(BUILD_EXAMPLES OFF)
  set(BUILD_SHARED_LIBS ON)

  FetchContent_Declare(
    ucxx
    URL ${VELOX_UCXX_SOURCE_URL}
    URL_HASH SHA256=${VELOX_UCXX_BUILD_SHA256_CHECKSUM}
    SOURCE_SUBDIR
    cpp
    UPDATE_DISCONNECTED 1
    PATCH_COMMAND
      git init -q COMMAND git apply "${CMAKE_CURRENT_LIST_DIR}/ucxx/control-plane-fairness.patch"
  )
  FetchContent_MakeAvailable(rapids-cmake ucxx)
endblock()
