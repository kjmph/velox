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

find_package(Threads REQUIRED)

add_executable(ucx_cpu_progress_stress CpuProgressStress.cpp)
target_include_directories(ucx_cpu_progress_stress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
target_link_libraries(ucx_cpu_progress_stress PRIVATE Threads::Threads)
add_test(NAME ucx_cpu_progress_stress COMMAND ucx_cpu_progress_stress)
set_tests_properties(ucx_cpu_progress_stress PROPERTIES TIMEOUT 60)

add_executable(ucx_cpu_get_stress CpuGetStress.cpp)
target_include_directories(ucx_cpu_get_stress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
target_link_libraries(ucx_cpu_get_stress PRIVATE Threads::Threads)
add_test(NAME ucx_cpu_get_stress COMMAND ucx_cpu_get_stress)
set_tests_properties(ucx_cpu_get_stress PROPERTIES TIMEOUT 90)

add_executable(ucx_cpu_emitter_stress CpuEmitterStress.cpp)
target_include_directories(ucx_cpu_emitter_stress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
target_link_libraries(ucx_cpu_emitter_stress PRIVATE Threads::Threads)
add_test(NAME ucx_cpu_emitter_stress COMMAND ucx_cpu_emitter_stress)
set_tests_properties(ucx_cpu_emitter_stress PROPERTIES TIMEOUT 60)

add_executable(ucx_cpu_frame_pool_stress CpuFramePoolStress.cpp)
target_include_directories(
  ucx_cpu_frame_pool_stress
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../..
)
target_link_libraries(ucx_cpu_frame_pool_stress PRIVATE Threads::Threads)
add_test(NAME ucx_cpu_frame_pool_stress COMMAND ucx_cpu_frame_pool_stress)
set_tests_properties(ucx_cpu_frame_pool_stress PROPERTIES TIMEOUT 90)

if(NOT VELOX_ENABLE_CUDF)
  add_executable(ucx_cpu_progress_test CpuProgressTest.cpp)
  target_link_libraries(
    ucx_cpu_progress_test
    PRIVATE velox_ucx_exchange Folly::folly GTest::gtest GTest::gtest_main Threads::Threads
  )
  add_test(NAME ucx_cpu_progress_test COMMAND ucx_cpu_progress_test)
  set_tests_properties(ucx_cpu_progress_test PROPERTIES TIMEOUT 90 ENVIRONMENT "UCX_TLS=tcp,self")
  # Each layout needs its own process because the communicator starts once.
  add_test(NAME ucx_cpu_shm_lane_test COMMAND ucx_cpu_progress_test)
  set_tests_properties(
    ucx_cpu_shm_lane_test
    PROPERTIES TIMEOUT 90 ENVIRONMENT "UCX_TLS=tcp,self;VELOX_TEST_DEDICATED_SHM=1"
  )
endif()

add_executable(ucx_communicator_test CommunicatorTest.cpp)

add_test(NAME ucx_communicator_test COMMAND ucx_communicator_test)

set_tests_properties(ucx_communicator_test PROPERTIES TIMEOUT 60)

# Resolve the transport's selected UCXX headers before cuDF's dependency
# include directories, which may contain another UCXX installation.
target_link_libraries(
  ucx_communicator_test
  PRIVATE velox_ucx_exchange Folly::folly GTest::gtest GTest::gtest_main Threads::Threads
)

if(VELOX_ENABLE_CUDF)
  set_tests_properties(ucx_communicator_test PROPERTIES LABELS cuda_driver)
  target_link_libraries(ucx_communicator_test PRIVATE velox_cudf_exec)
endif()

add_executable(ucx_communicator_progress_fairness_test CommunicatorProgressFairnessTest.cpp)

add_test(
  NAME ucx_communicator_progress_fairness_test
  COMMAND ucx_communicator_progress_fairness_test
)

set_tests_properties(ucx_communicator_progress_fairness_test PROPERTIES TIMEOUT 180)

target_link_libraries(
  ucx_communicator_progress_fairness_test
  PRIVATE velox_ucx_exchange Folly::folly GTest::gtest GTest::gtest_main Threads::Threads
)

if(VELOX_ENABLE_CUDF)
  set_tests_properties(ucx_communicator_progress_fairness_test PROPERTIES LABELS cuda_driver)
  target_link_libraries(ucx_communicator_progress_fairness_test PRIVATE velox_cudf_exec)
endif()

add_executable(
  ucx_cpu_row_completion_tracker_test
  CpuDispatchProbeTest.cpp
  CpuRowFrameCompletionTrackerTest.cpp
  CpuRowPayloadCopyTest.cpp
  ../CpuRowFrameCompletionTracker.cpp
  ../CpuRowPayloadCopy.cpp
)

add_test(NAME ucx_cpu_row_completion_tracker_test COMMAND ucx_cpu_row_completion_tracker_test)

target_link_libraries(
  ucx_cpu_row_completion_tracker_test
  PRIVATE Folly::folly GTest::gtest GTest::gtest_main Threads::Threads ucx::ucs
)

add_executable(
  ucx_cpu_row_output_queue_test
  UcxCpuRowOutputQueueTest.cpp
  ../UcxCpuRowExchangeQueue.cpp
  ../UcxCpuRowOutputQueueManager.cpp
  ../UcxCpuRowPartitionedOutput.cpp
  ../UcxCpuRowQueues.cpp
)

add_test(NAME ucx_cpu_row_output_queue_test COMMAND ucx_cpu_row_output_queue_test)

target_link_libraries(
  ucx_cpu_row_output_queue_test
  PRIVATE
    Folly::folly
    fmt::fmt
    GTest::gtest
    GTest::gtest_main
    Threads::Threads
    velox_exec
    velox_presto_serializer
)

if(VELOX_ENABLE_CUDF)
  add_executable(
    ucx_exchange_test
    UcxExchangeQueueTest.cpp
    UcxExchangeProtocolTest.cpp
    IntraNodeTransferRegistryTest.cpp
    UcxOutputQueueManagerTest.cpp
    UcxExchangeTest.cpp
    UcxPartitionedOutputTest.cpp
    UcxPartitionedOutputFairnessTest.cpp
    UcxExchangeTaskTest.cpp
    UcxExchangeTestBase.cpp
    Main.cpp
    UcxTestHelpers.cpp
    UcxTestData.cpp
    UcxPartitionedOutputMock.cpp
    SinkDriverMock.cpp
    SourceDriverMock.cpp
  )

  add_test(
    NAME ucx_exchange_test
    COMMAND ucx_exchange_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )

  set_tests_properties(ucx_exchange_test PROPERTIES LABELS cuda_driver TIMEOUT 3000)

  target_link_libraries(
    ucx_exchange_test
    velox_ucx_exchange
    velox_cudf_exec
    velox_exec
    velox_exec_test_lib
    velox_test_util
    velox_vector_fuzzer
    gtest
    gtest_main
    gmock
    Folly::folly
    fmt::fmt
    ucxx::ucxx
  )
endif()
