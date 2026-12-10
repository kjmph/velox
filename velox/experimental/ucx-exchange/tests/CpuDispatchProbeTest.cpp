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
#include "velox/experimental/ucx-exchange/CpuDispatchProbe.h"
#include <gtest/gtest.h>
#include "velox/experimental/ucx-exchange/WorkQueue.h"

namespace facebook::velox::ucx_exchange {
namespace {
TEST(CpuDispatchProbeTest, distinctTicketsRetainOriginalTimeAcrossRetry) {
  WorkQueue<int, true> q;
  const auto item = std::make_shared<int>(1);
  ASSERT_TRUE(q.push(item, 0, []() -> uint64_t { return 100; }));
  ASSERT_TRUE(q.push(item, 0, []() -> uint64_t { return 140; }));
  uint64_t ready = 0;
  size_t depth = 0;
  ASSERT_EQ(q.pop(&ready, &depth), item);
  EXPECT_EQ(ready, 100ULL);
  EXPECT_EQ(depth, 2ULL);
  ASSERT_TRUE(q.push(item, ready));
  ASSERT_EQ(q.pop(&ready), item);
  EXPECT_EQ(ready, 140ULL);
  ASSERT_EQ(q.pop(&ready, &depth), item);
  EXPECT_EQ(ready, 100ULL);
  EXPECT_EQ(depth, 1ULL);
  ASSERT_TRUE(q.push(item));
  ASSERT_EQ(q.pop(&ready), item);
  EXPECT_EQ(ready, 0ULL); // control does not read a clock
  ASSERT_TRUE(q.push(item, 9));
  EXPECT_TRUE(q.erase(item));
  EXPECT_FALSE(q.pop());
  q.stopAccepting();
  EXPECT_FALSE(q.push(item, 0, []() -> uint64_t {
    ADD_FAILURE() << "stamped a rejected item";
    return 0;
  }));
}

TEST(CpuDispatchProbeTest, emptyProductiveAndRetryOnlyAreDisjoint) {
  CpuDispatchProbe p;
  p.drain(0, 0, 3);
  p.drain(2, 2, 3);
  p.drain(3, 1, 3);
  EXPECT_EQ(p.empty, 1ULL);
  EXPECT_EQ(p.retryOnly, 1ULL);
  EXPECT_EQ(p.productive, 1ULL);
  EXPECT_EQ(p.retries, 3ULL);
  EXPECT_EQ(p.capped, 1ULL);
  p.pop(3);
  p.pop(1);
  EXPECT_EQ(p.maxDepth, 3ULL);
  EXPECT_EQ(p.behind, 1ULL);
  p.process(10, 1010, 1020);
  p.process(10, 1011, 1031);
  p.process(10, 2000000010, 2000000040);
  p.process(0, 5, 8);
  EXPECT_EQ(p.waits[0], 1ULL);
  EXPECT_EQ(p.waits[1], 1ULL);
  EXPECT_EQ(p.waits.back(), 1ULL);
  EXPECT_EQ(p.invalid, 1ULL);
  EXPECT_EQ(p.processed, 4ULL);
  EXPECT_EQ(p.waitSum, 2000002001ULL);
  EXPECT_EQ(p.waitMax, 2000000000ULL);
  EXPECT_EQ(p.serviceNs, 60ULL);
}
} // namespace
} // namespace facebook::velox::ucx_exchange
