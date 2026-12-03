/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <atomic>
#include <cstdint>
#include <vector>

#include <dispenso/parallel_for.h>
#include <dispenso/task_set.h>

#include <gtest/gtest.h>

using dispenso::detail::AdaptScratch;

namespace {
bool disjoint(const char* a, size_t an, const char* b, size_t bn) {
  return a + an <= b || b + bn <= a;
}
} // namespace

TEST(AdaptScratch, NestedRegionsDoNotOverlap) {
  AdaptScratch::Region outer(1000);
  {
    AdaptScratch::Region inner(1000);
    EXPECT_TRUE(disjoint(outer.data(), 1000, inner.data(), 1000));
  }
}

TEST(AdaptScratch, ReleasedRegionIsReused) {
  char* first;
  {
    AdaptScratch::Region r(4096);
    first = r.data();
  }
  AdaptScratch::Region again(4096);
  EXPECT_EQ(again.data(), first);
}

TEST(AdaptScratch, GrowsPastItsFirstBlock) {
  AdaptScratch::Region small(1024);
  // Larger than the minimum block, so it needs a block of its own.
  AdaptScratch::Region big(1 << 20);
  EXPECT_TRUE(disjoint(small.data(), 1024, big.data(), 1 << 20));
  big.data()[0] = 1;
  big.data()[(1 << 20) - 1] = 1;
}

TEST(AdaptScratch, RegionsAreCacheLineAligned) {
  AdaptScratch::Region a(1);
  AdaptScratch::Region b(1);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(a.data()) % dispenso::kCacheLineSize, 0u);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(b.data()) % dispenso::kCacheLineSize, 0u);
  EXPECT_NE(a.data(), b.data());
}

// A waiting kAdaptive caller can run other pool tasks, which may start kAdaptive loops of their
// own on this thread; each needs its own scratch region. Results must be exact.
TEST(AdaptScratch, LoopsStartedWhileWaitingKeepTheirOwnState) {
  dispenso::ThreadPool pool(7);
  constexpr size_t kN = 200000;
  constexpr int kOuter = 20;
  for (int rep = 0; rep < 4; ++rep) {
    std::atomic<int64_t> innerSum{0};
    dispenso::TaskSet background(pool);
    for (int t = 0; t < 32; ++t) {
      background.schedule([&pool, &innerSum]() {
        dispenso::TaskSet ts(pool);
        std::atomic<int64_t> local{0};
        dispenso::parallel_for(
            ts,
            dispenso::makeChunkedRange(
                size_t{0}, size_t{5000}, dispenso::ParForChunking::kAdaptive),
            [&local](size_t b, size_t e) {
              int64_t s = 0;
              for (size_t i = b; i < e; ++i) {
                s += static_cast<int64_t>(i);
              }
              local.fetch_add(s, std::memory_order_relaxed);
            });
        innerSum.fetch_add(local.load(), std::memory_order_relaxed);
      });
    }
    for (int o = 0; o < kOuter; ++o) {
      std::vector<uint8_t> hit(kN, 0);
      dispenso::TaskSet ts(pool);
      dispenso::parallel_for(
          ts,
          dispenso::makeChunkedRange(size_t{0}, kN, dispenso::ParForChunking::kAdaptive),
          [&hit](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              ++hit[i];
            }
          });
      for (size_t i = 0; i < kN; ++i) {
        ASSERT_EQ(hit[i], 1) << "index " << i;
      }
    }
    background.wait();
    EXPECT_EQ(innerSum.load(), int64_t{32} * (int64_t{5000} * 4999 / 2));
  }
}
