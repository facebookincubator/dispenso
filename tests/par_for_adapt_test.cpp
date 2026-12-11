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

// A waiting kAdaptive caller can run other pool tasks, which may start kAdaptive loops of their
// own on this thread; each needs its own scratch region. Results must be exact.
TEST(ParForAdapt, LoopsStartedWhileWaitingKeepTheirOwnState) {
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
