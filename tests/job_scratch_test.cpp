/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests of what callers rely on from job scratch: regions of the requested size that are usable,
// do not overlap while nested, are aligned for kDestructiveInterferenceSize-aligned objects, and
// stay separate across threads. Where regions are placed (pages, reuse, block growth) is a
// performance matter and is left to the benchmarks.

#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include <dispenso/detail/job_scratch.h>

#include <gtest/gtest.h>

using dispenso::detail::JobScratch;
using dispenso::detail::ScratchObject;

namespace {
void fill(char* p, size_t n, unsigned char seed) {
  for (size_t i = 0; i < n; ++i) {
    p[i] = static_cast<char>(seed + i * 31);
  }
}

bool holds(const char* p, size_t n, unsigned char seed) {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] != static_cast<char>(seed + i * 31)) {
      return false;
    }
  }
  return true;
}

bool aligned(const char* p) {
  return reinterpret_cast<uintptr_t>(p) % dispenso::kDestructiveInterferenceSize == 0;
}
} // namespace

TEST(JobScratch, NestedRegionsAreSeparate) {
  constexpr size_t kOuter = 1000;
  static constexpr size_t kInner = 3000;
  JobScratch::Region outer(kOuter);
  fill(outer.data(), kOuter, 1);
  {
    JobScratch::Region inner(kInner);
    fill(inner.data(), kInner, 2);
    EXPECT_TRUE(holds(outer.data(), kOuter, 1));
    EXPECT_TRUE(holds(inner.data(), kInner, 2));
  }
  // A region opened after the inner one closed does not disturb the outer one either.
  JobScratch::Region next(kInner);
  fill(next.data(), kInner, 3);
  EXPECT_TRUE(holds(outer.data(), kOuter, 1));
}

TEST(JobScratch, LargeRegionsAreUsable) {
  constexpr size_t kSmall = 64;
  constexpr size_t kBig = size_t{1} << 20;
  JobScratch::Region smallRegion(kSmall);
  fill(smallRegion.data(), kSmall, 4);
  JobScratch::Region big(kBig);
  fill(big.data(), kBig, 5);
  EXPECT_TRUE(holds(smallRegion.data(), kSmall, 4));
  EXPECT_TRUE(holds(big.data(), kBig, 5));
}

TEST(JobScratch, RegionsAreAligned) {
  JobScratch::Region a(1);
  JobScratch::Region b(dispenso::kDestructiveInterferenceSize + 1);
  JobScratch::Region c(1);
  EXPECT_TRUE(aligned(a.data()));
  EXPECT_TRUE(aligned(b.data()));
  EXPECT_TRUE(aligned(c.data()));
}

TEST(JobScratch, ConcurrentThreadsDoNotInterfere) {
  constexpr int kThreads = 8;
  static constexpr int kRounds = 200;
  std::vector<int> ok(kThreads, 0);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([t, &ok]() {
      bool good = true;
      for (int r = 0; r < kRounds; ++r) {
        // Sizes vary by round, so regions cross whatever blocks the scratch keeps.
        const size_t outerBytes = 100 + static_cast<size_t>(r % 7) * 1500;
        const size_t innerBytes = 50 + static_cast<size_t>(r % 5) * 2500;
        const auto seed = static_cast<unsigned char>(t * 16 + r);
        JobScratch::Region outer(outerBytes);
        fill(outer.data(), outerBytes, seed);
        {
          JobScratch::Region inner(innerBytes);
          fill(inner.data(), innerBytes, static_cast<unsigned char>(seed + 1));
          std::this_thread::yield();
          good = good && holds(inner.data(), innerBytes, static_cast<unsigned char>(seed + 1));
        }
        good = good && holds(outer.data(), outerBytes, seed);
      }
      ok[static_cast<size_t>(t)] = good ? 1 : 0;
    });
  }
  for (std::thread& th : threads) {
    th.join();
  }
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(ok[static_cast<size_t>(t)], 1) << "thread " << t;
  }
}

namespace {
struct alignas(dispenso::kDestructiveInterferenceSize) Counted {
  explicit Counted(int& live, int v) : live_(live), value(v) {
    ++live_;
  }
  ~Counted() {
    --live_;
  }
  int& live_;
  int value;
};
} // namespace

TEST(JobScratch, ScratchObjectIsBuiltAndDestroyed) {
  int live = 0;
  {
    ScratchObject<Counted> c(live, 7);
    EXPECT_EQ(live, 1);
    EXPECT_EQ(c->value, 7);
    EXPECT_EQ((*c).value, 7);
    EXPECT_TRUE(aligned(reinterpret_cast<const char*>(&*c)));
  }
  EXPECT_EQ(live, 0);
}
