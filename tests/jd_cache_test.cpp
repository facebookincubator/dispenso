/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// detail::jdAcquire / detail::jdRelease, and job regions on top of them.

#include <dispenso/detail/jd_cache.h>

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include <dispenso/detail/isolated_memory.h>
#include <dispenso/detail/job_region.h>

#include <gtest/gtest.h>

using dispenso::detail::jdAcquire;
using dispenso::detail::JdBlock;
using dispenso::detail::jdCacheStats;
using dispenso::detail::JdKind;
using dispenso::detail::jdRelease;

TEST(JdCache, BlocksAreAlignedAndBigEnough) {
  const size_t block = dispenso::detail::kIsolationBytes;
  for (size_t bytes : {size_t{1}, block, block + 1, 5 * block, 17 * block, 100 * block + 3}) {
    JdBlock b = jdAcquire(JdKind::kRegion, bytes);
    ASSERT_NE(b.data, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(b.data) % block, 0u);
    EXPECT_GE(b.bytes, bytes);
    // At most a quarter over, rounded up to whole isolation blocks.
    EXPECT_LE(b.bytes, (bytes + block - 1) / block * block * 5 / 4 + block);
    std::memset(b.data, 0xab, b.bytes);
    jdRelease(JdKind::kRegion, b);
  }
}

TEST(JdCache, ReleasedBlockIsReused) {
  const size_t block = dispenso::detail::kIsolationBytes;
  JdBlock a = jdAcquire(JdKind::kRegion, 3 * block);
  a.data[0] = 42;
  jdRelease(JdKind::kRegion, a);
  JdBlock b = jdAcquire(JdKind::kRegion, 3 * block);
  // The cache holds several blocks per kind; a block of the same class comes back, laid out as it
  // was left.
  EXPECT_FALSE(b.fresh);
  EXPECT_EQ(b.bytes, a.bytes);
  jdRelease(JdKind::kRegion, b);
}

// Blocks of many other sizes, released once and never asked for again, must not keep a size in
// steady use from being cached (as after pools of other sizes, or a pool's resize).
TEST(JdCache, SizeInUseIsCachedAfterManyOtherSizes) {
  const size_t block = dispenso::detail::kIsolationBytes;
  std::vector<JdBlock> others;
  for (size_t blocks = 1; blocks <= 64; blocks *= 2) {
    for (size_t extra : {size_t{0}, size_t{1}}) {
      others.push_back(jdAcquire(JdKind::kRegion, (blocks + extra) * block));
    }
  }
  for (const JdBlock& b : others) {
    jdRelease(JdKind::kRegion, b);
  }
  JdBlock a = jdAcquire(JdKind::kRegion, 300 * block);
  jdRelease(JdKind::kRegion, a);
  JdBlock b = jdAcquire(JdKind::kRegion, 300 * block);
  EXPECT_FALSE(b.fresh);
  EXPECT_EQ(b.bytes, a.bytes);
  jdRelease(JdKind::kRegion, b);
}

TEST(JdCache, ConcurrentAcquireAndReleaseHandOutDistinctBlocks) {
  const size_t block = dispenso::detail::kIsolationBytes;
  constexpr int kThreads = 16;
  constexpr int kRounds = 2000;
  std::vector<std::thread> threads;
  std::atomic<int> errors(0);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int r = 0; r < kRounds; ++r) {
        JdBlock b = jdAcquire(JdKind::kRegion, (1 + (r + t) % 3) * block);
        // Nobody else holds this block: what we write stays.
        const unsigned char mark = static_cast<unsigned char>(t * 7 + r);
        std::memset(b.data, mark, 64);
        std::this_thread::yield();
        for (int i = 0; i < 64; ++i) {
          if (static_cast<unsigned char>(b.data[i]) != mark) {
            errors.fetch_add(1);
            break;
          }
        }
        jdRelease(JdKind::kRegion, b);
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(errors.load(), 0);
}

namespace {
void spawnTree(std::atomic<int64_t>& nodes, int depth) {
  nodes.fetch_add(1, std::memory_order_relaxed);
  if (depth == 0) {
    return;
  }
  dispenso::detail::jobSpawn([&nodes, depth]() { spawnTree(nodes, depth - 1); });
  spawnTree(nodes, depth - 1);
}
} // namespace

// Regions opened from many threads at once, some nested in others' tasks: every task runs once,
// and once the cache is warm, regions of a steady size mostly reuse blocks.
TEST(JdCache, ConcurrentAndNestedRegionsReuseBlocks) {
  dispenso::ThreadPool pool(8);
  auto runAll = [&]() {
    constexpr int kOpeners = 6;
    std::vector<std::thread> openers;
    std::atomic<int> wrong(0);
    for (int o = 0; o < kOpeners; ++o) {
      openers.emplace_back([&]() {
        for (int rep = 0; rep < 20; ++rep) {
          std::atomic<int64_t> nodes(0);
          std::atomic<int64_t> inner(0);
          dispenso::detail::jobRegion(pool, [&]() {
            dispenso::detail::jobSpawn([&]() {
              // A region opened from inside another region's task nests as a scope.
              dispenso::detail::jobRegion(pool, [&]() { spawnTree(inner, 6); });
            });
            spawnTree(nodes, 8);
          });
          if (nodes.load() != (1 << 9) - 1 || inner.load() != (1 << 7) - 1) {
            wrong.fetch_add(1);
          }
        }
      });
    }
    for (auto& th : openers) {
      th.join();
    }
    EXPECT_EQ(wrong.load(), 0);
  };
  runAll();
  const auto warm = jdCacheStats(JdKind::kRegion);
  runAll();
  const auto after = jdCacheStats(JdKind::kRegion);
  const uint64_t hits = after.hits - warm.hits;
  const uint64_t misses = after.misses - warm.misses;
  // At most as many regions are open at once as there are opening threads plus the pool's job
  // slots, which the cache's slots and allocIsolated's cache cover; most acquisitions are hits.
  EXPECT_GT(hits, misses);
}
