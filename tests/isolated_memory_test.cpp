/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/isolated_memory.h>

#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using dispenso::detail::IsolatedBlock;
using dispenso::detail::kIsolationBytes;

TEST(IsolatedBlock, RoundsToWholeAlignedZeroedBlocks) {
  const size_t block = kIsolationBytes;
  for (size_t want : {size_t{0}, size_t{1}, block - 1, block, block + 1, 3 * block}) {
    IsolatedBlock p(want);
    ASSERT_NE(p.data(), nullptr);
    EXPECT_GE(p.size(), want);
    EXPECT_GE(p.size(), block);
    EXPECT_EQ(p.size() % block, size_t{0});
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p.data()) % block, uintptr_t{0});
    auto* bytes = static_cast<unsigned char*>(p.data());
    for (size_t i = 0; i < p.size(); ++i) {
      ASSERT_EQ(bytes[i], 0);
    }
    bytes[0] = 1;
    bytes[p.size() - 1] = 2;
  }
}

TEST(IsolatedBlock, Move) {
  IsolatedBlock empty;
  EXPECT_EQ(empty.data(), nullptr);
  EXPECT_EQ(empty.size(), size_t{0});

  IsolatedBlock a(100);
  void* data = a.data();
  size_t size = a.size();
  IsolatedBlock b(std::move(a));
  EXPECT_EQ(b.data(), data);
  EXPECT_EQ(b.size(), size);
  EXPECT_EQ(a.data(), nullptr); // NOLINT(bugprone-use-after-move)

  IsolatedBlock c(1);
  c = std::move(b);
  EXPECT_EQ(c.data(), data);
  EXPECT_EQ(b.data(), nullptr); // NOLINT(bugprone-use-after-move)
  static_cast<unsigned char*>(c.data())[0] = 3;
}

using dispenso::detail::allocIsolated;
using dispenso::detail::freeIsolated;
using dispenso::detail::IsolatedSpan;
using dispenso::detail::isolationBlocksFor;

TEST(IsolationCache, BlocksForRoundsUpToWholeBlocks) {
  const size_t block = kIsolationBytes;
  EXPECT_EQ(isolationBlocksFor(0), 1u);
  EXPECT_EQ(isolationBlocksFor(1), 1u);
  EXPECT_EQ(isolationBlocksFor(block), 1u);
  EXPECT_EQ(isolationBlocksFor(block + 1), 2u);
}

TEST(IsolationCache, RunsAreAlignedAndWritable) {
  const size_t block = kIsolationBytes;
  // Cached lengths (1..16 blocks) and past them (allocated and freed each time).
  for (size_t n : {size_t{1}, size_t{3}, size_t{16}, size_t{17}, size_t{64}}) {
    IsolatedSpan span = allocIsolated(n);
    ASSERT_NE(span.data, nullptr);
    EXPECT_EQ(span.numBlocks, n);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(span.data) % block, 0u);
    unsigned char* bytes = static_cast<unsigned char*>(span.data);
    bytes[0] = 1;
    bytes[n * block - 1] = 2;
    freeIsolated(span);
  }
  freeIsolated(IsolatedSpan{}); // null is ignored
}

TEST(IsolationCache, FreedRunsAreReused) {
#if defined(DISPENSO_ISOLATION_CACHE_BYTES) && (DISPENSO_ISOLATION_CACHE_BYTES == 0)
  GTEST_SKIP() << "built with the isolation cache off";
#endif
  IsolatedSpan a = allocIsolated(2);
  void* first = a.data;
  freeIsolated(a);
  IsolatedSpan b = allocIsolated(2);
  // With the cache on (the default), the block just freed comes back.
  EXPECT_EQ(b.data, first);
  freeIsolated(b);
}

TEST(IsolationCache, ManyThreadsAllocateAndFree) {
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([t]() {
      for (int i = 0; i < 1000; ++i) {
        const size_t n = static_cast<size_t>((t + i) % 4 + 1);
        IsolatedSpan span = allocIsolated(n);
        static_cast<unsigned char*>(span.data)[0] = static_cast<unsigned char>(i);
        freeIsolated(span);
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
}
