/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/buffer_cache.h>
#include <dispenso/detail/system_memory.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

using dispenso::detail::bufferAlloc;
using dispenso::detail::bufferFree;

namespace {
// Sizes on both sides of the size the cache starts at, page multiples and not.
const size_t kSizes[] = {1, 100, 4096, 60000, 65536, 70001, 1 << 20, (1 << 22) + 12};
const size_t kAlignments[] = {1, 8, 16, 64, 4096};
} // namespace

TEST(BufferCache, AlignedAndWholeBufferUsable) {
  for (size_t bytes : kSizes) {
    for (size_t align : kAlignments) {
      for (int rep = 0; rep < 3; ++rep) {
        void* p = bufferAlloc(bytes, align);
        ASSERT_NE(p, nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % align, 0u) << bytes << " " << align;
        std::memset(p, 0xab, bytes);
        bufferFree(p);
      }
    }
  }
}

TEST(BufferCache, FreeNullIsNoOp) {
  bufferFree(nullptr);
}

TEST(BufferCache, LiveBuffersNeverShareMemory) {
  // Many threads take and return buffers of a few sizes, each filling its buffer with its own
  // pattern and checking it before returning it: a buffer handed to two owners would show up as
  // a mismatch.
  constexpr int kThreads = 16;
  constexpr int kIters = 200;
  const size_t sizes[] = {65536, 200000, 1 << 20};
  std::atomic<int> bad{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < kIters; ++i) {
        const size_t bytes = sizes[(t + i) % 3];
        auto* p = static_cast<uint32_t*>(bufferAlloc(bytes, 64));
        const size_t n = bytes / sizeof(uint32_t);
        const uint32_t tag = static_cast<uint32_t>(t * 100000 + i);
        for (size_t k = 0; k < n; k += 97) {
          p[k] = tag;
        }
        std::this_thread::yield();
        for (size_t k = 0; k < n; k += 97) {
          if (p[k] != tag) {
            bad.fetch_add(1, std::memory_order_relaxed);
            break;
          }
        }
        bufferFree(p);
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(bad.load(), 0);
}

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BUFFER_CACHE_TEST_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define BUFFER_CACHE_TEST_ASAN 1
#endif

#if defined(BUFFER_CACHE_TEST_ASAN)
TEST(BufferCacheDeathTest, UseAfterFreeIsCaught) {
  EXPECT_DEATH(
      {
        auto* p = static_cast<char*>(bufferAlloc(1 << 20, 64));
        bufferFree(p);
        p[1000] = 1;
      },
      "use-after-poison|use-after-free");
}
#endif // BUFFER_CACHE_TEST_ASAN

TEST(SystemMemory, KnownOnMainPlatforms) {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32) || defined(__FreeBSD__)
  EXPECT_GT(dispenso::detail::availablePhysicalMemory(), size_t{64} << 20);
#endif
  // Stable across calls.
  EXPECT_EQ(
      dispenso::detail::availablePhysicalMemory(), dispenso::detail::availablePhysicalMemory());
}
