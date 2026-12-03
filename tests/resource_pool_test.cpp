/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <dispenso/resource_pool.h>
#include <dispenso/thread_pool.h>

namespace {
// In real use cases, the buffer may perform some expensive initialization such as allocate a large
// chunk of memory.
struct Buffer {
  Buffer(std::atomic_int& _total_count, std::atomic_int& _num_buffers)
      : total_count(_total_count), num_buffers(_num_buffers), count(0) {}
  // On destruction, add the count
  ~Buffer() {
    total_count += count;
    num_buffers += 1;
  }
  std::atomic_int& total_count;
  std::atomic_int& num_buffers;
  int count;
};

void BuffersTest(const int num_threads, const int num_buffers) {
  constexpr int kNumTasks = 100000;
  std::atomic_int total_count(0);
  std::atomic_int num_buffers_created(0);
  {
    dispenso::ResourcePool<Buffer> buffer_pool(num_buffers, [&total_count, &num_buffers_created]() {
      return Buffer(total_count, num_buffers_created);
    });
    dispenso::ThreadPool thread_pool(num_threads);
    for (int i = 0; i < kNumTasks; ++i) {
      thread_pool.schedule([&]() {
        auto buffer_resource = buffer_pool.acquire();
        ++buffer_resource.get().count;
      });
    }
  }

  // The sum of all the buffers counts should be equal to the number of tasks.
  EXPECT_EQ(total_count, kNumTasks);
  EXPECT_EQ(num_buffers_created, num_buffers);
}

} // namespace

TEST(ResourcePool, SameNumBuffersAsThreadsTest) {
  constexpr int kNumBuffers = 2;
  constexpr int kNumThreads = 2;
  BuffersTest(kNumBuffers, kNumThreads);
}

TEST(ResourcePool, FewerBuffersThanThreadsTest) {
  constexpr int kNumBuffers = 1;
  constexpr int kNumThreads = 2;
  BuffersTest(kNumBuffers, kNumThreads);
}

TEST(ResourcePool, MoreBuffersThanThreadsTest) {
  constexpr int kNumBuffers = 2;
  constexpr int kNumThreads = 1;
  BuffersTest(kNumBuffers, kNumThreads);
}

#if defined(__cpp_exceptions)
namespace {
struct LiveCounted {
  explicit LiveCounted(int& live) : live_(live) {
    ++live_;
  }
  LiveCounted(const LiveCounted& other) : live_(other.live_) {
    ++live_;
  }
  ~LiveCounted() {
    --live_;
  }
  int& live_;
};
} // namespace

TEST(ResourcePool, ThrowingInitDestroysConstructedResources) {
  int live = 0;
  int calls = 0;
  auto init = [&live, &calls]() {
    if (++calls == 4) {
      throw std::runtime_error("init failed");
    }
    return LiveCounted(live);
  };
  EXPECT_THROW(dispenso::ResourcePool<LiveCounted>(8, init), std::runtime_error);
  // The three resources constructed before the throw must have been destroyed (and the backing
  // buffer freed, which ASAN/LSan builds check).
  EXPECT_EQ(live, 0);
}
#endif // __cpp_exceptions

// Resources aligned more strictly than a cache line keep their alignment.
TEST(ResourcePool, OverAlignedResources) {
  struct alignas(256) Big {
    char bytes[300];
  };
  dispenso::ResourcePool<Big> pool(3, []() { return Big{}; });
  std::vector<dispenso::Resource<Big>> held;
  for (int i = 0; i < 3; ++i) {
    held.push_back(pool.acquire());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(&held.back().get()) % 256, 0u);
  }
}

// Destroying a pool while a resource is still out is a user bug; it must fail loudly in every
// build rather than wait for ever for the resource to come back.
TEST(ResourcePoolDeathTest, DestroyedWithResourceOut) {
  EXPECT_DEATH(
      {
        auto* pool = new dispenso::ResourcePool<int>(2, []() { return 0; });
        auto held = pool->acquire();
        delete pool;
      },
      "1 of its 2 resources not returned");
}
