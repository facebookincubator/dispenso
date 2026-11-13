/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// detail::jobRegion / detail::jobSpawn.

#include <dispenso/detail/job_region.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#include <dispenso/parallel_for.h>
#include <dispenso/task_set.h>

#include <gtest/gtest.h>

namespace {
// Spawns a binary tree of tasks; every node counts once.
void spawnTree(std::atomic<int64_t>& nodes, int depth) {
  nodes.fetch_add(1, std::memory_order_relaxed);
  if (depth == 0) {
    return;
  }
  dispenso::detail::jobSpawn([&nodes, depth]() { spawnTree(nodes, depth - 1); });
  spawnTree(nodes, depth - 1);
}
} // namespace

TEST(JobRegion, EveryTaskRunsOnce) {
  for (size_t threads : {size_t{0}, size_t{1}, size_t{4}, size_t{16}}) {
    dispenso::ThreadPool pool(threads);
    for (int rep = 0; rep < 5; ++rep) {
      std::atomic<int64_t> nodes(0);
      dispenso::detail::jobRegion(pool, [&]() { spawnTree(nodes, 16); });
      EXPECT_EQ(nodes.load(), (int64_t{1} << 17) - 1) << threads;
    }
  }
}

TEST(JobRegion, FromInsidePool) {
  dispenso::ThreadPool pool(8);
  std::atomic<int64_t> nodes(0);
  dispenso::TaskSet tasks(pool);
  tasks.schedule(
      [&]() { dispenso::detail::jobRegion(pool, [&]() { spawnTree(nodes, 14); }); },
      dispenso::ForceQueuingTag());
  tasks.wait();
  EXPECT_EQ(nodes.load(), (int64_t{1} << 15) - 1);
}

TEST(JobRegion, NestedRegionWaitsForItsSpawns) {
  dispenso::ThreadPool pool(8);
  std::vector<std::atomic<int64_t>> counts(16);
  std::atomic<int> checked(0);
  dispenso::detail::jobRegion(pool, [&]() {
    for (size_t i = 0; i < counts.size(); ++i) {
      dispenso::detail::jobSpawn([&, i]() {
        counts[i].store(0);
        dispenso::detail::jobRegion(pool, [&]() { spawnTree(counts[i], 10); });
        // Everything the nested region spawned has finished.
        EXPECT_EQ(counts[i].load(), (int64_t{1} << 11) - 1);
        checked.fetch_add(1);
      });
    }
  });
  EXPECT_EQ(checked.load(), 16);
}

#if defined(__cpp_exceptions)
TEST(JobRegion, ExceptionPropagatesAfterAllWork) {
  dispenso::ThreadPool pool(8);
  for (int rep = 0; rep < 20; ++rep) {
    std::atomic<int64_t> nodes(0);
    bool caught = false;
    try {
      dispenso::detail::jobRegion(pool, [&]() {
        spawnTree(nodes, 12);
        dispenso::detail::jobSpawn([]() { throw std::runtime_error("spawned"); });
      });
    } catch (const std::runtime_error&) {
      caught = true;
    }
    EXPECT_TRUE(caught);
    // The region returned only after every task finished.
    EXPECT_EQ(nodes.load(), (int64_t{1} << 13) - 1);
  }
}
#endif // __cpp_exceptions

TEST(JobRegion, ManyConcurrentRegions) {
  // More regions open at once than the pool has job slots: some run as jobs (several per thread
  // at times, which takes more than one record per thread), the rest inline.
  dispenso::ThreadPool pool(8);
  constexpr int kRegions = 32;
  std::vector<std::atomic<int64_t>> counts(kRegions);
  dispenso::TaskSet tasks(pool);
  for (int r = 0; r < kRegions; ++r) {
    tasks.schedule(
        [&, r]() {
          counts[r].store(0);
          dispenso::detail::jobRegion(pool, [&]() { spawnTree(counts[r], 12); });
          EXPECT_EQ(counts[r].load(), (int64_t{1} << 13) - 1);
        },
        dispenso::ForceQueuingTag());
  }
  tasks.wait();
}

TEST(JobRegion, SpawnsBeyondDequeCapacityRunNow) {
  // One task spawning far more children than a deque holds: the overflow runs inline.
  dispenso::ThreadPool pool(4);
  std::atomic<int64_t> n(0);
  dispenso::detail::jobRegion(pool, [&]() {
    for (int i = 0; i < 10000; ++i) {
      dispenso::detail::jobSpawn([&n]() { n.fetch_add(1, std::memory_order_relaxed); });
    }
  });
  EXPECT_EQ(n.load(), 10000);
}

TEST(JobRegion, ParkedParticipantsComeBackForLaterWork) {
  // A long serial stretch first, so idle participants park; then a fan-out they must wake for.
  dispenso::ThreadPool pool(8);
  for (int rep = 0; rep < 3; ++rep) {
    std::atomic<int64_t> nodes(0);
    dispenso::detail::jobRegion(pool, [&]() {
      const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
      while (std::chrono::steady_clock::now() < until) {
      }
      spawnTree(nodes, 14);
    });
    EXPECT_EQ(nodes.load(), (int64_t{1} << 15) - 1);
  }
}

// Region tasks that run parallel_for: each loop is a fork-join job of its own, and a thread
// waiting to join it must not take a slot of the region, whose completion waits on that thread.
TEST(JobRegion, TasksRunningParallelFor) {
  dispenso::ThreadPool& pool = dispenso::globalThreadPool();
  constexpr size_t kInner = 1 << 16;
  for (int rep = 0; rep < 50; ++rep) {
    std::vector<std::atomic<size_t>> sums(32);
    dispenso::detail::jobRegion(pool, [&]() {
      for (size_t i = 0; i < sums.size(); ++i) {
        dispenso::detail::jobSpawn([&, i]() {
          dispenso::parallel_for(
              dispenso::makeChunkedRange(size_t{0}, kInner, size_t{256}),
              [&sums, i](size_t b, size_t e) {
                size_t s = 0;
                for (size_t j = b; j < e; ++j) {
                  s += j;
                }
                sums[i].fetch_add(s, std::memory_order_relaxed);
              });
        });
      }
    });
    for (auto& s : sums) {
      EXPECT_EQ(s.load(), kInner * (kInner - 1) / 2);
    }
  }
}

#if defined(__cpp_exceptions)
// A nested region whose body throws still waits for its spawns (which refer to its scope) before
// the exception leaves it.
TEST(JobRegion, NestedRegionThrowWaitsForSpawns) {
  dispenso::ThreadPool pool(8);
  for (int rep = 0; rep < 50; ++rep) {
    std::atomic<int> done(0);
    dispenso::detail::jobRegion(pool, [&]() {
      try {
        dispenso::detail::jobRegion(pool, [&]() {
          dispenso::detail::jobSpawn([&]() {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            done.fetch_add(1);
          });
          throw std::runtime_error("nested");
        });
      } catch (const std::runtime_error&) {
        EXPECT_EQ(done.load(), 1);
      }
    });
  }
}
#endif // __cpp_exceptions
