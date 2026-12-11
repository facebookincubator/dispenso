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
  // More regions open at once than the pool has job entries: some run as jobs (several per thread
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

// A serial stretch long enough for idle participants to leave, then a burst of spawns that brings
// threads back through rejoin tokens; repeated, with other pool work running alongside so leaving
// participants find something else to do. The regions repeat until that work has run (at least 20
// times, for up to 10 s): on a small machine the pool's threads may still be starting when 20
// short regions are done, and the work must get to run while regions keep coming.
TEST(JobRegion, ParticipantsLeaveAndRejoin) {
  dispenso::ThreadPool pool(16);
  std::atomic<bool> stop(false);
  std::atomic<int64_t> background(0);
  dispenso::TaskSet other(pool);
  for (int i = 0; i < 4; ++i) {
    other.schedule([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        background.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::yield();
      }
    });
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (int rep = 0;
       rep < 20 || (background.load() == 0 && std::chrono::steady_clock::now() < deadline);
       ++rep) {
    std::atomic<int64_t> nodes(0);
    dispenso::detail::jobRegion(pool, [&]() {
      for (int phase = 0; phase < 3; ++phase) {
        auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(300);
        while (std::chrono::steady_clock::now() < until) {
        }
        // A nested scope waits for this phase's spawns before the next serial stretch.
        dispenso::detail::jobRegion(pool, [&]() { spawnTree(nodes, 10); });
      }
    });
    EXPECT_EQ(nodes.load(), 3 * ((int64_t{1} << 11) - 1));
  }
  stop.store(true);
  other.wait();
  EXPECT_GT(background.load(), 0);
}

// Short regions opened and closed from several threads at once: rejoin tokens of a closed region
// may still be queued when its block is reused or returned, and must do nothing.
TEST(JobRegion, ShortRegionsFromManyThreadsWithLateTokens) {
  dispenso::ThreadPool pool(16);
  std::vector<std::thread> threads;
  std::atomic<int> wrong(0);
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&]() {
      for (int rep = 0; rep < 200; ++rep) {
        std::atomic<int64_t> nodes(0);
        dispenso::detail::jobRegion(pool, [&]() { spawnTree(nodes, 6); });
        if (nodes.load() != (int64_t{1} << 7) - 1) {
          wrong.fetch_add(1);
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(wrong.load(), 0);
}

// Regions from outside the pool while another thread grows and shrinks it. A thread a resize starts
// while a region runs can take one of the region's slots with a ring the region did not count; it
// needs a record of its own, since sharing the caller's gives one deque two owners (tasks are lost
// and the region never finishes).
TEST(JobRegion, PoolResizedWhileRegionsRun) {
  dispenso::ThreadPool pool(4);
  std::atomic<bool> stop(false);
  std::thread resizer([&]() {
    for (bool grow = true; !stop.load(); grow = !grow) {
      pool.resize(grow ? 6 : 4);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  // Leaves that take a while, so regions are still open when the threads a resize starts arrive.
  auto spin = []() {
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(20);
    while (std::chrono::steady_clock::now() < end) {
    }
  };
  int wrong = 0;
  for (int rep = 0; rep < 1000; ++rep) {
    std::atomic<int64_t> leaves(0);
    dispenso::detail::jobRegion(pool, [&]() {
      for (int i = 0; i < 64; ++i) {
        dispenso::detail::jobSpawn([&]() {
          spin();
          leaves.fetch_add(1, std::memory_order_relaxed);
        });
      }
    });
    if (leaves.load() != 64) {
      ++wrong;
    }
  }
  stop.store(true);
  resizer.join();
  EXPECT_EQ(wrong, 0);
}

#if defined(__cpp_exceptions)
TEST(JobRegion, OversubscribedShortRegionsWithExceptions) {
  // More launching threads than cores, so threads that joined a region are often descheduled on
  // their way out while its caller returns and starts the next one; some regions throw.
  dispenso::ThreadPool pool(16);
  const int numLaunchers = static_cast<int>(std::thread::hardware_concurrency()) + 8;
  std::vector<std::thread> threads;
  std::atomic<int> wrong(0);
  for (int t = 0; t < numLaunchers; ++t) {
    threads.emplace_back([&, t]() {
      for (int rep = 0; rep < 100; ++rep) {
        const bool fail = (rep + t) % 7 == 0;
        std::atomic<int64_t> nodes(0);
        bool caught = false;
        try {
          dispenso::detail::jobRegion(pool, [&]() {
            spawnTree(nodes, 6);
            if (fail) {
              dispenso::detail::jobSpawn([]() { throw std::runtime_error("spawned"); });
            }
          });
        } catch (const std::runtime_error&) {
          caught = true;
        }
        if (caught != fail || nodes.load() != (int64_t{1} << 7) - 1) {
          wrong.fetch_add(1);
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(wrong.load(), 0);
}
#endif // __cpp_exceptions
