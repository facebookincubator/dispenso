/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/parallel_for.h>
#include <dispenso/task_set.h>
#include <dispenso/thread_pool.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif // __linux__

#include <gmock/gmock.h>
#include <gtest/gtest.h>

// Add a shim to account for older gtest
#if !defined INSTANTIATE_TEST_SUITE_P
#define INSTANTIATE_TEST_SUITE_P INSTANTIATE_TEST_CASE_P
#endif // INSTANTIATE_TEST_CASE_P

using testing::AnyOf;
using testing::Eq;

TEST(ThreadPool, SimpleCreationDestruction) {
  dispenso::ThreadPool pool(10);
  EXPECT_EQ(pool.numThreads(), 10);
}

TEST(ThreadPool, Resize) {
  dispenso::ThreadPool pool(10);
  EXPECT_EQ(10, pool.numThreads());
  pool.resize(8);
  EXPECT_EQ(8, pool.numThreads());
  pool.resize(12);
  EXPECT_EQ(12, pool.numThreads());
  pool.resize(12);
  EXPECT_EQ(12, pool.numThreads());
}

enum ScheduleType { kDefault, kForceQueue, kMixed };

class ThreadPoolTest : public testing::TestWithParam<ScheduleType> {
 protected:
  void initPool(size_t threads) {
    pool_ = std::make_unique<dispenso::ThreadPool>(threads);
  }

  template <typename F>
  void schedule(F&& f) {
    switch (GetParam()) {
      case kDefault:
        pool_->schedule(std::forward<F>(f));
        break;
      case kForceQueue:
        pool_->schedule(std::forward<F>(f), dispenso::ForceQueuingTag());
        break;
      case kMixed:
        if (count_++ & 1) {
          pool_->schedule(std::forward<F>(f));
        } else {
          pool_->schedule(std::forward<F>(f), dispenso::ForceQueuingTag());
        }
        break;
    }
  }

  void destroyPool() {
    pool_.reset();
  }

 protected:
  std::unique_ptr<dispenso::ThreadPool> pool_;
  size_t count_ = 0;
};

INSTANTIATE_TEST_SUITE_P(
    ThreadPoolTestParameters,
    ThreadPoolTest,
    testing::Values(kDefault, kForceQueue, kMixed));

TEST_P(ThreadPoolTest, SimpleWork) {
  constexpr int kWorkItems = 10000;
  std::vector<int> outputs(kWorkItems, 0);
  {
    initPool(10);
    int i = 0;
    for (int& o : outputs) {
      schedule([i, &o]() { o = i * i; });
      ++i;
    }
    destroyPool();
  }

  int i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST_P(ThreadPoolTest, MixedWork) {
  constexpr size_t kWorkItems = 10000;
  std::vector<size_t> outputsA(kWorkItems, 0);
  std::vector<size_t> outputsB(kWorkItems, 0);
  {
    initPool(10);
    for (size_t i = 0; i < kWorkItems; ++i) {
      auto& a = outputsA[i];
      auto& b = outputsB[i];
      schedule([i, &a]() { a = i * i; });
      schedule([i, &b]() { b = i * i * i; });
    }
    destroyPool();
  }

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsA[i], i * i);
    EXPECT_EQ(outputsB[i], i * i * i);
  }
}

TEST(ThreadPool, ResizeConcurrent) {
  constexpr int kWorkItems = 10000;
  std::vector<int> outputs(kWorkItems, 0);
  {
    dispenso::ThreadPool pool(10);
    int i = 0;
    for (int& o : outputs) {
      pool.schedule([i, &o]() { o = i * i; });
      ++i;

      if ((i & 127) == 0) {
        if (pool.numThreads() == 1) {
          pool.resize(10);
        }
        pool.resize(pool.numThreads() - 1);
      }
    }
    EXPECT_EQ(4, pool.numThreads());
  }

  int i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST(ThreadPool, ResizeMoreConcurrent) {
  constexpr int kWorkItems = 1000000;
  std::vector<int64_t> outputs(kWorkItems, 0);
  {
    dispenso::ThreadPool pool(10);

    std::thread resizer0([&pool]() {
      for (int i = 0; i < 2000; ++i) {
        pool.resize(4);
      }
    });

    std::thread resizer1([&pool]() {
      for (int i = 0; i < 2000; ++i) {
        pool.resize(8);
      }
    });

    int64_t i = 0;
    for (int64_t& o : outputs) {
      pool.schedule([i, &o]() { o = i * i; });
      ++i;
    }
    resizer0.join();
    resizer1.join();

    EXPECT_THAT(static_cast<int>(pool.numThreads()), AnyOf(Eq(4), Eq(8)));
  }

  int64_t i = 0;
  for (int64_t o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST(ThreadPool, SetSignalingWakeConcurrent) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 1000000;
  std::vector<int64_t> outputs(kWorkItems, 0);
  {
    dispenso::ThreadPool pool(10);

    std::thread resetter0([&pool]() {
      for (int i = 0; i < 100; ++i) {
        pool.setSignalingWake(true, 1000us);
      }
    });

    std::thread resetter1([&pool]() {
      for (int i = 0; i < 100; ++i) {
        pool.setSignalingWake(false, 400us);
      }
    });

    int64_t i = 0;
    for (int64_t& o : outputs) {
      pool.schedule([i, &o]() { o = i * i; });
      ++i;
    }
    resetter0.join();
    resetter1.join();

    EXPECT_EQ(static_cast<int>(pool.numThreads()), 10);
  }

  int64_t i = 0;
  for (int64_t o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST(ThreadPool, ResizeCheckApproxActualRunningThreads) {
  // Work is submitted in rounds rather than as one large batch: draining the
  // queue to empty is what can expose a lost wakeup, so N rounds give N
  // independent chances where a single batch gives one, at the same total
  // task count.
  constexpr int kRounds = 10;
  constexpr int kItemsPerRound = 100000;
  constexpr std::chrono::seconds kRoundTimeout(30);

  std::vector<int64_t> outputs(kItemsPerRound, 0);

  dispenso::ThreadPool pool(1);

  pool.resize(8);

  for (int round = 0; round < kRounds; ++round) {
    std::atomic<int> completed(0);
    std::fill(outputs.begin(), outputs.end(), 0);

    int64_t i = 0;
    for (int64_t& o : outputs) {
      pool.schedule([i, &o, &completed]() {
        o = i * i;
        completed.fetch_add(1, std::memory_order_release);
      });
      ++i;
    }

    // Bounded wait. A pool that strands a task would otherwise spin here until
    // the harness kills the process, which reports only "timeout" and says
    // nothing about what went wrong. Fail with the shortfall instead.
    const auto deadline = std::chrono::steady_clock::now() + kRoundTimeout;
    int done;
    while ((done = completed.load(std::memory_order_acquire)) < kItemsPerRound) {
      if (std::chrono::steady_clock::now() >= deadline) {
        FAIL() << "round " << round << ": pool stopped making progress with " << done << " of "
               << kItemsPerRound << " tasks run; " << (kItemsPerRound - done) << " never ran";
      }
      std::this_thread::yield();
    }

    i = 0;
    for (int64_t o : outputs) {
      ASSERT_EQ(o, i * i) << " round = " << round << " i = " << i;
      ++i;
    }
  }

  EXPECT_EQ(pool.numThreads(), 8);

  // Every thread that resize() added must run work. Counting the threads that ran the rounds above
  // can't show that: on a machine with few cores, a couple of threads can drain every round.
  // Instead, queue one probe per pool thread. Each probe arrives, then blocks until all the probes
  // have arrived, so no thread can run two and all arrive only if every pool thread runs one.
  // ForceQueuingTag keeps them off this thread. Idle threads find queued work on their wake
  // backstop even if a wake is lost, so only a thread that never runs work can miss the deadline.
  struct Barrier {
    std::mutex mtx;
    std::condition_variable cv;
    size_t arrived = 0;
  };
  // Shared, because on failure the probes still queued run during the pool's destruction.
  auto barrier = std::make_shared<Barrier>();
  const size_t numThreads = static_cast<size_t>(pool.numThreads());
  const auto deadline = std::chrono::steady_clock::now() + kRoundTimeout;
  auto allArrived = [&barrier, numThreads]() { return barrier->arrived == numThreads; };
  for (size_t p = 0; p < numThreads; ++p) {
    pool.schedule(
        [barrier, numThreads, deadline]() {
          std::unique_lock<std::mutex> lk(barrier->mtx);
          ++barrier->arrived;
          barrier->cv.notify_all();
          barrier->cv.wait_until(
              lk, deadline, [&barrier, numThreads]() { return barrier->arrived == numThreads; });
        },
        dispenso::ForceQueuingTag());
  }
  std::unique_lock<std::mutex> lk(barrier->mtx);
  EXPECT_TRUE(barrier->cv.wait_until(lk, deadline, allArrived))
      << "only " << barrier->arrived << " of " << numThreads
      << " pool threads ran a probe task after resize";
}

TEST_P(ThreadPoolTest, CrossPoolTest) {
  constexpr int kWorkItems = 10000;
  std::vector<int> outputs(kWorkItems, 0);
  {
    dispenso::ThreadPool otherPool(8);
    initPool(10);
    int i = 0;
    for (int& o : outputs) {
      schedule([i, &o, &otherPool]() { otherPool.schedule([i, &o]() { o = i * i; }); });
      ++i;
    }
    destroyPool();
  }

  int i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST(ThreadPool, SetSignalingWakeConcurrentZeroLatency) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 1000000;
  std::vector<int64_t> outputs(kWorkItems, 0);
  {
    dispenso::ThreadPool pool(10);

    std::thread resetter0([&pool]() {
      for (int i = 0; i < 100; ++i) {
        pool.setSignalingWake(true, 0us);
      }
    });

    std::thread resetter1([&pool]() {
      for (int i = 0; i < 100; ++i) {
        pool.setSignalingWake(false, 400us);
      }
    });

    int64_t i = 0;
    for (int64_t& o : outputs) {
      pool.schedule([i, &o]() { o = i * i; });
      ++i;
    }
    resetter0.join();
    resetter1.join();

    EXPECT_EQ(static_cast<int>(pool.numThreads()), 10);
  }

  int64_t i = 0;
  for (int64_t o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST_P(ThreadPoolTest, SimpleWorkZeroLatencyPoll) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 10000;
  std::vector<int> outputs(kWorkItems, 0);

  int i;

  {
    initPool(10);
    pool_->setSignalingWake(true, 0us);

    i = 0;
    for (int& o : outputs) {
      schedule([i, &o]() { o = i * i; });
      ++i;
    }
    destroyPool();
  }

  i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }

  // switch scheduling method

  {
    initPool(10);
    pool_->setSignalingWake(false, 0us);

    i = 0;
    for (int& o : outputs) {
      schedule([i, &o]() { o = i * i; });
      ++i;
    }
    destroyPool();
  }

  i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

// Tests for spin-poll with sleep mode (non-signaling wake)
// This mode was the previous default before signaling wake became default

TEST(ThreadPool, SpinPollWithSleep) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 1000;
  std::vector<int> outputs(kWorkItems, 0);

  {
    dispenso::ThreadPool pool(4);
    // Enable spin-poll with sleep mode (non-signaling)
    pool.setSignalingWake(false, 100us);

    int i = 0;
    for (int& o : outputs) {
      pool.schedule([i, &o]() { o = i * i; });
      ++i;
    }
  }

  int i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST(ThreadPool, SpinPollWithSleepForceQueue) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 1000;
  std::vector<int> outputs(kWorkItems, 0);

  {
    dispenso::ThreadPool pool(4);
    pool.setSignalingWake(false, 200us);

    int i = 0;
    for (int& o : outputs) {
      pool.schedule([i, &o]() { o = i * i; }, dispenso::ForceQueuingTag());
      ++i;
    }
  }

  int i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST(ThreadPool, SpinPollWithSleepResizeConcurrent) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 10000;
  std::vector<int> outputs(kWorkItems, 0);

  {
    dispenso::ThreadPool pool(8);
    pool.setSignalingWake(false, 50us);

    std::thread resizer([&pool]() {
      for (int j = 0; j < 20; ++j) {
        pool.resize(4);
        std::this_thread::sleep_for(1ms);
        pool.resize(8);
        std::this_thread::sleep_for(1ms);
      }
    });

    int i = 0;
    for (int& o : outputs) {
      pool.schedule([i, &o]() { o = i * i; });
      ++i;
    }

    resizer.join();
  }

  int i = 0;
  for (int o : outputs) {
    EXPECT_EQ(o, i * i);
    ++i;
  }
}

TEST(ThreadPool, TransitionBetweenModes) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 500;
  std::vector<int> outputs(kWorkItems, 0);

  dispenso::ThreadPool pool(4);

  // Start in signaling wake mode (default)
  int i = 0;
  for (; i < kWorkItems / 3; ++i) {
    pool.schedule([i, &outputs]() { outputs[static_cast<size_t>(i)] = i * 2; });
  }

  // Switch to spin-poll with sleep
  pool.setSignalingWake(false, 100us);
  for (; i < 2 * kWorkItems / 3; ++i) {
    pool.schedule([i, &outputs]() { outputs[static_cast<size_t>(i)] = i * 2; });
  }

  // Switch back to signaling wake
  pool.setSignalingWake(true, 100us);
  for (; i < kWorkItems; ++i) {
    pool.schedule([i, &outputs]() { outputs[static_cast<size_t>(i)] = i * 2; });
  }

  // Wait for completion by destroying pool
  pool.resize(0);

  for (i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputs[static_cast<size_t>(i)], i * 2);
  }
}

TEST(ThreadPool, SpinPollWithDifferentSleepDurations) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 200;

  for (auto sleepDur : {10us, 50us, 100us, 500us, 1000us}) {
    std::vector<int> outputs(kWorkItems, 0);

    {
      dispenso::ThreadPool pool(4);
      pool.setSignalingWake(false, sleepDur);

      for (int i = 0; i < kWorkItems; ++i) {
        pool.schedule([i, &outputs]() { outputs[static_cast<size_t>(i)] = i + 1; });
      }
    }

    for (int i = 0; i < kWorkItems; ++i) {
      EXPECT_EQ(outputs[static_cast<size_t>(i)], i + 1)
          << "Failed with sleep duration " << sleepDur.count() << "us";
    }
  }
}

TEST(ThreadPool, SingleThreadSpinPoll) {
  using namespace std::chrono_literals;
  constexpr int kWorkItems = 100;
  std::vector<int> outputs(kWorkItems, 0);

  {
    dispenso::ThreadPool pool(1);
    pool.setSignalingWake(false, 100us);

    for (int i = 0; i < kWorkItems; ++i) {
      pool.schedule([i, &outputs]() { outputs[static_cast<size_t>(i)] = i * 3; });
    }
  }

  for (int i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputs[static_cast<size_t>(i)], i * 3);
  }
}

TEST(ThreadPool, ScheduleBulkBasic) {
  constexpr size_t kWorkItems = 1000;
  std::vector<size_t> outputs(kWorkItems, 0);
  {
    dispenso::ThreadPool pool(10);
    pool.scheduleBulk(
        kWorkItems, [&outputs](size_t i) { return [i, &outputs]() { outputs[i] = i * i; }; });
  }

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputs[i], i * i);
  }
}

TEST(ThreadPool, ScheduleBulkZero) {
  dispenso::ThreadPool pool(10);
  bool called = false;
  pool.scheduleBulk(0, [&called](size_t) {
    called = true;
    return []() {};
  });
  // Generator should never be called for count=0
  EXPECT_FALSE(called);
}

TEST(ThreadPool, ScheduleBulkOne) {
  std::atomic<int> result{0};
  {
    dispenso::ThreadPool pool(10);
    pool.scheduleBulk(1, [&result](size_t i) {
      return [i, &result]() { result.store(static_cast<int>(i) + 42); };
    });
  }
  EXPECT_EQ(result.load(), 42);
}

TEST(ThreadPool, ScheduleBulkTwo) {
  std::vector<int> outputs(2, 0);
  {
    dispenso::ThreadPool pool(10);
    pool.scheduleBulk(2, [&outputs](size_t i) {
      return [i, &outputs]() { outputs[i] = static_cast<int>(i) + 1; };
    });
  }
  EXPECT_EQ(outputs[0], 1);
  EXPECT_EQ(outputs[1], 2);
}

TEST(ThreadPool, ScheduleBulkLarge) {
  constexpr size_t kWorkItems = 100000;
  std::vector<size_t> outputs(kWorkItems, 0);
  {
    dispenso::ThreadPool pool(10);
    pool.scheduleBulk(
        kWorkItems, [&outputs](size_t i) { return [i, &outputs]() { outputs[i] = i * i; }; });
  }

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputs[i], i * i);
  }
}

TEST(ThreadPool, ScheduleBulkMixedWithSchedule) {
  static constexpr size_t kBulkItems = 500;
  static constexpr size_t kScheduleItems = 500;
  static constexpr size_t kTotal = kBulkItems + kScheduleItems + kBulkItems;
  std::vector<size_t> outputs(kTotal, 0);
  {
    dispenso::ThreadPool pool(10);

    // First bulk batch: indices [0, 500)
    pool.scheduleBulk(
        kBulkItems, [&outputs](size_t i) { return [i, &outputs]() { outputs[i] = i + 1; }; });

    // Individual schedule: indices [500, 1000)
    for (size_t i = kBulkItems; i < kBulkItems + kScheduleItems; ++i) {
      pool.schedule([i, &outputs]() { outputs[i] = i + 1; });
    }

    // Second bulk batch: indices [1000, 1500)
    pool.scheduleBulk(kBulkItems, [&outputs](size_t i) {
      size_t idx = i + kBulkItems + kScheduleItems;
      return [idx, &outputs]() { outputs[idx] = idx + 1; };
    });
  }

  for (size_t i = 0; i < kTotal; ++i) {
    EXPECT_EQ(outputs[i], i + 1);
  }
}

TEST(ThreadPool, ScheduleBulkConcurrent) {
  static constexpr int kTasksPerThread = 1000;
  static constexpr int kNumSchedulers = 4;
  std::atomic<int> counter{0};
  {
    dispenso::ThreadPool pool(10);
    std::vector<std::thread> schedulers;
    for (int t = 0; t < kNumSchedulers; ++t) {
      schedulers.emplace_back([&pool, &counter]() {
        pool.scheduleBulk(static_cast<size_t>(kTasksPerThread), [&counter](size_t) {
          return [&counter]() { counter.fetch_add(1, std::memory_order_relaxed); };
        });
      });
    }
    for (auto& t : schedulers) {
      t.join();
    }
  }
  EXPECT_EQ(counter.load(), kTasksPerThread * kNumSchedulers);
}

TEST(ThreadPool, RepeatedCreationDestruction) {
  // Verify that creating and destroying many thread pools completes promptly.
  // This exercises the destructor's bulk-wake shutdown path and catches
  // regressions where threads wait for epoch timeouts instead of waking
  // immediately (particularly visible under TSAN).
  for (int i = 0; i < 50; ++i) {
    dispenso::ThreadPool pool(16);
    EXPECT_EQ(pool.numThreads(), 16);
  }
}

TEST(ThreadPool, ResizeGrowConcurrentBulk) {
  // Regression test: resize() growing the pool reallocates the ring array.
  // Without the distributed RW lock protecting rings_, the ring fast path
  // (scheduleBulkToRings) and thread loops (tryFindAndExecuteWork) hold
  // dangling Ring& references after reallocation — use-after-free under ASAN.
  //
  // The ring fast path is reachable only via TaskSet::scheduleBulk
  // (-> scheduleBulkImpl -> scheduleBulkToRings) when count <= numPool.
  // ThreadPool::scheduleBulk goes through scheduleBulkEnqueue (central queue)
  // and never touches rings, so we must use a TaskSet here.
  //
  // The race window is:
  //   Thread A: ringsLock_.lock_shared(slot) → rings_[i].try_push(task)
  //   Thread B: ringsLock_.lock()            → rings_ = make_unique<Ring[]>(n)
  // Without the lock, Thread A's rings_[i] becomes a dangling reference.
  constexpr int kBulkIters = 500;

  for (int trial = 0; trial < 3; ++trial) {
    std::atomic<int> count{0};
    std::atomic<int> scheduled{0};
    std::atomic<bool> done{false};
    std::atomic<bool> schedulerStarted{false};
    {
      dispenso::ThreadPool pool(4);

      // Thread that continuously schedules bulk work via TaskSet — this is
      // the only call site that exercises scheduleBulkToRings.
      std::thread bulkScheduler([&]() {
        dispenso::TaskSet taskSet(pool);
        schedulerStarted.store(true, std::memory_order_release);
        for (int i = 0; i < kBulkIters && !done.load(std::memory_order_relaxed); ++i) {
          // Match batch size to current pool size so that count <= numPool
          // and scheduleBulkImpl picks the ring fast path.
          size_t batch = static_cast<size_t>(pool.numThreads());
          if (batch == 0) {
            batch = 1;
          }
          taskSet.scheduleBulk(batch, [&count](size_t) {
            return [&count]() { count.fetch_add(1, std::memory_order_relaxed); };
          });
          scheduled.fetch_add(static_cast<int>(batch), std::memory_order_relaxed);
          std::this_thread::yield();
        }
        // wait() must return — the shrink path drains rings of stopped threads
        // back to the central queue, so the task set's tasks all finish even
        // if shrink races with scheduleBulkToRings.
        taskSet.wait();
      });

      // Wait for the bulk scheduler to start before resizing.
      while (!schedulerStarted.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      // Strictly increasing resize pattern so every iteration crosses the
      // n > numRings_ threshold and triggers a real ring reallocation.
      for (int i = 0; i < 20; ++i) {
        pool.resize(8 + i * 2);
      }

      done.store(true, std::memory_order_relaxed);
      bulkScheduler.join();
    } // pool destructor drains all outstanding ring + central-queue work

    EXPECT_GT(scheduled.load(), 0);
    EXPECT_EQ(count.load(), scheduled.load());
  }
}

namespace {
using dispenso::detail::ForkJoinAccess;

struct ForkJoinCount {
  std::vector<std::atomic<int>> runs;
  std::atomic<int> outsiders{0};
  dispenso::ThreadPool* pool = nullptr;
  size_t numOwners = 0;
  explicit ForkJoinCount(size_t n) : runs(n) {}
};

void countSlot(void* ctx, size_t slot) {
  auto& c = *static_cast<ForkJoinCount*>(ctx);
  c.runs[slot].fetch_add(1, std::memory_order_relaxed);
  int32_t ring = dispenso::detail::PerPoolPerThreadInfo::ringIndex(c.pool);
  if (ring >= 0 && static_cast<size_t>(ring) >= c.numOwners) {
    c.outsiders.fetch_add(1, std::memory_order_relaxed);
  }
}
} // namespace

TEST(ThreadPool, ForkJoinRunsEverySlotOnce) {
  for (size_t poolSize : {1, 3, 16}) {
    dispenso::ThreadPool pool(poolSize);
    for (size_t numSlots : {2, 5, 16, 17, 64, 65, 200, 257, 512, 4097, 70000}) {
      for (size_t numOwners : {size_t{1}, size_t{2}, poolSize + 1, numSlots}) {
        if (numOwners > numSlots) {
          continue;
        }
        for (int rep = 0; rep < (numSlots > 1000 ? 3 : 20); ++rep) {
          ForkJoinCount c(numSlots);
          c.pool = &pool;
          c.numOwners = numOwners;
          ASSERT_TRUE(
              ForkJoinAccess::tryForkJoin(pool, numSlots, numOwners, numOwners - 1, countSlot, &c));
          for (size_t i = 0; i < numSlots; ++i) {
            ASSERT_EQ(c.runs[i].load(), 1) << "slot " << i << " of " << numSlots;
          }
          // Pool threads outside the owner set never take part.
          EXPECT_EQ(c.outsiders.load(), 0);
        }
      }
    }
  }
}

TEST(ThreadPool, ForkJoinRejectsUnsupportedJobs) {
  dispenso::ThreadPool pool(4);
  ForkJoinCount c(1024);
  c.pool = &pool;
  EXPECT_FALSE(ForkJoinAccess::tryForkJoin(pool, 1, 1, 0, countSlot, &c));
  EXPECT_FALSE(ForkJoinAccess::tryForkJoin(pool, size_t{1} << 24, 4, 0, countSlot, &c));
  EXPECT_FALSE(ForkJoinAccess::tryForkJoin(pool, 8, 0, 0, countSlot, &c));
  EXPECT_FALSE(ForkJoinAccess::tryForkJoin(pool, 8, 9, 0, countSlot, &c));
  EXPECT_FALSE(ForkJoinAccess::tryForkJoin(pool, 8, 4, 4, countSlot, &c));
  for (auto& r : c.runs) {
    EXPECT_EQ(r.load(), 0);
  }
}

// A job opened from inside another job runs in another job entry while one is free; every
// accepted nested job runs each of its slots exactly once.
TEST(ThreadPool, ForkJoinNestedJobsRunInOtherSlots) {
  dispenso::ThreadPool pool(4);
  struct Ctx {
    dispenso::ThreadPool* pool;
    std::atomic<int> nestedAccepted{0};
    std::atomic<int> nestedSlotsRun{0};
    std::atomic<int> ran{0};
  } ctx{&pool};
  auto run = [](void* p, size_t) {
    auto& c = *static_cast<Ctx*>(p);
    c.ran.fetch_add(1, std::memory_order_relaxed);
    auto count = [](void* q, size_t) {
      static_cast<Ctx*>(q)->nestedSlotsRun.fetch_add(1, std::memory_order_relaxed);
    };
    if (ForkJoinAccess::tryForkJoin(*c.pool, 3, 3, 0, count, &c)) {
      c.nestedAccepted.fetch_add(1, std::memory_order_relaxed);
    }
  };
  for (int rep = 0; rep < 50; ++rep) {
    ctx.ran.store(0);
    ctx.nestedAccepted.store(0);
    ctx.nestedSlotsRun.store(0);
    ASSERT_TRUE(ForkJoinAccess::tryForkJoin(pool, 5, 5, 4, run, &ctx));
    EXPECT_EQ(ctx.ran.load(), 5);
    EXPECT_GE(ctx.nestedAccepted.load(), 1);
    EXPECT_EQ(ctx.nestedSlotsRun.load(), 3 * ctx.nestedAccepted.load());
  }
}

namespace {
struct CountingJob : dispenso::detail::JobDescriptor {
  explicit CountingJob(size_t n) : JobDescriptor{&runSlot}, runs(n) {}
  std::vector<std::atomic<int>> runs;
  std::atomic<size_t> badCount{0};

  static void runSlot(JobDescriptor& d, size_t slot, size_t numSlots) {
    auto& j = static_cast<CountingJob&>(d);
    if (numSlots != j.runs.size()) {
      j.badCount.fetch_add(1, std::memory_order_relaxed);
    }
    j.runs[slot].fetch_add(1, std::memory_order_relaxed);
  }
};
} // namespace

TEST(ThreadPool, ForkJoinTypedDescriptorRunsEverySlotOnce) {
  using dispenso::detail::JobOwnership;
  for (size_t poolSize : {1, 3, 16}) {
    dispenso::ThreadPool pool(poolSize);
    for (JobOwnership ownership : {JobOwnership::kOwned, JobOwnership::kShared}) {
      for (size_t numSlots : {2, 17, 64, 257, 4097}) {
        size_t numOwners = std::min(numSlots, poolSize + 1);
        for (int rep = 0; rep < 10; ++rep) {
          CountingJob job(numSlots);
          ASSERT_TRUE(
              ForkJoinAccess::runJob(pool, job, numSlots, numOwners, numOwners - 1, ownership));
          EXPECT_EQ(job.badCount.load(), 0u);
          for (size_t i = 0; i < numSlots; ++i) {
            ASSERT_EQ(job.runs[i].load(), 1) << "slot " << i << " of " << numSlots;
          }
        }
      }
    }
  }
}

// With every job entry held, another job is refused (the caller dispatches another way); once a
// slot frees, it is accepted again.
TEST(ThreadPool, ForkJoinAllSlotsBusyIsRejected) {
  dispenso::ThreadPool pool(8);
  struct Hold {
    std::atomic<int> started{0};
    std::atomic<bool> release{false};
  } hold;
  auto block = [](void* p, size_t slot) {
    auto& h = *static_cast<Hold*>(p);
    if (slot == 0) {
      h.started.fetch_add(1, std::memory_order_acq_rel);
      while (!h.release.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }
  };
  // Outside threads each hold a job entry with a job whose caller slot blocks.
  constexpr int kSlots = static_cast<int>(ForkJoinAccess::kJobEntries);
  std::vector<std::thread> holders;
  for (int i = 0; i < kSlots; ++i) {
    holders.emplace_back([&]() { ForkJoinAccess::tryForkJoin(pool, 2, 1, 0, block, &hold); });
  }
  while (hold.started.load(std::memory_order_acquire) < kSlots) {
    std::this_thread::yield();
  }
  std::atomic<int> ran{0};
  auto count = [](void* p, size_t) {
    static_cast<std::atomic<int>*>(p)->fetch_add(1, std::memory_order_relaxed);
  };
  EXPECT_FALSE(ForkJoinAccess::tryForkJoin(pool, 4, 4, 3, count, &ran));
  EXPECT_EQ(ran.load(), 0);
  hold.release.store(true, std::memory_order_release);
  for (auto& t : holders) {
    t.join();
  }
  EXPECT_TRUE(ForkJoinAccess::tryForkJoin(pool, 4, 4, 3, count, &ran));
  EXPECT_EQ(ran.load(), 4);
}

#if defined(__cpp_exceptions)
TEST(ThreadPool, ForkJoinRethrowsAfterAllSlotsRun) {
  dispenso::ThreadPool pool(4);
  struct Ctx {
    std::atomic<int> ran{0};
  } ctx;
  auto run = [](void* p, size_t slot) {
    static_cast<Ctx*>(p)->ran.fetch_add(1, std::memory_order_relaxed);
    if (slot % 3 == 0) {
      throw std::runtime_error("slot failed");
    }
  };
  EXPECT_THROW(ForkJoinAccess::tryForkJoin(pool, 30, 5, 4, run, &ctx), std::runtime_error);
  EXPECT_EQ(ctx.ran.load(), 30);
  // The pool accepts another job after a failed one.
  ctx.ran.store(0);
  auto ok = [](void* p, size_t) { static_cast<Ctx*>(p)->ran.fetch_add(1); };
  EXPECT_TRUE(ForkJoinAccess::tryForkJoin(pool, 30, 5, 4, ok, &ctx));
  EXPECT_EQ(ctx.ran.load(), 30);
}
#endif // __cpp_exceptions

// A slot that blocks (without stealing) on another pool task finishes once a free pool thread runs
// that task. The job has two slots and the pool two threads, so whichever thread blocks in slot 0,
// a pool thread is left to run the task. (With no free thread this would deadlock: a waiting
// caller runs only its own job, see docs/blocking_and_deadlock.md.)
TEST(ThreadPool, ForkJoinSlotBlockedOnPoolTaskRunsOnAFreeThread) {
  dispenso::ThreadPool pool(2);
  struct Ctx {
    dispenso::ThreadPool* pool;
    std::atomic<bool> released{false};
    std::atomic<bool> timedOut{false};
  };
  for (int rep = 0; rep < 200; ++rep) {
    Ctx ctx{&pool};
    auto run = [](void* p, size_t slot) {
      auto& c = *static_cast<Ctx*>(p);
      if (slot != 0) {
        return;
      }
      auto* released = &c.released;
      c.pool->schedule(
          [released]() { released->store(true, std::memory_order_release); },
          dispenso::ForceQueuingTag());
      auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!c.released.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() > deadline) {
          c.timedOut.store(true);
          return;
        }
      }
    };
    ASSERT_TRUE(ForkJoinAccess::tryForkJoin(pool, 2, 2, 1, run, &ctx));
    // The releasing task may still be queued if the slot timed out; let it run before ctx goes.
    while (!ctx.released.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    ASSERT_FALSE(ctx.timedOut.load()) << "blocked slot was never released, rep " << rep;
  }
}

// Bursts of tasks scheduled from outside the pool onto mostly idle threads, waited for without
// helping, so only the pool's threads can run them. However the threads go to sleep around the
// bursts, a queued task must not sit until a sleeping thread's wait times out: either the producer
// wakes someone, or a thread on its way to sleep sees the task. The test sets the backstop to 2 s,
// so a stranded task waits at least that long, and allows 500 ms, which covers the scheduling
// delays of a small loaded VM (CI macOS runners reached 74-116 ms against the default 100 ms).
TEST(ThreadPool, BurstsFromOutsideNeverWaitForASleepTimeout) {
  constexpr int kThreads = 7;
  constexpr int kBurst = 14;
  constexpr int kFrames = 1500;
  const auto kWork = std::chrono::microseconds(100);
  const auto kBound = std::chrono::milliseconds(500);
  dispenso::ThreadPool pool(kThreads);
  pool.setSignalingWake(true, std::chrono::seconds(2));
  std::chrono::steady_clock::duration worst{0};
  for (int f = 0; f < kFrames; ++f) {
    std::atomic<int> done(0);
    std::atomic<int64_t> latestNs(0);
    const auto t0 = std::chrono::steady_clock::now();
    {
      dispenso::ConcurrentTaskSet tasks(pool);
      for (int i = 0; i < kBurst; ++i) {
        tasks.schedule([&]() {
          const auto start = std::chrono::steady_clock::now();
          const int64_t d =
              std::chrono::duration_cast<std::chrono::nanoseconds>(start - t0).count();
          int64_t m = latestNs.load(std::memory_order_relaxed);
          while (d > m && !latestNs.compare_exchange_weak(m, d, std::memory_order_relaxed)) {
          }
          while (std::chrono::steady_clock::now() - start < kWork) {
          }
          done.fetch_add(1, std::memory_order_release);
        });
      }
      // Wait without running anything ourselves.
      while (done.load(std::memory_order_acquire) < kBurst) {
        std::this_thread::yield();
      }
      tasks.wait();
    }
    worst = std::max<std::chrono::steady_clock::duration>(
        worst, std::chrono::nanoseconds(latestNs.load(std::memory_order_relaxed)));
    if (worst > kBound) {
      break;
    }
    // A short gap, as between frames.
    const auto gapEnd = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
    while (std::chrono::steady_clock::now() < gapEnd) {
    }
  }
  EXPECT_LT(worst, kBound) << "a task waited "
                           << std::chrono::duration_cast<std::chrono::microseconds>(worst).count()
                           << " us to start";
}

#if defined(__linux__)
// Pool threads run only on CPUs the process may use, so taskset and cgroup limits hold (the pool
// places its threads itself on machines with several NUMA nodes). Restricts this process to half
// of its CPUs, taken from both ends so the set spans NUMA nodes where there are several.
TEST(ThreadPool, ThreadsStayWithinTheProcessAffinity) {
  cpu_set_t original;
  CPU_ZERO(&original);
  ASSERT_EQ(sched_getaffinity(0, sizeof(original), &original), 0);
  std::vector<int> cpus;
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (CPU_ISSET(c, &original)) {
      cpus.push_back(c);
    }
  }
  if (cpus.size() < 4) {
    GTEST_SKIP() << "needs at least 4 CPUs";
  }
  cpu_set_t restricted;
  CPU_ZERO(&restricted);
  for (size_t i = 0; i < cpus.size() / 4; ++i) {
    CPU_SET(cpus[i], &restricted);
    CPU_SET(cpus[cpus.size() - 1 - i], &restricted);
  }
  ASSERT_EQ(sched_setaffinity(0, sizeof(restricted), &restricted), 0);
  std::atomic<int> outside(0);
  {
    dispenso::ThreadPool pool(cpus.size());
    dispenso::TaskSet tasks(pool);
    for (int i = 0; i < 20000; ++i) {
      tasks.schedule([&outside, &restricted]() {
        if (!CPU_ISSET(sched_getcpu(), &restricted)) {
          outside.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    tasks.wait();
  }
  sched_setaffinity(0, sizeof(original), &original);
  EXPECT_EQ(outside.load(), 0);
}
#endif // __linux__

#if defined(__cpp_exceptions)
// A generator that throws in the middle of a chunk of the pool's queue (chunks of 24 on 16
// threads): the tasks made before the throw run, none leaks, and the pool keeps working.
TEST(ThreadPool, BulkGeneratorThrowsMidChunk) {
  auto alive = std::make_shared<int>(0);
  std::atomic<size_t> made(0);
  std::atomic<size_t> ran(0);
  {
    dispenso::ThreadPool pool(16);
    for (size_t throwAt = 1; throwAt < 24; ++throwAt) {
      EXPECT_THROW(
          pool.scheduleBulk(
              24,
              [&](size_t i) {
                if (i == throwAt) {
                  throw std::runtime_error("generator");
                }
                made.fetch_add(1);
                return [&ran, alive]() { ran.fetch_add(1); };
              }),
          std::runtime_error);
      std::atomic<size_t> after(0);
      pool.scheduleBulk(50, [&](size_t) { return [&after]() { after.fetch_add(1); }; });
      while (after.load() < 50) {
        std::this_thread::yield();
      }
    }
  }
  EXPECT_EQ(ran.load(), made.load());
  EXPECT_EQ(alive.use_count(), 1);
}
#endif // __cpp_exceptions

// A bulk schedule to the central queue wakes threads that are asleep, wherever they are. With the
// first half of a 16-thread pool busy and the second half asleep, a bulk of more tasks than the
// direct-wake threshold used to target the busy, low-index threads and leave the sleepers asleep
// until the wait's backstop (here 10 s) timed out.
TEST(ThreadPool, BulkWakeReachesSleepersBehindBusyThreads) {
  using namespace std::chrono_literals;
  // The flags outlive the pool: its destructor waits for the tasks still reading them.
  std::atomic<int> started(0);
  std::atomic<int> exited(0);
  std::atomic<bool> releaseSecond(false);
  std::atomic<bool> releaseAll(false);
  dispenso::ThreadPool pool(16);
  pool.setSignalingWake(true, 10s);
  // Occupy every thread once, then let the second half go idle and fall asleep.
  pool.scheduleBulk(16, [&](size_t) {
    return [&]() {
      const int32_t ring = dispenso::detail::PerPoolPerThreadInfo::ringIndex(&pool);
      started.fetch_add(1);
      while (!(ring >= 8 ? releaseSecond.load() : releaseAll.load())) {
        std::this_thread::sleep_for(1ms);
      }
      exited.fetch_add(1);
    };
  });
  const auto warm = std::chrono::steady_clock::now() + 5s;
  while (started.load() != 16 && std::chrono::steady_clock::now() < warm) {
    std::this_thread::sleep_for(1ms);
  }
  if (started.load() != 16) {
    releaseSecond = releaseAll = true;
    GTEST_SKIP() << "the warm-up did not reach every thread";
  }
  releaseSecond = true;
  while (exited.load() != 8) {
    std::this_thread::sleep_for(1ms);
  }
  std::this_thread::sleep_for(150ms); // long enough for the idle threads to park
  for (int batch : {5, 8}) {
    std::atomic<int> ran(0);
    const auto start = std::chrono::steady_clock::now();
    pool.scheduleBulk(
        static_cast<size_t>(batch), [&](size_t) { return [&ran]() { ran.fetch_add(1); }; });
    while (ran.load() != batch && std::chrono::steady_clock::now() - start < 9s) {
      std::this_thread::sleep_for(1ms);
    }
    EXPECT_EQ(ran.load(), batch);
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s) << "batch " << batch;
    std::this_thread::sleep_for(150ms);
  }
  releaseAll = true;
}

namespace {
// Holds a thread at block() until go is set.
struct ResizeGate {
  std::atomic<bool> entered{false};
  std::atomic<bool> go{false};
  void block() {
    entered.store(true);
    while (!go.load()) {
      std::this_thread::yield();
    }
  }
  void waitEntered() {
    while (!entered.load()) {
      std::this_thread::yield();
    }
  }
};

// A task whose first move waits at the gate: its schedule is past the pool's size check and has not
// queued it yet.
struct GatedMoveTask {
  GatedMoveTask(ResizeGate& g, std::atomic<int>& r) : gate(&g), ran(&r) {}
  GatedMoveTask(GatedMoveTask&& o) : gate(nullptr), ran(o.ran) {
    if (o.gate != nullptr) {
      o.gate->block();
    }
  }
  void operator()() const {
    ran->fetch_add(1);
  }
  ResizeGate* gate;
  std::atomic<int>* ran;
};

bool eventually(const std::atomic<int>& v, int want) {
  auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (v.load() != want && std::chrono::steady_clock::now() < until) {
    std::this_thread::yield();
  }
  return v.load() == want;
}
} // namespace

// A task scheduled while the pool is resized to zero threads still runs, without another resize.
TEST(ThreadPool, ScheduleRacingResizeToZeroRuns) {
  dispenso::ThreadPool pool(4);
  ResizeGate gate;
  std::atomic<int> ran(0);
  std::thread submitter(
      [&]() { pool.schedule(GatedMoveTask(gate, ran), dispenso::ForceQueuingTag()); });
  gate.waitEntered();
  pool.resize(0);
  gate.go.store(true);
  submitter.join();
  EXPECT_TRUE(eventually(ran, 1));
}

// Tasks bulk-scheduled while the pool shrinks all run, and the set's wait finds them.
TEST(ThreadPool, BulkScheduleRacingShrinkRuns) {
  dispenso::ThreadPool pool(4);
  ResizeGate gate;
  std::atomic<int> ran(0);
  dispenso::TaskSet tasks(pool);
  std::thread submitter([&]() {
    tasks.scheduleBulk(4, [&](size_t i) {
      if (i == 3) {
        gate.block();
      }
      return [&ran]() { ran.fetch_add(1); };
    });
  });
  gate.waitEntered();
  pool.resize(1);
  gate.go.store(true);
  submitter.join();
  tasks.wait();
  EXPECT_EQ(ran.load(), 4);
}

// Bulk schedules racing resizes between 4 threads and 1 all run.
TEST(ThreadPool, BulkSchedulesRacingResizesAllRun) {
  dispenso::ThreadPool pool(4);
  std::atomic<bool> stop(false);
  std::atomic<int64_t> ran(0);
  int64_t scheduled = 0;
  std::thread submitter([&]() {
    dispenso::TaskSet tasks(pool);
    while (!stop.load()) {
      tasks.scheduleBulk(4, [&ran](size_t) { return [&ran]() { ran.fetch_add(1); }; });
      scheduled += 4;
    }
    tasks.wait();
  });
  for (int i = 0; i < 200; ++i) {
    pool.resize(i % 2 ? 4 : 1);
  }
  stop.store(true);
  submitter.join();
  EXPECT_EQ(ran.load(), scheduled);
}

// Fork-join loops keep running while the pool is resized under them: a job that opened with more
// owners than the pool now has threads, or fewer, still runs every index exactly once (owners
// that are gone have their slots taken over; new threads past the job's owners stay out of it).
TEST(ThreadPool, ForkJoinLoopsAcrossResizes) {
  constexpr size_t kN = 4096;
  constexpr int kCallers = 3;
  dispenso::ThreadPool pool(8);
  std::atomic<bool> stop(false);
  std::atomic<int> wrong(0);
  std::atomic<int> loops(0);
  std::vector<std::thread> callers;
  for (int c = 0; c < kCallers; ++c) {
    callers.emplace_back([&, c]() {
      std::vector<std::atomic<int>> runs(kN);
      dispenso::ParForOptions options;
      options.defaultChunking =
          c % 2 == 0 ? dispenso::ParForChunking::kStatic : dispenso::ParForChunking::kAdaptive;
      while (!stop.load(std::memory_order_acquire)) {
        for (auto& r : runs) {
          r.store(0, std::memory_order_relaxed);
        }
        dispenso::TaskSet tasks(pool);
        dispenso::parallel_for(
            tasks, size_t{0}, kN, [&runs](size_t i) { runs[i].fetch_add(1); }, options);
        for (auto& r : runs) {
          if (r.load(std::memory_order_relaxed) != 1) {
            wrong.fetch_add(1);
            break;
          }
        }
        loops.fetch_add(1);
      }
    });
  }
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  size_t sizes[] = {2, 16, 1, 12, 4, 32, 8};
  for (size_t i = 0; std::chrono::steady_clock::now() < until; ++i) {
    pool.resize(static_cast<dispenso::ssize_t>(sizes[i % (sizeof(sizes) / sizeof(sizes[0]))]));
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  stop.store(true, std::memory_order_release);
  for (auto& t : callers) {
    t.join();
  }
  EXPECT_EQ(wrong.load(), 0);
  EXPECT_GT(loops.load(), kCallers);
}
