/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A task set's scheduled and finished counts only grow, and wrap after 2^32 tasks on 32-bit
// targets. These tests start the counts just below the wrap (through a test hook) and check that
// waits, inline decisions and futures still see the right amount of outstanding work as the counts
// cross it, on every target.

#include <dispenso/future.h>
#include <dispenso/parallel_for.h>
#include <dispenso/task_set.h>

#include <atomic>
#include <cstddef>
#include <limits>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

constexpr size_t kNearWrap = std::numeric_limits<size_t>::max() - 50;

class WrapTaskSet : public dispenso::TaskSet {
 public:
  explicit WrapTaskSet(dispenso::ThreadPool& pool) : TaskSet(pool) {
    startCountsAtForTesting(kNearWrap);
  }
};

class WrapConcurrentTaskSet : public dispenso::ConcurrentTaskSet {
 public:
  explicit WrapConcurrentTaskSet(dispenso::ThreadPool& pool) : ConcurrentTaskSet(pool) {
    startCountsAtForTesting(kNearWrap);
  }
};

// Rounds of tasks, each followed by a wait that must see every task of the round done. The first
// rounds cross the wrap; each round schedules more than the load factor, so producers also decide
// whether to run inline from counts on both sides of it.
template <typename Set>
void roundsAcrossWrap(Set& tasks) {
  std::atomic<int> ran{0};
  int expected = 0;
  for (int round = 0; round < 20; ++round) {
    const int n = 7 + 13 * round;
    for (int i = 0; i < n; ++i) {
      tasks.schedule([&ran]() {
        std::this_thread::yield();
        ran.fetch_add(1, std::memory_order_relaxed);
      });
    }
    expected += n;
    tasks.wait();
    ASSERT_EQ(ran.load(std::memory_order_relaxed), expected) << "round " << round;
  }
}

TEST(TaskSetCountWrap, TaskSetRounds) {
  dispenso::ThreadPool pool(4);
  WrapTaskSet tasks(pool);
  roundsAcrossWrap(tasks);
}

TEST(TaskSetCountWrap, ConcurrentTaskSetRounds) {
  dispenso::ThreadPool pool(4);
  WrapConcurrentTaskSet tasks(pool);
  roundsAcrossWrap(tasks);
}

TEST(TaskSetCountWrap, ConcurrentProducersAndNestedPushes) {
  dispenso::ThreadPool pool(4);
  WrapConcurrentTaskSet tasks(pool);
  constexpr int kProducers = 4;
  constexpr int kPerProducer = 200;
  std::atomic<int> ran{0};
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&]() {
      for (int i = 0; i < kPerProducer; ++i) {
        // Each task pushes one more from inside the set (onto its thread's deque).
        tasks.schedule([&]() {
          tasks.schedule([&ran]() { ran.fetch_add(1, std::memory_order_relaxed); });
          ran.fetch_add(1, std::memory_order_relaxed);
        });
      }
    });
  }
  for (auto& t : producers) {
    t.join();
  }
  tasks.wait();
  EXPECT_EQ(ran.load(std::memory_order_relaxed), 2 * kProducers * kPerProducer);
}

TEST(TaskSetCountWrap, BulkAndParallelFor) {
  dispenso::ThreadPool pool(4);
  WrapTaskSet tasks(pool);
  for (int round = 0; round < 4; ++round) {
    std::vector<int> hit(1000, 0);
    dispenso::parallel_for(
        tasks,
        dispenso::makeChunkedRange(size_t{0}, hit.size(), size_t{7}),
        [&hit](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            ++hit[i];
          }
        });
    tasks.wait();
    for (int h : hit) {
      ASSERT_EQ(h, 1);
    }
  }
}

TEST(TaskSetCountWrap, FuturesCountOnTheSet) {
  dispenso::ThreadPool pool(4);
  WrapTaskSet set(pool);
  dispenso::TaskSet& tasks = set;
  std::vector<dispenso::Future<int>> futures;
  for (int i = 0; i < 120; ++i) {
    futures.emplace_back([i]() { return i; }, tasks);
  }
  tasks.wait();
  for (int i = 0; i < 120; ++i) {
    ASSERT_TRUE(futures[static_cast<size_t>(i)].is_ready());
    EXPECT_EQ(futures[static_cast<size_t>(i)].get(), i);
  }
}

} // namespace
