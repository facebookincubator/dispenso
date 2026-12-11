/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// ConcurrentTaskSet tasks that schedule more tasks into their own set from pool threads (recursive
// spawning), which goes through the set's work-stealing deques.

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include <dispenso/task_set.h>

#include <gtest/gtest.h>

namespace {
void spawnTree(dispenso::ConcurrentTaskSet& tasks, std::atomic<int64_t>& nodes, int depth) {
  nodes.fetch_add(1, std::memory_order_relaxed);
  if (depth == 0) {
    return;
  }
  tasks.schedule([&tasks, &nodes, depth]() { spawnTree(tasks, nodes, depth - 1); });
  spawnTree(tasks, nodes, depth - 1);
}
} // namespace

TEST(ConcurrentTaskSetSpawn, EveryRecursiveTaskRunsOnce) {
  for (size_t threads : {size_t{1}, size_t{2}, size_t{8}, size_t{32}}) {
    dispenso::ThreadPool pool(threads);
    for (int rep = 0; rep < 5; ++rep) {
      std::atomic<int64_t> nodes(0);
      dispenso::ConcurrentTaskSet tasks(pool);
      tasks.schedule([&]() { spawnTree(tasks, nodes, 14); });
      tasks.wait();
      EXPECT_EQ(nodes.load(), (int64_t{1} << 15) - 1) << threads << " threads";
    }
  }
}

// Each task schedules the next, so the set never holds more than one task: on a pool of one thread
// only that thread and the waiter can run them.
TEST(ConcurrentTaskSetSpawn, ChainOfSingleSpawnsFinishes) {
  for (size_t threads : {size_t{1}, size_t{2}, size_t{8}}) {
    dispenso::ThreadPool pool(threads);
    for (int rep = 0; rep < 5; ++rep) {
      std::atomic<int> ran(0);
      dispenso::ConcurrentTaskSet tasks(pool);
      struct Link {
        dispenso::ConcurrentTaskSet* ts;
        std::atomic<int>* ran;
        int left;
        void operator()() const {
          ran->fetch_add(1, std::memory_order_relaxed);
          if (left > 0) {
            ts->schedule(Link{ts, ran, left - 1});
          }
        }
      };
      tasks.schedule(Link{&tasks, &ran, 9999});
      tasks.wait();
      EXPECT_EQ(ran.load(), 10000) << threads << " threads";
    }
  }
}

// A task that schedules a successor and then blocks until the successor has run: someone other
// than its thread (another pool thread, or the waiter) must take the successor.
TEST(ConcurrentTaskSetSpawn, TaskBlockedOnItsSpawnFinishes) {
  for (size_t threads : {size_t{1}, size_t{2}, size_t{8}}) {
    dispenso::ThreadPool pool(threads);
    for (int rep = 0; rep < 20; ++rep) {
      std::atomic<bool> successorRan(false);
      dispenso::ConcurrentTaskSet tasks(pool);
      tasks.schedule([&]() {
        tasks.schedule([&]() { successorRan.store(true, std::memory_order_release); });
        while (!successorRan.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
      });
      tasks.wait();
      EXPECT_TRUE(successorRan.load()) << threads << " threads";
    }
  }
}

TEST(ConcurrentTaskSetSpawn, WaitSeesEveryEffect) {
  dispenso::ThreadPool pool(8);
  std::vector<int> leaves(1 << 12, 0);
  dispenso::ConcurrentTaskSet tasks(pool);
  struct Rec {
    static void run(dispenso::ConcurrentTaskSet& ts, std::vector<int>& out, size_t b, size_t e) {
      if (e - b == 1) {
        out[b] = static_cast<int>(b) + 1; // plain write: wait() must publish it
        return;
      }
      size_t m = b + (e - b) / 2;
      ts.schedule([&ts, &out, b, m]() { run(ts, out, b, m); });
      run(ts, out, m, e);
    }
  };
  tasks.schedule([&]() { Rec::run(tasks, leaves, 0, leaves.size()); });
  tasks.wait();
  for (size_t i = 0; i < leaves.size(); ++i) {
    ASSERT_EQ(leaves[i], static_cast<int>(i) + 1);
  }
}

TEST(ConcurrentTaskSetSpawn, SetsReusedFromManyThreads) {
  dispenso::ThreadPool pool(8);
  std::vector<std::thread> threads;
  std::atomic<int> wrong(0);
  for (int t = 0; t < 6; ++t) {
    threads.emplace_back([&]() {
      for (int rep = 0; rep < 30; ++rep) {
        std::atomic<int64_t> nodes(0);
        {
          dispenso::ConcurrentTaskSet tasks(pool);
          tasks.schedule([&]() { spawnTree(tasks, nodes, 9); });
        } // the destructor waits
        if (nodes.load() != (int64_t{1} << 10) - 1) {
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

TEST(ConcurrentTaskSetSpawn, NestedSets) {
  dispenso::ThreadPool pool(8);
  std::atomic<int64_t> inner(0);
  dispenso::ConcurrentTaskSet outer(pool);
  for (int i = 0; i < 16; ++i) {
    outer.schedule([&]() {
      dispenso::ConcurrentTaskSet mine(pool);
      mine.schedule([&]() { spawnTree(mine, inner, 7); });
      mine.wait();
    });
  }
  outer.wait();
  EXPECT_EQ(inner.load(), 16 * ((int64_t{1} << 8) - 1));
}

TEST(ConcurrentTaskSetSpawn, TryWaitFinishes) {
  dispenso::ThreadPool pool(4);
  std::atomic<int64_t> nodes(0);
  dispenso::ConcurrentTaskSet tasks(pool);
  tasks.schedule([&]() { spawnTree(tasks, nodes, 12); });
  while (!tasks.tryWait(64)) {
  }
  EXPECT_EQ(nodes.load(), (int64_t{1} << 13) - 1);
}

#if defined(__cpp_exceptions)
TEST(ConcurrentTaskSetSpawn, ExceptionFromDeepTaskReachesWait) {
  dispenso::ThreadPool pool(8);
  dispenso::ConcurrentTaskSet tasks(pool);
  struct Rec {
    static void run(dispenso::ConcurrentTaskSet& ts, int depth) {
      if (depth == 0) {
        throw std::runtime_error("leaf");
      }
      ts.schedule([&ts, depth]() { run(ts, depth - 1); });
      run(ts, depth - 1);
    }
  };
  tasks.schedule([&]() { Rec::run(tasks, 8); });
  EXPECT_THROW(tasks.wait(), std::runtime_error);
}
#endif // __cpp_exceptions

TEST(ConcurrentTaskSetSpawn, CancelStopsRecursion) {
  dispenso::ThreadPool pool(8);
  std::atomic<int64_t> nodes(0);
  dispenso::ConcurrentTaskSet tasks(pool);
  struct Rec {
    static void run(dispenso::ConcurrentTaskSet& ts, std::atomic<int64_t>& n, int depth) {
      if (n.fetch_add(1, std::memory_order_relaxed) == 1000) {
        ts.cancel();
      }
      if (depth == 0 || ts.canceled()) {
        return;
      }
      ts.schedule([&ts, &n, depth]() { run(ts, n, depth - 1); });
      run(ts, n, depth - 1);
    }
  };
  tasks.schedule([&]() { Rec::run(tasks, nodes, 20); });
  EXPECT_TRUE(tasks.wait());
  // Far fewer than the 2^21 - 1 nodes of the full tree ran.
  EXPECT_LT(nodes.load(), int64_t{1} << 20);
}
