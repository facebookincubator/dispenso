/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <atomic>
#include <chrono>
#include <future>
#include <limits>
#include <list>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <dispenso/concurrent_vector.h>
#include <dispenso/parallel_for.h>
#include <dispenso/task_set.h>
#include <gtest/gtest.h>

TEST(ChunkedFor, SimpleLoopSmallRangeAtLargeValues) {
  std::atomic<uint64_t> numCalls(0);

  dispenso::ThreadPool pool(6);
  dispenso::TaskSet tasks(pool);

  dispenso::parallel_for(
      tasks,
      dispenso::makeChunkedRange(
          std::numeric_limits<uint64_t>::max() / 2 - 100,
          std::numeric_limits<uint64_t>::max() / 2 + 1000,
          dispenso::ParForChunking::kAdaptive),
      [&numCalls](auto ystart, auto yend) {
        numCalls.fetch_add(yend - ystart, std::memory_order_relaxed);
      });

  EXPECT_EQ(numCalls.load(std::memory_order_relaxed), 1100);
}

TEST(ChunkedFor, SimpleLoopSmallRange) {
  std::atomic<int> numCalls(0);

  dispenso::ThreadPool pool(6);
  dispenso::TaskSet tasks(pool);

  dispenso::parallel_for(
      tasks,
      dispenso::makeChunkedRange(
          std::numeric_limits<int16_t>::min(),
          std::numeric_limits<int16_t>::max(),
          dispenso::ParForChunking::kAdaptive),
      [&numCalls](auto ystart, auto yend) {
        numCalls.fetch_add(yend - ystart, std::memory_order_relaxed);
      });

  EXPECT_EQ(numCalls.load(std::memory_order_relaxed), (1 << 16) - 1);
}

TEST(ChunkedFor, LoopSmallRangeWithState) {
  std::atomic<int> numCalls(0);

  dispenso::ThreadPool pool(6);
  dispenso::TaskSet tasks(pool);

  std::vector<int> state;

  dispenso::parallel_for(
      tasks,
      state,
      []() { return 0; },
      dispenso::makeChunkedRange(
          std::numeric_limits<int16_t>::min(),
          std::numeric_limits<int16_t>::max(),
          dispenso::ParForChunking::kAdaptive),
      [&numCalls](auto& s, auto ystart, auto yend) {
        numCalls.fetch_add(yend - ystart, std::memory_order_relaxed);
        s += (yend - ystart);
      });

  EXPECT_EQ(numCalls.load(std::memory_order_relaxed), (1 << 16) - 1);
  int total = 0;
  for (int s : state) {
    total += s;
  }
  EXPECT_EQ(total, (1 << 16) - 1);
}

TEST(ChunkedFor, SimpleLoopSmallRangeExternalWait) {
  std::atomic<int> numCalls(0);

  dispenso::ThreadPool pool(6);
  dispenso::TaskSet tasks(pool);

  dispenso::ParForOptions options;
  options.wait = false;

  dispenso::parallel_for(
      tasks,
      dispenso::makeChunkedRange(
          std::numeric_limits<int16_t>::min(),
          std::numeric_limits<int16_t>::max(),
          dispenso::ParForChunking::kAdaptive),
      [&numCalls](auto ystart, auto yend) {
        numCalls.fetch_add(yend - ystart, std::memory_order_relaxed);
      },
      options);
  tasks.wait();

  EXPECT_EQ(numCalls.load(std::memory_order_relaxed), (1 << 16) - 1);
}

TEST(ChunkedFor, LoopSmallRangeWithStateWithExternalWait) {
  std::atomic<int> numCalls(0);

  dispenso::ThreadPool pool(6);
  dispenso::TaskSet tasks(pool);

  std::vector<int> state;
  dispenso::ParForOptions options;
  options.wait = false;

  dispenso::parallel_for(
      tasks,
      state,
      []() { return 0; },
      dispenso::makeChunkedRange(
          std::numeric_limits<int16_t>::min(),
          std::numeric_limits<int16_t>::max(),
          dispenso::ParForChunking::kAdaptive),
      [&numCalls](auto& s, auto ystart, auto yend) {
        numCalls.fetch_add(yend - ystart, std::memory_order_relaxed);
        s += (yend - ystart);
      },
      options);

  tasks.wait();

  EXPECT_EQ(numCalls.load(std::memory_order_relaxed), (1 << 16) - 1);
  int total = 0;
  for (int s : state) {
    total += s;
  }
  EXPECT_EQ(total, (1 << 16) - 1);
}

static void minChunkSize(dispenso::ParForChunking choice, int start, int end, int minSize) {
  dispenso::ConcurrentVector<std::pair<int, int>> ranges;

  dispenso::ThreadPool pool(16);
  dispenso::TaskSet tasks(pool);

  dispenso::ParForOptions options;
  options.minItemsPerChunk = minSize;

  dispenso::parallel_for(
      tasks,
      dispenso::makeChunkedRange(start, end, choice),
      [&ranges](int ystart, int yend) { ranges.push_back({ystart, yend}); },
      options);

  EXPECT_GE(ranges.size(), 1);

  // For kStatic, minItemsPerChunk is a hard floor on chunk size (only the last
  // chunk may be smaller).
  // For kAdaptive, it is a soft hint: up to numWorkers "last per worker" chunks
  // may fall below minSize due to steal-induced remainders. We bound the count
  // by the worker count (pool size + caller = 17 in this test).
  if (choice == dispenso::ParForChunking::kStatic) {
    for (auto& r : ranges) {
      if (r.second != end) {
        EXPECT_LE(minSize, r.second - r.first);
      }
    }
  } else {
    constexpr size_t kMaxWorkers = 17; // pool(16) + caller
    size_t belowMin = 0;
    for (auto& r : ranges) {
      if ((r.second - r.first) < minSize) {
        ++belowMin;
      }
    }
    EXPECT_LE(belowMin, kMaxWorkers)
        << "Too many sub-minSize chunks for kAdaptive (worker count = " << kMaxWorkers << ")";
  }
}

TEST(ChunkedFor, MinChunkSizeLoopAuto) {
  minChunkSize(dispenso::ParForChunking::kAdaptive, 0, 1000000, 200);
  minChunkSize(dispenso::ParForChunking::kAdaptive, 0, 100, 200);
  minChunkSize(dispenso::ParForChunking::kAdaptive, 10000, 10020, 200);
  minChunkSize(dispenso::ParForChunking::kAdaptive, 1000000, 10000000, 20000);
  minChunkSize(dispenso::ParForChunking::kAdaptive, -10000000, -1000000, 20000);
}

TEST(ChunkedFor, MinChunkSizeLoopStatic) {
  minChunkSize(dispenso::ParForChunking::kStatic, 0, 1000000, 200);
  minChunkSize(dispenso::ParForChunking::kStatic, 0, 100, 200);
  minChunkSize(dispenso::ParForChunking::kStatic, 10000, 10020, 200);
  minChunkSize(dispenso::ParForChunking::kStatic, 1000000, 10000000, 20000);
  minChunkSize(dispenso::ParForChunking::kStatic, -10000000, -1000000, 20000);
}

template <typename StateContainer>
void loopWithStateImplReuseState() {
  int w = 1024;
  int h = 1024;
  std::vector<int> image(static_cast<size_t>(w * h), 7);

  StateContainer state;

  dispenso::ParForOptions options;
  options.reuseExistingState = true;

  for (size_t i = 0; i < 3; ++i) {
    dispenso::parallel_for(
        state,
        []() { return int64_t{0}; },
        dispenso::makeChunkedRange(0, h, 16),
        [w, &image](int64_t& sum, int ystart, int yend) {
          EXPECT_EQ(yend - ystart, 16);
          int64_t s = 0;
          for (int y = ystart; y < yend; ++y) {
            int* row = image.data() + y * w;
            for (int i = 0; i < w; ++i) {
              s += row[i];
            }
          }
          sum += s;
        },
        options);
  }

  int64_t sum = 0;
  for (int64_t s : state) {
    sum += s;
  }

  EXPECT_EQ(sum, 3 * w * h * 7);
}

TEST(ChunkedFor, LoopWithDequeStateReuse) {
  loopWithStateImplReuseState<std::deque<int64_t>>();
}
TEST(ChunkedFor, LoopWithVectorStateReuse) {
  loopWithStateImplReuseState<std::vector<int64_t>>();
}
TEST(ChunkedFor, LoopWithListStateReuse) {
  loopWithStateImplReuseState<std::list<int64_t>>();
}

// Regression test: nested TaskSet + parallel_for with ring scheduling.
// TaskSet::wait() must drain per-thread rings, not just the central queue.
// Without the fix, scheduleBulkToRings puts work into rings but wait()
// only checks the central queue — all workers block in wait() while ring
// tasks are stranded, causing deadlock.
TEST(ChunkedFor, NestedTaskSetParallelForRingDeadlock) {
  constexpr int kThreads = 8;
  constexpr int kInnerSize = kThreads;

  auto future = std::async(std::launch::async, [=]() {
    dispenso::ThreadPool pool(kThreads);
    dispenso::ConcurrentTaskSet outerSet(pool);

    std::atomic<int> completed{0};

    for (int t = 0; t < kThreads; ++t) {
      outerSet.schedule([&pool, &completed, kInnerSize]() {
        dispenso::ConcurrentTaskSet innerSet(pool);
        std::atomic<int> innerCount{0};

        dispenso::parallel_for(
            innerSet,
            dispenso::makeChunkedRange(0, kInnerSize, dispenso::ParForChunking::kStatic),
            [&innerCount](int i, int end) {
              for (; i < end; ++i) {
                innerCount.fetch_add(1, std::memory_order_relaxed);
              }
            });

        innerSet.wait();
        EXPECT_EQ(innerCount.load(), kInnerSize);
        completed.fetch_add(1, std::memory_order_relaxed);
      });
    }

    outerSet.wait();
    EXPECT_EQ(completed.load(), kThreads);
  });

  auto waitStatus = future.wait_for(std::chrono::seconds(10));
  EXPECT_EQ(waitStatus, std::future_status::ready)
      << "Deadlock: TaskSet::wait() does not drain per-thread rings";
}
