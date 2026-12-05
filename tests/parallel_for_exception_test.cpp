/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// parallel_for bodies that throw: the exception reaches the caller (or wait()) once, no element
// runs twice, and no participant still runs, or uses the loop's state, once it has. Run under
// ASan, the loops' state must also be freed (LeakSanitizer) and never read after the caller's
// frame is gone.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#include <dispenso/parallel_for.h>
#include <dispenso/task_set.h>
#include <dispenso/thread_pool.h>

#include <gtest/gtest.h>

#if defined(__cpp_exceptions)

namespace {
using dispenso::detail::ForkJoinAccess;

constexpr size_t kN = 2000;

struct Counts {
  std::vector<std::atomic<int>> runs;
  Counts() : runs(kN) {
    for (auto& r : runs) {
      r.store(0);
    }
  }
  int maxRuns() const {
    int m = 0;
    for (auto& r : runs) {
      m = std::max(m, r.load());
    }
    return m;
  }
};

void spinFor(std::chrono::microseconds d) {
  auto until = std::chrono::steady_clock::now() + d;
  while (std::chrono::steady_clock::now() < until) {
  }
}

dispenso::ChunkedRange<size_t> rangeFor(dispenso::ParForChunking chunking) {
  return dispenso::makeChunkedRange(size_t{0}, kN, chunking);
}

// Holds every fork-join job entry of pool, so loops on it take the task-based paths, until the
// returned guard is destroyed.
class SlotHold {
 public:
  explicit SlotHold(dispenso::ThreadPool& pool) {
    auto block = [](void* p, size_t slot) {
      auto& h = *static_cast<SlotHold*>(p);
      if (slot == 0) {
        h.started_.fetch_add(1, std::memory_order_acq_rel);
        while (!h.release_.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
      }
    };
    for (size_t i = 0; i < ForkJoinAccess::kJobEntries; ++i) {
      holders_.emplace_back(
          [this, &pool, block]() { ForkJoinAccess::tryForkJoin(pool, 2, 1, 0, block, this); });
    }
    while (started_.load(std::memory_order_acquire) <
           static_cast<int>(ForkJoinAccess::kJobEntries)) {
      std::this_thread::yield();
    }
  }
  ~SlotHold() {
    release_.store(true, std::memory_order_release);
    for (auto& t : holders_) {
      t.join();
    }
  }

 private:
  std::atomic<int> started_{0};
  std::atomic<bool> release_{false};
  std::vector<std::thread> holders_;
};
} // namespace

// Every element throws: workers and the caller all throw; one exception reaches the caller, after
// every participant has stopped.
TEST(ParallelForException, EveryElementThrows) {
  for (auto chunking : {dispenso::ParForChunking::kStatic, dispenso::ParForChunking::kAdaptive}) {
    dispenso::ThreadPool pool(8);
    dispenso::TaskSet tasks(pool);
    Counts counts;
    EXPECT_THROW(
        dispenso::parallel_for(
            tasks,
            rangeFor(chunking),
            [&counts](size_t b, size_t e) {
              for (size_t i = b; i < e; ++i) {
                counts.runs[i].fetch_add(1);
              }
              throw std::runtime_error("element");
            }),
        std::runtime_error);
    EXPECT_LE(counts.maxRuns(), 1);
  }
  // Explicit chunks of one element.
  dispenso::ThreadPool pool(8);
  dispenso::TaskSet tasks(pool);
  Counts counts;
  EXPECT_THROW(
      dispenso::parallel_for(
          tasks,
          dispenso::makeChunkedRange(size_t{0}, kN, size_t{1}),
          [&counts](size_t b, size_t) {
            counts.runs[b].fetch_add(1);
            throw std::runtime_error("element");
          }),
      std::runtime_error);
  EXPECT_LE(counts.maxRuns(), 1);
}

// Only the calling thread's chunks throw, while workers are still busy with theirs: the exception
// must wait for them, since they use loop state in the caller's frame.
TEST(ParallelForException, CallerChunkThrowsWhileWorkersRun) {
  for (auto chunking : {dispenso::ParForChunking::kStatic, dispenso::ParForChunking::kAdaptive}) {
    dispenso::ThreadPool pool(8);
    dispenso::TaskSet tasks(pool);
    Counts counts;
    std::atomic<bool> returned{false};
    std::atomic<int> late{0};
    const auto caller = std::this_thread::get_id();
    try {
      dispenso::parallel_for(tasks, rangeFor(chunking), [&](size_t b, size_t e) {
        if (returned.load()) {
          late.fetch_add(1);
        }
        if (std::this_thread::get_id() == caller) {
          throw std::runtime_error("caller chunk");
        }
        for (size_t i = b; i < e; ++i) {
          counts.runs[i].fetch_add(1);
          spinFor(std::chrono::microseconds(20));
        }
      });
      ADD_FAILURE() << "no exception";
    } catch (const std::runtime_error&) {
      returned.store(true);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(late.load(), 0);
    EXPECT_LE(counts.maxRuns(), 1);
  }
}

// Explicit chunks with every fork-join job entry busy take the task-based path: a shared chunk
// index in the caller's frame (one group up to 16 participants, several groups above). The caller's
// chunk throws while workers still claim chunks from that index. Workers hold their first chunk
// until the caller has taken one: on a slow machine they could otherwise claim every chunk before
// the caller claims any, and nothing would throw.
TEST(ParallelForException, CallerChunkThrowsOnTaskPath) {
  for (size_t threads : {size_t{8}, size_t{32}}) {
    dispenso::ThreadPool pool(threads);
    SlotHold hold(pool);
    dispenso::TaskSet tasks(pool);
    Counts counts;
    std::atomic<bool> returned{false};
    std::atomic<bool> callerIn{false};
    std::atomic<int> late{0};
    const auto caller = std::this_thread::get_id();
    try {
      dispenso::parallel_for(
          tasks, dispenso::makeChunkedRange(size_t{0}, kN, size_t{1}), [&](size_t b, size_t) {
            if (returned.load()) {
              late.fetch_add(1);
            }
            if (std::this_thread::get_id() == caller) {
              callerIn.store(true);
              throw std::runtime_error("caller chunk");
            }
            while (!callerIn.load()) {
              std::this_thread::yield();
            }
            counts.runs[b].fetch_add(1);
            spinFor(std::chrono::microseconds(50));
          });
      ADD_FAILURE() << "no exception, " << threads << " threads";
    } catch (const std::runtime_error&) {
      returned.store(true);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(late.load(), 0) << threads << " threads";
    EXPECT_LE(counts.maxRuns(), 1) << threads << " threads";
  }
}

// A non-blocking loop (wait = false) over explicit chunks runs on tasks; a worker whose chunk
// throws must still leave the loop, so the loop's heap state is freed (one index up to 16
// participants, a block of group indices above) and wait() rethrows.
TEST(ParallelForException, NoWaitChunkThrows) {
  for (size_t threads : {size_t{8}, size_t{32}}) {
    dispenso::ThreadPool pool(threads);
    dispenso::TaskSet tasks(pool);
    Counts counts;
    dispenso::ParForOptions options;
    options.wait = false;
    dispenso::parallel_for(
        tasks,
        dispenso::makeChunkedRange(size_t{0}, kN, size_t{1}),
        [&counts](size_t b, size_t) {
          counts.runs[b].fetch_add(1);
          if (b % 97 == 13) {
            throw std::runtime_error("chunk");
          }
        },
        options);
    EXPECT_THROW(tasks.wait(), std::runtime_error) << threads << " threads";
    EXPECT_LE(counts.maxRuns(), 1) << threads << " threads";
    // The set and pool keep working.
    std::atomic<size_t> after{0};
    dispenso::parallel_for(tasks, size_t{0}, kN, [&after](size_t) { after.fetch_add(1); });
    EXPECT_EQ(after.load(), kN) << threads << " threads";
  }
}

#endif // __cpp_exceptions
