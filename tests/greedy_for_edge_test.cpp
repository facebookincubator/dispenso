/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <atomic>
#include <limits>
#include <list>
#include <vector>

#include <dispenso/for_each.h>
#include <dispenso/parallel_for.h>

#include <gtest/gtest.h>

#include "test_tid.h"

TEST(GreedyFor, NegativeRangeLength) {
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::parallel_for(taskSet, 2, -2, [](auto /*index*/) {
    EXPECT_FALSE(true) << "Shouldn't enter this function at all";
  });
}

TEST(GreedyFor, NegativeRangeLengthBig) {
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::parallel_for(taskSet, 2147483647, -2147483647, [](auto /*index*/) {
    EXPECT_FALSE(true) << "Shouldn't enter this function at all";
  });
}

TEST(GreedyFor, ZeroLength2) {
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::parallel_for(taskSet, -77, -77, [](auto /*index*/) {
    EXPECT_FALSE(true) << "Shouldn't enter this function at all";
  });
}

TEST(GreedyFor, AvoidOverflow1) {
  std::atomic<uint32_t> count(0);
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::parallel_for(
      taskSet,
      std::numeric_limits<int16_t>::min(),
      std::numeric_limits<int16_t>::max(),
      [&count](auto /*index*/) { count.fetch_add(1, std::memory_order_relaxed); });

  EXPECT_EQ(count.load(), std::numeric_limits<uint16_t>::max());
}

TEST(GreedyFor, AvoidOverflow2) {
  dispenso::ThreadPool pool(8);
  dispenso::TaskSet taskSet(pool);
  dispenso::ParForOptions options;
  options.wait = false;
  options.defaultChunking = dispenso::ParForChunking::kAdaptive;

  // CacheAligned is over-aligned; before C++17 std::allocator would misalign it.
  std::vector<
      dispenso::CacheAligned<uint32_t>,
      dispenso::detail::AlignedAllocator<dispenso::CacheAligned<uint32_t>>>
      vals;
  dispenso::parallel_for(
      taskSet,
      vals,
      []() { return uint32_t{0}; },
      std::numeric_limits<int32_t>::min() / 2 - 1,
      std::numeric_limits<int32_t>::max() / 2 + 1,
      [](auto& count, auto /*index*/) { ++count; },
      options);
  taskSet.wait();

  uint32_t count = 0;
  for (auto& v : vals) {
    count += v;
  }

  EXPECT_EQ(count, std::numeric_limits<uint32_t>::max() / 2 + 2);
}

TEST(GreedyFor, EmptyLoopsWaitIfToldTo) {
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::ParForOptions options;
  options.wait = false;

  std::atomic<int> count(0);

  dispenso::parallel_for(
      taskSet,
      0,
      1000,
      [&count](int /*index*/) {
        std::this_thread::sleep_for(std::chrono::microseconds(1));
        count.fetch_add(1, std::memory_order_acq_rel);
      },
      options);

  dispenso::ParForOptions waitOptions;
  dispenso::parallel_for(
      taskSet,
      0,
      0,
      [](int /*index*/) { EXPECT_FALSE(true) << "Should not reach this lambda"; },
      waitOptions);

  EXPECT_EQ(count.load(), 1000);
}

TEST(GreedyFor, SingleLoopWaitIfToldTo) {
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::ParForOptions options;
  options.wait = false;

  std::atomic<int> count(0);

  dispenso::parallel_for(
      taskSet,
      0,
      1000,
      [&count](int /*index*/) {
        std::this_thread::sleep_for(std::chrono::microseconds(1));
        count.fetch_add(1, std::memory_order_acq_rel);
      },
      options);

  dispenso::ParForOptions waitOptions;
  dispenso::parallel_for(taskSet, 0, 1, [](int i) { EXPECT_EQ(i, 0); }, waitOptions);

  EXPECT_EQ(count.load(), 1000);
}

namespace {
// A body that counts its calls in a mutable member of its own: correct only if no two threads call
// the same copy (every copy's count is added to the total when the copy is destroyed).
struct PerCopyCounter {
  explicit PerCopyCounter(std::atomic<int64_t>& t) : total(&t) {}
  PerCopyCounter(const PerCopyCounter& o) : total(o.total) {}
  ~PerCopyCounter() {
    total->fetch_add(count, std::memory_order_relaxed);
  }
  template <typename T>
  void operator()(T&&) const {
    ++count;
  }
  mutable int64_t count = 0;
  std::atomic<int64_t>* total;
};
// The same for explicit chunks: one call per chunk.
struct PerCopyChunkCounter : PerCopyCounter {
  using PerCopyCounter::PerCopyCounter;
  void operator()(int, int) const {
    ++count;
  }
};
} // namespace

TEST(GreedyFor, BodyCopiesAreNotShared) {
  dispenso::ThreadPool pool(4);
  std::atomic<int64_t> total(0);
  {
    PerCopyCounter body(total);
    for (int rep = 0; rep < 50; ++rep) {
      dispenso::TaskSet tasks(pool);
      dispenso::parallel_for(tasks, 0, 1000, body);
    }
  }
  EXPECT_EQ(total.load(), 50 * 1000);
}

TEST(GreedyFor, ExplicitChunkBodyCopiesAreNotShared) {
  dispenso::ThreadPool pool(4);
  std::atomic<int64_t> total(0);
  {
    PerCopyChunkCounter body(total);
    for (int rep = 0; rep < 50; ++rep) {
      dispenso::TaskSet tasks(pool);
      dispenso::parallel_for(tasks, dispenso::makeChunkedRange(0, 1000, 7), body);
    }
  }
  EXPECT_EQ(total.load(), 50 * ((1000 + 6) / 7));
}

namespace {
// A body whose copy constructor counts copies through its source, as some do: correct only if no
// two copies are made at once (copies were all made on the submitting thread before fork-join
// jobs). Counts copies that overlap another.
struct CopyCountingBody {
  struct Counts {
    std::atomic<bool> copying{false};
    std::atomic<int> overlaps{0};
    int copies = 0; // not atomic: copies must not race
  };
  explicit CopyCountingBody(Counts& c) : counts(&c) {}
  CopyCountingBody(const CopyCountingBody& o) : counts(o.counts) {
    if (counts->copying.exchange(true)) {
      counts->overlaps.fetch_add(1);
    }
    ++counts->copies;
    for (int i = 0; i < 200; ++i) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    counts->copying.store(false);
  }
  template <typename T>
  void operator()(T&&) const {}
  Counts* counts;
};
} // namespace

TEST(GreedyFor, StaticBodyCopiesDoNotOverlap) {
  dispenso::ThreadPool pool(8);
  CopyCountingBody::Counts counts;
  CopyCountingBody body(counts);
  dispenso::ParForOptions options;
  options.defaultChunking = dispenso::ParForChunking::kStatic;
  for (int rep = 0; rep < 50; ++rep) {
    dispenso::TaskSet tasks(pool);
    dispenso::parallel_for(tasks, 0, 1000, body, options);
  }
  EXPECT_GT(counts.copies, 0);
  EXPECT_EQ(counts.overlaps.load(), 0);
}

namespace {
struct CopyCountingChunkBody : CopyCountingBody {
  using CopyCountingBody::CopyCountingBody;
  void operator()(size_t, size_t) const {}
};
} // namespace

TEST(GreedyFor, ExplicitChunkBodyCopiesDoNotOverlap) {
  dispenso::ThreadPool pool(8);
  CopyCountingBody::Counts counts;
  CopyCountingChunkBody body(counts);
  for (int rep = 0; rep < 50; ++rep) {
    dispenso::TaskSet tasks(pool);
    dispenso::parallel_for(
        tasks, dispenso::makeChunkedRange(size_t{0}, size_t{100000}, size_t{100}), body);
  }
  EXPECT_GT(counts.copies, 0);
  EXPECT_EQ(counts.overlaps.load(), 0);
}

namespace {
// A body whose copies made from the outer loop's body run a loop of their own, on another pool,
// with a body of the same type: per index (kChunk false, a static loop) or per chunk (an
// explicit-chunk loop).
// The call operator: per index or per chunk.
template <bool kChunk>
struct LoopCall {
  void operator()(size_t) const {}
};
template <>
struct LoopCall<true> {
  void operator()(size_t, size_t) const {}
};

template <bool kChunk>
struct LoopInCopyBody : LoopCall<kChunk> {
  LoopInCopyBody(dispenso::ThreadPool& p, bool n) : other(&p), nest(n) {}
  LoopInCopyBody(const LoopInCopyBody& o) : LoopCall<kChunk>(), other(o.other), nest(false) {
    if (o.nest) {
      runLoop(*other, LoopInCopyBody(*other, false), 6400);
    }
  }
  static void runLoop(dispenso::ThreadPool& pool, const LoopInCopyBody& body, size_t n) {
    dispenso::TaskSet tasks(pool);
    run(tasks, body, n, std::integral_constant<bool, kChunk>());
  }
  static void run(dispenso::TaskSet& tasks, const LoopInCopyBody& body, size_t n, std::true_type) {
    dispenso::parallel_for(tasks, dispenso::makeChunkedRange(size_t{0}, n, size_t{100}), body);
  }
  static void run(dispenso::TaskSet& tasks, const LoopInCopyBody& body, size_t n, std::false_type) {
    dispenso::ParForOptions options;
    options.defaultChunking = dispenso::ParForChunking::kStatic;
    dispenso::parallel_for(tasks, size_t{0}, n, body, options);
  }
  dispenso::ThreadPool* other;
  bool nest;
};

template <bool kChunk>
void bodyCopyMayRunALoop() {
  dispenso::ThreadPool pool(4);
  dispenso::ThreadPool other(4);
  for (int rep = 0; rep < 20; ++rep) {
    LoopInCopyBody<kChunk>::runLoop(pool, LoopInCopyBody<kChunk>(other, true), 100000);
  }
}
} // namespace

TEST(GreedyFor, StaticBodyCopyMayRunALoop) {
  bodyCopyMayRunALoop<false>();
}
TEST(GreedyFor, ExplicitChunkBodyCopyMayRunALoop) {
  bodyCopyMayRunALoop<true>();
}

namespace {
// A type with a task set's public interface that wraps one: the loops accept these too.
struct TaskSetAdapter {
  dispenso::TaskSet& set;
  dispenso::ThreadPool& pool() {
    return set.pool();
  }
  dispenso::ssize_t numPoolThreads() {
    return set.numPoolThreads();
  }
  template <typename... Args>
  void scheduleBulk(Args&&... args) {
    set.scheduleBulk(std::forward<Args>(args)...);
  }
  bool wait() {
    return set.wait();
  }
};
} // namespace

TEST(GreedyFor, TaskSetAdapter) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet set(pool);
  TaskSetAdapter adapter{set};
  for (auto chunking : {dispenso::ParForChunking::kStatic, dispenso::ParForChunking::kAdaptive}) {
    std::vector<int> v(10000, 0);
    dispenso::ParForOptions options;
    options.defaultChunking = chunking;
    dispenso::parallel_for(
        adapter,
        0,
        static_cast<int>(v.size()),
        [&v](int i) { ++v[static_cast<size_t>(i)]; },
        options);
    dispenso::parallel_for(
        adapter, dispenso::makeChunkedRange(0, static_cast<int>(v.size()), 64), [&v](int b, int e) {
          for (int i = b; i < e; ++i) {
            ++v[static_cast<size_t>(i)];
          }
        });
    dispenso::for_each_n(adapter, v.begin(), v.size(), [](int& x) { ++x; });
    for (int x : v) {
      ASSERT_EQ(x, 3);
    }
  }
}

namespace {
// A blocking kAdaptive loop (the fork-join job path) over a range ending within one unit of its
// type's maximum, with a unit (minItemsPerChunk) that does not divide it: the start of the unit
// past the last, short one lies beyond the maximum. Every index must run exactly once, and the
// body must never see indices outside the range.
template <typename T>
void adaptiveNearMax(T start, T end, uint32_t minItems) {
  dispenso::ThreadPool pool(8);
  dispenso::TaskSet taskSet(pool);
  dispenso::ParForOptions options;
  options.defaultChunking = dispenso::ParForChunking::kAdaptive;
  options.minItemsPerChunk = minItems;
  const size_t n = static_cast<size_t>(end - start);
  std::vector<std::atomic<int>> runs(n);
  for (auto& r : runs) {
    r.store(0);
  }
  std::atomic<int> outside(0);
  dispenso::parallel_for(
      taskSet,
      dispenso::makeChunkedRange(start, end, dispenso::ParForChunking::kAdaptive),
      [&](T b, T e) {
        if (b < start || e > end || b > e) {
          outside.fetch_add(1);
          return;
        }
        for (T i = b; i < e; ++i) {
          runs[static_cast<size_t>(i - start)].fetch_add(1);
        }
      },
      options);
  EXPECT_EQ(outside.load(), 0);
  size_t wrong = 0;
  for (auto& r : runs) {
    wrong += r.load() != 1;
  }
  EXPECT_EQ(wrong, 0u);
}
} // namespace

TEST(GreedyFor, AdaptiveRangeEndingNearTypeMax) {
  adaptiveNearMax<uint64_t>(
      std::numeric_limits<uint64_t>::max() - 1000, std::numeric_limits<uint64_t>::max() - 1, 7);
  adaptiveNearMax<int64_t>(
      std::numeric_limits<int64_t>::max() - 1000, std::numeric_limits<int64_t>::max() - 1, 7);
  adaptiveNearMax<uint32_t>(
      std::numeric_limits<uint32_t>::max() - 1000, std::numeric_limits<uint32_t>::max() - 1, 7);
}
