/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <atomic>
#include <deque>
#include <list>
#include <numeric>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include <dispenso/for_each.h>

#include <gtest/gtest.h>

#include "test_tid.h"

template <typename Container>
void forEachTestHelper() {
  constexpr size_t kNumVals = 1 << 15;
  Container c;

  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace_back(i);
  }

  std::vector<uint8_t> validated(kNumVals, 0);

  dispenso::for_each(
      std::begin(c), std::end(c), [&validated](size_t val) { validated[val] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

TEST(ForEach, Vector) {
  forEachTestHelper<std::vector<size_t>>();
}

TEST(ForEach, List) {
  forEachTestHelper<std::list<size_t>>();
}

TEST(ForEach, Deque) {
  forEachTestHelper<std::deque<size_t>>();
}

TEST(ForEach, Set) {
  constexpr size_t kNumVals = 1 << 12;
  std::set<size_t> c;

  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace(i);
  }

  std::vector<uint8_t> validated(kNumVals, 0);

  dispenso::for_each(
      std::begin(c), std::end(c), [&validated](size_t val) { validated[val] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

TEST(ForEach, UnorderedMap) {
  constexpr size_t kNumVals = 1 << 12;
  std::unordered_map<size_t, size_t> c;

  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace(i, i);
  }

  std::vector<uint8_t> validated(kNumVals, 0);

  dispenso::for_each(
      std::begin(c), std::end(c), [&validated](auto p) { validated[p.second] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

template <typename Container>
void forEachNTestHelper() {
  constexpr size_t kNumVals = 1 << 15;
  Container c;

  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace_back(i);
  }

  std::vector<uint8_t> validated(kNumVals, 0);

  dispenso::for_each_n(
      std::begin(c), kNumVals, [&validated](size_t val) { validated[val] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

TEST(ForEachN, Vector) {
  forEachNTestHelper<std::vector<size_t>>();
}

TEST(ForEachN, List) {
  forEachNTestHelper<std::list<size_t>>();
}

TEST(ForEachN, Deque) {
  forEachNTestHelper<std::deque<size_t>>();
}

TEST(ForEachN, Set) {
  constexpr size_t kNumVals = 1 << 12;
  std::set<size_t> c;

  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace(i);
  }

  std::vector<uint8_t> validated(kNumVals, 0);

  dispenso::for_each_n(
      std::begin(c), kNumVals, [&validated](size_t val) { validated[val] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

TEST(ForEachN, UnorderedMap) {
  constexpr size_t kNumVals = 1 << 12;
  std::unordered_map<size_t, size_t> c;

  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace(i, i);
  }

  std::vector<uint8_t> validated(kNumVals, 0);

  dispenso::for_each_n(
      std::begin(c), kNumVals, [&validated](auto p) { validated[p.second] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

TEST(ForEach, NoWaitFewerThreads) {
  constexpr size_t kNumVals = 1 << 14;
  std::atomic<size_t> count(0);
  std::atomic<bool> canStart(false);

  std::vector<size_t> c;
  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace_back(i);
  }

  dispenso::TaskSet tasks(dispenso::globalThreadPool());

  dispenso::for_each(
      tasks,
      std::begin(c),
      std::end(c),
      [&count, &canStart](auto val) {
        while (!canStart.load(std::memory_order_acquire))
          ;

        count.fetch_add(val, std::memory_order_release);
      },
      {3, false} /* 3 threads, no wait */);

  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  // Use sequential consistency to ensure that this store can't be put before the sleep, nor after
  // the wait.
  canStart.store(true, std::memory_order_seq_cst);

  tasks.wait();

  EXPECT_EQ(count.load(std::memory_order_acquire), 134209536);
}

TEST(ForEachN, NoWaitFewerThreads) {
  constexpr size_t kNumVals = 1 << 13;
  std::atomic<size_t> count(0);
  std::atomic<bool> canStart(false);

  std::vector<size_t> c;
  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace_back(i);
  }

  dispenso::TaskSet tasks(dispenso::globalThreadPool());

  dispenso::for_each_n(
      tasks,
      std::begin(c),
      kNumVals,
      [&count, &canStart](auto val) {
        while (!canStart.load(std::memory_order_acquire))
          ;

        count.fetch_add(val, std::memory_order_release);
      },
      {3, false} /* 3 threads, no wait */);

  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  // Use sequential consistency to ensure that this store can't be put before the sleep, nor after
  // the wait.
  canStart.store(true, std::memory_order_seq_cst);

  tasks.wait();

  EXPECT_EQ(count.load(std::memory_order_acquire), 33550336);
}

TEST(ForEach, SmallSet) {
  constexpr size_t kNumVals = 3;
  std::set<size_t> c;

  for (size_t i = 0; i < kNumVals; ++i) {
    c.emplace(i);
  }

  std::vector<uint8_t> validated(kNumVals, 0);

  dispenso::for_each(
      std::begin(c), std::end(c), [&validated](size_t val) { validated[val] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

TEST(ForEach, EmptySet) {
  std::set<int> emptySet;
  dispenso::for_each(std::begin(emptySet), std::end(emptySet), [](int /*index*/) {
    EXPECT_FALSE(true) << "Should not get into this lambda";
  });
}

TEST(ForEach, References) {
  std::vector<int> values;
  for (int i = 0; i < 100; ++i) {
    values.push_back(i);
  }

  dispenso::for_each(std::begin(values), std::end(values), [](int& i) { i = -i; });

  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(values[i], -i);
  }
}

TEST(ForEach, Cascade) {
  std::vector<int> values;
  for (int i = 0; i < 100; ++i) {
    values.push_back(i);
  }

  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::ForEachOptions options;
  options.wait = false;

  dispenso::for_each(
      taskSet,
      std::begin(values),
      std::end(values),
      [](int& i) {
        std::this_thread::sleep_for(std::chrono::microseconds(1));
        i = -i;
      },
      options);

  dispenso::ForEachOptions waitOptions;
  std::set<int> emptySet;
  dispenso::for_each(
      taskSet,
      std::begin(emptySet),
      std::end(emptySet),
      [](int /*index*/) { EXPECT_FALSE(true) << "Should not get into this lambda"; },
      waitOptions);

  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(values[i], -i);
  }
}

// for_each inside for_each, started from several threads at once: every element of every inner
// list is visited exactly once.
TEST(ForEach, NestedFromConcurrentCallers) {
  constexpr int kCallers = 4;
  constexpr int kOuter = 64;
  constexpr int kInner = 200;
  std::vector<std::vector<std::list<int>>> hits(kCallers);
  for (auto& outer : hits) {
    outer.assign(kOuter, std::list<int>(kInner, 0));
  }
  std::vector<std::thread> callers;
  for (int c = 0; c < kCallers; ++c) {
    callers.emplace_back([c, &hits]() {
      auto& outer = hits[static_cast<size_t>(c)];
      dispenso::for_each(outer.begin(), outer.end(), [](std::list<int>& inner) {
        dispenso::for_each_n(inner.begin(), inner.size(), [](int& hit) { ++hit; });
      });
    });
  }
  for (std::thread& t : callers) {
    t.join();
  }
  for (const auto& outer : hits) {
    for (const auto& inner : outer) {
      for (int hit : inner) {
        EXPECT_EQ(hit, 1);
      }
    }
  }
}

static void testMaxThreads(size_t poolSize, uint32_t maxThreads, bool testWaitOption) {
  resetTestTid();
  size_t numAvailableThreads = poolSize + testWaitOption;
  std::vector<int> threadLocalSums(numAvailableThreads, 0);
  dispenso::ThreadPool pool(poolSize);
  dispenso::TaskSet tasks(pool);

  dispenso::ForEachOptions options;
  options.maxThreads = maxThreads;
  options.wait = testWaitOption;

  constexpr size_t kLen = 9999;

  auto func = [&threadLocalSums](int index) {
    assert(index > 0); // for correctness of numNonZero
    std::this_thread::yield();
    int tid = getTestTid();
    threadLocalSums[tid] += index;
  };

  std::vector<int> v(kLen);
  std::iota(v.begin(), v.end(), 1);

  dispenso::for_each_n(tasks, v.cbegin(), kLen, func, options);

  if (!testWaitOption) {
    // We didn't tell the parallel_for to wait, so we need to do it here to ensure the loop is
    // complete.
    tasks.wait();
  }
  int total = 0;
  int numNonZero = 0;

  for (size_t i = 0; i < numAvailableThreads; ++i) {
    numNonZero += threadLocalSums[i] > 0;
    total += threadLocalSums[i];
  }

  // 0 indicates serial execution per API spec
  size_t translatedMaxThreads = maxThreads == 0 ? 1 : maxThreads;
  EXPECT_LE(numNonZero, std::min((size_t)translatedMaxThreads, numAvailableThreads));
  EXPECT_EQ(total, 49995000);
}

TEST(ForEach, OptionsMaxThreadsBigPoolBlocking) {
  constexpr bool waitOption = true;
  testMaxThreads(8, 4, waitOption);
}

TEST(ForEach, OptionsMaxThreadsBigPoolNonBlocking) {
  constexpr bool waitOption = false;
  testMaxThreads(8, 4, waitOption);
}

TEST(ForEach, OptionsMaxThreadsSmallPoolBlocking) {
  constexpr bool waitOption = true;
  testMaxThreads(4, 8, waitOption);
}

TEST(ForEach, OptionsMaxThreadsSmallPoolNonBlocking) {
  constexpr bool waitOption = false;
  testMaxThreads(4, 8, waitOption);
}

TEST(ForEach, OptionsMaxThreadsSerialBlocking) {
  constexpr bool waitOption = true;
  testMaxThreads(8, 0, waitOption);
}

TEST(ForEach, OptionsMaxThreadsSerialNonBlocking) {
  constexpr bool waitOption = false;
  testMaxThreads(8, 0, waitOption);
}

// Iterator with no default constructor — exercises the SmallVector<Iter>
// boundary list which must not require Iter to be default-constructible.
struct NoDefaultCtorIterator {
  using iterator_category = std::input_iterator_tag;
  using difference_type = std::ptrdiff_t;
  using value_type = size_t;
  using pointer = const size_t*;
  using reference = const size_t&;

  explicit NoDefaultCtorIterator(const std::vector<size_t>& v, size_t idx) : v_(&v), idx_(idx) {}

  reference operator*() const {
    return (*v_)[idx_];
  }
  NoDefaultCtorIterator& operator++() {
    ++idx_;
    return *this;
  }
  NoDefaultCtorIterator operator++(int) {
    auto tmp = *this;
    ++idx_;
    return tmp;
  }
  friend bool operator==(const NoDefaultCtorIterator& a, const NoDefaultCtorIterator& b) {
    return a.idx_ == b.idx_;
  }
  friend bool operator!=(const NoDefaultCtorIterator& a, const NoDefaultCtorIterator& b) {
    return a.idx_ != b.idx_;
  }

 private:
  const std::vector<size_t>* v_;
  size_t idx_;
};

TEST(ForEach, NonDefaultConstructibleIterator) {
  constexpr size_t kNumVals = 1 << 12;
  std::vector<size_t> data(kNumVals);
  std::iota(data.begin(), data.end(), 0);

  std::vector<uint8_t> validated(kNumVals, 0);

  NoDefaultCtorIterator begin(data, 0);
  NoDefaultCtorIterator end(data, kNumVals);

  dispenso::for_each(begin, end, [&validated](size_t val) { validated[val] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
}

TEST(ForEachN, NonDefaultConstructibleIterator) {
  constexpr size_t kNumVals = 1 << 12;
  std::vector<size_t> data(kNumVals);
  std::iota(data.begin(), data.end(), 0);

  std::vector<uint8_t> validated(kNumVals, 0);

  NoDefaultCtorIterator begin(data, 0);

  dispenso::for_each_n(begin, kNumVals, [&validated](size_t val) { validated[val] = true; });

  for (auto v : validated) {
    EXPECT_TRUE(v);
  }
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
} // namespace

TEST(ForEach, BodyCopiesAreNotShared) {
  dispenso::ThreadPool pool(4);
  std::vector<int> v(1000);
  std::atomic<int64_t> total(0);
  {
    PerCopyCounter body(total);
    for (int rep = 0; rep < 50; ++rep) {
      dispenso::TaskSet tasks(pool);
      dispenso::for_each_n(tasks, v.begin(), v.size(), body);
    }
  }
  EXPECT_EQ(total.load(), 50 * 1000);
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

TEST(ForEach, BodyCopiesDoNotOverlap) {
  dispenso::ThreadPool pool(8);
  std::vector<int> v(1000);
  std::list<int> l(1000);
  CopyCountingBody::Counts counts;
  CopyCountingBody body(counts);
  for (int rep = 0; rep < 50; ++rep) {
    dispenso::TaskSet tasks(pool);
    dispenso::for_each_n(tasks, v.begin(), v.size(), body);
    dispenso::for_each(tasks, l.begin(), l.end(), body);
  }
  EXPECT_GT(counts.copies, 0);
  EXPECT_EQ(counts.overlaps.load(), 0);
}

namespace {
// A body whose copies made from the outer loop's body run a loop of their own, on another pool,
// with a body of the same type.
struct LoopInCopyBody {
  LoopInCopyBody(dispenso::ThreadPool& p, bool n) : other(&p), nest(n) {}
  LoopInCopyBody(const LoopInCopyBody& o) : other(o.other), nest(false) {
    if (o.nest) {
      std::vector<int> v(64);
      dispenso::TaskSet tasks(*other);
      dispenso::for_each_n(tasks, v.begin(), v.size(), LoopInCopyBody(*other, false));
    }
  }
  template <typename T>
  void operator()(T&&) const {}
  dispenso::ThreadPool* other;
  bool nest;
};
} // namespace

TEST(ForEach, BodyCopyMayRunALoop) {
  dispenso::ThreadPool pool(4);
  dispenso::ThreadPool other(4);
  std::vector<int> v(1000);
  for (int rep = 0; rep < 20; ++rep) {
    dispenso::TaskSet tasks(pool);
    dispenso::for_each_n(tasks, v.begin(), v.size(), LoopInCopyBody(other, true));
  }
}
