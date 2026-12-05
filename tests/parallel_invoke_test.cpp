/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/parallel_for.h>
#include <dispenso/parallel_invoke.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

TEST(ParallelInvokeTest, TwoFunctors) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  int a = 0, b = 0;
  dispenso::parallel_invoke(tasks, [&a]() { a = 42; }, [&b]() { b = 99; });
  tasks.wait();
  EXPECT_EQ(a, 42);
  EXPECT_EQ(b, 99);
}

TEST(ParallelInvokeTest, ThreeFunctors) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  int a = 0, b = 0, c = 0;
  dispenso::parallel_invoke(tasks, [&a]() { a = 1; }, [&b]() { b = 2; }, [&c]() { c = 3; });
  tasks.wait();
  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 2);
  EXPECT_EQ(c, 3);
}

TEST(ParallelInvokeTest, SingleFunctor) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  int a = 0;
  dispenso::parallel_invoke(tasks, [&a]() { a = 7; });
  tasks.wait();
  EXPECT_EQ(a, 7);
}

TEST(ParallelInvokeTest, LastRunsInline) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  auto callerThread = std::this_thread::get_id();
  std::thread::id lastThread;
  dispenso::parallel_invoke(
      tasks, []() {}, [&lastThread]() { lastThread = std::this_thread::get_id(); });
  tasks.wait();
  EXPECT_EQ(lastThread, callerThread);
}

TEST(ParallelInvokeTest, ManyFunctors) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  std::atomic<int> sum(0);
  dispenso::parallel_invoke(
      tasks,
      [&sum]() { sum.fetch_add(1, std::memory_order_relaxed); },
      [&sum]() { sum.fetch_add(2, std::memory_order_relaxed); },
      [&sum]() { sum.fetch_add(4, std::memory_order_relaxed); },
      [&sum]() { sum.fetch_add(8, std::memory_order_relaxed); },
      [&sum]() { sum.fetch_add(16, std::memory_order_relaxed); });
  tasks.wait();
  EXPECT_EQ(sum.load(), 31);
}

TEST(ParallelInvokeTest, RecursiveDivideAndConquer) {
  std::vector<int> data(1000);
  std::iota(data.begin(), data.end(), 0);
  std::vector<int> sorted_copy = data;
  std::sort(sorted_copy.begin(), sorted_copy.end());

  std::shuffle(data.begin(), data.end(), std::mt19937(42));

  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  size_t mid = data.size() / 2;
  dispenso::parallel_invoke(
      tasks,
      [&data, mid]() { std::sort(data.begin(), data.begin() + mid); },
      [&data, mid]() { std::sort(data.begin() + mid, data.end()); });
  tasks.wait();
  std::inplace_merge(data.begin(), data.begin() + mid, data.end());
  EXPECT_EQ(data, sorted_copy);
}

TEST(ParallelInvokeTest, HeavyWorkload) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  // static so the lambdas below can use it without an explicit capture; MSVC
  // (unlike GCC/Clang) otherwise rejects the reference with C3493.
  static constexpr int kSize = 100000;
  std::vector<double> a(kSize), b(kSize);

  dispenso::parallel_invoke(
      tasks,
      [&a]() {
        for (int i = 0; i < kSize; ++i) {
          a[static_cast<size_t>(i)] = static_cast<double>(i) * 1.5;
        }
      },
      [&b]() {
        for (int i = 0; i < kSize; ++i) {
          b[static_cast<size_t>(i)] = static_cast<double>(i) * 2.5;
        }
      });
  tasks.wait();

  EXPECT_DOUBLE_EQ(a[0], 0.0);
  EXPECT_DOUBLE_EQ(a[kSize - 1], (kSize - 1) * 1.5);
  EXPECT_DOUBLE_EQ(b[0], 0.0);
  EXPECT_DOUBLE_EQ(b[kSize - 1], (kSize - 1) * 2.5);
}

// The waiting overloads (ThreadPool& and global pool) return once every functor has finished.
TEST(ParallelInvokeWaitTest, TwoFunctorsOnPool) {
  int a = 0, b = 0;
  dispenso::parallel_invoke(dispenso::globalThreadPool(), [&a]() { a = 42; }, [&b]() { b = 99; });
  EXPECT_EQ(a, 42);
  EXPECT_EQ(b, 99);
}

TEST(ParallelInvokeWaitTest, GlobalPoolManyFunctors) {
  std::atomic<int> sum(0);
  auto add = [&sum]() { sum.fetch_add(1, std::memory_order_relaxed); };
  dispenso::parallel_invoke(add, add, add, add, add, add, add, add);
  EXPECT_EQ(sum.load(), 8);
}

TEST(ParallelInvokeWaitTest, SingleFunctor) {
  int a = 0;
  dispenso::parallel_invoke(dispenso::globalThreadPool(), [&a]() { a = 7; });
  EXPECT_EQ(a, 7);
}

TEST(ParallelInvokeWaitTest, OwnPool) {
  dispenso::ThreadPool pool(3);
  std::atomic<int> sum(0);
  for (int i = 0; i < 100; ++i) {
    dispenso::parallel_invoke(pool, [&sum]() { sum.fetch_add(1); }, [&sum]() { sum.fetch_add(2); });
  }
  EXPECT_EQ(sum.load(), 300);
}

TEST(ParallelInvokeWaitTest, ZeroThreadPool) {
  dispenso::ThreadPool pool(0);
  int a = 0, b = 0;
  dispenso::parallel_invoke(pool, [&a]() { a = 1; }, [&b]() { b = 2; });
  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 2);
}

namespace {
// Recursive sum: each nested call waits only for its own two halves.
int64_t recursiveSum(const std::vector<int>& v, size_t begin, size_t end) {
  if (end - begin <= 64) {
    return std::accumulate(v.begin() + begin, v.begin() + end, int64_t{0});
  }
  size_t mid = begin + (end - begin) / 2;
  int64_t left = 0;
  int64_t right = 0;
  dispenso::parallel_invoke(
      [&]() { left = recursiveSum(v, begin, mid); }, [&]() { right = recursiveSum(v, mid, end); });
  return left + right;
}
} // namespace

TEST(ParallelInvokeWaitTest, NestedRecursion) {
  std::vector<int> v(1 << 18);
  std::iota(v.begin(), v.end(), 0);
  int64_t expected = std::accumulate(v.begin(), v.end(), int64_t{0});
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(recursiveSum(v, 0, v.size()), expected);
  }
}

TEST(ParallelInvokeWaitTest, ConcurrentCallersFromPoolThreads) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  std::vector<int> v(1 << 14);
  std::iota(v.begin(), v.end(), 0);
  int64_t expected = std::accumulate(v.begin(), v.end(), int64_t{0});
  std::atomic<int> good(0);
  for (int i = 0; i < 32; ++i) {
    tasks.schedule([&]() {
      if (recursiveSum(v, 0, v.size()) == expected) {
        good.fetch_add(1);
      }
    });
  }
  tasks.wait();
  EXPECT_EQ(good.load(), 32);
}

// A call nested in a call on another pool runs on the pool it names: its functors run on that
// pool's threads or the calling thread, never on the outer pool's other threads.
TEST(ParallelInvokeWaitTest, NestedCallOnAnotherPoolRunsThere) {
  dispenso::ThreadPool outer(4);
  dispenso::ThreadPool inner(1);
  // inner's one thread (a queued pool task never runs on the scheduling thread).
  std::thread::id innerThread;
  std::atomic<bool> known(false);
  inner.schedule(
      [&]() {
        innerThread = std::this_thread::get_id();
        known.store(true, std::memory_order_release);
      },
      dispenso::ForceQueuingTag());
  while (!known.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::atomic<int> strays(0);
  std::atomic<int> ran(0);
  auto innerCall = [&]() {
    const std::thread::id caller = std::this_thread::get_id();
    auto f = [&]() {
      const std::thread::id me = std::this_thread::get_id();
      if (me != caller && me != innerThread) {
        strays.fetch_add(1);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(500));
      ran.fetch_add(1);
    };
    dispenso::parallel_invoke(inner, f, f, f, f, f, f, f, f);
  };
  dispenso::parallel_invoke(outer, innerCall, innerCall);
  EXPECT_EQ(ran.load(), 16);
  EXPECT_EQ(strays.load(), 0);
}

namespace {
// Runs body as the inline functor of a call on a one-thread pool whose thread is busy, so work
// that leaked into that call's job would still be queued when body returns.
template <typename F>
void inBusyOuterCall(F&& body) {
  // The flags outlive the pool: its destructor joins the thread still reading release.
  std::atomic<bool> ready(false);
  std::atomic<bool> release(false);
  dispenso::ThreadPool outer(1);
  struct Release {
    std::atomic<bool>& flag;
    ~Release() {
      flag.store(true, std::memory_order_release);
    }
  } releaseOnExit{release};
  outer.schedule(
      [&]() {
        ready.store(true, std::memory_order_release);
        while (!release.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
      },
      dispenso::ForceQueuingTag());
  while (!ready.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  dispenso::parallel_invoke(outer, []() {}, [&]() { body(); });
}

// Holds every fork-join job entry of pool (a call on it then has to run serially) until released.
class SlotHolders {
 public:
  explicit SlotHolders(dispenso::ThreadPool& pool) {
    for (size_t i = 0; i < kHolders; ++i) {
      threads_.emplace_back([this, &pool]() {
        // The region keeps its job entry while its inline (last) functor runs.
        dispenso::parallel_invoke(
            pool,
            []() {},
            [this]() {
              held_.fetch_add(1, std::memory_order_acq_rel);
              hold();
            });
      });
    }
    while (held_.load(std::memory_order_acquire) < static_cast<int>(kHolders)) {
      std::this_thread::yield();
    }
  }
  ~SlotHolders() {
    release_.store(true, std::memory_order_release);
    for (auto& t : threads_) {
      t.join();
    }
  }

 private:
  // At least as many as a pool has job entries (8 today); more only queue on the pool.
  static constexpr size_t kHolders = 8;
  void hold() {
    while (!release_.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }
  std::atomic<int> held_{0};
  std::atomic<bool> release_{false};
  std::vector<std::thread> threads_;
};
} // namespace

// A call that runs serially inside a call on another pool (a pool without threads) still returns
// only after its functors have run.
TEST(ParallelInvokeWaitTest, NestedCallOnZeroThreadPoolWaitsForItsFunctors) {
  dispenso::ThreadPool zero(0);
  std::atomic<bool> ran(false);
  bool sawRan = false;
  inBusyOuterCall([&]() {
    dispenso::parallel_invoke(zero, [&]() { ran.store(true); }, []() {});
    sawRan = ran.load();
  });
  EXPECT_TRUE(sawRan);
}

// The same when the nested call's pool has no free job entry.
TEST(ParallelInvokeWaitTest, NestedCallWithoutFreeJobEntryWaitsForItsFunctors) {
  dispenso::ThreadPool busy(1);
  SlotHolders holders(busy);
  std::atomic<bool> ran(false);
  bool sawRan = false;
  inBusyOuterCall([&]() {
    dispenso::parallel_invoke(busy, [&]() { ran.store(true); }, []() {});
    sawRan = ran.load();
  });
  EXPECT_TRUE(sawRan);
}

#if defined(__cpp_exceptions)
TEST(ParallelInvokeWaitTest, ExceptionPropagatesAfterAllFinish) {
  std::atomic<int> ran(0);
  EXPECT_THROW(
      dispenso::parallel_invoke(
          [&ran]() { ran.fetch_add(1); },
          []() { throw std::runtime_error("boom"); },
          [&ran]() { ran.fetch_add(1); }),
      std::runtime_error);
  EXPECT_EQ(ran.load(), 2);
}

// A nested call whose inline (last) functor throws still waits for its spawned functors.
TEST(ParallelInvokeWaitTest, NestedInlineThrowWaitsForSpawns) {
  for (int i = 0; i < 50; ++i) {
    std::atomic<int> ran(0);
    EXPECT_THROW(
        dispenso::parallel_invoke(
            [&ran]() {
              try {
                dispenso::parallel_invoke(
                    [&ran]() {
                      std::this_thread::sleep_for(std::chrono::microseconds(50));
                      ran.fetch_add(1);
                    },
                    []() { throw std::runtime_error("inner"); });
              } catch (const std::runtime_error&) {
                EXPECT_EQ(ran.load(), 1);
                throw;
              }
            },
            []() {}),
        std::runtime_error);
  }
}

// A serial call (a pool without threads) runs every functor before rethrowing, and the nested
// call, not the outer one, rethrows.
TEST(ParallelInvokeWaitTest, SerialCallRunsAllFunctorsThenRethrows) {
  dispenso::ThreadPool zero(0);
  std::atomic<int> ran(0);
  EXPECT_THROW(
      dispenso::parallel_invoke(
          zero,
          []() { throw std::runtime_error("first"); },
          [&ran]() { ran.fetch_add(1); },
          [&ran]() { ran.fetch_add(1); }),
      std::runtime_error);
  EXPECT_EQ(ran.load(), 2);

  bool caughtNested = false;
  ran.store(0);
  inBusyOuterCall([&]() {
    try {
      dispenso::parallel_invoke(
          zero, []() { throw std::runtime_error("inner"); }, [&ran]() { ran.fetch_add(1); });
    } catch (const std::runtime_error&) {
      caughtNested = ran.load() == 1;
    }
  });
  EXPECT_TRUE(caughtNested);
}
#endif // __cpp_exceptions

// Functors that run parallel_for: the loops' fork-join jobs open inside the invoke's job region.
TEST(ParallelInvokeWaitTest, FunctorsWithNestedParallelFor) {
  static constexpr size_t kInner = 1 << 14;
  for (int round = 0; round < 50; ++round) {
    std::atomic<size_t> a(0), b(0), c(0);
    auto loop = [](std::atomic<size_t>& s) {
      dispenso::parallel_for(
          size_t{0}, kInner, [&s](size_t j) { s.fetch_add(j, std::memory_order_relaxed); });
    };
    dispenso::parallel_invoke([&] { loop(a); }, [&] { loop(b); }, [&] { loop(c); });
    EXPECT_EQ(a.load(), kInner * (kInner - 1) / 2);
    EXPECT_EQ(b.load(), kInner * (kInner - 1) / 2);
    EXPECT_EQ(c.load(), kInner * (kInner - 1) / 2);
  }
}
