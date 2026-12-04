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

// Nested parallel_for tests: outer kAdaptive that runs an inner parallel_for
// from each chunk. Verifies (1) correctness — every (outer, inner) pair
// executes exactly once — and (2) no deadlock. The current dispenso behavior
// for nested parallel_for is to detect recursion and run the inner inline
// on the calling worker (avoids oversubscription and deadlock), but the
// correctness contract is the same regardless of implementation strategy.

namespace {

// Helper: run an outer parallel_for over [0, outerN) of the given strategy,
// where each outer chunk runs an inner parallel_for over [0, innerN) of the
// given strategy that increments matrix[o][i]. Returns the resulting matrix.
template <typename OuterRange, typename InnerRange>
std::vector<std::atomic<int>>
nestedExecute(int outerN, int innerN, OuterRange outerR, InnerRange innerR) {
  std::vector<std::atomic<int>> matrix(static_cast<size_t>(outerN) * innerN);
  for (auto& a : matrix) {
    a.store(0, std::memory_order_relaxed);
  }
  dispenso::parallel_for(outerR, [&matrix, innerN, innerR](int o0, int o1) {
    for (int o = o0; o < o1; ++o) {
      dispenso::parallel_for(innerR, [&matrix, o, innerN](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
          matrix[static_cast<size_t>(o) * innerN + i].fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
  });
  return matrix;
}

void expectExactlyOnce(const std::vector<std::atomic<int>>& m) {
  for (size_t i = 0; i < m.size(); ++i) {
    int v = m[i].load(std::memory_order_relaxed);
    EXPECT_EQ(v, 1) << "matrix[" << i << "] visited " << v << " times (expected 1)";
  }
}

} // namespace

TEST(ChunkedFor, NestedAdaptiveAdaptive) {
  const int outerN = 64;
  const int innerN = 200;
  auto m = nestedExecute(
      outerN,
      innerN,
      dispenso::makeChunkedRange(0, outerN, dispenso::ParForChunking::kAdaptive),
      dispenso::makeChunkedRange(0, innerN, dispenso::ParForChunking::kAdaptive));
  expectExactlyOnce(m);
}

TEST(ChunkedFor, NestedStaticAdaptive) {
  const int outerN = 64;
  const int innerN = 200;
  auto m = nestedExecute(
      outerN,
      innerN,
      dispenso::makeChunkedRange(0, outerN, dispenso::ParForChunking::kStatic),
      dispenso::makeChunkedRange(0, innerN, dispenso::ParForChunking::kAdaptive));
  expectExactlyOnce(m);
}

TEST(ChunkedFor, NestedAdaptiveStatic) {
  const int outerN = 64;
  const int innerN = 200;
  auto m = nestedExecute(
      outerN,
      innerN,
      dispenso::makeChunkedRange(0, outerN, dispenso::ParForChunking::kAdaptive),
      dispenso::makeChunkedRange(0, innerN, dispenso::ParForChunking::kStatic));
  expectExactlyOnce(m);
}

// Stress version with deeper outer × inner and uneven inner sizes to
// exercise the stripe-claim path under recursion.
TEST(ChunkedFor, NestedAdaptiveAdaptiveStress) {
  const int outerN = 256;
  const int innerN = 1024;
  auto m = nestedExecute(
      outerN,
      innerN,
      dispenso::makeChunkedRange(0, outerN, dispenso::ParForChunking::kAdaptive),
      dispenso::makeChunkedRange(0, innerN, dispenso::ParForChunking::kAdaptive));
  expectExactlyOnce(m);
}

// Three-level deep nesting: outer kAdaptive → middle kAdaptive → inner
// kAdaptive. Verifies the recursion handling doesn't break at depth > 2.
TEST(ChunkedFor, ThreeLevelNestedAdaptive) {
  const int a = 8;
  const int b = 16;
  const int c = 32;
  std::vector<std::atomic<int>> matrix(static_cast<size_t>(a) * b * c);
  for (auto& v : matrix) {
    v.store(0, std::memory_order_relaxed);
  }
  dispenso::parallel_for(
      dispenso::makeChunkedRange(0, a, dispenso::ParForChunking::kAdaptive),
      [&matrix, b, c](int a0, int a1) {
        for (int ai = a0; ai < a1; ++ai) {
          dispenso::parallel_for(
              dispenso::makeChunkedRange(0, b, dispenso::ParForChunking::kAdaptive),
              [&matrix, ai, b, c](int b0, int b1) {
                for (int bi = b0; bi < b1; ++bi) {
                  dispenso::parallel_for(
                      dispenso::makeChunkedRange(0, c, dispenso::ParForChunking::kAdaptive),
                      [&matrix, ai, bi, b, c](int c0, int c1) {
                        (void)b;
                        (void)c;
                        for (int ci = c0; ci < c1; ++ci) {
                          matrix
                              [(static_cast<size_t>(ai) * b + static_cast<size_t>(bi)) * c +
                               static_cast<size_t>(ci)]
                                  .fetch_add(1, std::memory_order_relaxed);
                        }
                      });
                }
              });
        }
      });
  expectExactlyOnce(matrix);
}

// ParForOptions::nestedFanOut: a nested loop that sets it (and is large enough) fans out across the
// pool; other nested loops still run inline on the calling thread.

namespace {

dispenso::ParForOptions nestedFanOutOptions(bool fanOut, uint32_t minItems) {
  dispenso::ParForOptions options;
  options.nestedFanOut = fanOut;
  options.nestedFanOutMinItems = minItems;
  return options;
}

// Runs outerN outer items, each with an inner loop over innerN items (strategy `chunking`) that
// fans out under `innerOptions`, and checks every (outer, inner) pair runs exactly once.
void nestedFanOutExactlyOnce(
    int outerN,
    int innerN,
    dispenso::ParForChunking chunking,
    dispenso::ParForOptions innerOptions) {
  dispenso::ThreadPool pool(6);
  std::vector<std::atomic<int>> matrix(static_cast<size_t>(outerN) * innerN);
  for (auto& a : matrix) {
    a.store(0, std::memory_order_relaxed);
  }
  dispenso::TaskSet outer(pool);
  dispenso::parallel_for(
      outer,
      dispenso::makeChunkedRange(0, outerN, dispenso::ParForChunking::kAdaptive),
      [&](int o0, int o1) {
        for (int o = o0; o < o1; ++o) {
          dispenso::TaskSet inner(pool);
          dispenso::parallel_for(
              inner,
              dispenso::makeChunkedRange(0, innerN, chunking),
              [&matrix, o, innerN](int i0, int i1) {
                for (int i = i0; i < i1; ++i) {
                  matrix[static_cast<size_t>(o) * innerN + i].fetch_add(
                      1, std::memory_order_relaxed);
                }
              },
              innerOptions);
        }
      });
  expectExactlyOnce(matrix);
}

// Returns how many distinct threads ran the chunks of one inner loop. With waitForSecond, each
// inner chunk waits (up to a timeout) until a second thread has joined that loop, so an inner loop
// that fans out reports at least 2. An inner loop that runs inline always reports exactly 1.
size_t threadsInNestedLoop(dispenso::ParForOptions innerOptions, int innerN, bool waitForSecond) {
  dispenso::ThreadPool pool(4);
  std::mutex mtx;
  std::set<std::thread::id> ids;
  std::atomic<int> joined(0);
  dispenso::TaskSet outer(pool);
  // Four outer items, so the outer loop really fans out (and its chunks count as nested); only
  // item 0 runs the inner loop, leaving the other threads free to join it.
  dispenso::parallel_for(
      outer,
      dispenso::makeChunkedRange(0, 4, dispenso::ParForChunking::kStatic),
      [&](int o0, int o1) {
        if (o0 > 0 || o1 <= 0) {
          return;
        }
        dispenso::TaskSet inner(pool);
        dispenso::parallel_for(
            inner,
            dispenso::makeChunkedRange(0, innerN, dispenso::ParForChunking::kStatic),
            [&](int, int) {
              bool isNew;
              {
                std::lock_guard<std::mutex> lk(mtx);
                isNew = ids.insert(std::this_thread::get_id()).second;
              }
              if (isNew) {
                joined.fetch_add(1, std::memory_order_acq_rel);
              }
              auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
              while (waitForSecond && joined.load(std::memory_order_acquire) < 2 &&
                     std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
              }
            },
            innerOptions);
      });
  return ids.size();
}

} // namespace

TEST(ChunkedFor, NestedFanOutAdaptive) {
  nestedFanOutExactlyOnce(
      3, 5000, dispenso::ParForChunking::kAdaptive, nestedFanOutOptions(true, 16));
}

TEST(ChunkedFor, NestedFanOutStatic) {
  nestedFanOutExactlyOnce(
      3, 5000, dispenso::ParForChunking::kStatic, nestedFanOutOptions(true, 16));
}

TEST(ChunkedFor, NestedFanOutStress) {
  nestedFanOutExactlyOnce(
      64, 2000, dispenso::ParForChunking::kAdaptive, nestedFanOutOptions(true, 16));
}

TEST(ChunkedFor, NestedFanOutFansOut) {
  EXPECT_GE(threadsInNestedLoop(nestedFanOutOptions(true, 16), 64, true), 2u);
}

TEST(ChunkedFor, NestedFanOutOffRunsInline) {
  EXPECT_EQ(threadsInNestedLoop(nestedFanOutOptions(false, 16), 64, false), 1u);
}

TEST(ChunkedFor, NestedFanOutBelowMinItemsRunsInline) {
  EXPECT_EQ(threadsInNestedLoop(nestedFanOutOptions(true, 1024), 64, false), 1u);
}

// nestedFanOut applies only to the loop it is passed to: here the second level sets it and fans
// out, while the third level keeps the default options and runs inline.
TEST(ChunkedFor, NestedFanOutOnlyWhereSet) {
  dispenso::ThreadPool pool(6);
  const int a = 2;
  const int b = 64;
  const int c = 64;
  std::vector<std::atomic<int>> matrix(static_cast<size_t>(a) * b * c);
  for (auto& v : matrix) {
    v.store(0, std::memory_order_relaxed);
  }
  std::atomic<int> multiThreadInnermost(0);
  auto options = nestedFanOutOptions(true, 16);
  dispenso::TaskSet top(pool);
  dispenso::parallel_for(
      top,
      dispenso::makeChunkedRange(0, a, dispenso::ParForChunking::kStatic),
      [&](int a0, int a1) {
        for (int ai = a0; ai < a1; ++ai) {
          dispenso::TaskSet mid(pool);
          dispenso::parallel_for(
              mid,
              dispenso::makeChunkedRange(0, b, dispenso::ParForChunking::kStatic),
              [&](int b0, int b1) {
                for (int bi = b0; bi < b1; ++bi) {
                  const auto caller = std::this_thread::get_id();
                  std::atomic<bool> other(false);
                  dispenso::TaskSet low(pool);
                  dispenso::parallel_for(
                      low,
                      dispenso::makeChunkedRange(0, c, dispenso::ParForChunking::kStatic),
                      [&](int c0, int c1) {
                        if (std::this_thread::get_id() != caller) {
                          other.store(true, std::memory_order_relaxed);
                        }
                        for (int ci = c0; ci < c1; ++ci) {
                          matrix[(static_cast<size_t>(ai) * b + bi) * c + ci].fetch_add(
                              1, std::memory_order_relaxed);
                        }
                      });
                  if (other.load(std::memory_order_relaxed)) {
                    multiThreadInnermost.fetch_add(1, std::memory_order_relaxed);
                  }
                }
              },
              options);
        }
      });
  expectExactlyOnce(matrix);
  EXPECT_EQ(multiThreadInnermost.load(), 0);
}

// A loop body that blocks (without stealing) on another pool task finishes once a free pool
// thread runs that task. Two chunks and two pool threads: whichever thread blocks in chunk 0, a
// pool thread is left to run the task. (With no free thread this would deadlock: the waiting caller
// runs only its own loop, see docs/blocking_and_deadlock.md.)
TEST(ChunkedFor, StaticBodyBlockedOnPoolTaskRunsOnAFreeThread) {
  dispenso::ThreadPool pool(2);
  for (int rep = 0; rep < 200; ++rep) {
    std::atomic<bool> released(false);
    bool ok = true;
    dispenso::TaskSet tasks(pool);
    dispenso::parallel_for(
        tasks,
        dispenso::makeChunkedRange(0, 2, dispenso::ParForChunking::kStatic),
        [&](int start, int) {
          if (start != 0) {
            return;
          }
          pool.schedule(
              [&released]() { released.store(true, std::memory_order_release); },
              dispenso::ForceQueuingTag());
          auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
          while (!released.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() > deadline) {
              ok = false;
              return;
            }
          }
        });
    ASSERT_TRUE(ok) << "blocked chunk was never released, rep " << rep;
    // The releasing task may still be queued if the blocked chunk timed out; let it drain.
    while (!released.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }
}
