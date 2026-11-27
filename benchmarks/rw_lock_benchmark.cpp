/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/platform.h>

// This benchmark relies on shared_lock from C++17
#if DISPENSO_CPLUSPLUS >= 201703L

#include <dispenso/distributed_rw_lock.h>
#include <dispenso/rw_lock.h>

#include <algorithm>
#include <map>
#include <vector>

#include <shared_mutex>

#include <dispenso/task_set.h>

#include "thread_benchmark_common.h"

constexpr size_t kNumValues = 1 << 20;

// Precondition: Start < writePeriod.  Note that this is enforced in BM_serial and BM_parallel
template <typename MtxType>
int64_t iterate(MtxType& mtx, std::vector<int64_t>& values, int start, int writePeriod) {
  int64_t total = 0;
  int w = start;
  for (auto& p : values) {
    if (w++ == writePeriod) {
      std::lock_guard<MtxType> lk(mtx);
      ++p;
      w = 0;
    } else {
      std::shared_lock<MtxType> lk(mtx);
      total += p;
    }
  }
  return total;
}

struct NopMutex {
  void lock() {}
  void unlock() {}
  void lock_shared() {}
  void unlock_shared() {}
};

template <typename MutexT>
void BM_serial(benchmark::State& state) {
  int writePeriod = static_cast<int>(state.range(0));
  std::vector<int64_t> values(kNumValues);
  int64_t total = 0;
  MutexT mtx;
  int start = 0;
  for (auto UNUSED_VAR : state) {
    total += iterate(mtx, values, start++, writePeriod);
    if (start == writePeriod) {
      start = 0;
    }
  }

  benchmark::DoNotOptimize(total);
}

static void CustomArgumentsSerial(benchmark::internal::Benchmark* b) {
  for (int j : {2, 8, 128, 512}) {
    b->Args({j});
  }
}

template <typename MutexT>
void BM_parallel(benchmark::State& state) {
  int concurrency = static_cast<int>(state.range(0));
  int writePeriod = static_cast<int>(state.range(1));
  std::vector<int64_t> values(kNumValues);
  std::atomic<int64_t> total(0);
  MutexT mtx;
  int start = 0;

  dispenso::ThreadPool pool(concurrency);
  dispenso::TaskSet tasks(pool);
  for (auto UNUSED_VAR : state) {
    for (int c = 0; c < concurrency; ++c) {
      tasks.schedule([&total, start, &mtx, &values, writePeriod]() {
        total.fetch_add(iterate(mtx, values, start, writePeriod), std::memory_order_acq_rel);
      });
      if (++start == writePeriod) {
        start = 0;
      }
    }
    tasks.wait();
  }

  benchmark::DoNotOptimize(total.load(std::memory_order_acquire));
}

// DISPENSO_BENCH_ALL_RWLOCK adds diagnostic cases to both sweeps below: cases whose outcome is
// already known (a lock used outside what it is for) and that take most of this benchmark's run
// time on a large machine. Leave it off for regular benchmarking and comparisons; turn it on when
// working on those cases.
//
// Every sweep takes its thread counts from benchmarkThreadCounts(), so it follows the machine (and
// any affinity mask). A contended lock needs at least 2 threads.
inline std::vector<int> contendedThreadCounts() {
  std::vector<int> counts;
  for (int n : benchmarkThreadCounts()) {
    if (n >= 2) {
      counts.push_back(n);
    }
  }
  return counts;
}

// The ends of the small-pool part of benchmarkThreadCounts() (its powers of 2 up to 8): 2 and 8
// threads on a machine with 8 or more, fewer below that. The default sweeps stop at these counts
// where higher counts re-measure a known outcome.
inline std::vector<int> smallContendedThreadCounts() {
  std::vector<int> small;
  for (int n : contendedThreadCounts()) {
    if (n <= 8) {
      small.push_back(n);
    }
  }
  if (small.size() > 2) {
    small = {small.front(), small.back()};
  }
  return small;
}

inline std::vector<int> withMax(std::vector<int> counts) {
  const int hw = benchmarkMaxThreads();
  if (hw >= 2 && (counts.empty() || counts.back() != hw)) {
    counts.push_back(hw);
  }
  return counts;
}

// RWLock is a single-word spin lock: cache-line bouncing makes it impractical beyond a few
// threads, so the default sweep is the small-pool counts; the diagnostic sweep runs every count.
static void CustomArgumentsRWLock(benchmark::internal::Benchmark* b) {
#if defined(DISPENSO_BENCH_ALL_RWLOCK)
  const std::vector<int> threads = contendedThreadCounts();
#else
  const std::vector<int> threads = smallContendedThreadCounts();
#endif
  for (int j : {2, 8, 128, 512}) {
    for (int s : threads) {
      b->Args({s, j});
    }
  }
}

// Scalable locks (shared_mutex, DistributedRWLock) are designed for high thread
// counts and read-heavy use: the read-heavy periods (128, 512) run up to hw threads.
//
// A sharded lock's writer must take every shard, so write-heavy contention
// convoys super-linearly: measured on a 166-thread host, DistributedRWLock<16>
// at writePeriod=2 costs 298ms at 2 threads, 2.9s at 8, but 706s at 166 and
// 1720s at 332 -- roughly threads^1.8. The small-pool counts already show that
// (DistributedRWLock is ~20x slower than std::shared_mutex at 8 threads), so the
// write-heavy periods (2, 8) stop there by default. On a 112-thread Windows host
// the 32- and 64-thread write-heavy cells took 78% of the benchmark's ~40
// minutes, and the 2x hw oversubscription cells another 13%; both are in the
// diagnostic sweep only, which runs every count (write-heavy up to half the
// machine, read-heavy up to 2x hw).
static void CustomArgumentsScalable(benchmark::internal::Benchmark* b) {
#if defined(DISPENSO_BENCH_ALL_RWLOCK)
  const int hw = benchmarkMaxThreads();
  std::vector<int> readHeavyThreads = contendedThreadCounts();
  if (hw >= 2) {
    readHeavyThreads.push_back(2 * hw);
  }
  std::vector<int> writeHeavyThreads;
  for (int n : contendedThreadCounts()) {
    if (n == 2 || n <= hw / 2) {
      writeHeavyThreads.push_back(n);
    }
  }
#else
  const std::vector<int> readHeavyThreads = withMax(smallContendedThreadCounts());
  const std::vector<int> writeHeavyThreads = smallContendedThreadCounts();
#endif // DISPENSO_BENCH_ALL_RWLOCK
  for (int j : {2, 8, 128, 512}) {
    const std::vector<int>& threads = (j <= 8) ? writeHeavyThreads : readHeavyThreads;
    for (int s : threads) {
      b->Args({s, j});
    }
  }
}

BENCHMARK_TEMPLATE(BM_serial, NopMutex)->Apply(CustomArgumentsSerial)->UseRealTime();

BENCHMARK_TEMPLATE(BM_serial, std::shared_mutex)->Apply(CustomArgumentsSerial)->UseRealTime();

BENCHMARK_TEMPLATE(BM_serial, dispenso::RWLock)->Apply(CustomArgumentsSerial)->UseRealTime();

BENCHMARK_TEMPLATE(BM_serial, dispenso::DistributedRWLock<16>)
    ->Apply(CustomArgumentsSerial)
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_parallel, std::shared_mutex)->Apply(CustomArgumentsScalable)->UseRealTime();

BENCHMARK_TEMPLATE(BM_parallel, dispenso::RWLock)->Apply(CustomArgumentsRWLock)->UseRealTime();

BENCHMARK_TEMPLATE(BM_parallel, dispenso::DistributedRWLock<16>)
    ->Apply(CustomArgumentsScalable)
    ->UseRealTime();

#endif // C++17
