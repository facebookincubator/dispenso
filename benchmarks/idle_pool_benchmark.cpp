/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * Benchmarks for thread pool behavior under low/idle workloads.
 * Tests CPU usage and responsiveness when threads are mostly waiting.
 */

#include <algorithm>
#include <chrono>
#include <cstdint>

#include <dispenso/parallel_for.h>
#include <dispenso/task_set.h>

#if !defined(BENCHMARK_WITHOUT_TBB)
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_group.h>
#include "tbb_compat.h"
#endif // !BENCHMARK_WITHOUT_TBB

#include "thread_benchmark_common.h"

using namespace std::chrono_literals;

static constexpr int kSmallSize = 1000;
static constexpr int kMediumSize = 10000;
static constexpr int kLargeSize = 1000000;

struct alignas(64) Work {
  size_t count = 0;

  void operator+=(size_t o) {
    count += o;
  }
};

Work g_work[1025];
std::atomic<int> g_tCounter{0};
inline int testTid() {
  static DISPENSO_THREAD_LOCAL int t = -1;
  if (t < 0) {
    t = g_tCounter.fetch_add(1, std::memory_order_acq_rel);
  }
  return t;
}

inline Work& work() {
  static DISPENSO_THREAD_LOCAL Work* w = nullptr;

  if (!w) {
    if (testTid() == 0) {
      w = g_work + 1024;
    } else {
      w = g_work + (testTid() & 1023);
    }
  }
  return *w;
}

// Mixed-cost chains. The plain mostly_idle chain gives every task the same trivial cost, which
// would reward a scheduler for assuming a task's successor is as cheap as the task itself. These
// chains give task i a cost from a fixed sequence (the same for every library): 90% trivial, 9%
// about 10 us of work, 1% about 500 us. kWorkThenSchedule does the task's work and then schedules
// its successor, so the chain is serial and only hand-off cost matters. kScheduleThenWork
// schedules the successor first and then does the work, so a scheduler that keeps the successor
// waiting behind an expensive task, instead of letting another thread take it, serializes work
// that could overlap.
enum ChainOrder { kWorkThenSchedule, kScheduleThenWork };

static constexpr uint32_t kMediumCostIters = 5000;
static constexpr uint32_t kHeavyCostIters = 250000;

inline uint32_t chainCostIters(int i) {
  uint32_t h = static_cast<uint32_t>(i) * 2654435761u;
  uint32_t pct = (h >> 16) % 100;
  return pct < 1 ? kHeavyCostIters : (pct < 10 ? kMediumCostIters : 0);
}

inline void chainWork(int i) {
  uint32_t iters = chainCostIters(i);
  uint64_t x = static_cast<uint64_t>(i) + 1;
  for (uint32_t k = 0; k < iters; ++k) {
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    benchmark::DoNotOptimize(x);
  }
  work() += static_cast<size_t>(x & 1);
}

#if !defined(BENCHMARK_WITHOUT_TBB)
void BM_tbb_mostly_idle(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0));
  const int num_elements = static_cast<int>(state.range(1));

  struct Recurse {
    void operator()() const {
      work() += i;
      if (i < num_elements) {
        ++i;
        g->run(*this);
      }
    }

    mutable int i;
    mutable tbb::task_group* g;
    int num_elements;
  };

  tbb_compat::task_scheduler_init initsched(num_threads);

  startRusage();

  for (auto UNUSED_VAR : state) {
    tbb::task_group g;
    Recurse rec;
    rec.i = 0;
    rec.g = &g;
    rec.num_elements = num_elements;
    rec();
    g.wait();
  }
  endRusage(state);
}

template <ChainOrder kOrder>
void BM_tbb_mixed_chain(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0));
  const int num_elements = static_cast<int>(state.range(1));

  struct Link {
    void operator()() const {
      if (kOrder == kWorkThenSchedule) {
        chainWork(i);
      }
      if (i < num_elements) {
        g->run(Link{i + 1, g, num_elements});
      }
      if (kOrder == kScheduleThenWork) {
        chainWork(i);
      }
    }

    int i;
    tbb::task_group* g;
    int num_elements;
  };

  tbb_compat::task_scheduler_init initsched(num_threads);

  startRusage();

  for (auto UNUSED_VAR : state) {
    tbb::task_group g;
    Link{0, &g, num_elements}();
    g.wait();
  }
  endRusage(state);
}

void BM_tbb_very_idle(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0));

  tbb_compat::task_scheduler_init initsched(num_threads);

  startRusage();

  for (auto UNUSED_VAR : state) {
    tbb::task_group g;
    g.run([]() {});
    std::this_thread::sleep_for(100ms);
    g.run([]() {});
    g.wait();
  }
  endRusage(state);
}
#endif // !BENCHMARK_WITHOUT_TBB

void BM_dispenso_mostly_idle(benchmark::State& state) {
  const int num_threads = std::max<int>(1, static_cast<int>(state.range(0) - 1));
  const int num_elements = static_cast<int>(state.range(1));

  struct Recurse {
    void operator()() {
      work() += i;
      if (i < num_elements) {
        ++i;
        tasks->schedule(*this);
      }
    }

    int i;
    dispenso::ConcurrentTaskSet* tasks;
    int num_elements;
  };

  dispenso::ThreadPool pool(num_threads);

  startRusage();

  for (auto UNUSED_VAR : state) {
    dispenso::ConcurrentTaskSet tasks(pool);
    Recurse rec;
    rec.i = 0;
    rec.tasks = &tasks;
    rec.num_elements = num_elements;
    rec();
    tasks.wait();
  }

  endRusage(state);
}

template <ChainOrder kOrder>
void BM_dispenso_mixed_chain(benchmark::State& state) {
  const int num_threads = std::max<int>(1, static_cast<int>(state.range(0) - 1));
  const int num_elements = static_cast<int>(state.range(1));

  struct Link {
    void operator()() const {
      if (kOrder == kWorkThenSchedule) {
        chainWork(i);
      }
      if (i < num_elements) {
        tasks->schedule(Link{i + 1, tasks, num_elements});
      }
      if (kOrder == kScheduleThenWork) {
        chainWork(i);
      }
    }

    int i;
    dispenso::ConcurrentTaskSet* tasks;
    int num_elements;
  };

  dispenso::ThreadPool pool(num_threads);

  startRusage();

  for (auto UNUSED_VAR : state) {
    dispenso::ConcurrentTaskSet tasks(pool);
    Link{0, &tasks, num_elements}();
    tasks.wait();
  }

  endRusage(state);
}

void BM_dispenso_very_idle(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0) - 1);
  dispenso::ThreadPool pool(num_threads);
  startRusage();

  for (auto UNUSED_VAR : state) {
    dispenso::TaskSet tasks(pool);
    tasks.schedule([]() {});
    std::this_thread::sleep_for(100ms);
    tasks.schedule([]() {});
    // TaskSet destructor waits for both tasks, mirroring TBB's g.wait()
  }

  endRusage(state);
}

// Periodic-burst pattern: pool sits truly idle most of the time, then a real
// parallel workload (large dot product) fires in a burst. Designed to validate
// (a) that idle threads don't burn CPU between bursts, (b) that wake fan-out
// is fast when the burst arrives. 5 ms is well past the spin window
// (kMaxSpinTimeoutSec is 128 µs on Linux, 256 µs on Windows) and far past
// futex_wait / WaitOnAddress entry latency on every supported platform,
// so workers have unambiguously parked. Going lower than ~3 ms risks
// catching the tail of the spin phase on Windows.
static constexpr int kBurstSleepMs = 5;
static constexpr int kBurstVecSize = 1 << 20; // 1M doubles

struct DotProductData {
  std::vector<double> a;
  std::vector<double> b;
  explicit DotProductData(int n) : a(n), b(n) {
    for (int i = 0; i < n; ++i) {
      a[i] = i * 1e-6;
      b[i] = (n - i) * 1e-6;
    }
  }
};

#if !defined(BENCHMARK_WITHOUT_TBB)
void BM_tbb_periodic_burst(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0));
  DotProductData data(kBurstVecSize);
  tbb_compat::task_scheduler_init initsched(num_threads);

  startRusage();
  for (auto UNUSED_VAR : state) {
    state.PauseTiming();
    std::this_thread::sleep_for(std::chrono::milliseconds(kBurstSleepMs));
    state.ResumeTiming();

    tbb::parallel_for(
        tbb::blocked_range<int>(0, kBurstVecSize), [&](const tbb::blocked_range<int>& r) {
          double s = 0.0;
          for (int i = r.begin(); i != r.end(); ++i) {
            s += data.a[i] * data.b[i];
          }
          benchmark::DoNotOptimize(s);
        });
  }
  endRusage(state);
}
#endif // !BENCHMARK_WITHOUT_TBB

void BM_dispenso_periodic_burst(benchmark::State& state) {
  const int num_threads = std::max<int>(1, static_cast<int>(state.range(0) - 1));
  DotProductData data(kBurstVecSize);
  dispenso::ThreadPool pool(num_threads);

  startRusage();
  for (auto UNUSED_VAR : state) {
    state.PauseTiming();
    std::this_thread::sleep_for(std::chrono::milliseconds(kBurstSleepMs));
    state.ResumeTiming();

    dispenso::TaskSet ts(pool);
    dispenso::parallel_for(ts, 0, kBurstVecSize, [&](int begin, int end) {
      double s = 0.0;
      for (int i = begin; i < end; ++i) {
        s += data.a[i] * data.b[i];
      }
      benchmark::DoNotOptimize(s);
    });
  }
  endRusage(state);
}

static void CustomArgumentsBurst(benchmark::internal::Benchmark* b) {
  const int kMax = static_cast<int>(std::thread::hardware_concurrency());
  int last = 0;
  for (int n = 1; n <= kMax; n *= 4) {
    b->Args({n});
    last = n;
  }
  if (last != kMax) {
    b->Args({kMax});
  }
}

static void CustomArguments(benchmark::internal::Benchmark* b) {
  for (int j : {kSmallSize, kMediumSize, kLargeSize}) {
    for (int s : benchmarkThreadCounts()) {
      b->Args({s, j});
    }
  }
}

// Mixed-cost chains: 1K and 10K links (10K holds about 100 heavy and 900 medium tasks, about
// 60 ms of work in all). From 2 threads: dispenso's chains use a pool of at least one thread plus
// the caller (a pool of none would run each link inline, recursing once per link), so at 1 thread
// it would have 2 threads to TBB's 1.
static void CustomArgumentsMixed(benchmark::internal::Benchmark* b) {
  for (int j : {kSmallSize, kMediumSize}) {
    for (int s : benchmarkThreadCounts()) {
      if (s >= 2) {
        b->Args({s, j});
      }
    }
  }
}

static void CustomArgumentsVeryIdle(benchmark::internal::Benchmark* b) {
  for (int s : benchmarkThreadCounts()) {
    b->Args({s});
  }
}

#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb_mostly_idle)->Apply(CustomArguments)->Unit(benchmark::kMicrosecond)->UseRealTime();
BENCHMARK_TEMPLATE(BM_tbb_mixed_chain, kWorkThenSchedule)
    ->Apply(CustomArgumentsMixed)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
BENCHMARK_TEMPLATE(BM_tbb_mixed_chain, kScheduleThenWork)
    ->Apply(CustomArgumentsMixed)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
BENCHMARK(BM_tbb_very_idle)
    ->Apply(CustomArgumentsVeryIdle)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
BENCHMARK(BM_tbb_periodic_burst)
    ->Apply(CustomArgumentsBurst)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK(BM_dispenso_mostly_idle)
    ->Apply(CustomArguments)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_mixed_chain, kWorkThenSchedule)
    ->Apply(CustomArgumentsMixed)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_mixed_chain, kScheduleThenWork)
    ->Apply(CustomArgumentsMixed)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
BENCHMARK(BM_dispenso_very_idle)
    ->Apply(CustomArgumentsVeryIdle)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
BENCHMARK(BM_dispenso_periodic_burst)
    ->Apply(CustomArgumentsBurst)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();

BENCHMARK_MAIN();
