/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Overlapping jobs: K external threads each launch parallel jobs back to back on one shared pool,
// so jobs from different launchers overlap. Every other benchmark launches one job at a time (or
// nests jobs inside one); this one measures what a job costs when others are running at the same
// time: per-job latency (launch to return), how many threads took part in each job, and the
// fraction of jobs no other thread helped with.
//
//   pfor    parallel_for over the items
//   region  recursive two-way split over the items (dispenso: job region with jobSpawn; TBB:
//           parallel_invoke)
//
// Sizes: short jobs are ~50 us of single-threaded work, long ones ~3 ms. Args are
// (launchers, kind, size).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#endif // !_WIN32

#include <dispenso/detail/job_region.h>
#include <dispenso/parallel_for.h>

#include "thread_benchmark_common.h"

#if !defined(BENCHMARK_WITHOUT_TBB)
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>
#include "tbb_compat.h"
#endif // !BENCHMARK_WITHOUT_TBB

namespace {

// The pool spans the CPUs this process may run on, as dispenso's default pool and TBB's do.
int poolThreads() {
  static const int n = benchmarkMaxThreads();
  return n;
}

constexpr uint32_t kItemWork = 32; // LCG steps per item, ~40-50 ns
constexpr size_t kShortItems = 1024;
constexpr size_t kLongItems = 65536;
size_t g_grain = 16;
constexpr int kJobsPerLauncher = 8; // per benchmark iteration

enum Kind { kPfor = 0, kRegion = 1 };

inline uint64_t work(uint64_t x) {
  for (uint32_t i = 0; i < kItemWork; ++i) {
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  }
  return x;
}

// Counts the distinct threads that ran items of a job: a thread bumps the count the first time it
// runs an item of that job.
std::atomic<uint64_t> g_jobIds{0};
thread_local uint64_t t_lastJob = 0;

// Read-mostly id and the two counters on lines of their own: every item reads id, and joining
// threads write the counters.
struct Job {
  alignas(128) uint64_t id = 0;
  alignas(128) std::atomic<uint32_t> threads{0};
  alignas(128) std::atomic<uint64_t> sink{0};
  void item(size_t i) {
    if (t_lastJob != id) {
      t_lastJob = id;
      threads.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t v = work(i + id);
    if ((v & 0xffff) == 0) {
      sink.fetch_add(1, std::memory_order_relaxed);
    }
  }
  void range(size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      item(i);
    }
  }
};

struct Stats {
  std::vector<double> latUs;
  std::vector<uint32_t> threads;
};

// K persistent launcher threads; each iteration every launcher runs kJobsPerLauncher jobs.
class Launchers {
 public:
  template <typename RunJob>
  Launchers(int k, RunJob runJob) : stats_(static_cast<size_t>(k)) {
    for (int t = 0; t < k; ++t) {
      threads_.emplace_back([this, t, runJob]() {
        uint64_t seen = 0;
        Stats& st = stats_[static_cast<size_t>(t)];
        for (;;) {
          {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&] { return gen_ != seen || quit_; });
            if (quit_) {
              return;
            }
            seen = gen_;
          }
          for (int j = 0; j < kJobsPerLauncher; ++j) {
            Job job;
            job.id = g_jobIds.fetch_add(1, std::memory_order_relaxed) + 1;
            auto t0 = std::chrono::steady_clock::now();
            runJob(job);
            auto t1 = std::chrono::steady_clock::now();
            st.latUs.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            st.threads.push_back(job.threads.load(std::memory_order_relaxed));
          }
          {
            std::lock_guard<std::mutex> lk(mtx_);
            if (--running_ == 0) {
              doneCv_.notify_one();
            }
          }
        }
      });
    }
  }
  void runIteration() {
    std::unique_lock<std::mutex> lk(mtx_);
    running_ = static_cast<int>(threads_.size());
    ++gen_;
    cv_.notify_all();
    doneCv_.wait(lk, [&] { return running_ == 0; });
  }
  ~Launchers() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      quit_ = true;
      cv_.notify_all();
    }
    for (auto& t : threads_) {
      t.join();
    }
  }
  void report(benchmark::State& state) {
    std::vector<double> lat, latSolo, latHelped;
    size_t solo = 0;
    double thr = 0;
    for (auto& s : stats_) {
      lat.insert(lat.end(), s.latUs.begin(), s.latUs.end());
      for (size_t i = 0; i < s.threads.size(); ++i) {
        uint32_t n = s.threads[i];
        thr += n;
        solo += n <= 1;
        (n <= 1 ? latSolo : latHelped).push_back(s.latUs[i]);
      }
    }
    auto p99of = [](std::vector<double>& v) {
      if (v.empty())
        return 0.0;
      std::sort(v.begin(), v.end());
      return v[std::min(v.size() - 1, static_cast<size_t>(0.99 * static_cast<double>(v.size())))];
    };
    state.counters["p99_solo_us"] = p99of(latSolo);
    state.counters["p99_helped_us"] = p99of(latHelped);
    {
      size_t slow = 0, slowSolo = 0;
      for (auto& s : stats_)
        for (size_t i = 0; i < s.latUs.size(); ++i)
          if (s.latUs[i] > 1000) {
            ++slow;
            slowSolo += s.threads[i] <= 1;
          }
      state.counters["slow_pct"] =
          lat.empty() ? 0 : 100.0 * static_cast<double>(slow) / static_cast<double>(lat.size());
      state.counters["slow_solo_pct"] =
          slow ? 100.0 * static_cast<double>(slowSolo) / static_cast<double>(slow) : 0;
    }
    if (lat.empty()) {
      return;
    }
    std::sort(lat.begin(), lat.end());
    auto pct = [&](double p) {
      return lat[std::min(
          lat.size() - 1, static_cast<size_t>(p * static_cast<double>(lat.size())))];
    };
    state.counters["p50_us"] = pct(0.5);
    state.counters["p99_us"] = pct(0.99);
    state.counters["max_us"] = lat.back();
    state.counters["thr_per_job"] = thr / static_cast<double>(lat.size());
    state.counters["solo_pct"] =
        100.0 * static_cast<double>(solo) / static_cast<double>(lat.size());
  }

 private:
  std::vector<Stats> stats_;
  std::vector<std::thread> threads_;
  std::mutex mtx_;
  std::condition_variable cv_;
  std::condition_variable doneCv_;
  uint64_t gen_ = 0;
  int running_ = 0;
  bool quit_ = false;
};

struct CpuMeter {
  double start = now();
  static double now() {
#if defined(_WIN32)
    return processCpuSeconds() * 1e3;
#else
    rusage r;
    getrusage(RUSAGE_SELF, &r);
    return static_cast<double>(r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1e3 +
        static_cast<double>(r.ru_utime.tv_usec + r.ru_stime.tv_usec) * 1e-3;
#endif // _WIN32
  }
  void report(benchmark::State& state) {
    state.counters["cpu_ms"] =
        (now() - start) / static_cast<double>(std::max<int64_t>(1, state.iterations()));
  }
};

size_t itemsFor(int64_t size) {
  return size == 0 ? kShortItems : kLongItems;
}

template <typename RunJob>
void runCase(benchmark::State& state, RunJob runJob) {
  Launchers launchers(static_cast<int>(state.range(0)), runJob);
  launchers.runIteration(); // warm the launchers and the pool
  CpuMeter cpu;
  for (auto UNUSED_VAR : state) {
    launchers.runIteration();
  }
  cpu.report(state);
  launchers.report(state);
}

void dispensoRegionSplit(Job& job, size_t b, size_t e) {
  while (e - b > g_grain) {
    size_t m = b + (e - b) / 2;
    dispenso::detail::jobSpawn([&job, b, m]() { dispensoRegionSplit(job, b, m); });
    b = m;
  }
  job.range(b, e);
}

void BM_dispenso(benchmark::State& state) {
  g_grain = 16;
  dispenso::resizeGlobalThreadPool(poolThreads() - 1);
  auto& pool = dispenso::globalThreadPool();
  const size_t n = itemsFor(state.range(2));
  if (state.range(1) == kPfor) {
    runCase(state, [n](Job& job) {
      dispenso::parallel_for(size_t{0}, n, [&job](size_t i) { job.item(i); });
    });
  } else {
    runCase(state, [n, &pool](Job& job) {
      dispenso::detail::jobRegion(pool, [&job, n]() { dispensoRegionSplit(job, 0, n); });
    });
  }
}

#if !defined(BENCHMARK_WITHOUT_TBB)
void tbbRegionSplit(Job& job, size_t b, size_t e) {
  if (e - b <= g_grain) {
    job.range(b, e);
    return;
  }
  size_t m = b + (e - b) / 2;
  tbb::parallel_invoke(
      [&job, b, m]() { tbbRegionSplit(job, b, m); }, [&job, m, e]() { tbbRegionSplit(job, m, e); });
}

void BM_tbb(benchmark::State& state) {
  g_grain = 16;
  tbb_compat::task_scheduler_init init(poolThreads());
  const size_t n = itemsFor(state.range(2));
  if (state.range(1) == kPfor) {
    runCase(state, [n](Job& job) {
      tbb::parallel_for(size_t{0}, n, [&job](size_t i) { job.item(i); });
    });
  } else {
    runCase(state, [n](Job& job) { tbbRegionSplit(job, 0, n); });
  }
}
#endif // !BENCHMARK_WITHOUT_TBB

// A large region on a cold pool: the pool sits idle long enough for its threads to park before
// each job (the idle time is not timed). Args: items.
void BM_dispenso_cold(benchmark::State& state) {
  g_grain = static_cast<size_t>(state.range(1));
  const int idleMs = static_cast<int>(state.range(2));
  dispenso::resizeGlobalThreadPool(poolThreads() - 1);
  auto& pool = dispenso::globalThreadPool();
  const size_t n = static_cast<size_t>(state.range(0));
  uint32_t thr = 0;
  int64_t jobs = 0;
  for (auto UNUSED_VAR : state) {
    state.PauseTiming();
    if (idleMs > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(idleMs));
    Job job;
    job.id = g_jobIds.fetch_add(1, std::memory_order_relaxed) + 1;
    state.ResumeTiming();
    dispenso::detail::jobRegion(pool, [&job, n]() { dispensoRegionSplit(job, 0, n); });
    thr += job.threads.load(std::memory_order_relaxed);
    ++jobs;
  }
  state.counters["thr_per_job"] =
      static_cast<double>(thr) / static_cast<double>(std::max<int64_t>(jobs, 1));
}
#if !defined(BENCHMARK_WITHOUT_TBB)
void BM_tbb_cold(benchmark::State& state) {
  g_grain = static_cast<size_t>(state.range(1));
  const int idleMs = static_cast<int>(state.range(2));
  tbb_compat::task_scheduler_init init(poolThreads());
  const size_t n = static_cast<size_t>(state.range(0));
  uint32_t thr = 0;
  int64_t jobs = 0;
  for (auto UNUSED_VAR : state) {
    state.PauseTiming();
    if (idleMs > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(idleMs));
    Job job;
    job.id = g_jobIds.fetch_add(1, std::memory_order_relaxed) + 1;
    state.ResumeTiming();
    tbbRegionSplit(job, 0, n);
    thr += job.threads.load(std::memory_order_relaxed);
    ++jobs;
  }
  state.counters["thr_per_job"] =
      static_cast<double>(thr) / static_cast<double>(std::max<int64_t>(jobs, 1));
}
#endif // !BENCHMARK_WITHOUT_TBB

// A fixed count: the idle time between jobs is not timed, so a time-based run would sit through
// as many idle periods as it takes to accumulate its timed minimum (over an hour per sweep).
constexpr int kColdIterations = 40;

void coldCases(benchmark::internal::Benchmark* b) {
  b->ArgNames({"items", "grain", "idle_ms"});
  for (int idle : {0, 50}) {
    for (int grain : {16, 256}) {
      for (int items : {65536, 1 << 20}) {
        b->Args({items, grain, idle});
      }
    }
  }
}

// Launcher counts: benchmarkThreadCounts() up to half the machine, so the launchers and the pool
// they share do not by themselves oversubscribe the CPUs (1, 2, 4, 8, 32, 56 on 112 CPUs; 1, 2, 4
// on 10). Each launcher is a thread of its own, on top of the pool.
std::vector<int> launcherCounts() {
  std::vector<int> counts;
  const int half = std::max(1, benchmarkMaxThreads() / 2);
  for (int n : benchmarkThreadCounts()) {
    if (n <= half) {
      counts.push_back(n);
    }
  }
  return counts;
}

void cases(benchmark::internal::Benchmark* b) {
  b->ArgNames({"launchers", "kind", "size"});
  for (int size : {0, 1}) {
    for (int kind : {kPfor, kRegion}) {
      for (int k : launcherCounts()) {
        b->Args({k, kind, size});
      }
    }
  }
}

} // namespace

BENCHMARK(BM_dispenso)->Apply(cases)->UseRealTime()->Unit(benchmark::kMicrosecond);
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb)->Apply(cases)->UseRealTime()->Unit(benchmark::kMicrosecond);
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK(BM_dispenso_cold)
    ->Apply(coldCases)
    ->Iterations(kColdIterations)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb_cold)
    ->Apply(coldCases)
    ->Iterations(kColdIterations)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK_MAIN();
