/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <unordered_map>

#include <dispenso/parallel_for.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if !defined(BENCHMARK_WITHOUT_TBB)
#include "tbb/blocked_range.h"
#include "tbb/parallel_reduce.h"
#include "tbb_compat.h"
#endif // !BENCHMARK_WITHOUT_TBB

#include "thread_benchmark_common.h"

struct alignas(dispenso::kCacheLineSize) AlignedSum {
  int64_t value{0};
};

static uint32_t kSeed(8);
static constexpr int kSmallSize = 1000;
static constexpr int kMediumSize = 1000000;
static constexpr int kLargeSize = 100000000;

const std::vector<int>& getInputs(int num_elements) {
  static std::unordered_map<int, std::vector<int>> vecs;
  auto it = vecs.find(num_elements);
  if (it != vecs.end()) {
    return it->second;
  }
  // No need to use a high-quality rng for this test.
  srand(kSeed);
  std::vector<int> values;
  values.reserve(num_elements);
  for (int i = 0; i < num_elements; ++i) {
    values.push_back((rand() & 255) - 127);
  }
  auto res = vecs.emplace(num_elements, std::move(values));
  assert(res.second);
  return res.first->second;
}

void checkResults(const std::vector<int>& inputs, int64_t actual, int foo) {
  int64_t expected = 0;
  for (auto v : inputs) {
    expected += v * v - 3 * foo * v;
  }
  if (expected != actual) {
    std::cerr << "FAIL! " << expected << " vs " << actual << std::endl;
    abort();
  }
}

template <int num_elements>
void BM_serial(benchmark::State& state) {
  auto& input = getInputs(num_elements);
  int64_t sum = 0;
  int foo = 0;
  for (auto UNUSED_VAR : state) {
    sum = 0;
    ++foo;
    for (size_t i = 0; i < num_elements; ++i) {
      sum += input[i] * input[i] - 3 * foo * input[i];
    }
    // Each iteration overwrites sum, so without this every iteration but the last is dead code
    // and the compiler may elide the work being timed.
    benchmark::DoNotOptimize(sum);
  }
  checkResults(input, sum, foo);
}

template <dispenso::ParForChunking kChunking>
void runDispenso(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0) - 1);
  const int num_elements = static_cast<int>(state.range(1));

  dispenso::ThreadPool pool(num_threads);

  int64_t sum = 0;
  int foo = 0;

  dispenso::ParForOptions options;
  options.minItemsPerChunk = 50000;

  auto& input = getInputs(num_elements);
  for (auto UNUSED_VAR : state) {
    dispenso::TaskSet tasks(pool);

    std::vector<AlignedSum> sums;
    sums.reserve(num_threads + 1);
    ++foo;
    dispenso::parallel_for(
        tasks,
        sums,
        []() { return AlignedSum{}; },
        dispenso::makeChunkedRange(0, num_elements, kChunking),
        [&input, foo](AlignedSum& lsumStore, size_t i, size_t end) {
          int64_t lsum = 0;
          for (; i != end; ++i) {
            lsum += input[i] * input[i] - 3 * foo * input[i];
          }
          lsumStore.value += lsum;
        },
        options);
    sum = 0;
    for (auto& s : sums) {
      sum += s.value;
    }
  }

  checkResults(input, sum, foo);
}

// The benchmark dashboard publishes this as dispenso's line (_OFFICIAL_DISPENSO in
// scripts/generate_plotly_benchmarks.py), so it should use the method we recommend for this
// workload, chosen by measurement: kAdaptive. Every element costs the same, but at 100M elements
// the loop is memory bound, and on a two-socket machine the input sits on the node that filled it,
// so threads on the other socket run slower; kAdaptive moves work to the faster threads where
// kStatic waits for the slowest chunk (32-112 threads: 12-33% faster than kStatic, ahead of TBB).
// kStatic stays as BM_dispenso_static; it is faster for an 8-thread pool over 1M elements.
void BM_dispenso(benchmark::State& state) {
  runDispenso<dispenso::ParForChunking::kAdaptive>(state);
}

void BM_dispenso_static(benchmark::State& state) {
  runDispenso<dispenso::ParForChunking::kStatic>(state);
}

#if defined(_OPENMP)
void BM_omp(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0));
  const int num_elements = static_cast<int>(state.range(1));

  omp_set_num_threads(num_threads);

  int64_t sum = 0;

  int foo = 0;

  auto& input = getInputs(num_elements);
  for (auto UNUSED_VAR : state) {
    sum = 0;
    ++foo;
#pragma omp parallel for reduction(+ : sum)
    for (int i = 0; i < num_elements; ++i) {
      sum += input[i] * input[i] - 3 * foo * input[i];
    }
  }
  checkResults(input, sum, foo);
}
#endif /*defined(_OPENMP)*/

#if !defined(BENCHMARK_WITHOUT_TBB)
void BM_tbb(benchmark::State& state) {
  const int num_threads = static_cast<int>(state.range(0));
  const int num_elements = static_cast<int>(state.range(1));

  int64_t sum = 0;

  int foo = 0;

  auto& input = getInputs(num_elements);
  for (auto UNUSED_VAR : state) {
    tbb_compat::task_scheduler_init initsched(num_threads);
    ++foo;
    sum = tbb::parallel_reduce(
        tbb::blocked_range<const int*>(&input[0], &input[0] + num_elements),
        int64_t{0},
        [foo](const tbb::blocked_range<const int*>& r, int64_t init) -> int64_t {
          for (const int* a = r.begin(); a != r.end(); ++a)
            init += *a * *a - 3 * foo * *a;
          return init;
        },
        [](int64_t x, int64_t y) -> int64_t { return x + y; });
  }
  checkResults(input, sum, foo);
}
#endif // !BENCHMARK_WITHOUT_TBB

static void CustomArguments(benchmark::internal::Benchmark* b) {
  for (int j : {kSmallSize, kMediumSize, kLargeSize}) {
    for (int i : benchmarkThreadCounts()) {
      b->Args({i, j});
    }
  }
}

BENCHMARK_TEMPLATE(BM_serial, kSmallSize);
BENCHMARK_TEMPLATE(BM_serial, kMediumSize);
BENCHMARK_TEMPLATE(BM_serial, kLargeSize);

#if defined(_OPENMP)
BENCHMARK(BM_omp)->Apply(CustomArguments)->UseRealTime();
#endif // OPENMP
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb)->Apply(CustomArguments)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB
BENCHMARK(BM_dispenso)->Apply(CustomArguments)->UseRealTime();
BENCHMARK(BM_dispenso_static)->Apply(CustomArguments)->UseRealTime();

BENCHMARK_MAIN();
