/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>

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

namespace {
constexpr int kWorkMultiplier = 4;
constexpr int kSmallSize = 10;
constexpr int kMediumSize = 500;
constexpr int kLargeSize = 2500;

int g_numThreads = 0;
} // namespace

uint32_t getInputs(int numElements) {
  srand(numElements);
  return rand() & 127;
}

inline uint64_t calculate(uint64_t input, uint64_t index, size_t foo) {
  return static_cast<uint64_t>(std::cos(std::log(
      std::sin(std::exp(std::sqrt(static_cast<double>((input ^ index) - 3 * foo * input)))))));
}

uint64_t calculateInnerSerial(uint64_t input, size_t foo, int numElements) {
  uint64_t sum = 0;
  for (size_t i = 0; i < static_cast<size_t>(kWorkMultiplier * numElements); ++i) {
    sum += calculate(input, i, foo);
  }
  return sum;
}

void checkResults(uint32_t input, uint64_t actual, int foo, int numElements) {
  if (!foo)
    return;
  if (input != getInputs(numElements)) {
    std::cerr << "Failed to recover input!" << std::endl;
    abort();
  }
  uint64_t expected = 0;
  for (int i = 0; i < numElements; ++i) {
    expected += calculateInnerSerial(input, foo, numElements);
  }
  if (expected != actual) {
    std::cerr << "FAIL! " << expected << " vs " << actual << std::endl;
    abort();
  }
}

template <int numElements>
void BM_serial(benchmark::State& state) {
  auto input = getInputs(numElements);
  uint64_t sum = 0;
  int foo = 0;
  for (auto UNUSED_VAR : state) {
    sum = 0;
    ++foo;
    for (size_t j = 0; j < numElements; ++j) {
      sum += calculateInnerSerial(input, foo, numElements);
    }
    // Each iteration overwrites sum, so without this every iteration but the last is dead code
    // and the compiler may elide the work being timed.
    benchmark::DoNotOptimize(sum);
  }
  checkResults(input, sum, foo, numElements);
}

uint64_t calculateInnerDispensoAuto(uint64_t input, size_t foo, int numElements) {
  std::vector<uint64_t> sums;
  sums.reserve(g_numThreads + 1);
  dispenso::ParForOptions options;
  options.defaultChunking = dispenso::ParForChunking::kAdaptive;
  dispenso::parallel_for(
      sums,
      []() { return uint64_t{0}; },
      0,
      kWorkMultiplier * numElements,
      [input, foo](uint64_t& lsumStore, size_t i, size_t end) {
        uint64_t lsum = 0;
        for (; i != end; ++i) {
          lsum += calculate(input, i, foo);
        }
        lsumStore += lsum;
      },
      options);
  uint64_t sum = 0;
  for (auto s : sums) {
    sum += s;
  }
  return sum;
}

// The benchmark dashboard publishes this as dispenso's line (_OFFICIAL_DISPENSO in
// scripts/generate_plotly_benchmarks.py), so it should use the method we recommend for this
// workload: kAdaptive on both levels. Measured against the default kStatic on a 112-thread,
// two-socket Xeon, kAdaptive was as fast or faster at 500 and 2500 elements, increasingly so with
// thread count (2500 elements at 112 threads: 52 ms vs 85 ms), and much less variable. kStatic
// was ahead only at 10 elements on 4-8 threads, by about 3 us.
void BM_dispenso_auto(benchmark::State& state) {
  g_numThreads = static_cast<int>(state.range(0) - 1);
  const int numElements = static_cast<int>(state.range(1));

  dispenso::resizeGlobalThreadPool(g_numThreads);

  uint64_t sum = 0;
  int foo = 0;

  dispenso::ParForOptions options;
  options.defaultChunking = dispenso::ParForChunking::kAdaptive;

  auto input = getInputs(numElements);
  for (auto UNUSED_VAR : state) {
    std::vector<uint64_t> sums;
    sums.reserve(g_numThreads + 1);
    ++foo;
    dispenso::parallel_for(
        sums,
        []() { return uint64_t{0}; },
        0,
        numElements,
        [numElements, input, foo](uint64_t& lsumStore, size_t j, size_t end) {
          uint64_t lsum = 0;
          for (; j != end; ++j) {
            lsum += calculateInnerDispensoAuto(input, foo, numElements);
          }
          lsumStore += lsum;
        },
        options);
    sum = 0;
    for (auto s : sums) {
      sum += s;
    }
  }

  checkResults(input, sum, foo, numElements);
}

#if defined(_OPENMP)
uint64_t calculateInnerOmp(uint64_t input, size_t foo, int numElements) {
  uint64_t sum = 0;
#pragma omp parallel for reduction(+ : sum)
  for (int i = 0; i < kWorkMultiplier * numElements; ++i) {
    sum += calculate(input, i, foo);
  }
  return sum;
}

void BM_omp(benchmark::State& state) {
  g_numThreads = static_cast<int>(state.range(0));
  const int numElements = static_cast<int>(state.range(1));

  omp_set_num_threads(g_numThreads);

  uint64_t sum = 0;

  int foo = 0;

  auto input = getInputs(numElements);
  for (auto UNUSED_VAR : state) {
    sum = 0;
    ++foo;
#pragma omp parallel for reduction(+ : sum)
    for (int i = 0; i < numElements; ++i) {
      sum += calculateInnerOmp(input, foo, numElements);
    }
  }
  checkResults(input, sum, foo, numElements);
}
#endif /*defined(_OPENMP)*/

#if !defined(BENCHMARK_WITHOUT_TBB)
uint64_t calculateInnerTbb(uint64_t input, size_t foo, int numElements) {
  return tbb::parallel_reduce(
      tbb::blocked_range<size_t>(0, kWorkMultiplier * numElements),
      uint64_t{0},
      [input, foo](const tbb::blocked_range<size_t>& r, uint64_t init) -> uint64_t {
        for (size_t a = r.begin(); a != r.end(); ++a)
          init += calculate(input, a, foo);
        return init;
      },
      [](uint64_t x, uint64_t y) -> uint64_t { return x + y; });
}

void BM_tbb(benchmark::State& state) {
  g_numThreads = static_cast<int>(state.range(0));
  const int numElements = static_cast<int>(state.range(1));

  uint64_t sum = 0;

  int foo = 0;

  auto input = getInputs(numElements);
  for (auto UNUSED_VAR : state) {
    tbb_compat::task_scheduler_init initsched(g_numThreads);
    ++foo;
    sum = tbb::parallel_reduce(
        tbb::blocked_range<size_t>(0, numElements),
        uint64_t{0},
        [numElements, input, foo](const tbb::blocked_range<size_t>& r, uint64_t init) -> uint64_t {
          for (size_t a = r.begin(); a != r.end(); ++a)
            init += calculateInnerTbb(input, foo, numElements);
          return init;
        },
        [](uint64_t x, uint64_t y) -> uint64_t { return x + y; });
  }
  checkResults(input, sum, foo, numElements);
}
#endif // !BENCHMARK_WITHOUT_TBB

static void CustomArguments(benchmark::internal::Benchmark* b) {
  for (int j : {kSmallSize, kMediumSize, kLargeSize}) {
    for (int i : benchmarkThreadCounts()) {
      b->Args({i, j});
    }
  }
}

//--------------------------------------------------------------------------------
// Other nesting shapes. The loops above are square (an outer loop of N items, each with an inner
// loop of 4N), so the outer loop alone fills the pool and inner loops are best run inline. These
// shapes are where that is not true:
//   narrow:      a few outer items (2, 4, 8), each with a large inner loop;
//   uneven:      64 outer items, every 16th with a large inner loop and the rest small ones;
//   three-level: 2 x 4 outer items, each with a large innermost loop.
// Each runs with dispenso's default (nested loops inline), with ParForOptions::nestedFanOut
// set so that the nested loops may fan out, and with TBB (whose nested loops always can).
//--------------------------------------------------------------------------------
namespace shapes {
constexpr size_t kLargeInner = 20000;
constexpr size_t kSmallInner = 200;
constexpr size_t kUnevenOuter = 64;
constexpr size_t kUnevenEvery = 16;
constexpr size_t kThreeOuter = 2;
constexpr size_t kThreeMiddle = 4;

size_t unevenInner(size_t j) {
  return j % kUnevenEvery == 0 ? kLargeInner : kSmallInner;
}

uint64_t serialInner(uint64_t input, size_t foo, size_t n) {
  uint64_t sum = 0;
  for (size_t i = 0; i < n; ++i) {
    sum += calculate(input, i, foo);
  }
  return sum;
}

dispenso::ParForOptions adaptive(bool nestedFanOut) {
  dispenso::ParForOptions options;
  options.defaultChunking = dispenso::ParForChunking::kAdaptive;
  options.nestedFanOut = nestedFanOut;
  return options;
}

// A parallel sum of f(i) over [0, n).
template <typename F>
uint64_t dispensoSum(size_t n, const dispenso::ParForOptions& options, F f) {
  std::vector<uint64_t> sums;
  dispenso::parallel_for(
      sums,
      []() { return uint64_t{0}; },
      size_t{0},
      n,
      [&f](uint64_t& s, size_t b, size_t e) {
        uint64_t lsum = 0;
        for (; b != e; ++b) {
          lsum += f(b);
        }
        s += lsum;
      },
      options);
  uint64_t sum = 0;
  for (auto v : sums) {
    sum += v;
  }
  return sum;
}

uint64_t dispensoInner(uint64_t input, size_t foo, size_t n, const dispenso::ParForOptions& o) {
  return dispensoSum(n, o, [input, foo](size_t i) { return calculate(input, i, foo); });
}

void check(uint64_t actual, uint64_t expected) {
  if (actual != expected) {
    std::cerr << "FAIL! " << expected << " vs " << actual << std::endl;
    abort();
  }
}

void runNarrow(benchmark::State& state, bool nestedFanOut) {
  g_numThreads = static_cast<int>(state.range(0) - 1);
  const size_t outer = static_cast<size_t>(state.range(1));
  dispenso::resizeGlobalThreadPool(g_numThreads);
  const auto options = adaptive(nestedFanOut);
  const uint64_t input = getInputs(static_cast<int>(outer));
  uint64_t sum = 0;
  for (auto UNUSED_VAR : state) {
    sum = dispensoSum(
        outer, options, [&](size_t j) { return dispensoInner(input, j, kLargeInner, options); });
  }
  uint64_t expected = 0;
  for (size_t j = 0; j < outer; ++j) {
    expected += serialInner(input, j, kLargeInner);
  }
  check(sum, expected);
}

void runUneven(benchmark::State& state, bool nestedFanOut) {
  g_numThreads = static_cast<int>(state.range(0) - 1);
  dispenso::resizeGlobalThreadPool(g_numThreads);
  const auto options = adaptive(nestedFanOut);
  const uint64_t input = getInputs(static_cast<int>(kUnevenOuter));
  uint64_t sum = 0;
  for (auto UNUSED_VAR : state) {
    sum = dispensoSum(kUnevenOuter, options, [&](size_t j) {
      return dispensoInner(input, j, unevenInner(j), options);
    });
  }
  uint64_t expected = 0;
  for (size_t j = 0; j < kUnevenOuter; ++j) {
    expected += serialInner(input, j, unevenInner(j));
  }
  check(sum, expected);
}

void runThreeLevel(benchmark::State& state, bool nestedFanOut) {
  g_numThreads = static_cast<int>(state.range(0) - 1);
  dispenso::resizeGlobalThreadPool(g_numThreads);
  const auto options = adaptive(nestedFanOut);
  const uint64_t input = getInputs(3);
  uint64_t sum = 0;
  for (auto UNUSED_VAR : state) {
    sum = dispensoSum(kThreeOuter, options, [&](size_t a) {
      return dispensoSum(kThreeMiddle, options, [&](size_t b) {
        return dispensoInner(input, a * kThreeMiddle + b, kLargeInner, options);
      });
    });
  }
  uint64_t expected = 0;
  for (size_t k = 0; k < kThreeOuter * kThreeMiddle; ++k) {
    expected += serialInner(input, k, kLargeInner);
  }
  check(sum, expected);
}
} // namespace shapes

void BM_dispenso_narrow(benchmark::State& state) {
  shapes::runNarrow(state, false);
}
void BM_dispenso_narrow_nested(benchmark::State& state) {
  shapes::runNarrow(state, true);
}
void BM_dispenso_uneven(benchmark::State& state) {
  shapes::runUneven(state, false);
}
void BM_dispenso_uneven_nested(benchmark::State& state) {
  shapes::runUneven(state, true);
}
void BM_dispenso_three_level(benchmark::State& state) {
  shapes::runThreeLevel(state, false);
}
void BM_dispenso_three_level_nested(benchmark::State& state) {
  shapes::runThreeLevel(state, true);
}

#if !defined(BENCHMARK_WITHOUT_TBB)
namespace shapes {
template <typename F>
uint64_t tbbSum(size_t n, F f) {
  return tbb::parallel_reduce(
      tbb::blocked_range<size_t>(0, n),
      uint64_t{0},
      [&f](const tbb::blocked_range<size_t>& r, uint64_t init) -> uint64_t {
        for (size_t a = r.begin(); a != r.end(); ++a) {
          init += f(a);
        }
        return init;
      },
      [](uint64_t x, uint64_t y) -> uint64_t { return x + y; });
}
uint64_t tbbInner(uint64_t input, size_t foo, size_t n) {
  return tbbSum(n, [input, foo](size_t i) { return calculate(input, i, foo); });
}
} // namespace shapes

void BM_tbb_narrow(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const size_t outer = static_cast<size_t>(state.range(1));
  const uint64_t input = getInputs(static_cast<int>(outer));
  tbb_compat::task_scheduler_init initsched(numThreads);
  uint64_t sum = 0;
  for (auto UNUSED_VAR : state) {
    sum = shapes::tbbSum(
        outer, [&](size_t j) { return shapes::tbbInner(input, j, shapes::kLargeInner); });
  }
  uint64_t expected = 0;
  for (size_t j = 0; j < outer; ++j) {
    expected += shapes::serialInner(input, j, shapes::kLargeInner);
  }
  shapes::check(sum, expected);
}

void BM_tbb_uneven(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const uint64_t input = getInputs(static_cast<int>(shapes::kUnevenOuter));
  tbb_compat::task_scheduler_init initsched(numThreads);
  uint64_t sum = 0;
  for (auto UNUSED_VAR : state) {
    sum = shapes::tbbSum(shapes::kUnevenOuter, [&](size_t j) {
      return shapes::tbbInner(input, j, shapes::unevenInner(j));
    });
  }
  uint64_t expected = 0;
  for (size_t j = 0; j < shapes::kUnevenOuter; ++j) {
    expected += shapes::serialInner(input, j, shapes::unevenInner(j));
  }
  shapes::check(sum, expected);
}

void BM_tbb_three_level(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const uint64_t input = getInputs(3);
  tbb_compat::task_scheduler_init initsched(numThreads);
  uint64_t sum = 0;
  for (auto UNUSED_VAR : state) {
    sum = shapes::tbbSum(shapes::kThreeOuter, [&](size_t a) {
      return shapes::tbbSum(shapes::kThreeMiddle, [&](size_t b) {
        return shapes::tbbInner(input, a * shapes::kThreeMiddle + b, shapes::kLargeInner);
      });
    });
  }
  uint64_t expected = 0;
  for (size_t k = 0; k < shapes::kThreeOuter * shapes::kThreeMiddle; ++k) {
    expected += shapes::serialInner(input, k, shapes::kLargeInner);
  }
  shapes::check(sum, expected);
}
#endif // !BENCHMARK_WITHOUT_TBB

static void NarrowArguments(benchmark::internal::Benchmark* b) {
  for (int outer : {2, 4, 8}) {
    for (int i : benchmarkThreadCounts()) {
      b->Args({i, outer});
    }
  }
}

static void ThreadArguments(benchmark::internal::Benchmark* b) {
  for (int i : benchmarkThreadCounts()) {
    b->Args({i});
  }
}

BENCHMARK_TEMPLATE(BM_serial, kSmallSize);
BENCHMARK_TEMPLATE(BM_serial, kMediumSize);
BENCHMARK_TEMPLATE(BM_serial, kLargeSize);

#if defined(_OPENMP)
BENCHMARK(BM_omp)->Apply(CustomArguments)->UseRealTime();
#endif

#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb)->Apply(CustomArguments)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK(BM_dispenso_auto)->Apply(CustomArguments)->UseRealTime();

BENCHMARK(BM_dispenso_narrow)->Apply(NarrowArguments)->UseRealTime();
BENCHMARK(BM_dispenso_narrow_nested)->Apply(NarrowArguments)->UseRealTime();
BENCHMARK(BM_dispenso_uneven)->Apply(ThreadArguments)->UseRealTime();
BENCHMARK(BM_dispenso_uneven_nested)->Apply(ThreadArguments)->UseRealTime();
BENCHMARK(BM_dispenso_three_level)->Apply(ThreadArguments)->UseRealTime();
BENCHMARK(BM_dispenso_three_level_nested)->Apply(ThreadArguments)->UseRealTime();
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb_narrow)->Apply(NarrowArguments)->UseRealTime();
BENCHMARK(BM_tbb_uneven)->Apply(ThreadArguments)->UseRealTime();
BENCHMARK(BM_tbb_three_level)->Apply(ThreadArguments)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK_MAIN();
