/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Explicitly chunked loops whose chunk is a unit of SIMD work. Every library walks the same index
// space of SIMD vectors (DefaultSimdFloat, the widest type the build enables; plain float
// otherwise; the "lanes" counter says which), and a chunk is a whole number of vectors, so the
// chunk size is a real choice a user would make rather than an arbitrary grain.
//
// The per-vector kernel applies fast_math sin and exp `reps` times, where `reps` follows one of
// three cost profiles over the array:
//   uniform: 1 everywhere (static scheduling's home ground);
//   ramp:    1 rising to 8 across the array (a static split leaves the last threads the most work);
//   spiky:   1, but 16 in a pseudo-random sixteenth of 4096-element blocks (needs fine balancing).
//
// Variants: dispenso with an explicit chunk size (its dynamic schedule), dispenso kAdaptive and
// kStatic as references, TBB with simple_partitioner and the same grain, and OpenMP
// schedule(dynamic, chunk).

#include <dispenso/fast_math/simd.h>
#include <dispenso/parallel_for.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#if !defined(BENCHMARK_WITHOUT_TBB)
#include "tbb/blocked_range.h"
#include "tbb/parallel_for.h"
#include "tbb_compat.h"
#endif // !BENCHMARK_WITHOUT_TBB

#include "thread_benchmark_common.h"

namespace {

using Flt = dispenso::fast_math::DefaultSimdFloat;
using Traits = dispenso::fast_math::FloatTraits<Flt>;
constexpr size_t kLanes = Traits::kLanes;

constexpr size_t kNumElements = size_t{1} << 22;
constexpr size_t kNumVectors = kNumElements / kLanes;
constexpr size_t kBlock = 4096;

enum Profile : int64_t { kUniform = 0, kRamp = 1, kSpiky = 2 };

uint32_t repsAt(Profile p, size_t element) {
  switch (p) {
    case kUniform:
      return 1;
    case kRamp:
      return 1 + static_cast<uint32_t>(element * 8 / kNumElements) % 8;
    case kSpiky: {
      uint32_t h = static_cast<uint32_t>(element / kBlock) * 2654435761u;
      return (h >> 28) == 0 ? 16 : 1;
    }
  }
  return 1;
}

struct Data {
  std::vector<float> input;
  std::vector<uint32_t> reps; // per vector
  std::vector<float> expected;
};

DISPENSO_INLINE void kernel(const float* in, float* out, const uint32_t* reps, size_t v) {
  Flt x = Traits::load(in + v * kLanes);
  for (uint32_t r = 0; r < reps[v]; ++r) {
    x = dispenso::fast_math::sin(x) * Flt(0.5f) +
        dispenso::fast_math::exp(Flt(0.0f) - x) * Flt(0.25f);
  }
  Traits::store(out + v * kLanes, x);
}

const Data& getData(Profile p) {
  static Data data[3];
  Data& d = data[p];
  if (d.input.empty()) {
    d.input.resize(kNumElements);
    for (size_t i = 0; i < kNumElements; ++i) {
      d.input[i] = static_cast<float>(i % 1000) * 0.004f;
    }
    d.reps.resize(kNumVectors);
    for (size_t v = 0; v < kNumVectors; ++v) {
      d.reps[v] = repsAt(p, v * kLanes);
    }
    d.expected.resize(kNumElements);
    for (size_t v = 0; v < kNumVectors; ++v) {
      kernel(d.input.data(), d.expected.data(), d.reps.data(), v);
    }
  }
  return d;
}

void check(const Data& d, const std::vector<float>& out) {
  for (size_t i = 0; i < kNumElements; ++i) {
    // Contraction into FMAs may differ between inlining contexts; allow a few ulps.
    if (std::fabs(out[i] - d.expected[i]) > 1e-5f * (1.0f + std::fabs(d.expected[i]))) {
      std::cerr << "FAIL at " << i << ": " << out[i] << " vs " << d.expected[i] << std::endl;
      std::abort();
    }
  }
}

void setCounters(benchmark::State& state, const Data& d) {
  state.counters["lanes"] = static_cast<double>(kLanes);
  uint64_t work = 0;
  for (uint32_t r : d.reps) {
    work += r;
  }
  state.counters["vec_reps"] = static_cast<double>(work);
}

// Args: threads, profile, chunk (in vectors).
void BM_dispenso(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0) - 1);
  const auto profile = static_cast<Profile>(state.range(1));
  const size_t chunk = static_cast<size_t>(state.range(2));
  const Data& d = getData(profile);
  std::vector<float> out(kNumElements);
  dispenso::ThreadPool pool(numThreads);
  for (auto UNUSED_VAR : state) {
    dispenso::TaskSet tasks(pool);
    dispenso::parallel_for(
        tasks,
        dispenso::makeChunkedRange(size_t{0}, kNumVectors, chunk),
        [&d, &out](size_t b, size_t e) {
          for (size_t v = b; v < e; ++v) {
            kernel(d.input.data(), out.data(), d.reps.data(), v);
          }
        });
  }
  check(d, out);
  setCounters(state, d);
}

// Args: threads, profile (the chunking is the library's choice).
template <dispenso::ParForChunking kChunking>
void BM_dispenso_reference(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0) - 1);
  const auto profile = static_cast<Profile>(state.range(1));
  const Data& d = getData(profile);
  std::vector<float> out(kNumElements);
  dispenso::ThreadPool pool(numThreads);
  for (auto UNUSED_VAR : state) {
    dispenso::TaskSet tasks(pool);
    dispenso::parallel_for(
        tasks,
        dispenso::makeChunkedRange(size_t{0}, kNumVectors, kChunking),
        [&d, &out](size_t b, size_t e) {
          for (size_t v = b; v < e; ++v) {
            kernel(d.input.data(), out.data(), d.reps.data(), v);
          }
        });
  }
  check(d, out);
  setCounters(state, d);
}

#if defined(_OPENMP)
void BM_omp(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const auto profile = static_cast<Profile>(state.range(1));
  const int chunk = static_cast<int>(state.range(2));
  const Data& d = getData(profile);
  std::vector<float> out(kNumElements);
  omp_set_num_threads(numThreads);
  const int64_t n = static_cast<int64_t>(kNumVectors);
  for (auto UNUSED_VAR : state) {
#pragma omp parallel for schedule(dynamic, chunk)
    for (int64_t v = 0; v < n; ++v) {
      kernel(d.input.data(), out.data(), d.reps.data(), static_cast<size_t>(v));
    }
  }
  check(d, out);
  setCounters(state, d);
}
#endif // _OPENMP

#if !defined(BENCHMARK_WITHOUT_TBB)
void BM_tbb(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const auto profile = static_cast<Profile>(state.range(1));
  const size_t chunk = static_cast<size_t>(state.range(2));
  const Data& d = getData(profile);
  std::vector<float> out(kNumElements);
  for (auto UNUSED_VAR : state) {
    tbb_compat::task_scheduler_init initsched(numThreads);
    tbb::parallel_for(
        tbb::blocked_range<size_t>(0, kNumVectors, chunk),
        [&d, &out](const tbb::blocked_range<size_t>& r) {
          for (size_t v = r.begin(); v < r.end(); ++v) {
            kernel(d.input.data(), out.data(), d.reps.data(), v);
          }
        },
        tbb::simple_partitioner());
  }
  check(d, out);
  setCounters(state, d);
}
#endif // !BENCHMARK_WITHOUT_TBB

void BM_serial(benchmark::State& state) {
  const auto profile = static_cast<Profile>(state.range(0));
  const Data& d = getData(profile);
  std::vector<float> out(kNumElements);
  for (auto UNUSED_VAR : state) {
    for (size_t v = 0; v < kNumVectors; ++v) {
      kernel(d.input.data(), out.data(), d.reps.data(), v);
    }
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }
  check(d, out);
  setCounters(state, d);
}

constexpr int64_t kChunks[] = {8, 64, 512};
constexpr int64_t kProfiles[] = {kUniform, kRamp, kSpiky};

void ChunkedArgs(benchmark::internal::Benchmark* b) {
  for (int64_t p : kProfiles) {
    for (int64_t c : kChunks) {
      for (int t : benchmarkThreadCounts()) {
        b->Args({t, p, c});
      }
    }
  }
}

void ReferenceArgs(benchmark::internal::Benchmark* b) {
  for (int64_t p : kProfiles) {
    for (int t : benchmarkThreadCounts()) {
      b->Args({t, p});
    }
  }
}

} // namespace

BENCHMARK(BM_serial)->Arg(kUniform)->Arg(kRamp)->Arg(kSpiky);
BENCHMARK(BM_dispenso)->Apply(ChunkedArgs)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_reference, dispenso::ParForChunking::kAdaptive)
    ->Apply(ReferenceArgs)
    ->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_reference, dispenso::ParForChunking::kStatic)
    ->Apply(ReferenceArgs)
    ->UseRealTime();
#if defined(_OPENMP)
BENCHMARK(BM_omp)->Apply(ChunkedArgs)->UseRealTime();
#endif // _OPENMP
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb)->Apply(ChunkedArgs)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK_MAIN();
