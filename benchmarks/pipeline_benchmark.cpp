/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <type_traits>

#include <dispenso/pipeline.h>

#include "thread_benchmark_common.h"

#if !defined(BENCHMARK_WITHOUT_TBB)
#include "tbb_compat.h"
#endif // !BENCHMARK_WITHOUT_TBB

#include <taskflow/taskflow.hpp>
#if TF_VERSION > 300000
#include <taskflow/algorithm/pipeline.hpp>
#endif // TF_VERSION

// (1) Generate images
// (2) Calculate geometric mean
// (3) Tonemap based on geometric mean

constexpr size_t kWidth = 256;
constexpr size_t kHeight = 256;
constexpr size_t kNumImages = 500;
constexpr size_t kSeed = 55;

struct Work {
  Work(size_t idx) : index(idx) {}

  Work(Work&& w) noexcept = default;
  Work& operator=(Work&& w) noexcept = default;

  size_t index;
  double geometricMean = 0;
  std::unique_ptr<uint16_t[]> inputImage;
};

std::vector<std::unique_ptr<uint8_t[]>> g_serialResults;

Work fillImage(Work work) {
  std::mt19937 rng(kSeed + work.index);

  work.inputImage = std::make_unique<uint16_t[]>(kWidth * kHeight);
  std::uniform_int_distribution<uint16_t> dist;

  for (size_t i = 0; i < kWidth * kHeight; ++i) {
    work.inputImage[i] = dist(rng);
  }

  return work;
}

Work computeGeometricMean(Work work) {
  double sum = 0;
  for (size_t i = 0; i < kWidth * kHeight; ++i) {
    sum += std::log(1.0e-10 + work.inputImage[i]);
  }
  work.geometricMean = std::exp(sum / (kWidth * kHeight));
  return work;
}

std::unique_ptr<uint8_t[]> tonemap(Work work) {
  auto out = std::make_unique<uint8_t[]>(kWidth * kHeight);
  for (size_t i = 0; i < kWidth * kHeight; ++i) {
    double adjLum = work.inputImage[i] / work.geometricMean;
    out[i] = static_cast<uint8_t>(255 * adjLum / (1.0 + adjLum));
  }
  return out;
}

void runSerial() {
  g_serialResults.resize(kNumImages);

  size_t index = 0;
  for (auto& out : g_serialResults) {
    out = tonemap(computeGeometricMean(fillImage(Work(index++))));
  }
}

void checkResults(const std::vector<std::unique_ptr<uint8_t[]>>& results) {
  if (g_serialResults.empty()) {
    runSerial();
  }

  if (g_serialResults.size() != results.size()) {
    std::cerr << "Number of results don't match" << std::endl;
    std::abort();
  }

  for (size_t i = 0; i < results.size(); ++i) {
    if (std::memcmp(
            g_serialResults[i].get(), results[i].get(), kWidth * kHeight * sizeof(uint8_t))) {
      std::cerr << "Mismatch in results" << std::endl;

      for (size_t j = 0; j < 10; ++j) {
        std::cerr << (int)g_serialResults[i][j] << " vs " << (int)results[i][j] << std::endl;
      }
      std::abort();
    }
  }
}

void BM_serial(benchmark::State& state) {
  for (auto UNUSED_VAR : state) {
    runSerial();
  }
}

void runDispenso(std::vector<std::unique_ptr<uint8_t[]>>& results) {
  results.resize(kNumImages);

  size_t counter = 0;

  dispenso::pipeline(
      [&counter]() -> dispenso::OpResult<Work> {
        if (counter < kNumImages) {
          return fillImage(Work(counter++));
        }
        return {};
      },
      computeGeometricMean,
      [&results](Work work) {
        size_t index = work.index;
        results[index] = tonemap(std::move(work));
      });
}

void BM_dispenso(benchmark::State& state) {
  std::vector<std::unique_ptr<uint8_t[]>> results;

  (void)dispenso::globalThreadPool();

  for (auto UNUSED_VAR : state) {
    runDispenso(results);
  }

  checkResults(results);
}

void runDispensoPar(std::vector<std::unique_ptr<uint8_t[]>>& results) {
  results.resize(kNumImages);
  std::atomic<size_t> counter(0);

  dispenso::pipeline(
      dispenso::stage(
          [&counter]() -> dispenso::OpResult<Work> {
            size_t curIndex = counter.fetch_add(1, std::memory_order_acquire);
            if (curIndex < kNumImages) {
              return fillImage(Work(curIndex));
            }
            return {};
          },
          dispenso::kStageNoLimit),
      dispenso::stage(computeGeometricMean, dispenso::kStageNoLimit),
      dispenso::stage(
          [&results](Work work) {
            size_t index = work.index;
            results[index] = tonemap(std::move(work));
          },
          dispenso::kStageNoLimit));
}

void BM_dispenso_par(benchmark::State& state) {
  std::vector<std::unique_ptr<uint8_t[]>> results;

  (void)dispenso::globalThreadPool();

  for (auto UNUSED_VAR : state) {
    runDispensoPar(results);
  }

  checkResults(results);
}

#if !defined(BENCHMARK_WITHOUT_TBB)
void runTBB(std::vector<std::unique_ptr<uint8_t[]>>& results) {
  results.resize(kNumImages);

  size_t counter = 0;
  tbb::parallel_pipeline(
      /*max_number_of_live_token=*/static_cast<size_t>(benchmarkMaxThreads()),
      tbb::make_filter<void, Work*>(
          tbb_compat::filter::serial,
          [&counter](tbb::flow_control& fc) -> Work* {
            if (counter < kNumImages) {
              return new Work(fillImage(Work(counter++)));
            }
            fc.stop();
            return nullptr;
          }) &
          tbb::make_filter<Work*, Work*>(
              tbb_compat::filter::serial,
              [](Work* workIn) {
                Work& work = *workIn;
                work = computeGeometricMean(std::move(work));
                return workIn;
              }) &
          tbb::make_filter<Work*, void>(tbb_compat::filter::serial, [&results](Work* workIn) {
            size_t index = workIn->index;
            results[index] = tonemap(std::move(*workIn));
            delete workIn;
          }));
}

void BM_tbb(benchmark::State& state) {
  std::vector<std::unique_ptr<uint8_t[]>> results;

  for (auto UNUSED_VAR : state) {
    runTBB(results);
  }

  checkResults(results);
}

void runTBBPar(std::vector<std::unique_ptr<uint8_t[]>>& results) {
  results.resize(kNumImages);

  std::atomic<size_t> counter(0);
  tbb::parallel_pipeline(
      /*max_number_of_live_token=*/static_cast<size_t>(benchmarkMaxThreads()),
      tbb::make_filter<void, Work*>(
          tbb_compat::filter::parallel,
          [&counter](tbb::flow_control& fc) -> Work* {
            size_t curIndex = counter.fetch_add(1, std::memory_order_acquire);
            if (curIndex < kNumImages) {
              return new Work(fillImage(Work(curIndex)));
            }
            fc.stop();
            return nullptr;
          }) &
          tbb::make_filter<Work*, Work*>(
              tbb_compat::filter::parallel,
              [](Work* work) {
                *work = computeGeometricMean(std::move(*work));
                return work;
              }) &
          tbb::make_filter<Work*, void>(tbb_compat::filter::parallel, [&results](Work* work) {
            size_t index = work->index;
            results[index] = tonemap(std::move(*work));
            delete work;
          }));
}

void BM_tbb_par(benchmark::State& state) {
  std::vector<std::unique_ptr<uint8_t[]>> results;

  for (auto UNUSED_VAR : state) {
    runTBBPar(results);
  }

  checkResults(results);
}
#endif // !BENCHMARK_WITHOUT_TBB

#if TF_VERSION > 300000
void runTaskflow(std::vector<std::unique_ptr<uint8_t[]>>& results, tf::Executor& exec) {
  results.resize(kNumImages);
  std::vector<std::unique_ptr<Work>> work;
  // Ensure we don't resize underlying buffer causing data races
  work.reserve(kNumImages);

  tf::Taskflow taskflow;

  size_t counter2 = 0;
  size_t counter3 = 0;
  tf::Pipeline pl(
      static_cast<size_t>(benchmarkMaxThreads()),
      tf::Pipe{
          tf::PipeType::SERIAL,
          [&work](auto& pf) mutable {
            if (work.size() < kNumImages) {
              work.push_back(std::make_unique<Work>(fillImage(Work(work.size()))));
            } else {
              pf.stop();
            }
          }},
      tf::Pipe{
          tf::PipeType::SERIAL,
          [&counter2, &work](auto&) mutable {
            Work& w = *work[counter2++];
            w = computeGeometricMean(std::move(w));
          }},
      tf::Pipe{tf::PipeType::SERIAL, [&counter3, &work, &results](auto&) mutable {
                 Work& w = *work[counter3];
                 results[counter3++] = tonemap(std::move(w));
               }});
  taskflow.composed_of(pl);
  exec.run(taskflow).wait();
}

void BM_taskflow(benchmark::State& state) {
  std::vector<std::unique_ptr<uint8_t[]>> results;
  tf::Executor executor(static_cast<size_t>(benchmarkMaxThreads()));

  for (auto UNUSED_VAR : state) {
    runTaskflow(results, executor);
  }

  checkResults(results);
}

// Capability difference (not a handicap): Taskflow requires the first pipe of a
// tf::Pipeline to be SERIAL, so the image-generation stage cannot be
// parallelized here. dispenso and TBB parallelize all three stages. When
// comparing, attribute the first-stage gap to this Taskflow constraint.
void runTaskflowPar(std::vector<std::unique_ptr<uint8_t[]>>& results, tf::Executor& exec) {
  results.resize(kNumImages);
  std::vector<std::unique_ptr<Work>> work(kNumImages);

  tf::Taskflow taskflow;

  tf::Pipeline pl(
      static_cast<size_t>(benchmarkMaxThreads()),
      tf::Pipe{
          tf::PipeType::SERIAL, // First pipe must be serial in taskflow
          [&work](tf::Pipeflow& pf) {
            if (pf.token() >= kNumImages) {
              pf.stop();
              return;
            }
            work[pf.token()] = std::make_unique<Work>(fillImage(Work(pf.token())));
          }},
      tf::Pipe{
          tf::PipeType::PARALLEL,
          [&work](tf::Pipeflow& pf) {
            Work& w = *work[pf.token()];
            w = computeGeometricMean(std::move(w));
          }},
      tf::Pipe{tf::PipeType::PARALLEL, [&work, &results](tf::Pipeflow& pf) {
                 size_t token = pf.token();
                 results[token] = tonemap(std::move(*work[token]));
               }});

  taskflow.composed_of(pl);
  exec.run(taskflow).wait();
}

void BM_taskflow_par(benchmark::State& state) {
  std::vector<std::unique_ptr<uint8_t[]>> results;
  tf::Executor executor(static_cast<size_t>(benchmarkMaxThreads()));

  for (auto UNUSED_VAR : state) {
    runTaskflowPar(results, executor);
  }

  checkResults(results);
}
#endif // TF_VERSION > 300000

// Light items, where the cost of handing an item from stage to stage shows, in two types that
// differ only in whether their moves are noexcept. A pipeline must not charge items whose moves may
// throw (a user-declared move without noexcept, a class with only a copy, std::deque in libstdc++)
// more per hand-off than other items: the two rows should match. Nothing here ever throws.
constexpr uint64_t kLightItems = 100000;

template <bool kNothrowMove>
struct LightItem {
  explicit LightItem(uint64_t i) : index(i) {}
  LightItem(LightItem&& o) noexcept(kNothrowMove) : index(o.index), value(o.value) {}
  LightItem& operator=(LightItem&& o) noexcept(kNothrowMove) {
    index = o.index;
    value = o.value;
    return *this;
  }

  uint64_t index;
  uint64_t value = 0;
};
static_assert(std::is_nothrow_move_constructible<LightItem<true>>::value, "");
static_assert(!std::is_nothrow_move_constructible<LightItem<false>>::value, "");

// A few rounds of splitmix64: a little work per item, so the stages are not empty.
uint64_t mixLight(uint64_t x) {
  for (int i = 0; i < 4; ++i) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
  }
  return x;
}

template <bool kNothrowMove>
uint64_t runDispensoLight() {
  using Item = LightItem<kNothrowMove>;
  std::atomic<uint64_t> next(0);
  uint64_t sum = 0;
  dispenso::pipeline(
      dispenso::stage(
          [&next]() -> dispenso::OpResult<Item> {
            uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i < kLightItems) {
              return Item(i);
            }
            return {};
          },
          dispenso::kStageNoLimit),
      dispenso::stage(
          [](Item item) {
            item.value = mixLight(item.index);
            return item;
          },
          dispenso::kStageNoLimit),
      [&sum](Item item) { sum += item.value; });
  return sum;
}

template <bool kNothrowMove>
void BM_dispenso_light(benchmark::State& state) {
  uint64_t expected = 0;
  for (uint64_t i = 0; i < kLightItems; ++i) {
    expected += mixLight(i);
  }

  (void)dispenso::globalThreadPool();

  uint64_t sum = 0;
  for (auto UNUSED_VAR : state) {
    sum = runDispensoLight<kNothrowMove>();
  }

  if (sum != expected) {
    std::cerr << "Light pipeline sum mismatch" << std::endl;
    std::abort();
  }
}

void BM_dispenso_light_nothrow_move(benchmark::State& state) {
  BM_dispenso_light<true>(state);
}

void BM_dispenso_light_throwing_move(benchmark::State& state) {
  BM_dispenso_light<false>(state);
}

BENCHMARK(BM_serial)->UseRealTime();
BENCHMARK(BM_dispenso)->UseRealTime();
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB
#if TF_VERSION > 300000
BENCHMARK(BM_taskflow)->UseRealTime();
#endif // TF_VERSION > 300000

BENCHMARK(BM_dispenso_par)->UseRealTime();
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb_par)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB

#if TF_VERSION > 300000
BENCHMARK(BM_taskflow_par)->UseRealTime();
#endif // TF_VERSION > 300000

BENCHMARK(BM_dispenso_light_nothrow_move)->UseRealTime();
BENCHMARK(BM_dispenso_light_throwing_move)->UseRealTime();

BENCHMARK_MAIN();
