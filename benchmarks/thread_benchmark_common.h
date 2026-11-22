/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#ifdef _POSIX_C_SOURCE
#include <sys/resource.h>
#endif // _POSIX_C_SOURCE

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif // _WIN32

#include <cmath>
#include <iostream>
#include <thread>

#include "benchmark_common.h"

// Standard set of thread counts for thread-count-varying benchmarks:
// powers of 2 from 1 up to the number of hardware threads, plus the
// hardware-thread count itself if it isn't already a power of 2 (so a
// 166-thread SMT machine ends up measuring ..., 128, 166).
//
// The earlier half-step schedule (3, 6, 12, 24, 48, 96, ...) doubled
// sweep wall time without yielding meaningfully different signal —
// adjacent measurements were almost always within noise of each other.
inline std::vector<int> benchmarkThreadCounts() {
  const int kRunningThreads = std::thread::hardware_concurrency();
  std::vector<int> result;
  for (int n = 1; n <= kRunningThreads; n *= 2) {
    result.push_back(n);
  }
  if (!result.empty() && result.back() != kRunningThreads) {
    result.push_back(kRunningThreads);
  }
  return result;
}

#if defined(_POSIX_C_SOURCE) || defined(__APPLE__)
struct rusage g_rusage;

inline void startRusage() {
  std::atomic_thread_fence(std::memory_order_acquire);
  getrusage(RUSAGE_SELF, &g_rusage);
  std::atomic_thread_fence(std::memory_order_release);
}

inline double duration(struct timeval start, struct timeval end) {
  return (static_cast<double>(end.tv_sec) + 1e-6 * static_cast<double>(end.tv_usec)) -
      (static_cast<double>(start.tv_sec) + 1e-6 * static_cast<double>(start.tv_usec));
}

inline void endRusage(benchmark::State& state) {
  std::atomic_thread_fence(std::memory_order_acquire);
  struct rusage res;
  getrusage(RUSAGE_SELF, &res);
  std::atomic_thread_fence(std::memory_order_release);

  double userTime = duration(g_rusage.ru_utime, res.ru_utime);
  double sysTime = duration(g_rusage.ru_stime, res.ru_stime);

  state.counters["\t0 User"] = userTime;
  state.counters["\t1 System"] = sysTime;
}
#elif defined(_WIN32)
// The process's user and kernel time, as getrusage(RUSAGE_SELF) gives them elsewhere.
inline void processTimes(double& user, double& sys) {
  FILETIME creation, exit, kernel, userTime;
  GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &userTime);
  auto seconds = [](const FILETIME& t) {
    return 1e-7 *
        static_cast<double>((static_cast<uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime);
  };
  user = seconds(userTime);
  sys = seconds(kernel);
}

// GetProcessTimes advances in scheduler ticks (15.6 ms by default), too coarse for a run of a few
// milliseconds. QueryProcessCycleTime counts the cycles of every thread of the process (user and
// kernel together) exactly; it has no fixed rate, so it is converted with a rate measured once: a
// thread spinning for 20 ms against QueryPerformanceCounter.
inline double secondsPerCycle() {
  static const double kRate = [] {
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    ULONG64 c0, c1;
    HANDLE self = GetCurrentThread();
    QueryPerformanceCounter(&t0);
    QueryThreadCycleTime(self, &c0);
    do {
      QueryPerformanceCounter(&t1);
    } while (t1.QuadPart - t0.QuadPart < freq.QuadPart / 50);
    QueryThreadCycleTime(self, &c1);
    const double seconds =
        static_cast<double>(t1.QuadPart - t0.QuadPart) / static_cast<double>(freq.QuadPart);
    return c1 > c0 ? seconds / static_cast<double>(c1 - c0) : 0.0;
  }();
  return kRate;
}

inline double processCpuSeconds() {
  ULONG64 cycles = 0;
  QueryProcessCycleTime(GetCurrentProcess(), &cycles);
  return static_cast<double>(cycles) * secondsPerCycle();
}

double g_startUser;
double g_startSys;
double g_startCpu;

inline void startRusage() {
  (void)secondsPerCycle(); // calibrate outside the measured interval
  std::atomic_thread_fence(std::memory_order_acquire);
  processTimes(g_startUser, g_startSys);
  g_startCpu = processCpuSeconds();
  std::atomic_thread_fence(std::memory_order_release);
}

inline void endRusage(benchmark::State& state) {
  std::atomic_thread_fence(std::memory_order_acquire);
  double user, sys;
  processTimes(user, sys);
  const double cpu = processCpuSeconds();
  std::atomic_thread_fence(std::memory_order_release);

  state.counters["\t0 User"] = user - g_startUser;
  state.counters["\t1 System"] = sys - g_startSys;
  // User and kernel together, from cycle counts: exact where the two above round to ticks.
  state.counters["\t2 CPU"] = cpu - g_startCpu;
}
#else
inline void startRusage() {}
inline void endRusage(benchmark::State& state) {}
#endif //_POSIX_C_SOURCE

inline double getMean(const std::vector<double>& data) {
  double sum = 0.0;
  for (auto d : data) {
    sum += d;
  }
  return sum / static_cast<double>(data.size());
}

inline double getStddev(double mean, const std::vector<double>& data) {
  double sumsq = 0.0;
  for (auto d : data) {
    auto dev = mean - d;
    sumsq += dev * dev;
  }
  return std::sqrt(sumsq / static_cast<double>(data.size()));
}

void doStats(const std::vector<double>& times, benchmark::State& state) {
  double mean = getMean(times);
  state.counters["mean"] = mean;
  state.counters["stddev"] = getStddev(mean, times);
}
