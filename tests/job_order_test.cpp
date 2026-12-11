/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Jobs and tasks submitted alternately (job, tasks, job, tasks, ...) run roughly in that order.
//
// dispenso schedules for throughput, not time slicing: a job submitted before some tasks may finish
// before those tasks start. What must not happen is reordering across many jobs: with jobs J and
// tasks T submitted as J T T T J T T T J T T T ..., the pool must not run J J J ... and only then
// the tasks, because pool threads keep choosing job work over queued tasks.
//
// Each task records which job was running when it started; its lag is that job's index minus the
// index of the job it was queued after. Healthy pools give lags of 0-1. The reordering above gives
// lags that grow toward the number of jobs left (a median around half the jobs). An operating
// system that does not run the pool's threads for a while (an oversubscribed machine) can delay a
// few tasks by several jobs without any scheduler fault. Measured over 200 runs of each test on a
// 112-CPU Xeon (idle, every CPU busy, and 4 CPUs at 3x load) and a 10-core M5 (idle and 2x load):
// median lag at most 1, 90th percentile up to 8 and worst up to 12, the high ones in single runs
// under load. The bounds sit between that and the reordering's size (median ~26, 90th percentile
// ~46, worst ~50 for 50 jobs): the median is the discriminating one.
//
// Only the median is guaranteed. A busy CI runner has pushed one task in 200 to a lag of 28
// (Windows, 2026-12-04) while the median and 90th percentile stayed at 0, so the 90th-percentile
// and worst-case bounds are checked only in job_order_strict_test, the same file built with
// DISPENSO_JOB_ORDER_STRICT and labelled flaky (run by the weekly timing workflow, not on pull
// requests). They catch a few tasks stranded behind many jobs, which the median does not.

#include <dispenso/parallel_for.h>
#include <dispenso/parallel_invoke.h>
#include <dispenso/thread_pool.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

// The strict copy gets its own suite name, so CTest sees distinct test names.
#if defined(DISPENSO_JOB_ORDER_STRICT)
#define JOB_ORDER_SUITE JobOrderStrict
#else
#define JOB_ORDER_SUITE JobOrder
#endif

namespace {

constexpr int kJobs = 50;
constexpr int kTasksPerGap = 4;
constexpr int kPoolThreads = 4;

void spinFor(std::chrono::microseconds d) {
  const auto end = std::chrono::steady_clock::now() + d;
  while (std::chrono::steady_clock::now() < end) {
  }
}

// About half a millisecond of work on five threads: 2047 nodes of about 1 us.
void invokeTree(dispenso::ThreadPool& pool, int depth) {
  spinFor(std::chrono::microseconds(1));
  if (depth == 0) {
    return;
  }
  dispenso::parallel_invoke(
      pool,
      [&pool, depth]() { invokeTree(pool, depth - 1); },
      [&pool, depth]() { invokeTree(pool, depth - 1); });
}

enum class JobKind { kParallelInvoke, kParallelFor };

void runJob(dispenso::ThreadPool& pool, JobKind kind) {
  if (kind == JobKind::kParallelInvoke) {
    invokeTree(pool, 10);
  } else {
    dispenso::TaskSet tasks(pool);
    dispenso::parallel_for(
        tasks, size_t{0}, size_t{2048}, [](size_t) { spinFor(std::chrono::microseconds(1)); });
  }
}

struct Lags {
  std::vector<int> sorted;
  int at(double q) const {
    const auto i = static_cast<size_t>(q * static_cast<double>(sorted.size()));
    return sorted[std::min(sorted.size() - 1, i)];
  }
};

void expectInOrder(const Lags& lags, const char* what) {
  const int median = lags.at(0.5);
  const int p90 = lags.at(0.9);
  const int worst = lags.sorted.back();
  std::printf(
      "JOBORDER %s: lag in jobs p50=%d p90=%d max=%d over %d tasks\n",
      what,
      median,
      p90,
      worst,
      static_cast<int>(lags.sorted.size()));
  // The reordering this guards against puts the median near kJobs / 2 and the worst near kJobs.
  EXPECT_LE(median, 2) << what << ": most tasks waited for later jobs (p90 " << p90 << ", max "
                       << worst << ")";
#if defined(DISPENSO_JOB_ORDER_STRICT)
  EXPECT_LE(p90, kJobs / 4) << what << ": many tasks waited for later jobs (median " << median
                            << ", max " << worst << ")";
  EXPECT_LE(worst, kJobs / 2) << what << ": a task waited for " << worst << " later jobs (median "
                              << median << ", p90 " << p90 << ")";
#endif
}

// One thread alternates: run a job (the call returns when it is done), then queue tasks.
Lags serialJobsThenTasks(JobKind kind) {
  dispenso::ThreadPool pool(kPoolThreads);
  std::atomic<int> currentJob(0);
  std::atomic<int> tasksDone(0);
  std::vector<int> startedDuring(kJobs * kTasksPerGap, -1);
  for (int job = 0; job < kJobs; ++job) {
    currentJob.store(job, std::memory_order_relaxed);
    runJob(pool, kind);
    // Queued after job `job`, before job `job + 1` starts.
    for (int t = 0; t < kTasksPerGap; ++t) {
      const size_t slot = static_cast<size_t>(job * kTasksPerGap + t);
      pool.schedule(
          [&, slot]() {
            startedDuring[slot] = currentJob.load(std::memory_order_relaxed);
            tasksDone.fetch_add(1, std::memory_order_release);
          },
          dispenso::ForceQueuingTag());
    }
  }
  // Tasks still waiting after the last job lag by the number of jobs after theirs.
  currentJob.store(kJobs, std::memory_order_relaxed);
  while (tasksDone.load(std::memory_order_acquire) < kJobs * kTasksPerGap) {
    std::this_thread::yield();
  }
  Lags lags;
  for (int slot = 0; slot < kJobs * kTasksPerGap; ++slot) {
    lags.sorted.push_back(startedDuring[static_cast<size_t>(slot)] - slot / kTasksPerGap);
  }
  std::sort(lags.sorted.begin(), lags.sorted.end());
  return lags;
}

// A launcher thread runs jobs back to back while this thread queues tasks as each job starts, so
// later jobs are ready to run while earlier tasks wait.
Lags concurrentJobsAndTasks(JobKind kind) {
  dispenso::ThreadPool pool(kPoolThreads);
  std::atomic<int> currentJob(-1);
  std::atomic<int> tasksDone(0);
  std::vector<int> queuedDuring(kJobs * kTasksPerGap, -1);
  std::vector<int> startedDuring(kJobs * kTasksPerGap, -1);
  std::thread launcher([&]() {
    for (int job = 0; job < kJobs; ++job) {
      currentJob.store(job, std::memory_order_release);
      runJob(pool, kind);
    }
    currentJob.store(kJobs, std::memory_order_release);
  });
  int slot = 0;
  for (int seen = -1; slot < kJobs * kTasksPerGap;) {
    const int job = currentJob.load(std::memory_order_acquire);
    if (job == seen) {
      std::this_thread::yield();
      continue;
    }
    seen = job;
    // Queue a gap's tasks for each job seen start (the last gaps may come after the last job).
    for (int t = 0; t < kTasksPerGap && slot < kJobs * kTasksPerGap; ++t, ++slot) {
      const size_t s = static_cast<size_t>(slot);
      queuedDuring[s] = std::min(job, kJobs);
      pool.schedule(
          [&, s]() {
            startedDuring[s] = currentJob.load(std::memory_order_relaxed);
            tasksDone.fetch_add(1, std::memory_order_release);
          },
          dispenso::ForceQueuingTag());
    }
    if (job >= kJobs) {
      seen = -2; // jobs are done: queue whatever gaps remain without waiting
    }
  }
  launcher.join();
  while (tasksDone.load(std::memory_order_acquire) < kJobs * kTasksPerGap) {
    std::this_thread::yield();
  }
  Lags lags;
  for (size_t s = 0; s < startedDuring.size(); ++s) {
    lags.sorted.push_back(startedDuring[s] - queuedDuring[s]);
  }
  std::sort(lags.sorted.begin(), lags.sorted.end());
  return lags;
}

} // namespace

TEST(JOB_ORDER_SUITE, TasksBetweenSerialInvokeJobs) {
  expectInOrder(serialJobsThenTasks(JobKind::kParallelInvoke), "parallel_invoke jobs, one thread");
}

TEST(JOB_ORDER_SUITE, TasksBetweenSerialForJobs) {
  expectInOrder(serialJobsThenTasks(JobKind::kParallelFor), "parallel_for jobs, one thread");
}

TEST(JOB_ORDER_SUITE, TasksAmongConcurrentInvokeJobs) {
  expectInOrder(
      concurrentJobsAndTasks(JobKind::kParallelInvoke), "parallel_invoke jobs, launcher thread");
}

TEST(JOB_ORDER_SUITE, TasksAmongConcurrentForJobs) {
  expectInOrder(
      concurrentJobsAndTasks(JobKind::kParallelFor), "parallel_for jobs, launcher thread");
}
