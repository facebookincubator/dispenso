/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS // We don't want warnings regarding the getenv use in this test.
#endif

#include <dispenso/completion_event.h>
#include <dispenso/schedulable.h>
#include <dispenso/task_set.h>
#include <dispenso/timed_task.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

// Some baseline error epsilon values.
constexpr double kp50Epsilon = 0.5e-3;
constexpr double kp90Epsilon = 1.0e-3;
constexpr double kp95Epsilon = 2.0e-3;

bool g_isRealtime = false;

// Adjust basic epsilons via multipliers based on real-time status and platform.
double errAdjust(double eps) {
  if (g_isRealtime) {
#if defined(__APPLE__)
    return eps * 0.5;
#elif defined(_WIN32)
    return 2.0 * eps;
#else
    return eps * 0.33;
#endif // platform
  } else {
    return eps;
  }
}

dispenso::TimedTaskScheduler& testScheduler() {
  static const bool rtEnv = getenv("TEST_WITH_REALTIME") != nullptr;
  if (rtEnv) {
    static dispenso::TimedTaskScheduler sched(dispenso::ThreadPriority::kRealtime);
    if (!g_isRealtime) {
      std::cerr << "Running with real-time priority" << std::endl;
    }
    g_isRealtime = true;
    return sched;
  } else {
    return dispenso::globalTimedTaskScheduler();
  }
}

TEST(TimedTaskTest, RunLikelyZeroTimes) {
  // 40 ms
  constexpr double kWaitLen = 0.04;

  double start;
  double calledTime;
  bool calledAtAll = false;

  {
    dispenso::ThreadPool pool(1);
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &calledAtAll]() {
          calledTime = dispenso::getTime();
          calledAtAll = true;
          return true;
        },
        start + kWaitLen);
  }

  if (calledAtAll) {
    EXPECT_GT(calledTime - start, kWaitLen - errAdjust(kp95Epsilon));
    EXPECT_LT(calledTime - start, kWaitLen + errAdjust(kp95Epsilon));
  }
}

TEST(TimedTaskTest, MoveAndRunLikelyZeroTimes) {
  // 40 ms
  constexpr double kWaitLen = 0.04;

  double start;
  double calledTime;
  bool calledAtAll = false;

  {
    dispenso::ThreadPool pool(1);
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &calledAtAll]() {
          calledTime = dispenso::getTime();
          calledAtAll = true;
          return true;
        },
        start + kWaitLen);

    dispenso::TimedTask movedTo = std::move(task);
  }

  if (calledAtAll) {
    EXPECT_GT(calledTime - start, kWaitLen - errAdjust(kp95Epsilon));
    EXPECT_LT(calledTime - start, kWaitLen + errAdjust(kp95Epsilon));
  }
}

TEST(TimedTaskTest, RunOnce) {
  // 40 ms
  constexpr double kWaitLen = 0.04;

  double start;
  double calledTime;
  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &fin]() {
          calledTime = dispenso::getTime();
          fin.notify();
          return true;
        },
        start + kWaitLen);

    fin.wait();
  }

  EXPECT_GT(calledTime - start, kWaitLen - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime - start, kWaitLen + errAdjust(kp95Epsilon));
}

constexpr size_t k100Times = 100;

TEST(TimedTaskTest, RunPeriodic) {
  // 2 ms
  constexpr double kWaitLen = 0.002;

  double start;
  std::vector<double> calledTimes(k100Times);
  std::atomic<size_t> count(0);
  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTimes, &count, &fin]() {
          auto cur = count.fetch_add(1, std::memory_order_release);
          calledTimes[cur] = dispenso::getTime();
          if (cur + 1 == k100Times) {
            fin.notify();
            return false;
          }
          return true;
        },
        start + kWaitLen,
        kWaitLen,
        k100Times);
    fin.wait();
  }

  double prev = start;
  for (double& t : calledTimes) {
    double absT = std::abs(kWaitLen - (t - prev));
    prev = t;
    t = absT;
  }

  std::sort(calledTimes.begin(), calledTimes.end());

  EXPECT_LE(calledTimes[50], errAdjust(kp50Epsilon));
  EXPECT_LE(calledTimes[90], errAdjust(kp90Epsilon));
  EXPECT_LE(calledTimes[95], errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunPeriodicSteady) {
  // 2 ms
  constexpr double kWaitLen = 0.002;

  double start;
  std::vector<double> calledTimes(k100Times);
  std::atomic<size_t> count(0);
  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTimes, &count, &fin]() {
          auto cur = count.fetch_add(1, std::memory_order_release);
          calledTimes[cur] = dispenso::getTime();
          if (cur + 1 == k100Times) {
            fin.notify();
            return false;
          }
          return true;
        },
        start + kWaitLen,
        kWaitLen,
        k100Times,
        dispenso::TimedTaskType::kSteady);

    fin.wait();
  }

  double prev = start;
  for (double& t : calledTimes) {
    double absT = std::abs(kWaitLen - (t - prev));
    prev += kWaitLen;
    t = absT;
  }

  std::sort(calledTimes.begin(), calledTimes.end());

  EXPECT_LE(calledTimes[50], errAdjust(kp50Epsilon));
  EXPECT_LE(calledTimes[90], errAdjust(kp90Epsilon));
  EXPECT_LE(calledTimes[95], errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunPeriodicDontWait) {
  // 2 ms
  constexpr double kWaitLen = 0.002;

  double start;
  std::vector<double> calledTimes(2 * k100Times);
  std::atomic<size_t> count(0);
  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTimes, &count, &fin]() {
          auto cur = count.fetch_add(1, std::memory_order_release);
          calledTimes[cur] = dispenso::getTime();
          if (cur + 1 == k100Times) {
            fin.notify();
            return false;
          }
          return true;
        },
        start + kWaitLen,
        kWaitLen,
        calledTimes.size());
    fin.wait();
  }

  EXPECT_GE(count.load(std::memory_order_acquire), k100Times);

  calledTimes.resize(k100Times);

  double prev = start;
  for (double& t : calledTimes) {
    double absT = std::abs(kWaitLen - (t - prev));
    prev = t;
    t = absT;
  }

  std::sort(calledTimes.begin(), calledTimes.end());

  EXPECT_LE(calledTimes[50], errAdjust(kp50Epsilon));
  EXPECT_LE(calledTimes[90], errAdjust(kp90Epsilon));
  EXPECT_LE(calledTimes[95], errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunPeriodicSteadyUnderLoad) {
  // 2 ms
  constexpr double kWaitLen = 0.002;

  double start;
  std::vector<double> calledTimes(k100Times);
  std::atomic<size_t> count(0);
  std::atomic<size_t> dummy(0);

  // The load task below spins until the timed task has run k100Times, and the timed task runs on
  // this pool, so the pool needs a thread besides the spinning one. The global pool has just one on
  // a 2-CPU machine, and the test then never finished (2-vCPU Windows VM, 2026-11).
  dispenso::ThreadPool pool(std::max<size_t>(2, dispenso::globalThreadPool().numThreads()));
  dispenso::ConcurrentTaskSet tasks(pool);
  dispenso::CompletionEvent fin;

  tasks.schedule([&tasks, &count, times = k100Times, &dummy]() {
    while (count.load(std::memory_order_acquire) < times) {
      tasks.schedule([&dummy]() { dummy.fetch_add(1, std::memory_order_relaxed); });
    }
  });

  {
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTimes, &count, &fin]() {
          auto cur = count.fetch_add(1, std::memory_order_acq_rel);
          calledTimes[cur] = dispenso::getTime();
          if (cur + 1 == k100Times) {
            fin.notify();
            return false;
          }
          return true;
        },
        start + kWaitLen,
        kWaitLen,
        k100Times,
        dispenso::TimedTaskType::kSteady);
    fin.wait();
  }

  tasks.wait();

  double prev = start;
  for (double& t : calledTimes) {
    double absT = std::abs(kWaitLen - (t - prev));
    prev += kWaitLen;
    t = absT;
  }

  std::sort(calledTimes.begin(), calledTimes.end());

#if !DISPENSO_HAS_TSAN
  double kMultiplier = g_isRealtime ? 1.0 : 5.0;
#else
  double kMultiplier = 15.0;
#endif // TSAN

  double p90Bound = kMultiplier * errAdjust(kp90Epsilon);
  double p95Bound = kMultiplier * errAdjust(kp95Epsilon);
#if defined(_WIN32) && !DISPENSO_HAS_TSAN
  if (!g_isRealtime) {
    // Under load a Windows VM (GCP e2-standard-8, Server 2022) misses p90/p95 by about one
    // 15.6 ms timer tick: p90 12.7 ms, p95 16.5 ms. Allow one 60 Hz frame there. Worth digging
    // into on VMs: a real-time priority class may well bring it back under the general bound.
    constexpr double kWindowsUnderLoadBound = 16.7e-3;
    p90Bound = std::max(p90Bound, kWindowsUnderLoadBound);
    p95Bound = std::max(p95Bound, kWindowsUnderLoadBound);
  }
#endif // _WIN32

  EXPECT_LE(calledTimes[50], kMultiplier * errAdjust(kp50Epsilon));
  EXPECT_LE(calledTimes[90], p90Bound);
  EXPECT_LE(calledTimes[95], p95Bound);
}

constexpr size_t k10Times = 10;

TEST(TimedTaskTest, RunDetach) {
  // 2 ms
  constexpr double kWaitLen = 0.007;

  double start;
  std::vector<double> calledTimes(k10Times);
  std::atomic<size_t> count(0);
  dispenso::CompletionEvent fin;

  // Warm the global pool first, by running a task on it: this measures the timed task's periods,
  // not the pool's startup (when this test runs alone, its first period would otherwise include
  // creating the pool, and with a single pool thread, on a 2-CPU machine, the ~10 ms that thread
  // spends starting up before it takes work).
  dispenso::ThreadPool& pool = dispenso::globalThreadPool();
  {
    dispenso::CompletionEvent warm;
    pool.schedule([&warm]() { warm.notify(); }, dispenso::ForceQueuingTag());
    warm.wait();
  }

  {
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTimes, &count, &fin]() {
          auto cur = count.fetch_add(1, std::memory_order_release);
          calledTimes[cur] = dispenso::getTime();
          if (cur + 1 == k10Times) {
            fin.notify();
          }
          return true;
        },
        start + kWaitLen,
        kWaitLen,
        k10Times);
    task.detach();
  }

  fin.wait();

  double prev = start;
  for (double& t : calledTimes) {
    double absT = std::abs(kWaitLen - (t - prev));
    prev = t;
    t = absT;
  }

  std::sort(calledTimes.begin(), calledTimes.end());

  EXPECT_LE(calledTimes[5], errAdjust(kp50Epsilon));
  EXPECT_LE(calledTimes[9], errAdjust(kp90Epsilon));
}

TEST(TimedTaskTest, RunChronoDelayByDuration) {
  // 40 ms
  constexpr auto kWaitLenChrono = 40ms;
  constexpr double kWaitLen = 0.04;

  double start;
  double calledTime;
  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &fin]() {
          calledTime = dispenso::getTime();
          fin.notify();
          return true;
        },
        kWaitLenChrono);

    fin.wait();
  }

  EXPECT_GT(calledTime - start, kWaitLen - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime - start, kWaitLen + errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunChronoDelayToTimePoint) {
  // 40 ms
  constexpr auto kWaitLenChrono = 40ms;
  constexpr double kWaitLen = 0.04;

  double start;
  double calledTime;
  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &fin]() {
          calledTime = dispenso::getTime();
          fin.notify();
          return true;
        },
        std::chrono::high_resolution_clock::now() + kWaitLenChrono);

    fin.wait();
  }

  EXPECT_GT(calledTime - start, kWaitLen - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime - start, kWaitLen + errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunChronoDelayByDurationWithPeriod) {
  constexpr auto kWaitLenChrono = 6ms;
  constexpr double kWaitLen = 0.006;
  constexpr auto kPeriodChrono = 2ms;
  constexpr auto kPeriod = 0.002;

  double start;
  double calledTime[2];
  std::atomic<int> slot(0);

  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &slot, &fin]() {
          auto cur = slot.fetch_add(1, std::memory_order_acq_rel);
          calledTime[cur] = dispenso::getTime();
          if (cur + 1 == 2) {
            fin.notify();
            return false;
          }
          return true;
        },
        kWaitLenChrono,
        kPeriodChrono,
        2);

    fin.wait();
  }

  EXPECT_GT(calledTime[0] - start, kWaitLen - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[0] - start, kWaitLen + errAdjust(kp95Epsilon));

  EXPECT_GT(calledTime[1] - calledTime[0], kPeriod - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[1] - calledTime[0], kPeriod + errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunChronoDelayByDurationWithPeriodSteady) {
  constexpr auto kWaitLenChrono = 6ms;
  constexpr double kWaitLen = 0.006;
  constexpr auto kPeriodChrono = 2ms;
  constexpr auto kPeriod = 0.002;

  double start;
  double calledTime[2];
  std::atomic<int> slot(0);

  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &slot, &fin]() {
          auto cur = slot.fetch_add(1, std::memory_order_acq_rel);
          calledTime[cur] = dispenso::getTime();
          if (cur + 1 == 2) {
            fin.notify();
            return false;
          }
          return true;
        },
        kWaitLenChrono,
        kPeriodChrono,
        2);

    fin.wait();
  }

  EXPECT_GT(calledTime[0] - start, kWaitLen - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[0] - start, kWaitLen + errAdjust(kp95Epsilon));

  EXPECT_GT(calledTime[1] - start, (kWaitLen + kPeriod) - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[1] - start, (kWaitLen + kPeriod) + errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunChronoDelayToTimepointWithPeriod) {
  constexpr auto kWaitLenChrono = 6ms;
  constexpr double kWaitLen = 0.006;
  constexpr auto kPeriodChrono = 2ms;
  constexpr auto kPeriod = 0.002;

  double start;
  double calledTime[2];
  std::atomic<int> slot(0);

  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &slot, &fin]() {
          auto cur = slot.fetch_add(1, std::memory_order_acq_rel);
          calledTime[cur] = dispenso::getTime();
          if (cur + 1 == 2) {
            fin.notify();
            return false;
          }
          return true;
        },
        std::chrono::high_resolution_clock::now() + kWaitLenChrono,
        kPeriodChrono,
        2);

    fin.wait();
  }

  EXPECT_GT(calledTime[0] - start, kWaitLen - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[0] - start, kWaitLen + errAdjust(kp95Epsilon));

  EXPECT_GT(calledTime[1] - calledTime[0], kPeriod - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[1] - calledTime[0], kPeriod + errAdjust(kp95Epsilon));
}

TEST(TimedTaskTest, RunChronoDelayToTimepointWithPeriodSteady) {
  constexpr auto kWaitLenChrono = 6ms;
  constexpr double kWaitLen = 0.006;
  constexpr auto kPeriodChrono = 2ms;
  constexpr auto kPeriod = 0.002;

  double start;
  double calledTime[2];
  std::atomic<int> slot(0);

  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &slot, &fin]() {
          auto cur = slot.fetch_add(1, std::memory_order_acq_rel);
          calledTime[cur] = dispenso::getTime();
          if (cur + 1 == 2) {
            fin.notify();
            return false;
          }
          return true;
        },
        std::chrono::high_resolution_clock::now() + kWaitLenChrono,
        kPeriodChrono,
        2);

    fin.wait();
  }

  EXPECT_GT(calledTime[0] - start, kWaitLen - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[0] - start, kWaitLen + errAdjust(kp95Epsilon));

  EXPECT_GT(calledTime[1] - start, (kWaitLen + kPeriod) - errAdjust(kp95Epsilon));
  EXPECT_LT(calledTime[1] - start, (kWaitLen + kPeriod) + errAdjust(kp95Epsilon));
}

constexpr size_t kRunForever = std::numeric_limits<size_t>::max();

TEST(TimedTaskTest, RunOnceImmediatelyLongPeriod) {
  constexpr double kWaitLen = 0.0;
  constexpr double kPeriod = 100.0;

  double start;
  double calledTime;
  dispenso::CompletionEvent fin;

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&calledTime, &fin]() {
          calledTime = dispenso::getTime();
          fin.notify();
          return true;
        },
        start + kWaitLen,
        kPeriod,
        kRunForever);

    fin.wait();
  }

  EXPECT_GT(calledTime - start, kWaitLen - errAdjust(kp50Epsilon));
  EXPECT_LT(calledTime - start, kWaitLen + errAdjust(kp50Epsilon));
}

constexpr int kTerminateCount = 7;

TEST(TimedTaskTest, CancelViaProvidedFunction) {
  constexpr double kWaitLen = 0.004;
  // Make the period very tiny
  constexpr double kPeriod = 50e-6;

  double start;
  std::atomic<int> counter(0);

  {
    dispenso::ImmediateInvoker pool;
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        pool,
        [&counter]() {
          if (counter.fetch_add(1, std::memory_order_acq_rel) + 1 == kTerminateCount) {
            return false;
          }
          return true;
        },
        start + kWaitLen,
        kPeriod,
        kRunForever);

    while (counter.load(std::memory_order_acquire) < kTerminateCount) {
    }

    // Task should be terminating
    std::this_thread::sleep_for(10ms);
  }

  EXPECT_EQ(counter.load(std::memory_order_acquire), kTerminateCount);
}

TEST(TimedTaskTest, CancelViaProvidedFunctionInThreadPool) {
  constexpr double kWaitLen = 0.004;
  // Make the period very tiny
  constexpr double kPeriod = 50e-6;

  double start;
  std::atomic<int> counter(0);

  {
    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        dispenso::globalThreadPool(),
        [&counter]() {
          if (counter.fetch_add(1, std::memory_order_acq_rel) + 1 == kTerminateCount) {
            return false;
          }
          return true;
        },
        start + kWaitLen,
        kPeriod,
        kRunForever);

    while (counter.load(std::memory_order_acquire) < kTerminateCount) {
    }

    // Task should be terminating
    std::this_thread::sleep_for(10ms);
  }

  EXPECT_GE(counter.load(std::memory_order_acquire), kTerminateCount);
  EXPECT_LE(counter.load(std::memory_order_acquire), kTerminateCount + 1);
}

TEST(TimedTaskTest, FunctionDestructionPostTaskDestruct) {
  constexpr double kWaitLen = 0.004;
  // Make the period very tiny
  constexpr double kPeriod = 50e-6;

  double start;

  {
    std::vector<size_t> dummyObj1;

    struct Dummy {
      std::vector<size_t>& vec;

      ~Dummy() {
        if (vec.size() != 0) {
          std::cerr << "INVALID CALL TO DESTRUCTOR" << std::endl;
          std::abort();
        }
      }

    } dummy{dummyObj1};

    start = dispenso::getTime();
    dispenso::TimedTask task = testScheduler().schedule(
        dispenso::globalThreadPool(),
        [dummy]() { return true; },
        start + kWaitLen,
        kPeriod,
        kRunForever);
    // Here task goes out of scope
  }

  // Goal: passed function destructor should never execute out here... if it does it will
  // incorrectly reference value that went out of scope
}

namespace {
bool becomesTrue(const std::atomic<bool>& flag) {
  auto until = std::chrono::steady_clock::now() + 10s;
  while (!flag.load() && std::chrono::steady_clock::now() < until) {
    std::this_thread::yield();
  }
  return flag.load();
}
} // namespace

// The pool's only thread schedules a task due now and drops its handle before the task's
// invocation (queued on that same thread) can run: dropping the handle must not wait for it.
TEST(TimedTaskTest, HandleDroppedOnPoolsOnlyThreadDoesNotWaitForQueuedRun) {
  dispenso::ThreadPool pool(1);
  dispenso::TimedTaskScheduler scheduler;
  std::atomic<bool> returned(false);
  std::atomic<bool> ran(false);
  pool.schedule(
      [&]() {
        {
          auto t = scheduler.schedule(
              pool,
              [&ran]() {
                ran.store(true);
                return false;
              },
              dispenso::getTime());
        }
        returned.store(true);
      },
      dispenso::ForceQueuingTag());
  EXPECT_TRUE(becomesTrue(returned));
}

// Two invocations of a periodic task overlap and the first ends the task (returns false): the
// callback, and what it captures, stays alive until the second returns.
TEST(TimedTaskTest, OverlappingInvocationsKeepTheCallbackAlive) {
  dispenso::ThreadPool pool(2);
  dispenso::TimedTaskScheduler scheduler;
  std::atomic<int> started(0);
  std::atomic<bool> firstReturned(false);
  std::atomic<bool> release(false);
  auto resource = std::make_shared<int>(17);
  std::weak_ptr<int> weak = resource;
  {
    auto t = scheduler.schedule(
        pool,
        [owned = std::move(resource), &started, &firstReturned, &release]() {
          if (started.fetch_add(1) == 0) {
            while (started.load() < 2) {
              std::this_thread::yield();
            }
            firstReturned.store(true);
            return false;
          }
          while (!release.load()) {
            std::this_thread::yield();
          }
          return true;
        },
        dispenso::getTime() + 0.001,
        0.002,
        2);
    ASSERT_TRUE(becomesTrue(firstReturned));
    // The second invocation is still inside the callback.
    std::this_thread::sleep_for(10ms);
    EXPECT_FALSE(weak.expired());
    release.store(true);
  }
  // The handle is gone: the callback has been destroyed.
  EXPECT_TRUE(weak.expired());
}

// Move-assigning over a handle that was not detached cancels its task, as destroying it would.
TEST(TimedTaskTest, MoveAssignCancelsTheReplacedTask) {
  dispenso::ThreadPool pool(1);
  dispenso::TimedTaskScheduler scheduler;
  std::atomic<bool> oldRan(false);
  auto t = scheduler.schedule(
      pool,
      [&oldRan]() {
        oldRan.store(true);
        return false;
      },
      dispenso::getTime() + 0.1);
  t = scheduler.schedule(pool, []() { return false; }, dispenso::getTime() + 10.0);
  std::this_thread::sleep_for(300ms);
  EXPECT_FALSE(oldRan.load());
}

// Detaching belongs to the task: it carries over when the handle is moved, and the moved-into
// handle's own (undetached) task is still cancelled when replaced.
TEST(TimedTaskTest, DetachSurvivesMoves) {
  dispenso::ThreadPool pool(1);
  dispenso::TimedTaskScheduler scheduler;
  dispenso::CompletionEvent ran;
  std::atomic<bool> replacedRan(false);
  {
    auto a = scheduler.schedule(
        pool,
        [&ran]() {
          ran.notify();
          return false;
        },
        dispenso::getTime() + 0.1);
    a.detach();
    dispenso::TimedTask b(std::move(a));
    auto c = scheduler.schedule(
        pool,
        [&replacedRan]() {
          replacedRan.store(true);
          return false;
        },
        dispenso::getTime() + 0.1);
    c = std::move(b);
  }
  // c held the detached task when it was destroyed, so that task still runs.
  EXPECT_TRUE(ran.waitFor(5s));
  std::this_thread::sleep_for(200ms);
  EXPECT_FALSE(replacedRan.load());
}

// A callback may replace its own handle (cancelling itself): the assignment must not wait for the
// callback it is called from.
TEST(TimedTaskTest, CallbackReplacesItsOwnHandle) {
  dispenso::ThreadPool pool(1);
  dispenso::TimedTaskScheduler scheduler;
  std::unique_ptr<dispenso::TimedTask> handle;
  std::atomic<bool> published(false);
  std::atomic<bool> replaced(false);
  handle.reset(new dispenso::TimedTask(scheduler.schedule(
      pool,
      [&]() {
        while (!published.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        *handle = scheduler.schedule(pool, []() { return false; }, dispenso::getTime() + 30.0);
        replaced.store(true);
        return false;
      },
      dispenso::getTime() + 0.005)));
  published.store(true, std::memory_order_release);
  EXPECT_TRUE(becomesTrue(replaced));
  handle.reset();
}

namespace {
// Queues invocations until runAll(), which runs them on the calling thread.
struct ManualInvoker {
  template <typename F>
  void schedule(F&& f, dispenso::ForceQueuingTag) {
    std::lock_guard<std::mutex> lk(mutex);
    queued.emplace_back(std::forward<F>(f));
  }
  template <typename F>
  void schedule(F&& f) {
    schedule(std::forward<F>(f), dispenso::ForceQueuingTag{});
  }
  size_t size() {
    std::lock_guard<std::mutex> lk(mutex);
    return queued.size();
  }
  void runAll() {
    std::vector<std::function<void()>> run;
    {
      std::lock_guard<std::mutex> lk(mutex);
      run.swap(queued);
    }
    for (auto& f : run) {
      f();
    }
  }
  std::mutex mutex;
  std::vector<std::function<void()>> queued;
};
} // namespace

// Timer A's callback runs timer B's invocation inline, and B replaces A's handle: the assignment
// must not wait for A's callback, which is suspended below it on the same stack.
TEST(TimedTaskTest, NestedCallbackReplacesOuterHandle) {
  dispenso::ImmediateInvoker immediate;
  ManualInvoker manual;
  dispenso::TimedTaskScheduler scheduler;
  std::unique_ptr<dispenso::TimedTask> outer;
  std::atomic<bool> published(false);
  std::atomic<bool> replaced(false);
  auto inner = scheduler.schedule(
      manual,
      [&]() {
        *outer = scheduler.schedule(immediate, []() { return false; }, dispenso::getTime() + 30.0);
        replaced.store(true);
        return false;
      },
      dispenso::getTime());
  outer.reset(new dispenso::TimedTask(scheduler.schedule(
      immediate,
      [&]() {
        while (!published.load(std::memory_order_acquire) || manual.size() == 0) {
          std::this_thread::yield();
        }
        manual.runAll();
        return false;
      },
      dispenso::getTime() + 0.005)));
  published.store(true, std::memory_order_release);
  EXPECT_TRUE(becomesTrue(replaced));
  outer.reset();
}

#if defined(__cpp_exceptions)
// A callback that throws (the exception goes to its task set) still leaves the task destructible.
TEST(TimedTaskTest, ThrowingCallbackThenDestroy) {
  dispenso::ThreadPool pool(1);
  dispenso::TaskSet set(pool);
  dispenso::TimedTaskScheduler scheduler;
  std::atomic<bool> destroyed(false);
  std::thread t([&]() {
    {
      auto timer = scheduler.schedule(
          set, []() -> bool { throw std::runtime_error("callback"); }, dispenso::getTime());
      EXPECT_THROW(set.wait(), std::runtime_error);
    }
    destroyed.store(true);
  });
  EXPECT_TRUE(becomesTrue(destroyed));
  if (destroyed.load()) {
    t.join();
  } else {
    t.detach();
  }
}
#endif // __cpp_exceptions
