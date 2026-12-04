/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <iostream>

#if defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <Windows.h>
#if !defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif // _WIN32

#include <dispenso/detail/priority_impl.h>
#include <dispenso/detail/quanta.h>
#include <dispenso/platform.h>
#include <dispenso/timed_task.h>

namespace dispenso {
namespace detail {
RunningTimedTask*& runningTimedTasks() {
  static DISPENSO_THREAD_LOCAL RunningTimedTask* running = nullptr;
  return running;
}
} // namespace detail

namespace {
// The scheduler thread's priority: prio, but kNormal a little above the process's normal threads
// where the OS allows it without privilege (see raiseTimerThreadPriority), and kHigh where the OS
// refuses kRealtime. kNormal on a thread that still has the priority it was created with sets
// nothing first: the thread already runs as the process's threads do, and setting it outright
// would override how the process was started (Linux: a process run under `nice -n 10` could not
// return the thread to nice 0 without privilege, so the default scheduler failed and said so, or
// with privilege made it less nice than the rest of the process).
bool applySchedulerPriority(ThreadPriority prio, bool inherited) {
  if (!(prio == ThreadPriority::kNormal && inherited) && !detail::setThreadPriority(prio) &&
      (prio != ThreadPriority::kRealtime || !detail::setThreadPriority(ThreadPriority::kHigh))) {
    return false;
  }
  if (prio == ThreadPriority::kNormal) {
    detail::raiseTimerThreadPriority();
  }
  return true;
}
} // namespace

TimedTaskScheduler::TimedTaskScheduler(ThreadPriority prio) : priority_(prio) {
#if defined(_WIN32)
  // High resolution (Windows 10 1803 and later) wakes close to the deadline instead of on the next
  // timer tick. Without it the run loop sleeps on the epoch with millisecond timeouts, as before.
  timer_ = CreateWaitableTimerExW(
      nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
  if (timer_) {
    wakeEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!wakeEvent_) {
      CloseHandle(timer_);
      timer_ = nullptr;
    }
  }
#endif // _WIN32
  // The run loop applies priority_ (prio, until setPriority() changes it).
  thread_ = std::thread([this]() {
    detail::registerFineSchedulerQuanta();
    timeQueueRunLoop();
  });
}
TimedTaskScheduler::~TimedTaskScheduler() {
  {
    std::lock_guard<std::mutex> lk(queueMutex_);
    running_ = false;
  }
  wake();
  thread_.join();
#if defined(_WIN32)
  if (timer_) {
    CloseHandle(timer_);
    CloseHandle(wakeEvent_);
  }
#endif // _WIN32
}

void TimedTaskScheduler::wake() {
  epoch_.bumpAndWake();
#if defined(_WIN32)
  if (wakeEvent_) {
    SetEvent(wakeEvent_);
  }
#endif // _WIN32
}

uint32_t TimedTaskScheduler::sleepFor(uint32_t curEpoch, double seconds) {
#if defined(_WIN32)
  if (timer_) {
    uint32_t current = epoch_.current();
    if (current != curEpoch) {
      return current;
    }
    // Relative due time, in 100 ns units. wake() bumps the epoch before it sets the event, so a
    // wake after the check above ends the wait; one before it leaves the event set, and the next
    // sleep returns early once (the run loop rechecks its deadline).
    LARGE_INTEGER due;
    due.QuadPart = -std::max<LONGLONG>(1, static_cast<LONGLONG>(seconds * 1e7));
    if (SetWaitableTimerEx(timer_, &due, 0, nullptr, nullptr, nullptr, 0)) {
      HANDLE handles[2] = {wakeEvent_, timer_};
      WaitForMultipleObjects(2, handles, FALSE, INFINITE);
      return epoch_.current();
    }
  }
#endif // _WIN32
  return epoch_.waitFor(curEpoch, static_cast<uint64_t>(seconds * 1e6));
}

void TimedTaskScheduler::kickOffTask(std::shared_ptr<detail::TimedTaskImpl> next, double curTime) {
  size_t remaining = next->timesToRun.fetch_sub(1, std::memory_order_acq_rel);
  if (remaining == 1) {
    next->fire(next);
  } else if (remaining > 1) {
    next->fire(next);

    if (next->steady) {
      next->nextAbsTime += next->period;
    } else {
      next->nextAbsTime = curTime + next->period;
    }
    std::lock_guard<std::mutex> lk(queueMutex_);
    tasks_.push(std::move(next));
  }
}

constexpr double kSmallTimeBuffer = 10e-6;

void TimedTaskScheduler::timeQueueRunLoop() {
  // The thread sleeps until kWakeMargin before the next deadline, then spins the rest of the way
  // whenever less than kSpinWindow remains: the epoch wait on Windows takes whole milliseconds, so
  // its sleeps end up to 1 ms early; the high-resolution timer's end near the deadline. The spin
  // does not yield: on an idle machine a yield returns at once (it costs the same), and under load
  // it handed the core to another thread for up to a full quantum, which made the deadline late by
  // that much (RunPeriodicSteadyUnderLoad).
#if defined(_WIN32)
  // The high-resolution timer wakes up to a few hundred microseconds late. On an 8-vCPU EPYC VM
  // (2026-11), a 500 us margin cut mean lateness at idle from 180-390 us (200 us margin) to 50-140
  // us and failed fewest timing tests under load, for 2-10% of a core while timers wait; 1 ms
  // reached 10-30 us, but cost 9-35% of a core and failed more tests with the CPUs oversubscribed.
  const double kSpinWindow = timer_ ? 700e-6 : 1e-3;
  const double kWakeMargin = timer_ ? 500e-6 : 100e-6;
#else
  // A wider margin (200 us), or the same margin without the futex wait's default 50 us of timer
  // slack, made deadlines later with every core contended: the longer spin seemingly costs the
  // thread its place in the scheduler.
  constexpr double kSpinWindow = 500e-6;
  constexpr double kWakeMargin = 50e-6;
#endif // platform

  uint32_t curEpoch = epoch_.current();

  // The priority last asked of the OS, applied once per change: a priority the OS refuses is not
  // retried on every pass.
  bool priorityApplied = false;
  ThreadPriority appliedPriority = ThreadPriority::kNormal;
  // Whether the thread still has the priority it was created with (nothing but kNormal applied).
  bool inherited = true;

  while (true) {
    {
      std::unique_lock<std::mutex> lk(queueMutex_);
      if (!priorityApplied || priority_ != appliedPriority) {
        priorityApplied = true;
        appliedPriority = priority_;
        if (!applySchedulerPriority(appliedPriority, inherited)) {
          std::cerr << "Couldn't set thread priority" << std::endl;
        }
        inherited = inherited && appliedPriority == ThreadPriority::kNormal;
      }

      if (!running_) {
        break;
      }
      if (tasks_.empty()) {
        lk.unlock();
        curEpoch = epoch_.wait(curEpoch);
        continue;
      }
    }
    double curTime = getTime();
    double timeRemaining;
    std::unique_lock<std::mutex> lk(queueMutex_);
    timeRemaining = tasks_.top()->nextAbsTime - curTime;
    if (timeRemaining < kSmallTimeBuffer) {
      auto next = tasks_.top();
      tasks_.pop();
      lk.unlock();

      kickOffTask(std::move(next), curTime);
    } else if (timeRemaining < kSpinWindow) {
      lk.unlock();
      detail::cpuRelax();
    } else {
      lk.unlock();
#if defined(__APPLE__)
      // macOS lets a timed wait end late by an amount that grows with the wait (timer coalescing:
      // on an M5, 0.07 ms late after 0.24 ms, 0.6 ms after 2.4 ms, 2 ms after 24 ms), so one long
      // sleep can land past kWakeMargin and past the deadline. Sleeping at most half of what is
      // left keeps each wait's lateness well inside what remains, and the last one ends in the
      // spin window: about log2(wait / kSpinWindow) wakes per deadline.
      curEpoch = sleepFor(curEpoch, std::min(timeRemaining - kWakeMargin, 0.5 * timeRemaining));
#else
      curEpoch = sleepFor(curEpoch, timeRemaining - kWakeMargin);
#endif // __APPLE__
    }
  }
}

void TimedTaskScheduler::addTimedTask(std::shared_ptr<detail::TimedTaskImpl> task) {
  double curTime = getTime();
  double timeRemaining;
  timeRemaining = task->nextAbsTime - curTime;
  if (timeRemaining < kSmallTimeBuffer) {
    kickOffTask(std::move(task), curTime);
  } else {
    std::lock_guard<std::mutex> lk(queueMutex_);
    tasks_.push(std::move(task));
  }
  wake();
}

TimedTaskScheduler& globalTimedTaskScheduler() {
  static TimedTaskScheduler scheduler;
  return scheduler;
}

} // namespace dispenso
