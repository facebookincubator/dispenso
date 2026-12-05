/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <thread>

#include <dispenso/thread_pool.h>

namespace dispenso {
namespace detail {

enum FunctionFlags : uint32_t { kFFlagsNone = 0, kFFlagsDetached = 1 };

struct TimedTaskImpl;
// The timed tasks whose callbacks the calling thread is inside, innermost first: a callback can run
// another task's inline (say through an immediate invoker). Each entry lives on the stack of the
// invocation it describes.
struct RunningTimedTask {
  TimedTaskImpl* task;
  RunningTimedTask* outer;
};
// The innermost (null outside any). In the library, so that every module sees the same one.
DISPENSO_DLL_ACCESS RunningTimedTask*& runningTimedTasks();

// A timed task's shared state. The callback (func, which holds the user's functor) is touched by
// the scheduler thread when it fires the task and by every queued invocation while it runs; state
// counts the threads inside and says whether the task is cancelled and its callback released.
// Each such thread enters (counts itself, then backs out if the task is cancelled) and leaves. The
// callback is destroyed only by whoever moves state from "cancelled, nobody inside" to
// "releasing", so no thread is inside it then and none can get in afterwards. An invocation that
// is queued but has not started holds nothing: a handle destroyed on the pool's only thread does
// not wait for an invocation that thread would have to run.
struct TimedTaskImpl {
  static constexpr uint32_t kCancelled = 1u << 31;
  static constexpr uint32_t kReleasing = 1u << 30;
  static constexpr uint32_t kReleased = 1u << 29;

  alignas(kCacheLineSize) std::atomic<size_t> count{0};
  std::atomic<size_t> timesToRun;
  std::atomic<uint32_t> flags{kFFlagsNone};
  std::atomic<uint32_t> state{0};
  double nextAbsTime;
  double period;
  bool steady;
  std::function<void(std::shared_ptr<TimedTaskImpl>)> func;

  template <typename F, typename Schedulable>
  TimedTaskImpl(size_t times, double next, double per, F&& f, Schedulable& sched, bool stdy)
      : timesToRun(times), nextAbsTime(next), period(per), steady(stdy) {
    func = [&sched, f = std::move(f), this](std::shared_ptr<TimedTaskImpl> me) {
      auto wrap = [&f, this, me = std::move(me)]() mutable {
        if (enter()) {
          // Leaves even if f throws (the exception goes on to the schedulable, a task set say),
          // and marks this thread as inside this task's callback meanwhile (see
          // cancelAndRelease).
          struct Inside {
            RunningTimedTask entry;
            explicit Inside(TimedTaskImpl* i) : entry{i, runningTimedTasks()} {
              runningTimedTasks() = &entry;
            }
            ~Inside() {
              runningTimedTasks() = entry.outer;
              entry.task->leave();
            }
          } inside(this);
          if (!f()) {
            cancel();
          }
          count.fetch_add(1, std::memory_order_acq_rel);
        }
        me.reset();
      };
      sched.schedule(wrap, ForceQueuingTag());
    };
  }

  // Counts this thread inside the callback; false (and not counted) once the task is cancelled.
  bool enter() {
    if (state.fetch_add(1, std::memory_order_acq_rel) & kCancelled) {
      leave();
      return false;
    }
    return true;
  }

  // The last thread out of a cancelled task releases its callback.
  void leave() {
    if (state.fetch_sub(1, std::memory_order_acq_rel) - 1 == kCancelled) {
      tryRelease();
    }
  }

  void cancel() {
    timesToRun.store(0, std::memory_order_release);
    state.fetch_or(kCancelled, std::memory_order_acq_rel);
  }

  // Destroys the callback if the task is cancelled, nobody is inside it, and nobody else has.
  void tryRelease() {
    uint32_t expected = kCancelled;
    if (state.compare_exchange_strong(
            expected, kCancelled | kReleasing, std::memory_order_acq_rel)) {
      func = {};
      state.fetch_or(kReleased, std::memory_order_release);
    }
  }

  // Called by the scheduler thread when the task is due: queues an invocation unless cancelled.
  // me keeps this alive until we have left (the invocation may run, and drop its reference,
  // before func returns).
  void fire(const std::shared_ptr<TimedTaskImpl>& me) {
    if (enter()) {
      struct Leave {
        TimedTaskImpl* impl;
        ~Leave() {
          impl->leave();
        }
      } leave{this};
      func(me);
    }
  }

  // Cancels the task and returns once its callback has been destroyed: no invocation is inside it
  // and none will start. Waits for an invocation running on another thread. From inside the
  // task's own callback (a callback replacing or dropping its handle), or from a callback that
  // one of the task's invocations runs inline, it only cancels: that invocation is the one being
  // waited for, suspended below on this stack, and its exit releases the callback.
  void cancelAndRelease() {
    cancel();
    for (const RunningTimedTask* r = runningTimedTasks(); r; r = r->outer) {
      if (r->task == this) {
        return;
      }
    }
    tryRelease();
    while (!(state.load(std::memory_order_acquire) & kReleased)) {
      std::this_thread::yield();
      tryRelease();
    }
  }
};

} // namespace detail
} // namespace dispenso
