/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file task_set.h
 * A file providing TaskSet and ConcurrentTaskSet.  These interfaces allow the user to
 * submit/schedule multiple closures and then wait on them.
 **/

#pragma once

#include <cassert>

#include <exception>

#include <dispenso/detail/module_slot.h>
#include <dispenso/detail/per_thread_info.h>
#include <dispenso/thread_pool.h>

namespace dispenso {

class TaskSetBase;

namespace detail {
// Used for the worker tasks of a nested parallel_for that fans out
// (ParForOptions::nestedFanOut): load from the enclosing loops on the pool does not make them
// run inline. Large but finite, so numPool * factor stays in range.
constexpr float kNestedPoolRecursiveLoadFactor = 1048576.0f;

template <typename Result>
class FutureBase;
template <typename Result>
class FutureImplBase;

class LimitGatedScheduler;

struct SchedulePlacedWrapper;

// The calling thread's stack of task sets whose tasks it is running (the innermost is
// parentTaskSet()). Waits run other tasks, so the depth can exceed kMaxSize; past it, size keeps
// counting but nothing more is stored, and parentTaskSet() reports no parent (see there).
struct ThreadTaskStack {
  static constexpr int32_t kMaxSize = 64;
  int32_t size = 0;
  TaskSetBase* sets[kMaxSize] = {};

  TaskSetBase* top() const {
    return size > 0 && size <= kMaxSize ? sets[size - 1] : nullptr;
  }
  void push(TaskSetBase* t) {
    if (size < kMaxSize) {
      sets[size] = t;
    }
    ++size;
  }
};
// The calling thread's stack, which the library owns.
DISPENSO_DLL_ACCESS ThreadTaskStack& threadTaskStackImpl();

// Through this module's slot (see ModuleSlot): it is read around every task.
DISPENSO_INLINE ThreadTaskStack& threadTaskStack() {
  ThreadTaskStack* s = ModuleSlot<ThreadTaskStack>::get();
  if (DISPENSO_EXPECT(s == nullptr, false)) {
    s = &threadTaskStackImpl();
    ModuleSlot<ThreadTaskStack>::get() = s;
  }
  return *s;
}

// Makes a task set the thread's current parent for the scope, unless it already is (a set
// running its own tasks recursively). One thread-local lookup for the push, the check and the
// pop: they run around every task, and each out-of-line call costs a call into the library.
class ParentTaskSetScope {
 public:
  explicit ParentTaskSetScope(TaskSetBase* t)
      : stack_(threadTaskStack()), pushed_(stack_.size == 0 || stack_.top() != t) {
    if (pushed_) {
      stack_.push(t);
    }
  }
  ~ParentTaskSetScope() {
    if (pushed_) {
      --stack_.size;
    }
  }
  ParentTaskSetScope(const ParentTaskSetScope&) = delete;
  ParentTaskSetScope& operator=(const ParentTaskSetScope&) = delete;

 private:
  ThreadTaskStack& stack_;
  bool pushed_;
};

// A task set's scheduled and finished counts, kDestructiveInterferenceSize apart: producers write
// pushed (and the doneSeen hint beside it) and finishing threads write completed, so neither
// side's writes invalidate the lines the other writes. (On x86 the adjacent-line prefetcher moves
// 64-byte lines in 128-byte pairs, so kCacheLineSize apart is not enough.)
//
// The counts only grow (a set that lives long and runs many tasks keeps counting), so they are
// unsigned and wrap: on 32-bit targets after 2^32 tasks, about 7 minutes at 10 million tasks a
// second. Only differences are used (outstanding work = pushed - done, in unsigned arithmetic,
// then converted to ssize_t), and those stay exact across a wrap as long as fewer than 2^31 tasks
// are outstanding at once. Never compare the raw counts with < or >: after pushed wraps and
// before done does, pushed is numerically smaller than done although tasks are outstanding.
// Equality and differences are what matter, and pushed - done is 0 exactly when every pushed task
// has finished.
using TaskCount = size_t;
struct DISPENSO_INTERFERENCE_ALIGNED TaskSetCounters {
  std::atomic<TaskCount> pushed{0};
  mutable std::atomic<TaskCount> doneSeen{0};
  // A TaskSet's tasks finished on its owner's thread, counted by the owner
  // alone with plain stores; only tasks other threads finish take a read-modify-write (completed).
  std::atomic<TaskCount> ownDone{0};
  alignas(kDestructiveInterferenceSize) std::atomic<TaskCount> completed{0};
};

// pushed - done as a signed count of outstanding tasks (see TaskSetCounters): exact across a
// wrap, and negative when a stale pushed is read against a newer done.
inline ssize_t countDifference(TaskCount pushed, TaskCount done) {
  return static_cast<ssize_t>(pushed - done);
}

// Counters in an isolation block of their own (see isolated_memory.h), for a ConcurrentTaskSet,
// from a small cache. Every thread scheduling through the set writes them, and the L2 streamer
// prefetches within a 4K block: in the set's own block they would drag the lines schedule() reads
// (the pool, the cancel flag) into every writer's cache. (A TaskSet has one producer at a time and
// keeps its counters inline, as does every set under DISPENSO_NO_REGION_ISOLATION.)
DISPENSO_DLL_ACCESS TaskSetCounters* acquireTaskSetCounters();
DISPENSO_DLL_ACCESS void releaseTaskSetCounters(TaskSetCounters* counters);
} // namespace detail

DISPENSO_DLL_ACCESS TaskSetBase* parentTaskSet();

class TaskSetBase {
 public:
  TaskSetBase(
      ThreadPool& p,
      ParentCascadeCancel registerForParentCancel = ParentCascadeCancel::kOff,
      ssize_t stealingLoadMultiplier = 4)
      : TaskSetBase(p, registerForParentCancel, stealingLoadMultiplier, false) {}

  TaskSetBase(TaskSetBase&& other) = delete;
  TaskSetBase& operator=(TaskSetBase&& other) = delete;

 protected:
#if defined(DISPENSO_NO_REGION_ISOLATION)
  static constexpr bool kIsolateCounters = false;
#else
  static constexpr bool kIsolateCounters = true;
#endif // DISPENSO_NO_REGION_ISOLATION
  // countersOnOwnPage: keep the counters in an isolation block of their own (see
  // acquireTaskSetCounters), unless DISPENSO_NO_REGION_ISOLATION is defined.
  TaskSetBase(
      ThreadPool& p,
      ParentCascadeCancel registerForParentCancel,
      ssize_t stealingLoadMultiplier,
      bool countersOnOwnPage,
      TaskCost cost = TaskCost::kHeavy)
      : counters_(
            countersOnOwnPage && kIsolateCounters ? detail::acquireTaskSetCounters()
                                                  : &inlineCounters_),
        pool_(p),
        taskSetLoadFactor_(stealingLoadMultiplier * p.numThreads()),
        cost_(cost) {
#if defined DISPENSO_DEBUG
    assert(stealingLoadMultiplier > 0);
    pool_.outstandingTaskSets_.fetch_add(1, std::memory_order_acquire);
#endif

    parent_ = (registerForParentCancel == ParentCascadeCancel::kOn) ? parentTaskSet() : nullptr;

    if (parent_) {
      parent_->registerChild(this);
      if (parent_->canceled()) {
        canceled_.store(true, std::memory_order_release);
      }
    }
  }

 public:
  ssize_t numPoolThreads() const {
    return pool_.numThreads();
  }

  ThreadPool& pool() {
    return pool_;
  }

  void cancel() {
    canceled_.store(true, std::memory_order_release);
    cancelChildren();
  }

  bool canceled() const {
    return canceled_.load(std::memory_order_acquire);
  }

  // For a wait that has seen every task finish: clears the canceled state (by cancel() or by a
  // task's exception), so the set runs what is scheduled next, unless a canceled parent still
  // cascades it. Returns whether the set was canceled.
  bool takeCanceled() {
    if (!canceled_.load(std::memory_order_acquire)) {
      return false;
    }
    if (parent_ == nullptr || !parent_->canceled()) {
      canceled_.store(false, std::memory_order_release);
    }
    return true;
  }

  /**
   * Check whether an exception has been captured by this task set.
   * When exceptions are disabled at compile time, this always returns false,
   * allowing the compiler to eliminate exception-related branches entirely.
   **/
#if defined(__cpp_exceptions)
  bool hasException() const {
    return guardException_.load(std::memory_order_acquire) != kUnset;
  }
#else
  constexpr bool hasException() const {
    return false;
  }
#endif

  ~TaskSetBase() {
#if defined DISPENSO_DEBUG
    pool_.outstandingTaskSets_.fetch_sub(1, std::memory_order_release);
#endif

    if (parent_) {
      parent_->unregisterChild(this);
    }
    if (counters_ != &inlineCounters_) {
      detail::releaseTaskSetCounters(counters_);
    }
  }

 protected:
  // Counts n more tasks scheduled through this set. kSingleProducer: at most one thread schedules
  // through the set at a time (TaskSet), so no read-modify-write is needed; ConcurrentTaskSet
  // passes false.
  // A negative n uncounts tasks; the unsigned count wraps back (see detail::TaskSetCounters).
  template <bool kSingleProducer>
  void notePushed(ssize_t n) {
    const auto delta = static_cast<detail::TaskCount>(n);
    if (kSingleProducer) {
      // One producer at a time (TaskSet): no read-modify-write needed.
      counters_->pushed.store(
          counters_->pushed.load(std::memory_order_relaxed) + delta, std::memory_order_relaxed);
    } else {
      counters_->pushed.fetch_add(delta, std::memory_order_relaxed);
    }
  }

  // Counts n tasks as scheduled through this set, then runs publish(published), which queues
  // them (or runs some inline) and says how many it did. If publish throws (the caller's
  // generator, or copying or allocating a task), the tasks it did not publish are uncounted before
  // the exception propagates, so wait() does not wait for tasks that will never run.
  template <bool kSingleProducer, typename Publish>
  void publishCounted(size_t n, Publish&& publish) {
    notePushed<kSingleProducer>(static_cast<ssize_t>(n));
    size_t published = 0;
#if defined(__cpp_exceptions)
    try {
      publish(published);
    } catch (...) {
      notePushed<kSingleProducer>(-static_cast<ssize_t>(n - published));
      throw;
    }
#else
    publish(published);
#endif // __cpp_exceptions
  }

  // Counts one of this set's tasks as finished. Release: a waiter that sees the count sees the
  // task's effects.
  void noteCompleted() {
    counters_->completed.fetch_add(1, std::memory_order_release);
  }

  // The completion count; futures scheduled through the set count their completion on it too.
  std::atomic<detail::TaskCount>& completionCounter() {
    return counters_->completed;
  }

  // Tasks scheduled and not yet finished, read exactly. Completions are read before pushes: every
  // counted completion's push then precedes the read of pushed, so a result of 0 means every
  // task pushed so far has finished, even with concurrent producers; the acquire makes the
  // finished tasks' effects visible. Waiters poll this, so it writes nothing.
  ssize_t outstanding() const {
    const detail::TaskCount done = counters_->completed.load(std::memory_order_acquire) +
        counters_->ownDone.load(std::memory_order_acquire);
    return detail::countDifference(counters_->pushed.load(std::memory_order_acquire), done);
  }

  // Counts one of this set's tasks as finished on its owner's thread (see
  // TaskSetCounters::ownDone).
  void noteOwnCompleted() {
    counters_->ownDone.store(
        counters_->ownDone.load(std::memory_order_relaxed) + 1, std::memory_order_release);
  }

  // outstanding() for producers deciding whether to run inline: also remembers the completions
  // read in doneSeen (when they moved) for outstandingAtMost().
  ssize_t refreshOutstanding() const {
    const detail::TaskCount done = counters_->completed.load(std::memory_order_acquire) +
        counters_->ownDone.load(std::memory_order_acquire);
    // Completions only grow, so a stale (earlier) value stored by a racing producer is still a
    // lower bound, in the modular sense: pushed minus it is at least the true outstanding count.
    if (counters_->doneSeen.load(std::memory_order_relaxed) != done) {
      counters_->doneSeen.store(done, std::memory_order_relaxed);
    }
    return detail::countDifference(counters_->pushed.load(std::memory_order_acquire), done);
  }

  // An upper bound on outstanding() that reads only the line producers write: pushes minus the
  // completions last read. It never reads the line that finishing threads write.
  ssize_t outstandingAtMost() const {
    return detail::countDifference(
        counters_->pushed.load(std::memory_order_relaxed),
        counters_->doneSeen.load(std::memory_order_relaxed));
  }

  // Test hook: starts every count of a set with nothing scheduled at start, so a test can cross
  // the wrap of the counts quickly (see detail::TaskSetCounters).
  void startCountsAtForTesting(detail::TaskCount start) {
    counters_->pushed.store(start, std::memory_order_relaxed);
    counters_->doneSeen.store(start, std::memory_order_relaxed);
    counters_->ownDone.store(0, std::memory_order_relaxed);
    counters_->completed.store(start, std::memory_order_release);
  }

  // Whether more than limit tasks are outstanding. Reads the completion line only when the cheap
  // bound is over the limit, so a producer scheduling below it never touches that line.
  bool outstandingOver(ssize_t limit) const {
    return outstandingAtMost() > limit && refreshOutstanding() > limit;
  }

  // Runs f() the way one of this set's scheduled tasks runs (this set as the thread's current
  // parent, skipped once canceled, exceptions captured for wait()), without counting a task. For
  // algorithms that run work through a fork-join job instead of scheduling it (reached through
  // detail::ForkJoinAccess).
  template <typename F>
  void runAsTask(F&& f) {
    detail::ParentTaskSetScope parent(this);
    if (!canceled_.load(std::memory_order_acquire)) {
#if defined(__cpp_exceptions)
      try {
        f();
      } catch (...) {
        trySetCurrentException(std::current_exception());
      }
#else
      f();
#endif // __cpp_exceptions
    }
  }

  // Counts one task, then runs submit(task) with f packaged as the set's tasks are, which queues
  // it (or runs it inline). The count comes first so wait() cannot miss the task once it is
  // queued; if packaging or queuing throws (a throwing move of f, an allocation), it is undone.
  template <bool kSingleProducer, typename F, typename Submit>
  void publishTask(F&& f, Submit&& submit) {
    publishCounted<kSingleProducer>(1, [&](size_t& published) {
      submit(packageTaskNoIncrement(std::forward<F>(f)));
      published = 1;
    });
  }

  // Packages a task without counting it: the caller counts it (see publishTask, publishCounted).
  template <typename F>
  auto packageTaskNoIncrement(F&& f) {
    return [this, f = std::move(f)]() mutable {
      // Skip push/pop if this TaskSet is already the current parent on this
      // thread. This happens with ConcurrentTaskSet self-recursion (scheduling
      // tasks from within tasks on the same set), which is normal and expected.
      // Only actual nesting of *different* TaskSets needs stack tracking.
      {
        detail::ParentTaskSetScope parent(this);
        if (!canceled_.load(std::memory_order_acquire)) {
#if defined(__cpp_exceptions)
          try {
            f();
          } catch (...) {
            trySetCurrentException(std::current_exception());
          }
#else
          f();
#endif // __cpp_exceptions
        }
      }
      noteCompleted();
    };
  }

  // Run gen(i)() inline with exception handling. Shared by scheduleBulkImpl's
  // overloaded and at-capacity paths.
  template <typename Generator>
  DISPENSO_INLINE void invokeInline(Generator&& gen, size_t i) {
    detail::InlineDepthGuard depthGuard;
#if defined(__cpp_exceptions)
    try {
      gen(i)();
    } catch (...) {
      trySetCurrentException(std::current_exception());
    }
#else
    gen(i)();
#endif // __cpp_exceptions
  }

  // Check pool-level overload: recursive load factor (tight, numThreads*1.5)
  // for pool-recursive callers, global poolLoadFactor_ (loose, numThreads*32)
  // for external callers. Separated from scheduleBulkImpl for CCN reduction.
  DISPENSO_INLINE bool
  shouldInlineBulk(ssize_t curWork, ssize_t numPool, float poolRecursiveLoadFactor) const {
    return (detail::PerPoolPerThreadInfo::isPoolRecursive(&pool_) &&
            curWork >
                static_cast<ssize_t>(static_cast<float>(numPool) * poolRecursiveLoadFactor)) ||
        curWork > pool_.poolLoadFactor_.load(std::memory_order_relaxed);
  }

  // Counts and queues the chunk [base, base + n) of a bulk schedule. Out of line: these bulk loops
  // run most tasks inline once the pool is loaded, and inlining the queueing (and its unwinding for
  // a throw) into them costs that inline path registers and stack spills.
  template <bool kSingleProducer, typename Generator>
  DISPENSO_NOINLINE void
  enqueueBulkChunk(size_t base, size_t n, Generator& gen, moodycamel::ProducerToken* token) {
    publishCounted<kSingleProducer>(n, [&](size_t& published) {
      pool_.scheduleBulkEnqueue(
          n,
          [this, &gen, base](size_t j) { return packageTaskNoIncrement(gen(base + j)); },
          token,
          &published);
    });
  }

  // As enqueueBulkChunk, through the pool's placed path.
  template <bool kSingleProducer, typename Generator>
  DISPENSO_NOINLINE void placeBulkChunk(size_t base, size_t n, Generator& gen) {
    publishCounted<kSingleProducer>(n, [&](size_t& published) {
      pool_.template scheduleBulkImpl<true>(
          n,
          [this, &gen, base](size_t j) { return packageTaskNoIncrement(gen(base + j)); },
          &published);
    });
  }

  template <bool kSingleProducer, typename Generator>
  void scheduleBulkImpl(
      size_t count,
      Generator&& gen,
      moodycamel::ProducerToken* token,
      float poolRecursiveLoadFactor = kDefaultPoolRecursiveLoadFactor) {
    if (count == 0) {
      return;
    }

    ssize_t numPool = pool_.numThreads();

    // Ring fast path: for kStatic parallel_for where count ≈ numPool.
    // Push task i directly to ring i for deterministic thread-to-chunk affinity.
    if (count * 4 >= static_cast<size_t>(numPool) && count <= static_cast<size_t>(numPool) &&
        pool_.numRings_.load(std::memory_order_relaxed) >= count &&
        !detail::PerPoolPerThreadInfo::isPoolRecursive(&pool_) &&
        !outstandingOver(taskSetLoadFactor_)) {
      publishCounted<kSingleProducer>(count, [&](size_t& published) {
        pool_.scheduleBulkToRings(
            count,
            [this, &gen](size_t j) { return packageTaskNoIncrement(gen(j)); },
            token,
            &published);
      });
      return;
    }

    // Standard path: interleave enqueue and inline execution based on load.
    size_t chunkSize = static_cast<size_t>(numPool) + static_cast<size_t>(numPool) / 2;
    if (chunkSize < 1) {
      chunkSize = 1;
    }

    size_t i = 0;
    while (i < count) {
      if (canceled()) {
        break;
      }
      // The cheap bound overstates what is pending, so use it only while the room it leaves
      // could not limit this chunk anyway; otherwise read the completions.
      ssize_t pending = outstandingAtMost();
      if (taskSetLoadFactor_ - pending < static_cast<ssize_t>(chunkSize)) {
        pending = refreshOutstanding();
      }
      ssize_t curWork = pool_.workRemaining_.load(std::memory_order_relaxed);
      ssize_t room = taskSetLoadFactor_ - pending;

      if ((room <= 0 || shouldInlineBulk(curWork, numPool, poolRecursiveLoadFactor)) &&
          detail::PerPoolPerThreadInfo::canInlineSchedule()) {
        // At/over our task set limit, or pool is overloaded — run inline.
        invokeInline(gen, i);
        ++i;
      } else {
        // If inline execution is capped by recursion depth, queue work even
        // when the task-set load factor says there is no room.
        size_t enqueueLimit = room > 0 ? std::min(chunkSize, static_cast<size_t>(room)) : chunkSize;
        size_t toEnqueue = std::min(count - i, enqueueLimit);
        enqueueBulkChunk<kSingleProducer>(i, toEnqueue, gen, token);
        i += toEnqueue;
      }
    }
  }

  template <bool kSingleProducer, typename Generator>
  void scheduleBulkImplPlaced(
      size_t count,
      Generator&& gen,
      float poolRecursiveLoadFactor = kDefaultPoolRecursiveLoadFactor) {
    if (count == 0) {
      return;
    }

    ssize_t numPool = pool_.numThreads();
    size_t chunkSize = static_cast<size_t>(numPool) + static_cast<size_t>(numPool) / 2;
    if (chunkSize < 1) {
      chunkSize = 1;
    }

    size_t i = 0;
    while (i < count) {
      if (canceled()) {
        break;
      }
      // The cheap bound overstates what is pending, so use it only while the room it leaves
      // could not limit this chunk anyway; otherwise read the completions.
      ssize_t pending = outstandingAtMost();
      if (taskSetLoadFactor_ - pending < static_cast<ssize_t>(chunkSize)) {
        pending = refreshOutstanding();
      }
      ssize_t curWork = pool_.workRemaining_.load(std::memory_order_relaxed);
      ssize_t room = taskSetLoadFactor_ - pending;

      if ((room <= 0 || shouldInlineBulk(curWork, numPool, poolRecursiveLoadFactor)) &&
          detail::PerPoolPerThreadInfo::canInlineSchedule()) {
        invokeInline(gen, i);
        ++i;
      } else {
        // If inline execution is capped by recursion depth, queue work even
        // when the task-set load factor says there is no room.
        size_t enqueueLimit = room > 0 ? std::min(chunkSize, static_cast<size_t>(room)) : chunkSize;
        size_t toEnqueue = std::min(count - i, enqueueLimit);
        placeBulkChunk<kSingleProducer>(i, toEnqueue, gen);
        i += toEnqueue;
      }
    }
  }

  // Force-queue variant: enqueues every task to the pool, never runs inline on
  // the caller. Needed when the caller must not be trapped executing a task
  // before the rest are scheduled (e.g. adaptive parallel_for no-wait, where
  // an inline-executed worker would block on liveTasks waiting for peers that
  // haven't been queued yet).
  template <bool kSingleProducer, typename Generator>
  void scheduleBulkImplForceQueue(size_t count, Generator&& gen, moodycamel::ProducerToken* token) {
    if (count == 0) {
      return;
    }
    ssize_t numPool = pool_.numThreads();
    size_t chunkSize = static_cast<size_t>(numPool) + static_cast<size_t>(numPool) / 2;
    if (chunkSize < 1) {
      chunkSize = 1;
    }
    size_t i = 0;
    while (i < count) {
      if (canceled()) {
        break;
      }
      size_t toEnqueue = std::min(count - i, chunkSize);
      size_t base = i;
      publishCounted<kSingleProducer>(toEnqueue, [&](size_t& published) {
        pool_.scheduleBulkEnqueue(
            toEnqueue,
            [this, &gen, base](size_t j) { return packageTaskNoIncrement(gen(base + j)); },
            token,
            &published);
      });
      i += toEnqueue;
    }
  }

  // Takes the exception_ptr rather than calling std::current_exception()
  // itself, because this function lives in the dispenso library while every
  // caller's catch block is header code compiled into the *caller's* module.
  // Under clang on Windows, std::current_exception() called across that
  // boundary returns null for an exception thrown in the other module, which
  // silently loses the exception. Capturing at the catch site keeps it.
  DISPENSO_DLL_ACCESS void trySetCurrentException(std::exception_ptr e);
  bool testAndResetException();

  void registerChild(TaskSetBase* child) DISPENSO_NO_THREAD_SAFETY_ANALYSIS {
    std::lock_guard<std::mutex> lk(mtx_);

    child->prev_ = tail_;
    child->next_ = nullptr;
    if (tail_) {
      tail_->next_ = child;
      tail_ = child;
    } else {
      head_ = tail_ = child;
    }
  }

  void unregisterChild(TaskSetBase* child) DISPENSO_NO_THREAD_SAFETY_ANALYSIS {
    std::lock_guard<std::mutex> lk(mtx_);

    if (child->prev_) {
      child->prev_->next_ = child->next_;
    } else {
      // We're head
      assert(child == head_);
      head_ = child->next_;
    }
    if (child->next_) {
      child->next_->prev_ = child->prev_;
    } else {
      // We're tail
      assert(child == tail_);
      tail_ = child->prev_;
    }
  }

  void cancelChildren() DISPENSO_NO_THREAD_SAFETY_ANALYSIS {
    std::lock_guard<std::mutex> lk(mtx_);

    auto* node = head_;
    while (node) {
      node->cancel();
      node = node->next_;
    }
  }

  // What every schedule and every running task reads, on one line. Pool threads read these on the
  // caller's object, which often shares a page with data the caller's threads write. Spread over
  // three lines 256 bytes apart, they made tree_benchmark's ConcurrentTaskSet tree up to 11x slower
  // when its allocator's shared counter sat on the set's 4K page (2.4-13 ms by stack offset); on
  // one line the tree runs at 2.1-2.6 ms wherever the counter is.
  alignas(kDestructiveInterferenceSize) detail::TaskSetCounters* const counters_;
  ThreadPool& pool_;
  const ssize_t taskSetLoadFactor_;
  // A ConcurrentTaskSet's work-stealing job (see ConcurrentTaskSet::wsJob); unused by a TaskSet.
  std::atomic<detail::WsJob*> ws_{nullptr};
  std::atomic<bool> canceled_{false};
  // A ConcurrentTaskSet's cost hint; unused by a TaskSet.
  const TaskCost cost_;
  // Always present to ensure stable ABI layout regardless of __cpp_exceptions.
  enum ExceptionState { kUnset, kSetting, kSet };
  std::atomic<ExceptionState> guardException_{kUnset};
  std::exception_ptr exception_;

  TaskSetBase* parent_;

  // This mutex guards modifications/use of the intusive linked list between head_ and tail_
  std::mutex mtx_;
  TaskSetBase* head_{nullptr};
  TaskSetBase* tail_{nullptr};

  // prev_ and next_ are links in our *parent's* intrusive linked list.
  TaskSetBase* prev_{nullptr};
  TaskSetBase* next_{nullptr};

  // Tasks scheduled through this set and tasks finished (outstanding() is the difference): inline
  // for a TaskSet, in an isolation block of their own for a ConcurrentTaskSet (see
  // acquireTaskSetCounters).
  detail::TaskSetCounters inlineCounters_;

  friend struct detail::ForkJoinAccess;
};

} // namespace dispenso
