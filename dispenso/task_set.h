/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file task_set.h
 * @ingroup group_core
 * A file providing TaskSet and ConcurrentTaskSet.  These interfaces allow the user to
 * submit/schedule multiple closures and then wait on them.
 **/

#pragma once

#include <new>

namespace dispenso {
enum class ParentCascadeCancel { kOff, kOn };

/**
 * Hint to ConcurrentTaskSet about how much work each scheduled task does.
 * Affects how the task set distributes work across pool threads.
 *
 *   kHeavy (default) — Each task does meaningful work — typically anything
 *                      taking microseconds or longer (e.g. a parallel_for
 *                      chunk, a tree-build subproblem, image-tile processing,
 *                      a numerical kernel). Choose kHeavy if you want best
 *                      scaling across many cores, or if many threads will
 *                      concurrently submit tasks (e.g. fork-join recursion).
 *
 *   kLightweight     — Each task does very little work and you are submitting
 *                      a large number of them, where submission cost matters
 *                      more than scaling. Typical: short callbacks, small
 *                      counter updates, simple per-element operations from a
 *                      single producer.
 *
 * If unsure, leave at kHeavy. Picking kHeavy for genuinely tiny tasks costs
 * a small constant overhead per submission; picking kLightweight for heavy
 * parallel work can leave many cores idle.
 **/
// Implementation note: both costs queue on the pool's central queue. kHeavy
// (schedulePlaced / scheduleBulkPlaced) also wakes a sleeping helper whenever
// few threads are spinning, so heavy tasks start promptly; kLightweight wakes
// only when queued work outnumbers awake threads, which costs less per task.
enum class TaskCost { kLightweight, kHeavy };
} // namespace dispenso

#include <dispenso/detail/task_set_impl.h>
#include <dispenso/detail/ws_job.h>

namespace dispenso {
namespace detail {
class ExecutorBase;
} // namespace detail

constexpr ssize_t kDefaultStealingMultiplier = 4;

/**
 * <code>TaskSet</code> is an object that allows scheduling multiple functors to a thread pool, and
 * allows to wait on that set of tasks.  <code>TaskSet</code> supplies more efficient schedule/wait
 * than <code>ConcurrentTaskSet</code>, but at the expense of only being usable from one thread at a
 * time.
 *
 * <code>TaskSet</code> is "thread-compatible".  This means that you can safely use
 * different <code>TaskSet</code> objects on different threads concurrently. Any given
 * <code>TaskSet</code> object may only be used from a single thread, so no concurrent use of that
 * object is allowed.
 **/
class TaskSet : public TaskSetBase {
 public:
  /**
   * Construct a TaskSet with the given backing pool.
   *
   * @param p The backing pool for this TaskSet
   * @param registerForParentCancel Whether to register for parent cancellation cascade.
   * @param stealingLoadMultiplier An over-load factor.  If this factor of load is reached by the
   * underlying pool, scheduled tasks may run immediately in the calling thread.
   **/
  TaskSet(
      ThreadPool& p,
      ParentCascadeCancel registerForParentCancel,
      ssize_t stealingLoadMultiplier = kDefaultStealingMultiplier)
      : TaskSetBase(p, registerForParentCancel, stealingLoadMultiplier) {}

  /** Construct a TaskSet with default options. @param p The backing pool. */
  TaskSet(ThreadPool& p) : TaskSet(p, ParentCascadeCancel::kOff, kDefaultStealingMultiplier) {}
  /** Construct a TaskSet with custom load multiplier. @param p The backing pool. @param
   * stealingLoadMultiplier The over-load factor. */
  TaskSet(ThreadPool& p, ssize_t stealingLoadMultiplier)
      : TaskSet(p, ParentCascadeCancel::kOff, stealingLoadMultiplier) {}

  TaskSet(TaskSet&& other) = delete;
  TaskSet& operator=(TaskSet&& other) = delete;

  /**
   * Schedule a functor for execution on the underlying pool.  If the load on the
   * underlying pool is high, immediate inline execution may occur on the current thread.
   *
   * @param f A functor matching signature <code>void()</code>.  Best performance will come from
   * passing lambdas, other concrete functors, or <code>OnceFunction</code>, but
   * <code>std::function</code> or similarly type-erased objects will also work.
   *
   * @note If <code>f</code> can throw exceptions, then <code>schedule</code> may throw if the task
   * is run inline.  Otherwise, exceptions will be caught on the running thread and best-effort
   * propagated to the <code>ConcurrentTaskSet</code>, where the first one from the set is rethrown
   * in <code>wait</code>.
   **/
  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedule(F&& f) {
    if (DISPENSO_EXPECT(canceled(), false)) {
      return;
    }
    if (outstandingOver(taskSetLoadFactor_)) {
      f();
      return;
    }
    // Read the calling thread's record once for the whole schedule: each read of a thread-local
    // costs several dependent loads on Windows.
    detail::PerThreadInfo& self = detail::PerPoolPerThreadInfo::current();
    if (!spawnShared(f, self)) {
      publishTask<true>(
          std::forward<F>(f), [&](auto&& task) { pool_.schedule(token(), std::move(task), self); });
    }
  }

  /**
   * Schedule a functor for execution on the underlying pool.
   *
   * @param f A functor matching signature <code>void()</code>.  Best performance will come from
   * passing lambdas, other concrete functors, or <code>OnceFunction</code>, but
   * <code>std::function</code> or similarly type-erased objects will also work.
   * @param fq Tag to force queuing instead of potential inline execution.
   *
   * @note If <code>f</code> can throw exceptions, then exceptions will be caught on the running
   * thread and best-effort propagated to the <code>ConcurrentTaskSet</code>, where the first one
   * from the set is rethrown in <code>wait</code>.
   **/
  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedule(F&& f, ForceQueuingTag fq) {
    publishTask<true>(
        std::forward<F>(f), [&](auto&& task) { pool_.schedule(token(), std::move(task), fq); });
  }

  /**
   * Schedule multiple functors for execution on the underlying pool in bulk.
   * This is more efficient than calling schedule() multiple times when you have many tasks to
   * submit, as it reduces atomic contention and allows for better thread wakeup behavior.
   *
   * @param count The number of functors to schedule.
   * @param gen A generator functor that takes an index and returns a functor to execute.
   *            gen(i) will be called for i in [0, count) to produce each task.
   *
   * @note Work is processed in chunks, interleaving enqueue and inline execution based on the
   *       task set's load factor, preventing both pool thread starvation and excessive overhead.
   **/
  template <typename Generator>
  void scheduleBulk(size_t count, Generator&& gen) {
    scheduleBulkImpl<true>(count, std::forward<Generator>(gen), &token());
  }

  /**
   * Schedule multiple functors for execution on the underlying pool in bulk, forcing each
   * task to be queued rather than potentially run inline on the calling thread.
   *
   * @param count The number of functors to schedule.
   * @param gen A generator functor that takes an index and returns a functor to execute.
   *            gen(i) will be called for i in [0, count) to produce each task.
   **/
  template <typename Generator>
  void scheduleBulk(size_t count, Generator&& gen, ForceQueuingTag) {
    scheduleBulkImplForceQueue<true>(count, std::forward<Generator>(gen), &token());
  }

 private:
  // See detail::ForkJoinAccess::scheduleBulkLoop.
  template <typename Generator>
  void scheduleBulkLoop(size_t count, Generator&& gen, float poolRecursiveLoadFactor) {
    scheduleBulkImpl<true>(count, std::forward<Generator>(gen), &token(), poolRecursiveLoadFactor);
  }
  friend struct detail::ForkJoinAccess;

 public:
  /**
   * Wait for all currently scheduled functors to finish execution.  If exceptions are thrown
   * during execution of the set of tasks, <code>wait</code> will propagate the first exception.
   *
   * @return true if the TaskSet was canceled, false otherwise. Either way the set is no longer
   * canceled afterwards (unless a canceled parent set still cascades to it), so tasks scheduled
   * after <code>wait</code> run; this holds when <code>wait</code> rethrows a task's exception too.
   **/
  bool wait() {
    // Nothing outstanding and nothing thrown: done, without calling into the library.
    if (outstanding() == 0 && !hasException()) {
      wsMark_ = kNoMark;
      return takeCanceled();
    }
    return waitSlow();
  }

  /**
   * See if the currently scheduled functors can be completed while stealing and executing at most
   * <code>maxToExecute</code> of them from the pool. If not used in conjunction with wait, there
   * may be cases that <code>tryWait</code> must be called multiple times with
   * <code>maxToExecute &gt 0</code> to prevent livelock/deadlock.  If exceptions have been
   * propagated since the last call to <code>wait</code> or <code>tryWait</code>,
   * <code>tryWait</code> will propagate the first of them.
   *
   * @param maxToExecute The maximum number of tasks to proactively execute on the current thread.
   *
   * @return <code>true</code> if all currently scheduled functors have been completed prior to
   * returning, and <code>false</code> otherwise.  This includes returning false if the TaskSet was
   * cancelled.
   **/
  DISPENSO_DLL_ACCESS bool tryWait(size_t maxToExecute);

  /**
   * Set the TaskSet to canceled state.  No unexecuted tasks will execute once this is set.
   * Already executing tasks may check canceled() status to exit early.
   *
   **/
  void cancel() {
    TaskSetBase::cancel();
  }

  /**
   * Check the canceled status of the TaskSet.
   *
   * @return a boolean indicating whether or not the TaskSet has been canceled.
   **/
  bool canceled() const {
    return TaskSetBase::canceled();
  }

  /**
   * Destroy the TaskSet, first waiting for all currently scheduled functors to
   * finish execution.
   *
   * If a task threw and <code>wait</code> has not reported it, the exception cannot leave the
   * destructor and the program terminates (<code>std::terminate</code>). To catch a task's
   * exception, call <code>wait</code> before the set is destroyed.
   **/
  ~TaskSet() {
    wait();
    if (hasToken_) {
      token().~ProducerToken();
    }
  }

 private:
  DISPENSO_DLL_ACCESS moodycamel::ProducerToken makeToken(
      moodycamel::ConcurrentQueue<OnceFunction>& pool);

  DISPENSO_DLL_ACCESS bool waitSlow();

  // On a pool thread, pushes f onto the thread's deque in the pool's shared work-stealing job (or
  // runs it inline once 16 of the thread's pushes are still waiting there), instead of the pool's
  // queue. Returns false (f untouched) elsewhere.
  template <typename F>
  bool spawnShared(F& f, detail::PerThreadInfo& self) {
    const int32_t ring = self.pool == &pool_ ? self.ringIndex : -1;
    if (ring < 0 || (wsMark_ != kNoMark && wsMarkRing_ != ring)) {
      return false;
    }
    detail::WsJob* ws = pool_.sharedWsJob();
    const size_t r = static_cast<size_t>(ring);
    if (r >= ws->numRecords) {
      return false;
    }
    // Inline when this thread's earlier pushes still wait (nobody needed them): 16 of them, or 2
    // while work is already advertised to idle threads (the job's hint is set) and none has taken
    // it, so no thread is hungry. Local signals only: the pool's shared count stays unread.
    // Also inline while every pool thread is busy: nobody could take the task before we do.
    const size_t waiting = ws->record(r).deque.size();
    if ((waiting >= detail::WsJob::kSpawnLimit ||
         (waiting >= 2 && ws->hint.load(std::memory_order_relaxed)) ||
         detail::ForkJoinAccess::allThreadsWorking(pool_)) &&
        self.inlineDepth < detail::kMaxInlineDepth) {
      detail::InlineDepthGuard depthGuard(self);
      f();
      return true;
    }
    // A full deque: the task goes to the pool's queue instead (the caller's queue path).
    auto& deque = ws->record(r).deque;
    if (deque.size() >= detail::WsRecord::kDequeCapacity) {
      return false;
    }
    // The set's tasks start at this position of its owner's deque: its wait pops no lower.
    // Run as the set's tasks are (this set as the thread's parent, skipped once canceled,
    // exceptions captured for wait()); counted finished with a plain store on the owner's thread
    // and an atomic add elsewhere; then its thread runs what the task pushed meanwhile.
    auto task = [this, ws, ring, f = std::move(f)]() mutable {
      ThreadPool* pool = &pool_;
      // Where the running thread's deque stands now: the drain below runs only what f pushes.
      const int64_t mark = detail::wsBottom(*pool, ws);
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
      if (detail::PerPoolPerThreadInfo::ringIndex(pool) == ring) {
        noteOwnCompleted();
      } else {
        noteCompleted();
      }
      detail::wsDrainShared(*pool, ws, mark);
    };
    using Task = detail::WsTaskOf<decltype(task)>;
    detail::WsTask* t = Task::make(std::move(task));
    if (wsMark_ == kNoMark) {
      wsMark_ = deque.bottomIndex();
      wsMarkRing_ = ring;
    }
    notePushed<true>(1);
    // Cannot fail: only this thread pushes, and the deque had room.
    ws->push(r, t);
    // Idle pool threads find it through the job's hint (see WsJob::hint).
    detail::wsNoteSharedPush(pool_, ws);
    return true;
  }

  static constexpr int64_t kNoMark = INT64_MIN;
  // The owner deque position of this set's first push since its last
  // wait (kNoMark: none).
  int64_t wsMark_ = kNoMark;
  // Before the next wait, only this deque can use the single-writer completion count.
  int32_t wsMarkRing_ = -1;

  // The producer token for this set's tasks in the pool's queue, made the first time a task is
  // scheduled: making one walks the queue's producer list, and a set whose work all runs as a
  // fork-join job (a blocking static parallel_for) never queues anything.
  moodycamel::ProducerToken& token() {
    if (DISPENSO_EXPECT(!hasToken_, false)) {
      new (tokenStorage_) moodycamel::ProducerToken(makeToken(pool_.work_));
      hasToken_ = true;
    }
    return *reinterpret_cast<moodycamel::ProducerToken*>(tokenStorage_);
  }

  alignas(moodycamel::ProducerToken) unsigned char tokenStorage_[sizeof(moodycamel::ProducerToken)];
  bool hasToken_ = false;

  template <typename Result>
  friend class detail::FutureBase;
  template <typename Result>
  friend class detail::FutureImplBase;
};

/**
 * <code>ConcurrentTaskSet</code> fulfills the same API as <code>TaskSet</code> with one minor
 * difference: It may be used to schedule tasks concurrently from multiple threads (see more below).
 * It is an object that allows scheduling multiple function-like objects to a thread pool, and
 * allows to wait on that set of tasks.
 *
 * <code>ConcurrentTaskSet</code> is "thread-compatible".  This means that you can safely use
 * different <code>ConcurrentTaskSet</code> objects on different threads concurrently.
 * <code>ConcurrentTaskSet</code> also allows multiple threads to concurrently schedule against it.
 * It is an error to call wait() concurrently with schedule() on the same
 * <code>ConcurrentTaskSet</code>.
 */
class ConcurrentTaskSet : public TaskSetBase {
 public:
  /**
   * Construct a ConcurrentTaskSet with the given backing pool.
   *
   * @param pool The backing pool for this ConcurrentTaskSet
   * @param registerForParentCancel Whether to register for parent cancellation cascade.
   * @param stealingLoadMultiplier An over-load factor.  If this factor of load is reached by the
   * underlying pool, scheduled tasks may run immediately in the calling thread.
   * @param cost Hint about per-task cost; see TaskCost.
   **/
  ConcurrentTaskSet(
      ThreadPool& pool,
      ParentCascadeCancel registerForParentCancel,
      ssize_t stealingLoadMultiplier = kDefaultStealingMultiplier,
      TaskCost cost = TaskCost::kHeavy)
      : TaskSetBase(pool, registerForParentCancel, stealingLoadMultiplier, true, cost) {}

  /** Construct a ConcurrentTaskSet with default options. @param p The backing pool. */
  ConcurrentTaskSet(ThreadPool& p)
      : ConcurrentTaskSet(p, ParentCascadeCancel::kOff, kDefaultStealingMultiplier) {}
  /** Construct a ConcurrentTaskSet with a task-cost hint. @param p The backing pool. @param cost
   * Hint about per-task cost; see TaskCost. */
  ConcurrentTaskSet(ThreadPool& p, TaskCost cost)
      : ConcurrentTaskSet(p, ParentCascadeCancel::kOff, kDefaultStealingMultiplier, cost) {}
  /** Construct a ConcurrentTaskSet with custom load multiplier. @param p The backing pool. @param
   * stealingLoadMultiplier The over-load factor. */
  ConcurrentTaskSet(ThreadPool& p, ssize_t stealingLoadMultiplier)
      : ConcurrentTaskSet(p, ParentCascadeCancel::kOff, stealingLoadMultiplier) {}
  /** Construct a ConcurrentTaskSet with a task-cost hint and custom load multiplier. */
  ConcurrentTaskSet(ThreadPool& p, TaskCost cost, ssize_t stealingLoadMultiplier)
      : ConcurrentTaskSet(p, ParentCascadeCancel::kOff, stealingLoadMultiplier, cost) {}

  ConcurrentTaskSet(ConcurrentTaskSet&& other) = delete;
  ConcurrentTaskSet& operator=(ConcurrentTaskSet&& other) = delete;

  /**
   * Schedule a functor for execution on the underlying pool.  If the load on the
   * underlying pool is high, immediate inline execution may occur on the current thread.
   *
   * @param f A functor matching signature <code>void()</code>.  Best performance will come from
   * passing lambdas, other concrete functors, or <code>OnceFunction</code>, but
   * <code>std::function</code> or similarly type-erased objects will also work.
   *
   * @param skipRecheck A poweruser knob that says that if we don't have enough outstanding tasks to
   * immediately work steal, we should bypass the similar check in the ThreadPool.
   *
   * @param poolRecursiveLoadFactor Controls how aggressively pool threads
   *   inline work.  Lower values (1.0) cause more inlining (pipeline-like),
   *   higher values (3.0) cause more distribution (graph-like).
   *
   * @note If <code>f</code> can throw exceptions, then <code>schedule</code> may throw if the task
   * is run inline.  Otherwise, exceptions will be caught on the running thread and best-effort
   * propagated to the <code>ConcurrentTaskSet</code>, where the first one from the set is rethrown
   * in <code>wait</code>.
   **/
  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedule(
      F&& f,
      bool skipRecheck = false,
      float poolRecursiveLoadFactor = kDefaultPoolRecursiveLoadFactor) {
    if (spawnLocal(f)) {
      return;
    }
    scheduleQueued(std::forward<F>(f), skipRecheck, poolRecursiveLoadFactor);
  }

 private:
  // schedule() without the work-stealing job: the pool's queue, or inline under load. For
  // producer/consumer flows (pipelines), where running a stalled consumer inline would serialize
  // the flow on the producer's thread.
  template <typename F>
  void scheduleQueued(
      F&& f,
      bool skipRecheck = false,
      float poolRecursiveLoadFactor = kDefaultPoolRecursiveLoadFactor) {
    if (cost_ == TaskCost::kHeavy) {
      schedulePlaced(std::forward<F>(f), skipRecheck, poolRecursiveLoadFactor);
      return;
    }
    // Combined inline decision (mirrors scheduleBulkImpl):
    // 1. TaskSet-level overload
    // 2. Pool-recursive: pool threads inline when workRemaining_ exceeds
    //    numThreads * poolRecursiveLoadFactor
    // 3. Pool global: non-recursive callers inline at the loose poolLoadFactor_
    // After this check, use ForceQueuingTag to skip the redundant check
    // in ThreadPool::schedule.
    if (outstandingOver(taskSetLoadFactor_) && DISPENSO_EXPECT(!canceled(), true) &&
        detail::PerPoolPerThreadInfo::canInlineSchedule()) {
      detail::InlineDepthGuard depthGuard;
      f();
      return;
    }
    if (!skipRecheck) {
      ssize_t curWork = pool_.workRemaining_.load(std::memory_order_relaxed);
      ssize_t quickFactor =
          static_cast<ssize_t>(static_cast<float>(pool_.numThreads()) * poolRecursiveLoadFactor);
      if ((detail::PerPoolPerThreadInfo::isPoolRecursive(&pool_) && curWork > quickFactor) ||
          curWork > pool_.poolLoadFactor_.load(std::memory_order_relaxed)) {
        if (!detail::PerPoolPerThreadInfo::canInlineSchedule()) {
          publishQueued(std::forward<F>(f), [&](auto&& task) {
            pool_.schedule(std::move(task), ForceQueuingTag());
          });
          return;
        }
        detail::InlineDepthGuard depthGuard;
        f();
        return;
      }
    }
    publishQueued(std::forward<F>(f), [&](auto&& task) {
      pool_.schedule(std::move(task), ForceQueuingTag());
    });
  }

 public:
  /**
   * Schedule a functor for execution on the underlying pool.
   *
   * @param f A functor matching signature <code>void()</code>.  Best performance will come from
   * passing lambdas, other concrete functors, or <code>OnceFunction</code>, but
   * <code>std::function</code> or similarly type-erased objects will also work.
   * @param fq Tag to force queuing instead of potential inline execution.
   *
   * @note If <code>f</code> can throw exceptions, then exceptions will be caught on the running
   * thread and best-effort propagated to the <code>ConcurrentTaskSet</code>, where the first one
   * from the set is rethrown in <code>wait</code>.
   **/
  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedule(F&& f, ForceQueuingTag fq) {
    if (cost_ == TaskCost::kHeavy) {
      publishQueued(
          std::forward<F>(f), [&](auto&& task) { pool_.schedulePlaced(std::move(task), fq); });
      return;
    }
    publishQueued(std::forward<F>(f), [&](auto&& task) { pool_.schedule(std::move(task), fq); });
  }

  /**
   * Schedule multiple functors for execution on the underlying pool in bulk.
   * This is more efficient than calling schedule() multiple times when you have many tasks to
   * submit, as it reduces atomic contention and allows for better thread wakeup behavior.
   *
   * @param count The number of functors to schedule.
   * @param gen A generator functor that takes an index and returns a functor to execute.
   *            gen(i) will be called for i in [0, count) to produce each task.
   *
   * @note Work is processed in chunks, interleaving enqueue and inline execution based on the
   *       task set's load factor, preventing both pool thread starvation and excessive overhead.
   **/
  template <typename Generator>
  void scheduleBulk(size_t count, Generator&& gen) {
    if (cost_ == TaskCost::kHeavy) {
      scheduleBulkImplPlaced<false>(count, std::forward<Generator>(gen));
      return;
    }
    scheduleBulkImpl<false>(count, std::forward<Generator>(gen), nullptr);
  }

  /**
   * Schedule multiple functors for execution on the underlying pool in bulk, forcing each
   * task to be queued rather than potentially run inline on the calling thread.
   *
   * @param count The number of functors to schedule.
   * @param gen A generator functor that takes an index and returns a functor to execute.
   *            gen(i) will be called for i in [0, count) to produce each task.
   **/
  template <typename Generator>
  void scheduleBulk(size_t count, Generator&& gen, ForceQueuingTag) {
    scheduleBulkImplForceQueue<false>(count, std::forward<Generator>(gen), nullptr);
  }

 private:
  // See detail::ForkJoinAccess::scheduleBulkLoop.
  template <typename Generator>
  void scheduleBulkLoop(size_t count, Generator&& gen, float poolRecursiveLoadFactor) {
    if (cost_ == TaskCost::kHeavy) {
      scheduleBulkImplPlaced<false>(count, std::forward<Generator>(gen), poolRecursiveLoadFactor);
      return;
    }
    scheduleBulkImpl<false>(count, std::forward<Generator>(gen), nullptr, poolRecursiveLoadFactor);
  }
  friend struct detail::ForkJoinAccess;

 public:
  /**
   * Wait for all currently scheduled functors to finish execution.  If exceptions are thrown
   * during execution of the set of tasks, <code>wait</code> will propagate the first exception.
   *
   * @return true if the ConcurrentTaskSet was canceled, false otherwise. Either way the set is no
   * longer canceled afterwards (unless a canceled parent set still cascades to it), so tasks
   * scheduled after <code>wait</code> run; this holds when <code>wait</code> rethrows a task's
   * exception too.
   **/
  bool wait() {
    // Nothing outstanding and nothing thrown: done, without calling into the library.
    if (outstandingAll() == 0 && !hasException()) {
      return takeCanceled();
    }
    return waitSlow();
  }

  /**
   * See if the currently scheduled functors can be completed while stealing and executing at most
   * <code>maxToExecute</code> of them from the pool. If not used in conjunction with wait, there
   * may be cases that <code>tryWait</code> must be called multiple times with
   * <code>maxToExecute &gt 0</code> to prevent livelock/deadlock.  If exceptions have been
   * propagated since the last call to <code>wait</code> or <code>tryWait</code>,
   * <code>tryWait</code> will propagate the first of them.
   *
   * @param maxToExecute The maximum number of tasks to proactively execute on the current thread.
   *
   * @return <code>true</code> if all currently scheduled functors have been completed prior to
   * returning, and <code>false</code> otherwise (including cancelled cases).
   **/
  DISPENSO_DLL_ACCESS bool tryWait(size_t maxToExecute);

  /**
   * Set the ConcurrentTaskSet to canceled state.  No unexecuted tasks will execute once this is
   * set.  Already executing tasks may check canceled() status to exit early.
   *
   * @note This will be reset automatically by wait.
   **/
  void cancel() {
    TaskSetBase::cancel();
  }

  /**
   * Check the canceled status of the ConcurrentTaskSet.
   *
   * @return a boolean indicating whether or not the ConcurrentTaskSet has been canceled.
   **/
  bool canceled() const {
    return TaskSetBase::canceled();
  }

  /**
   * Destroy the ConcurrentTaskSet, first waiting for all currently scheduled functors to
   * finish execution.
   *
   * If a task threw and <code>wait</code> has not reported it, the exception cannot leave the
   * destructor and the program terminates (<code>std::terminate</code>). To catch a task's
   * exception, call <code>wait</code> before the set is destroyed.
   **/
  ~ConcurrentTaskSet() {
    wait();
    if (detail::WsJob* ws = ws_.load(std::memory_order_acquire)) {
      detail::WsJob::destroy(ws);
    }
  }

 private:
  DISPENSO_DLL_ACCESS bool waitSlow();

  bool tryExecuteNext() {
    return pool_.tryExecuteNext();
  }

  // The set's work-stealing job (see detail/ws_job.h), made on the first push from a pool thread.
  detail::WsJob* wsJob() {
    detail::WsJob* ws = ws_.load(std::memory_order_acquire);
    if (ws == nullptr) {
      detail::WsJob* made = detail::WsJob::create(static_cast<size_t>(pool_.numThreads()));
      if (ws_.compare_exchange_strong(ws, made, std::memory_order_acq_rel)) {
        ws = made;
      } else {
        detail::WsJob::destroy(made);
      }
    }
    return ws;
  }

  // On a pool thread: runs f inline if this thread's earlier pushes are still waiting (lazy binary
  // splitting), else pushes it onto the thread's deque. Returns false (f untouched) elsewhere.
  template <typename F>
  bool spawnLocal(F& f) {
    const int32_t ring = detail::PerPoolPerThreadInfo::ringIndex(&pool_);
    if (ring < 0 || DISPENSO_EXPECT(canceled(), false)) {
      return false;
    }
    detail::WsJob* ws = wsJob();
    const size_t r = static_cast<size_t>(ring);
    if (r >= ws->numRecords) {
      return false;
    }
    if (ws->shouldInline(r) && detail::PerPoolPerThreadInfo::canInlineSchedule()) {
      detail::InlineDepthGuard depthGuard;
      f();
      return true;
    }
    auto task = packageWs(std::move(f));
    using Task = detail::WsTaskOf<decltype(task)>;
    detail::WsTask* t = Task::make(std::move(task));
    ws->notePushed(r);
    if (!ws->push(r, t)) {
      t->runAndFree(t); // deque full: run it now
      return true;
    }
    // Pairs with a token's seq_cst decrement as it starts (see runToken): either we see no token
    // queued and arm one, or a queued token's scan sees our push.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // One token whenever none is queued; more only while this thread's deque has a backlog (a burst
    // of spawns), so a chain of single tasks does not wake threads it cannot use. None in a pool of
    // one thread: there is no other pool thread to invite, and a token taken from the queue by a
    // waiter outside the pool only moved the chain off its thread (idle_pool's chains 3x slower).
    // The pushes still run: their thread runs them when its task returns, and the set's waiter
    // takes them once they stop moving (see waitSlow).
    const int32_t queued = ws->tokens.load(std::memory_order_relaxed);
    if (pool_.numThreads() > 1 &&
        (queued == 0 ||
         (queued <= detail::WsJob::kPushArmQueued && ws->record(r).deque.size() >= 2))) {
      armToken(ws);
    }
    return true;
  }

  // A task queued on the pool. Once its body returns (or throws), its thread runs what the body
  // pushed, newest first, as a task from the deques does (see packageWs): the pushes do not wait
  // for a steal token, and the first task of a chain keeps the chain on its thread.
  template <typename F>
  struct DrainAfter {
    ConcurrentTaskSet* set;
    F f;
    void operator()() {
      struct Drain {
        ConcurrentTaskSet* set;
        ~Drain() {
          set->drainOwn();
        }
      } drain{set};
      f();
    }
  };
  // Queues f through submit as publishTask does, draining what it pushes after it runs.
  template <typename F, typename Submit>
  void publishQueued(F&& f, Submit&& submit) {
    publishTask<false>(DrainAfter<std::decay_t<F>>{this, std::forward<F>(f)}, submit);
  }

  // A task in the set's deques, run as the set's tasks are (this set as the thread's parent,
  // skipped once canceled, exceptions captured for wait()), then whatever its thread pushed
  // meanwhile, newest first; counted finished on the running thread's record.
  template <typename F>
  auto packageWs(F&& f) {
    return [this, f = std::move(f)]() mutable {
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
      drainOwn();
      ws_.load(std::memory_order_relaxed)
          ->noteFinished(detail::PerPoolPerThreadInfo::ringIndex(&pool_));
    };
  }

  // Whether any task is outstanding (outstandingAll() != 0). A task counted in the pool's queue
  // path settles it from one line, as when a waiter drains its set's queued tasks; the deque
  // records are scanned only when that count shows none (scanning them for every task the waiter
  // ran cost 107-110 ns per task against 69-74 with eight threads).
  bool anyOutstanding() const {
    return outstanding() > 0 || outstandingAll() != 0;
  }

  // Tasks scheduled and not finished, through the pool's queue and the deques. All finished counts
  // are read before all pushed counts: a task's pushes happen before its finish, so a finish seen
  // brings its pushes into view, and an unfinished task is always counted pushed.
  ssize_t outstandingAll() const {
    // A queued task can publish the first deque and then finish. If we count its
    // completion, the following pointer load must see the work-stealing job it published.
    // (The set's counts wrap; see detail::TaskSetCounters. The deques' are 64-bit and do not.)
    const detail::TaskCount done = counters_->completed.load(std::memory_order_acquire);
    detail::WsJob* ws = ws_.load(std::memory_order_acquire);
    const int64_t wsDone = ws != nullptr ? ws->sumFinished() : 0;
    const detail::TaskCount pushed = counters_->pushed.load(std::memory_order_acquire);
    return detail::countDifference(pushed, done) +
        (ws != nullptr ? static_cast<ssize_t>(ws->sumPushed() - wsDone) : 0);
  }

  // Runs what this thread pushed to the set's deque, newest first. Inline, so the per-task indirect
  // call is made from the module the tasks are compiled in: from inside a shared library each one
  // mispredicted (twice the branch misses of a static build).
  DISPENSO_INLINE void drainOwn() {
    detail::PerThreadInfo& info = detail::PerPoolPerThreadInfo::current();
    // A task run from the drain drains nothing more of the same set; the outer loop does.
    if (info.drainingSet == this) {
      return;
    }
    detail::WsJob* ws = ws_.load(std::memory_order_acquire);
    const int32_t ring = info.pool == &pool_ ? info.ringIndex : -1;
    if (ws == nullptr || ring < 0 || static_cast<size_t>(ring) >= ws->numRecords) {
      return;
    }
    const void* saved = info.drainingSet;
    info.drainingSet = this;
    while (detail::WsTask* t = ws->popOwn(static_cast<size_t>(ring))) {
      t->runAndFree(t);
    }
    info.drainingSet = saved;
  }
  DISPENSO_DLL_ACCESS void armToken(detail::WsJob* ws);
  DISPENSO_DLL_ACCESS void runToken(detail::WsJob* ws);
  // Runs tasks from the deques (own first) until none is found; for waiters. Other threads' deques
  // holding fewer than minSize tasks are left to their owners.
  DISPENSO_DLL_ACCESS bool helpFromDeques(size_t minSize = 1);

  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedulePlaced(
      F&& f,
      bool skipRecheck = false,
      float poolRecursiveLoadFactor = kDefaultPoolRecursiveLoadFactor) {
    ssize_t placedThreshold = std::max(pool_.numThreads() + 1, taskSetLoadFactor_ / 2);
    if (outstandingOver(placedThreshold) && DISPENSO_EXPECT(!canceled(), true) &&
        detail::PerPoolPerThreadInfo::canInlineSchedule()) {
      detail::InlineDepthGuard depthGuard;
      f();
      return;
    }
    if (!skipRecheck) {
      ssize_t curWork = pool_.workRemaining_.load(std::memory_order_relaxed);
      ssize_t quickFactor =
          static_cast<ssize_t>(static_cast<float>(pool_.numThreads()) * poolRecursiveLoadFactor);
      if ((detail::PerPoolPerThreadInfo::isPoolRecursive(&pool_) && curWork > quickFactor) ||
          curWork > pool_.poolLoadFactor_.load(std::memory_order_relaxed)) {
        if (!detail::PerPoolPerThreadInfo::canInlineSchedule()) {
          publishQueued(std::forward<F>(f), [&](auto&& task) {
            pool_.schedulePlaced(std::move(task), ForceQueuingTag());
          });
          return;
        }
        detail::InlineDepthGuard depthGuard;
        f();
        return;
      }
    }
    publishQueued(std::forward<F>(f), [&](auto&& task) {
      pool_.schedulePlaced(std::move(task), ForceQueuingTag());
    });
  }

  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedulePlaced(F&& f, ForceQueuingTag) {
    publishQueued(std::forward<F>(f), [&](auto&& task) {
      pool_.schedulePlaced(std::move(task), ForceQueuingTag());
    });
  }

  template <typename Result>
  friend class detail::FutureBase;
  template <typename Result>
  friend class detail::FutureImplBase;

  friend class detail::LimitGatedScheduler;
  friend class detail::ExecutorBase;

  // Whether the calling pool thread's deque holds tasks of this set that other threads could
  // steal. For lazy splitting (see ExecutorBase::evaluateStartRange): split off work only when
  // thieves would otherwise find none here. True off the pool (nothing to split into).
  bool hasLocalBacklog() const {
    const int32_t ring = detail::PerPoolPerThreadInfo::ringIndex(&pool_);
    detail::WsJob* ws = ws_.load(std::memory_order_acquire);
    if (ring < 0 || ws == nullptr || static_cast<size_t>(ring) >= ws->numRecords) {
      return ring < 0;
    }
    return ws->record(static_cast<size_t>(ring)).deque.size() > 0;
  }
};

/**
 * Get access to the parent task set that scheduled the currently running code. nullptr if called
 * outside the context of a (Concurrent)TaskSet schedule.
 *
 **/
DISPENSO_DLL_ACCESS TaskSetBase* parentTaskSet();

} // namespace dispenso
