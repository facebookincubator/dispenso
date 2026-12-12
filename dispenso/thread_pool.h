/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file thread_pool.h
 * @ingroup group_core
 * A file providing ThreadPool.  This is the heart of dispenso.  All other scheduling paradigms,
 * including TaskSets, Futures, pipelines, and parallel loops, are built on top of ThreadPool.
 **/

#pragma once

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <iterator>
#include <mutex>
#include <thread>
#include <vector>

#include <moodycamel/concurrentqueue.h>

#include <dispenso/concurrent_object_arena.h>
#include <dispenso/cpu_set.h>
#include <dispenso/detail/asymmetric_fence.h>
#include <dispenso/detail/fork_join_tree.h>
#include <dispenso/detail/isolated_memory.h>
#include <dispenso/detail/job_descriptor.h>
#include <dispenso/detail/math.h>
#include <dispenso/detail/per_thread_info.h>
#include <dispenso/detail/thread_pool_wake.h>
#include <dispenso/mpmc_ring_buffer.h>
#include <dispenso/once_function.h>
#include <dispenso/platform.h>
#include <dispenso/tsan_annotations.h>

namespace dispenso {

namespace detail {
// Relaxed atomic load with TSAN happens-after annotation.
// Semantically equivalent to memory_order_consume (which compilers promote to
// acquire). On real hardware, address-dependent loads are naturally ordered —
// you can't dereference a pointer before loading it. The relaxed load avoids
// the acquire fence cost on weakly-ordered architectures (ARM: ldr vs ldar).
// The TSAN annotation establishes the happens-before edge that the C++ abstract
// machine requires but hardware provides for free via dependency ordering.
template <typename T>
T* consumeLoad(std::atomic<T*>& ptr) {
  T* p = ptr.load(std::memory_order_relaxed);
  DISPENSO_TSAN_ANNOTATE_HAPPENS_AFTER(&ptr);
  return p;
}
} // namespace detail

class TaskSetBase;

namespace detail {
struct ForkJoinAccess;
struct WsJob;
template <typename Result>
class FutureBase;
template <typename Result>
class FutureImplBase;
} // namespace detail

#if !defined(DISPENSO_WAKEUP_ENABLE)
#if defined(_WIN32) || defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
#define DISPENSO_WAKEUP_ENABLE 1
#else
#define DISPENSO_WAKEUP_ENABLE 0
#endif // platform
#endif // DISPENSO_WAKEUP_ENABLE

// Poll-mode timeout: the interval at which idle threads wake to check for work
// when explicit wake signaling is disabled. Short because polling is the only
// mechanism that discovers newly scheduled work.
#if !defined(DISPENSO_POLL_PERIOD_US)
#if defined(_WIN32)
#define DISPENSO_POLL_PERIOD_US 1000
#else
#define DISPENSO_POLL_PERIOD_US 200
#endif
#endif // DISPENSO_POLL_PERIOD_US

// Wake-mode backstop: in wake mode, threads are woken explicitly via
// futex/WaitOnAddress/ulock. This timeout bounds worst-case latency from rare
// races (e.g., a thread entering sleep between wakeAll's epoch bump and its
// own enterSleep). Uniform across all platforms — the wake system handles
// normal-path latency; this is purely a safety net.
#if !defined(DISPENSO_WAKE_BACKSTOP_US)
#define DISPENSO_WAKE_BACKSTOP_US 100000
#endif

constexpr bool kDefaultWakeupEnable = DISPENSO_WAKEUP_ENABLE;

constexpr uint32_t kDefaultSleepLenUs =
    kDefaultWakeupEnable ? DISPENSO_WAKE_BACKSTOP_US : DISPENSO_POLL_PERIOD_US;

/**
 * A simple tag specifier that can be fed to TaskSets and
 * ThreadPools to denote that the current thread should never immediately execute a functor, but
 * rather, the functor should always be placed in the ThreadPool's queue.
 **/
struct ForceQueuingTag {};

/**
 * Default pool-recursive inline load factor.  When a pool thread schedules
 * work and workRemaining exceeds numThreads * this factor, the work is
 * executed inline instead of queued.  Lower values (1.0) favor inlining
 * (good for pipeline data locality), higher values (3.0) favor distribution
 * (good for wide graph parallelism).
 **/
constexpr float kDefaultPoolRecursiveLoadFactor = 3.0f;

namespace detail {
// kDefaultPoolRecursiveLoadFactor as an integer, for ThreadPool::schedule's own check (no float
// conversion on the schedule path).
constexpr ssize_t kPoolRecursiveLoadMultiplier = 3;
static_assert(
    static_cast<float>(kPoolRecursiveLoadMultiplier) == kDefaultPoolRecursiveLoadFactor,
    "the pool's inline check uses the default pool-recursive load factor");
} // namespace detail

/**
 * The basic executor for dispenso.  It provides typical thread pool functionality, plus allows work
 * stealing by related types (e.g. TaskSet, Future, etc...), which prevents deadlock when waiting
 * for pool-recursive tasks.
 */
class DISPENSO_INTERFERENCE_ALIGNED ThreadPool {
 public:
  /**
   * Construct a thread pool.
   *
   * @param n The number of threads to spawn at construction.
   * @param poolLoadMultiplier A parameter that specifies how overloaded the pool should be before
   * allowing the current thread to self-steal work.
   **/
  DISPENSO_DLL_ACCESS ThreadPool(size_t n, size_t poolLoadMultiplier = 32);

  /**
   * Enable or disable signaling wake functionality.  If enabled, this will try to ensure that
   * threads are woken up proactively when work has not been available and it becomes available.
   * This function is blocking and potentially very slow.  Repeated use is discouraged.
   *
   * @param enable If set true, turns on signaling wake.  If false, turns it off.
   * @param sleepDuration If enable is true, this is the length of time a thread will wait for a
   * signal before waking up.  If enable is false, this is the length of time a thread will sleep
   * between polling.
   *
   * @note It is highly recommended to leave signaling wake enabled on Windows platforms, as
   * sleeping/polling tends to perform poorly for intermittent workloads.  For Mac/Linux platforms,
   * it is okay to enable signaling wake, particularly if you wish to set a longer expected duration
   * between work.  If signaling wake is disabled, ensure sleepDuration is small (e.g. 200us) for
   * best performance.  Most users will not need to call this function, as defaults are reasonable.
   *
   *
   **/
  template <class Rep, class Period>
  void setSignalingWake(
      bool enable,
      const std::chrono::duration<Rep, Period>& sleepDuration =
          std::chrono::microseconds(kDefaultSleepLenUs)) {
    setSignalingWake(
        enable,
        static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(sleepDuration).count()));
  }

  /**
   * Change the number of threads backing the thread pool.  This is a blocking and potentially
   * slow operation, and repeatedly resizing is discouraged.
   *
   * @param n The number of threads in use after call completion
   **/
  DISPENSO_DLL_ACCESS void resize(ssize_t n) DISPENSO_NO_THREAD_SAFETY_ANALYSIS {
    std::lock_guard<std::mutex> lk(threadsMutex_);
    resizeLocked(n);
  }

  /**
   * Get the number of threads backing the pool.  If called concurrently to <code>resize</code>, the
   * number returned may be stale.
   *
   * @return The current number of threads backing the pool.
   **/
  ssize_t numThreads() const {
    return numThreads_.load(std::memory_order_relaxed);
  }

  /**
   * Schedule a functor to be executed.  If the pool's load factor is high, execution may happen
   * inline by the calling thread.
   *
   * @param f The functor to be executed.  <code>f</code>'s signature must match void().  Best
   * performance will come from passing lambdas, other concrete functors, or OnceFunction, but
   * std::function or similarly type-erased objects will also work.
   **/
  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedule(F&& f);

  /**
   * Schedule a functor to be executed.  The functor will always be queued and executed by pool
   * threads.
   *
   * @param f The functor to be executed.  <code>f</code>'s signature must match void().  Best
   * performance will come from passing lambdas, other concrete functors, or OnceFunction, but
   * std::function or similarly type-erased objects will also work.
   **/
  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedule(F&& f, ForceQueuingTag);

  /**
   * Schedule multiple functors to be executed in bulk.  This is more efficient than calling
   * schedule() multiple times when you have many tasks to submit, as it reduces atomic contention
   * and allows for better thread wakeup behavior.
   *
   * @param count The number of functors to schedule.
   * @param gen A generator functor that takes an index and returns a functor to execute.
   *            gen(i) will be called for i in [0, count) to produce each task.
   *
   * @note Work is enqueued in chunks and interleaved with inline execution based on the pool's
   *       load factor, preventing both pool thread starvation and excessive queueing overhead.
   **/
  template <typename Generator>
  void scheduleBulk(size_t count, Generator&& gen);

  /**
   * Destruct the pool.  This destructor is blocking until all queued work is completed.  It is
   * illegal to call the destructor while any other thread makes calls to the pool (as is generally
   * the case with C++ classes).
   **/
  DISPENSO_DLL_ACCESS ~ThreadPool();

 private:
  class PerThreadData {
   public:
    void setThread(std::thread&& t);

    bool running();

    void stop();

    ~PerThreadData();

    alignas(kDestructiveInterferenceSize) std::thread thread_;
    std::atomic<bool> running_{true};
  };

  DISPENSO_DLL_ACCESS uint32_t waitOnThread(int32_t threadIdx, uint32_t priorEpoch);

  void setSignalingWake(bool enable, uint32_t sleepDurationUs) DISPENSO_NO_THREAD_SAFETY_ANALYSIS {
    std::lock_guard<std::mutex> lk(threadsMutex_);
    ssize_t currentPoolSize = numThreads();
    resizeLocked(0);
    enableEpochWaiter_.store(enable, std::memory_order_release);
    sleepLengthUs_.store(sleepDurationUs, std::memory_order_release);
    resizeLocked(currentPoolSize);
  }

  DISPENSO_DLL_ACCESS void resizeLocked(ssize_t n);

  void executeNext(OnceFunction work);

  template <bool kUseWakeSleep>
  void threadLoopImpl(PerThreadData& threadData, int32_t ringIndex);

  void threadLoopWake(PerThreadData& threadData, int32_t ringIndex) {
    threadLoopImpl<true>(threadData, ringIndex);
  }
  void threadLoopPoll(PerThreadData& threadData, int32_t ringIndex) {
    threadLoopImpl<false>(threadData, ringIndex);
  }

  void markWorkDone(bool& isWorking);
  // Count the thread as working before it runs a task it found. Wake decisions read
  // numNotWorking_ as "threads still searching", so a thread that found work must leave that
  // count before its task runs, not after its run of tasks ends. A thread that stops searching
  // for a central-queue task continues the wake chain (chainWake).
  DISPENSO_INLINE void startWork(bool& isWorking, bool fromQueue) {
    if (!isWorking) {
      markWorkDone(isWorking);
      if (fromQueue) {
        chainWake();
      }
    }
  }
  void markIdle(bool& isWorking);

  bool tryExecuteNext();
  bool tryExecuteNextFromProducerToken(moodycamel::ProducerToken& token);
  bool tryExecuteNextFromRings(size_t& startRing);

  // Load-factor check shared by all inline-or-queue schedule overloads. t is the calling thread's
  // record: callers that already hold it pass it, so the thread-local is read once per schedule.
  DISPENSO_INLINE bool shouldRunInline() {
    return shouldRunInline(detail::PerPoolPerThreadInfo::current());
  }
  DISPENSO_INLINE bool shouldRunInline(detail::PerThreadInfo& t);

  // Core scheduling: central queue + bulk-like wake (default, throughput-oriented).
  DISPENSO_INLINE void scheduleImpl(OnceFunction task, moodycamel::ProducerToken* token);

  // Placed scheduling: central queue + a proactive wake whenever few spinners are left.
  // Higher per-call cost but better latency for individual tasks (futures, pipelines).
  DISPENSO_INLINE void scheduleImplPlaced(OnceFunction task, moodycamel::ProducerToken* token);

  // Shared body for all ForceQueuingTag overloads. kPlaced selects
  // scheduleImplPlaced (true) vs scheduleImpl (false).
  template <bool kPlaced, typename F>
  inline void forceEnqueue(F&& f, moodycamel::ProducerToken* token) {
    forceEnqueue<kPlaced>(std::forward<F>(f), token, detail::PerPoolPerThreadInfo::current());
  }
  template <bool kPlaced, typename F>
  inline void forceEnqueue(F&& f, moodycamel::ProducerToken* token, detail::PerThreadInfo& t);

  // schedule(token, f) for a caller holding the calling thread's record (TaskSet::schedule).
  template <typename F>
  void schedule(moodycamel::ProducerToken& token, F&& f, detail::PerThreadInfo& t) {
    if (shouldRunInline(t)) {
      f();
    } else {
      forceEnqueue<false>(std::forward<F>(f), &token, t);
    }
  }

  template <typename F>
  void schedule(moodycamel::ProducerToken& token, F&& f);

  template <typename F>
  void schedule(moodycamel::ProducerToken& token, F&& f, ForceQueuingTag);

  template <typename F>
  void schedulePlaced(moodycamel::ProducerToken& token, F&& f);

  template <typename F>
  void schedulePlaced(moodycamel::ProducerToken& token, F&& f, ForceQueuingTag);

  // Placed scheduling: public-like API but private — only for internal dispenso callers.
  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedulePlaced(F&& f);

  template <typename F>
  DISPENSO_REQUIRES(OnceCallableFunc<F>)
  void schedulePlaced(F&& f, ForceQueuingTag);

  // Shared body for scheduleBulk/scheduleBulkPlaced. kPlaced selects
  // placed path (scheduleImplPlaced per-task) vs central queue (scheduleBulkEnqueue).
  // If gen (or making a task) throws, the tasks not yet queued or run are uncounted from the
  // pool's work and the exception propagates; published, if given, says how many were.
  template <bool kPlaced, typename Generator>
  void scheduleBulkImpl(size_t count, Generator&& gen, size_t* published = nullptr);

  // Bulk placed scheduling: chunked submit through scheduleImplPlaced. Internal only —
  // exposed via ConcurrentTaskSet's scheduleBulk under TaskCost::kHeavy routing.
  template <typename Generator>
  void scheduleBulkPlaced(size_t count, Generator&& gen);

  // Core bulk enqueue: unconditionally stage, enqueue, and wake for a chunk of tasks.
  // Caller is responsible for load factor checks. Count should be small (e.g. <= 2*numThreads).
  // When a producer token is provided, uses token-based enqueue for better throughput.
  // If gen throws, the tasks it made before the throw are queued and run, the rest of the chunk is
  // queued as no-ops (gen is not called again), and the exception propagates once they are queued.
  // published, if given, is increased by how many of gen's tasks were queued.
  template <typename Generator>
  void scheduleBulkEnqueue(
      size_t count,
      Generator&& gen,
      moodycamel::ProducerToken* token = nullptr,
      size_t* published = nullptr);

  // Threads looking for work: awake but not working, plus wakes on their way (a woken thread
  // takes ~10 us to arrive). The placed path and the wake chain wake another thread only while
  // fewer than kSpinnerWakeThreshold are searching.
  int32_t searchingThreads(const detail::PoolWakeState& ws, int32_t sleeping) const {
    return numNotWorking_.load(std::memory_order_relaxed) - sleeping + ws.wakesInFlight();
  }

  // Wake chain, after the Go runtime scheduler (see scheduling_references.md): a thread that
  // stops searching because it found a queued task wakes another thread if none is left
  // searching and the queue still holds more work than awake threads. Producers wake only while
  // few threads search, so a burst ramps up through the threads that find work, and the chain
  // stops as soon as a woken thread finds nothing.
  void chainWake();

 public:
  // If we are not yet C++17, we provide aligned new/delete to avoid false sharing.
#if DISPENSO_CPLUSPLUS < 201703L
  static void* operator new(size_t sz) {
    return detail::alignedMallocOrThrow(sz);
  }
  static void operator delete(void* ptr) {
    return detail::alignedFree(ptr);
  }
#endif // DISPENSO_CPLUSPLUS

 private:
  // Per-thread ring buffer type for fork-join scheduling.
  // 16 slots matches ChunkedRange::calcChunkSize's default maxDynFactor (at most 16 chunks per
  // working thread, parallel_for.h); tasks that do not fit fall back to the central queue.
  using Ring = MpmcRingBuffer<OnceFunction, 16>;

  // Enqueue a task to the central concurrent queue with optional producer token.
  // Handles TSAN annotations. Used by scheduleBulkToRings for overflow tasks.
  // moodycamel::ConcurrentQueue::enqueue returns false only on allocation
  // failure; we propagate that as std::bad_alloc so callers don't silently
  // drop work (which would deadlock TaskSet::wait via inflated outstanding
  // counts). Out-of-memory recovery from individual small allocs is not
  // tractable in general; throwing lets the application unwind or terminate.
  DISPENSO_INLINE void enqueueToCentralQueue(OnceFunction task, moodycamel::ProducerToken* token) {
    DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
    bool enqueued;
    if (token) {
      enqueued = work_.enqueue(*token, std::move(task));
    } else {
      enqueued = work_.enqueue(std::move(task));
    }
    DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
    if (DISPENSO_EXPECT(!enqueued, false)) {
#if defined(__cpp_exceptions)
      throw std::bad_alloc();
#else
      std::abort();
#endif
    }
    // Mark queue as possibly-non-empty so spinning workers will try_dequeue.
    setQueueHint();
    runIfStranded(0);
  }

  // After publishing work, with the light fence of setQueueHint (or enqueueFence_) behind it: if a
  // resize has since left fewer than usedRings threads (or none), run what it may have stranded,
  // as a pool without threads runs new work inline. A producer reads the pool's size before it
  // publishes, so it can publish to queues a resize has already drained for the last time: the
  // central queue of a pool resized to zero threads, or a ring above the new thread count, which
  // nothing scans. The resizer stores the new count, issues the heavy fence and drains them again
  // (resizeLocked): either that drain sees our push, or this load sees the new count. One relaxed
  // load of a line written only by resize (strandCheckThreads_).
  DISPENSO_INLINE void runIfStranded(size_t usedRings) {
    const ssize_t live = strandCheckThreads_.load(std::memory_order_relaxed);
    if (DISPENSO_EXPECT(live == 0 || static_cast<size_t>(live) < usedRings, false)) {
      runStranded(static_cast<size_t>(live), usedRings);
    }
  }
  // Runs the tasks in rings [live, usedRings) and, with no threads left, the central queue. Pool
  // tasks must not throw (on a pool thread a throw terminates); noexcept keeps that true here, so
  // one cannot escape into a producer's rollback.
  DISPENSO_DLL_ACCESS void runStranded(size_t live, size_t usedRings) noexcept;
  // Runs the tasks in rings [from, to).
  DISPENSO_DLL_ACCESS void runStrandedRings(size_t from, size_t to) noexcept;

  // Push task i to ring i (linear layout) for fork-join scheduling.
  // Tasks that don't fit in their ring go to central queue via fallbackToken.
  // Handles workRemaining_ accounting and waking (one batch wake at the end).
  // The TaskSet's task counts must be managed by the caller. If gen (or making a task) throws,
  // the tasks already pushed stay queued (and are woken for), the rest are uncounted from the
  // pool's work, and the exception propagates; published, if given, says how many were pushed.
  template <typename Generator>
  void scheduleBulkToRings(
      size_t count,
      Generator&& gen,
      moodycamel::ProducerToken* fallbackToken,
      size_t* published = nullptr);

  // Both count the tasks they push in done.
  template <typename Generator>
  DISPENSO_INLINE void scheduleBulkToRingsFastPath(
      size_t count,
      size_t ringCount,
      Generator&& gen,
      moodycamel::ProducerToken* fallbackToken,
      size_t& done);

  template <typename Generator>
  DISPENSO_INLINE void scheduleBulkToRingsBatched(
      size_t count,
      size_t ringCount,
      size_t tasksPerRing,
      Generator&& gen,
      moodycamel::ProducerToken* fallbackToken,
      size_t& done);

  // Wakes threads for count tasks just pushed to the rings.
  void wakeForRingBulk(size_t count);

  // Shared work-finding logic for both loop variants. Checks the thread's own ring and the
  // central queue. Returns true if work was found and executed.
  // preferRing: sticky hint — true = try ring first, false = try central queue first.
  // isWorking: the thread's working flag; set (see startWork) before a found task runs.
  DISPENSO_INLINE bool tryFindAndExecuteWork(
      Ring& myRing,
      moodycamel::ConsumerToken& ctoken,
      bool& preferRing,
      bool& isWorking,
      bool checkQueue = true);

  // Number of tasks each thread accumulates before flushing workRemaining_.
  // This batching reduces atomic contention in threadLoop, but inflates
  // workRemaining_ by up to kWorkBatchSize * numThreads, so poolLoadFactor_
  // must be reduced accordingly for accurate load-shedding in schedule().
  static constexpr int kWorkBatchSize = 8;

  // Checks of shouldRunInline per read of workRemaining_ while the pool is overloaded.
  static constexpr uint32_t kInlineRecheck = 8;

  // Minimum searching threads (see searchingThreads) before a placed schedule or the wake chain
  // skips waking a sleeper. Higher = more aggressive waking; lower = trust searchers more.
  static constexpr int32_t kSpinnerWakeThreshold = 2;

  mutable std::mutex threadsMutex_;
  // PerThreadData is cache-line aligned; before C++17 std::allocator would misalign it.
  std::deque<PerThreadData, detail::AlignedAllocator<PerThreadData>> threads_;
  size_t poolLoadMultiplier_;

  // These atomics are read frequently in the hot schedule() path, so they need
  // cache-line alignment to avoid false sharing with the mutex/deque above.
  alignas(kDestructiveInterferenceSize) std::atomic<ssize_t> poolLoadFactor_;
  std::atomic<ssize_t> numThreads_;

  moodycamel::ConcurrentQueue<OnceFunction> work_;

  // Flag indicating the central queue may have work. Set after an enqueue
  // (setQueueHint), cleared when try_dequeue comes back empty (clearQueueHint).
  // Used to gate try_dequeue in tryFindAndExecuteWork: a relaxed load replaces
  // the expensive try_dequeue when the queue is known empty, and one thread
  // finding the queue empty stops the rest from trying. No atomic RMW, only
  // plain stores and loads, so producers do not contend with the spinners that
  // poll it.
  //
  // It can read false over a queued task: a clear can overwrite a concurrent
  // producer's set, or follow a try_dequeue that failed spuriously. The last
  // thread to stop searching looks at the queue itself before it sleeps (see
  // threadLoopImpl) and sets the flag again, so such a task waits at most for
  // the searching threads to give up, never for a sleeping thread's timeout.
  alignas(kDestructiveInterferenceSize) std::atomic<bool> centralQueueNonEmpty_{false};
  // Producers' enqueue fence (light) and the last searcher's before it looks at the queue on its
  // way to sleep (heavy); see detail/asymmetric_fence.h.
  const detail::AsymmetricFence enqueueFence_;

  // After an enqueue. The fence pairs with the one the last searching thread issues on its way to
  // sleep, after it counts itself asleep: either the producer's wake decision sees that thread
  // asleep, or the thread sees the task. The producer's side is the light one, a compiler barrier
  // where the platform has a heavy fence (it ran on every enqueue: a full fence here cost ~100 ns
  // per task with one worker, 2-3x on a two-thread pool).
  DISPENSO_INLINE void setQueueHint() {
    enqueueFence_.light();
    centralQueueNonEmpty_.store(true, std::memory_order_relaxed);
  }
  // After a try_dequeue found nothing.
  DISPENSO_INLINE void clearQueueHint() {
    centralQueueNonEmpty_.store(false, std::memory_order_relaxed);
  }

  alignas(kDestructiveInterferenceSize) std::atomic<ssize_t> workRemaining_{0};

  // The work-stealing job task sets share, made on first use and
  // destroyed with the pool (steal tokens queued on the pool hold it until the queue drains).
  detail::WsJob* sharedWsJob() {
    detail::WsJob* job = sharedWs_.load(std::memory_order_acquire);
    return DISPENSO_EXPECT(job != nullptr, true) ? job : makeSharedWsJob();
  }
  DISPENSO_DLL_ACCESS detail::WsJob* makeSharedWsJob();
  // Read on every TaskSet schedule from a pool thread: on a line of its own, not beside
  // workRemaining_, which every enqueue and finished task writes.
  alignas(kDestructiveInterferenceSize) std::atomic<detail::WsJob*> sharedWs_{nullptr};
  char sharedWsPad_[kDestructiveInterferenceSize - sizeof(std::atomic<detail::WsJob*>)];
  // Shared jobs replaced by a resize, freed with the pool (under threadsMutex_).
  std::vector<detail::WsJob*> retiredWs_;

  // Idle spins of a region's caller between looks at how long it has waited (see
  // ForkJoinPolicy::idle). A power of 2.
  static constexpr size_t kForkJoinYieldCheckInterval = 16;
  // Idle spins of a fork-join job's caller between passes over the jobs its job depends on (see
  // ForkJoinPolicy::idle). A power of 2.
  static constexpr size_t kForkJoinHelpInterval = 256;

  // A fork-join job entry: one open job at a time (see tryForkJoin). gen is the job's 64-bit
  // generation, odd while it is open; workers poll it. The description is read between two
  // loads of gen so it is consistent with it. Claims and completions live in tree. The job's
  // descriptor is read only after a successful claim, which requires the job to be open.
  struct JobEntry {
    // Written for every job: the generation (twice), and when the open job started (in
    // fork-join clock ticks; the steal grace runs from it, see thread_pool.cpp).
    alignas(kDestructiveInterferenceSize) std::atomic<uint64_t> gen{0};
    std::atomic<int64_t> startTicks{0};
    // The job's description. Workers read it for every job, so the producer stores a field only
    // when it changes: a loop run again and again leaves the line shared by every worker.
    alignas(kDestructiveInterferenceSize) std::atomic<detail::JobDescriptor*> job{nullptr};
    std::atomic<size_t> numSlots{0};
    std::atomic<size_t> numOwners{0};
    std::atomic<detail::JobOwnership> ownership{detail::JobOwnership::kOwned};
    // Set when the job's wake goes through the cascade tree (see tryForkJoin).
    std::atomic<bool> cascade{false};
    // The job entry, and that job's generation, whose slot the opening thread was running when it
    // opened this job (null if none): this job is then part of that slot's work, so that job's
    // caller may help with it (see helpDependentJobs).
    std::atomic<const JobEntry*> parent{nullptr};
    std::atomic<uint64_t> parentGen{0};
    alignas(kDestructiveInterferenceSize) detail::ForkJoinTree tree;
    // Producers only: busy holds the slot, and under it, when the slot's last job ended and
    // moving averages of the gap between its jobs and of their length. Workers never read this
    // line.
    alignas(kDestructiveInterferenceSize) std::atomic<bool> busy{false};
    int64_t endTicks = 0;
    int64_t gapAvgTicks = 0;
    int64_t lenAvgTicks = 0;
    // The first exception a slot threw. Present without exceptions too, so the layout does not
    // depend on the exception mode.
    alignas(kDestructiveInterferenceSize) std::atomic<bool> failed{false};
    std::exception_ptr exception;
  };
  // Entry 0 takes jobs from callers outside the pool and the first job of a burst; the others
  // let jobs opened while it is busy (from pool threads running other work, or concurrent
  // callers) run as fork-join jobs too, instead of falling back to per-thread tasks. A loop
  // started from a task, graph node or region task counts as outermost, so several can be open
  // at once: 8 entries made nested_for_benchmark's fan-out cases 1.5-2x faster at 112 threads
  // than 4 did, at no cost elsewhere; 16 added nothing.
  static constexpr size_t kJobEntries = 8;
  // The fork-join state every idle worker polls.
  struct ForkJoinState {
    JobEntry jobs[kJobEntries];
    // Warm window, in fork-join clock ticks: how long a worker keeps spinning, instead of
    // parking, after taking part in a job. The producer of slot 0's jobs sets it from their
    // recent spacing and length (see tryForkJoin); it is zero when jobs come far apart, are
    // long, or are further apart than they are long.
    alignas(kDestructiveInterferenceSize) std::atomic<int64_t> warmTicks{0};
  };
  // In isolation blocks of its own (fjBlock_), wherever the pool itself lives: the L2 streamer
  // prefetches within a 4K block, so a hot line of someone else's in the same block (say, a
  // counter next to a pool on the stack) would be dragged into every core polling the job entries.
  detail::IsolatedBlock fjBlock_;
  ForkJoinState* const fj_;
  ForkJoinState& fj() {
    return *fj_;
  }

  // The fork-join job primitive behind dispenso's algorithms (reached through
  // detail::ForkJoinAccess).
  // Runs job.run(job, slot, numSlots) exactly once for every slot in [0, numSlots). With
  // JobOwnership::kOwned the slots are split into numOwners contiguous owner ranges: pool thread i
  // owns range i and the calling thread owns range callerOwner. Owners run their own range first,
  // and any participant that runs out of its own (the caller included) takes over slots whose
  // owners are parked or late, so the job completes even if some owners never wake. With
  // JobOwnership::kShared any participant takes any unclaimed slot at once. Pool threads at or
  // beyond numOwners do not take part. While every remaining slot is running elsewhere, the
  // caller runs only work the job depends on: unclaimed slots of jobs opened from inside the
  // job's slots and, for a kSharedNoHelpers job, waitHelp(job), once, if given (the job's own
  // work beyond its slots, such as a region's tasks). The first exception a slot throws is
  // rethrown here once every slot has finished. Returns false without running anything when
  // every job entry is busy or the arguments are outside what a job entry supports; the caller
  // then dispatches another way.
  DISPENSO_DLL_ACCESS bool tryForkJoin(
      detail::JobDescriptor& job,
      size_t numSlots,
      size_t numOwners,
      size_t callerOwner,
      detail::JobOwnership ownership,
      void (*waitHelp)(detail::JobDescriptor&) = nullptr);

  // Runs slot `slot` of the open job, recording the first exception.
  void forkJoinRun(JobEntry& js, detail::JobDescriptor& job, size_t slot, size_t numSlots);
  // The fork-join tree's policy (see ForkJoinTree): when to take over another owner's slot,
  // how to run one, and what to do while waiting.
  struct ForkJoinPolicy;
  // For an idle job region participant: one pass over the open fork-join jobs other than
  // regions, taking the unclaimed slots it may (at once in shared jobs, once owners are late in
  // owned ones). Returns how many slots it ran.
  DISPENSO_DLL_ACCESS size_t helpOpenJobs(size_t hint);
  // For the caller of the job open in self at generation gen while it waits: one pass over the
  // open jobs opened, directly or through other open jobs, from inside that job's slots, taking
  // the unclaimed slots it may. Its job cannot finish before they do, so running them adds no
  // wait the caller did not already have. Returns whether any such job was open.
  bool helpDependentJobs(JobEntry& self, uint64_t gen, detail::PoolWakeState* ws, size_t rings);
  // ws and rings are the worker's own copies of wakeState_ and numRings_, which change only while
  // every worker is stopped (resizeLocked), so a job does not read those shared lines again. The
  // worker counts as working (isWorking, see startWork) from its first slot on.
  bool forkJoinParticipate(
      JobEntry& js,
      int32_t ringIndex,
      uint64_t& seenGen,
      detail::PoolWakeState* ws,
      size_t rings,
      bool& isWorking);

  alignas(kDestructiveInterferenceSize) std::atomic<bool> enableEpochWaiter_{kDefaultWakeupEnable};
  std::atomic<uint32_t> sleepLengthUs_{kDefaultSleepLenUs};

  // Wake infrastructure: per-group EpochWaiters and sleep masks, cascade table.
  // Atomic pointer — schedule paths load with relaxed ordering.
  //
  // Retired PoolWakeState objects are kept alive for the lifetime of the pool
  // (grow-only graveyard); they are intentionally NOT freed at resize. schedule()
  // reads wakeState_ lock-free (no threadsMutex_) and dereferences it (e.g.
  // ws->totalSleeping()), so freeing a retired generation while a concurrent
  // schedule() may still hold that pointer is a use-after-free. resize() joins all
  // *pool* threads before swapping wakeState_, but external (non-pool) schedule()
  // callers race the swap, so a retired object must outlive any such in-flight
  // reader. Without a safe-reclamation protocol, never freeing during operation is
  // the only correct option (an earlier bounded variant that freed old
  // generations was reverted after TSAN caught exactly this free-vs-read race).
  //
  // Cost: one PoolWakeState (~O(numThreads)) is retained per resize() until the
  // pool is destroyed. resize() is expected to be rare, so this is bounded in
  // practice; only a process performing hundreds of thousands of resizes would
  // accumulate meaningful memory. See
  // docs/development/roadmap/core_scheduling.md ("Bounded PoolWakeState
  // reclamation") for the planned asymmetric-fence / hazard-pointer
  // scheme to bound this without taxing the schedule() hot path.
  std::atomic<detail::PoolWakeState*> wakeState_{nullptr};
  std::vector<decltype(detail::makeAligned<detail::PoolWakeState>(0))> wakeStateGraveyard_;

  // Per-thread rings for fork-join scheduling. ConcurrentObjectArena provides
  // stable pointers (grow-only, never freed), eliminating the need for a resize
  // lock on the schedule path. Threads check own ring first in the steal order.
  ConcurrentObjectArena<Ring> rings_;
  std::atomic<size_t> numRings_{0};
  // numThreads_ as of the last resize, for runIfStranded's reload after every publish. A copy on
  // this read-mostly line: numThreads_ shares a line with the head of the central queue, which
  // every enqueue and dequeue writes, and reloading it there after each enqueue cost a one-worker
  // pool's ConcurrentTaskSet nested_pool row 1.8x (a miss per task).
  std::atomic<ssize_t> strandCheckThreads_{0};

  // Threads not currently in their inner work loop (spinning or sleeping).
  // Incremented when a thread exhausts work (exits inner loop with nothing found).
  // Decremented when a thread finds work (enters inner loop) or at thread exit.
  // Updated at burst boundaries (not per-task), so contention is low.
  // Used by schedule paths to skip wake calls when spinners exist.
  alignas(kDestructiveInterferenceSize) std::atomic<int32_t> numNotWorking_{0};

#if defined DISPENSO_DEBUG
  alignas(kDestructiveInterferenceSize) std::atomic<ssize_t> outstandingTaskSets_{0};
#endif // DISPENSO_DEBUG

  friend class ConcurrentTaskSet;
  friend class TaskSet;
  friend class TaskSetBase;
  friend struct detail::ForkJoinAccess;

  template <typename Result>
  friend class detail::FutureBase;
  template <typename Result>
  friend class detail::FutureImplBase;
};

namespace detail {
// Internal, not public API: dispenso's algorithms (and tests) reach the pool's fork-join job
// primitive through here. See ThreadPool::tryForkJoin.
struct ForkJoinAccess {
  // Queues f on the pool's placed path (proactive wake), never inline.
  template <typename F>
  static void scheduleQueuedPlaced(ThreadPool& pool, F&& f) {
    pool.schedulePlaced(std::forward<F>(f), ForceQueuingTag());
  }
  // Whether every pool thread is running a task (none searching or
  // asleep), so work pushed for thieves would wait for its owner anyway. numNotWorking_ changes
  // only when a thread starts or stops working, rarely while all of them work, so this read is
  // cheap.
  static bool allThreadsWorking(const ThreadPool& pool) {
    return pool.numNotWorking_.load(std::memory_order_relaxed) <= 0;
  }
  // Wakes one sleeping pool thread when few are left searching for work,
  // as a placed schedule does (searching threads will find the work themselves; waking one per
  // push made threads wake, find nothing, and park again: 230x the context switches).
  static void wakeOneSleeper(ThreadPool& pool) {
    auto* ws = consumeLoad(pool.wakeState_);
    if (ws == nullptr || !pool.enableEpochWaiter_.load(std::memory_order_relaxed)) {
      return;
    }
    const int32_t sleeping = ws->totalSleeping();
    if (sleeping > 0 && pool.searchingThreads(*ws, sleeping) < ThreadPool::kSpinnerWakeThreshold) {
      ws->claimAndWakeOne();
    }
  }
  // How many fork-join jobs a pool can have open at once.
  static constexpr size_t kJobEntries = ThreadPool::kJobEntries;
  // Runs job as a fork-join job on pool (see ThreadPool::tryForkJoin).
  static bool runJob(
      ThreadPool& pool,
      JobDescriptor& job,
      size_t numSlots,
      size_t numOwners,
      size_t callerOwner,
      JobOwnership ownership = JobOwnership::kOwned,
      void (*waitHelp)(JobDescriptor&) = nullptr) {
    return pool.tryForkJoin(job, numSlots, numOwners, callerOwner, ownership, waitHelp);
  }
  // Whether the pool's central queue may hold tasks (a hint: read without ordering).
  static bool centralQueueHint(const ThreadPool& pool) {
    return pool.centralQueueNonEmpty_.load(std::memory_order_relaxed);
  }
  // Tasks in the pool's queues (a hint: read without ordering).
  static ssize_t queuedWork(ThreadPool& pool) {
    return pool.workRemaining_.load(std::memory_order_relaxed);
  }
  // See ThreadPool::helpOpenJobs.
  static size_t helpOpenJobs(ThreadPool& pool, size_t hint) {
    return pool.helpOpenJobs(hint);
  }
  // A job given as a function and context (see FunctionJob).
  static bool tryForkJoin(
      ThreadPool& pool,
      size_t numSlots,
      size_t numOwners,
      size_t callerOwner,
      void (*run)(void*, size_t),
      void* ctx) {
    FunctionJob job(run, ctx);
    return pool.tryForkJoin(job, numSlots, numOwners, callerOwner, JobOwnership::kOwned);
  }
  // Whether TaskSetT is one of dispenso's task sets, whose private hooks (below) the loops'
  // fork-join jobs use. Loops also accept other types with a task set's public interface
  // (pool(), numPoolThreads(), scheduleBulk(), wait()); those run as scheduled tasks, without
  // fork-join jobs.
  template <typename TaskSetT>
  static constexpr bool isTaskSet() {
    return std::is_base_of<TaskSetBase, TaskSetT>::value;
  }
  // Bulk-schedules a parallel_for's worker tasks: scheduleBulk with the given pool-recursion load
  // factor (see detail::scheduleLoopTasks).
  template <typename TaskSetT, typename Generator>
  static void scheduleBulkLoop(
      TaskSetT& taskSet,
      size_t count,
      Generator&& gen,
      float poolRecursiveLoadFactor) {
    scheduleBulkLoop(
        taskSet,
        count,
        std::forward<Generator>(gen),
        poolRecursiveLoadFactor,
        std::integral_constant<bool, isTaskSet<TaskSetT>()>());
  }
  // See TaskSetBase::runAsTask. Reached only from fork-join jobs, which run only for dispenso's
  // task sets (see isTaskSet); for other types it only has to compile.
  template <typename TaskSetT, typename F>
  static void runAsTask(TaskSetT& taskSet, F&& f) {
    runAsTask(taskSet, std::forward<F>(f), std::integral_constant<bool, isTaskSet<TaskSetT>()>());
  }

#if defined(__cpp_exceptions)
  // Records e in taskSet as if one of its tasks had thrown it: the set reads as canceled and
  // failed, and its wait() rethrows e once the tasks already scheduled have finished. For work that
  // fails to start after part of it was queued.
  template <typename TaskSetT>
  static void captureException(TaskSetT& taskSet, std::exception_ptr e) {
    taskSet.trySetCurrentException(std::move(e));
  }
#endif // __cpp_exceptions

 private:
  template <typename TaskSetT, typename Generator>
  static void scheduleBulkLoop(
      TaskSetT& taskSet,
      size_t count,
      Generator&& gen,
      float poolRecursiveLoadFactor,
      std::true_type) {
    taskSet.scheduleBulkLoop(count, std::forward<Generator>(gen), poolRecursiveLoadFactor);
  }
  template <typename TaskSetT, typename Generator>
  static void
  scheduleBulkLoop(TaskSetT& taskSet, size_t count, Generator&& gen, float, std::false_type) {
    taskSet.scheduleBulk(count, std::forward<Generator>(gen));
  }
  template <typename TaskSetT, typename F>
  static void runAsTask(TaskSetT& taskSet, F&& f, std::true_type) {
    taskSet.runAsTask(std::forward<F>(f));
  }
  template <typename TaskSetT, typename F>
  static void runAsTask(TaskSetT&, F&& f, std::false_type) {
    std::forward<F>(f)();
  }
};
} // namespace detail

/**
 * Get access to the global thread pool.
 *
 * The pool starts with CpuSet::availableCount() - 1 threads: one per hardware thread the process
 * may run on, less one for the calling thread, which usually takes part in the work.
 *
 * @return the global thread pool
 **/
DISPENSO_DLL_ACCESS ThreadPool& globalThreadPool();

/**
 * Change the number of threads backing the global thread pool.
 *
 * @param numThreads The number of threads to back the global thread pool.
 **/
DISPENSO_DLL_ACCESS void resizeGlobalThreadPool(size_t numThreads);

// ----------------------------- Implementation details -------------------------------------

DISPENSO_INLINE bool ThreadPool::shouldRunInline(detail::PerThreadInfo& t) {
  // Run inline while the pool holds more queued work than its load factor. The work count is
  // written by every enqueue and every finished task, so reading it on every schedule pulled its
  // line from the threads updating it: half of all cycles with 111 threads scheduling tiny tasks
  // (nested_pool). A check reads it once per kInlineRecheck checks on this thread; in between it
  // uses the count this thread last read or got back from its own enqueue (forceEnqueue). The
  // decision is a load proxy, not a correctness condition, so a count a few schedules old will do
  // to queue a task; running one inline always rests on the latest count this thread has seen.
  ssize_t curWork;
  if (t.inlineAge > 0 && t.inlinePool == this) {
    --t.inlineAge;
    curWork = static_cast<ssize_t>(t.inlineSeen);
  } else {
    curWork = workRemaining_.load(std::memory_order_relaxed);
    t.inlinePool = this;
    t.inlineSeen = curWork;
    t.inlineAge = kInlineRecheck - 1;
  }
  ssize_t quickLoadFactor =
      detail::kPoolRecursiveLoadMultiplier * numThreads_.load(std::memory_order_relaxed);
  bool overloaded = (t.pool == this && curWork > quickLoadFactor) ||
      (curWork > poolLoadFactor_.load(std::memory_order_relaxed));
  if (overloaded) {
    // The task now runs inline, for however long it takes, and the queue may drain meanwhile:
    // read the count again next time instead of running more tasks inline on an old count.
    t.inlineAge = 0;
  }
  return overloaded;
}

template <bool kPlaced, typename F>
inline void
ThreadPool::forceEnqueue(F&& f, moodycamel::ProducerToken* token, detail::PerThreadInfo& t) {
  if (!numThreads_.load(std::memory_order_relaxed)) {
    f();
    return;
  }
  // Made before counting: making it moves f, which may throw.
  OnceFunction task(std::forward<F>(f));
  const ssize_t queued = workRemaining_.fetch_add(1, std::memory_order_release) + 1;
  // The count is fresh here: let this thread's next shouldRunInline check use it.
  if (t.inlinePool == this) {
    t.inlineSeen = queued;
  }
#if defined(__cpp_exceptions)
  try {
#endif // __cpp_exceptions
    if (kPlaced) {
      scheduleImplPlaced(std::move(task), token);
    } else {
      scheduleImpl(std::move(task), token);
    }
#if defined(__cpp_exceptions)
  } catch (...) {
    // The queue could not take it (allocation): it was not queued.
    workRemaining_.fetch_sub(1, std::memory_order_relaxed);
    throw;
  }
#endif // __cpp_exceptions
}

template <typename F>
DISPENSO_REQUIRES(OnceCallableFunc<F>)
inline void ThreadPool::schedule(F&& f) {
  if (shouldRunInline()) {
    f();
  } else {
    schedule(std::forward<F>(f), ForceQueuingTag());
  }
}

template <typename F>
DISPENSO_REQUIRES(OnceCallableFunc<F>)
inline void ThreadPool::schedule(F&& f, ForceQueuingTag) {
  auto* token =
      static_cast<moodycamel::ProducerToken*>(detail::PerPoolPerThreadInfo::producer(this));
  forceEnqueue<false>(std::forward<F>(f), token);
}

template <typename F>
inline void ThreadPool::schedule(moodycamel::ProducerToken& token, F&& f) {
  if (shouldRunInline()) {
    f();
  } else {
    schedule(token, std::forward<F>(f), ForceQueuingTag());
  }
}

template <typename F>
inline void ThreadPool::schedule(moodycamel::ProducerToken& token, F&& f, ForceQueuingTag) {
  forceEnqueue<false>(std::forward<F>(f), &token);
}

template <typename F>
DISPENSO_REQUIRES(OnceCallableFunc<F>)
inline void ThreadPool::schedulePlaced(F&& f) {
  if (shouldRunInline()) {
    f();
  } else {
    schedulePlaced(std::forward<F>(f), ForceQueuingTag());
  }
}

template <typename F>
DISPENSO_REQUIRES(OnceCallableFunc<F>)
inline void ThreadPool::schedulePlaced(F&& f, ForceQueuingTag) {
  auto* token =
      static_cast<moodycamel::ProducerToken*>(detail::PerPoolPerThreadInfo::producer(this));
  forceEnqueue<true>(std::forward<F>(f), token);
}

template <typename F>
inline void ThreadPool::schedulePlaced(moodycamel::ProducerToken& token, F&& f) {
  if (shouldRunInline()) {
    f();
  } else {
    schedulePlaced(token, std::forward<F>(f), ForceQueuingTag());
  }
}

template <typename F>
inline void ThreadPool::schedulePlaced(moodycamel::ProducerToken& token, F&& f, ForceQueuingTag) {
  forceEnqueue<true>(std::forward<F>(f), &token);
}

DISPENSO_INLINE void ThreadPool::scheduleImpl(OnceFunction task, moodycamel::ProducerToken* token) {
  enqueueToCentralQueue(std::move(task), token);

  // Wake when pending work exceeds awake threads. Each schedule()
  // call wakes at most one sleeper — matching baseline's wake-per-task
  // cadence but using per-thread futexes. The one-at-a-time approach
  // avoids thundering herd on the central queue while still waking
  // threads proportionally to submitted work over a burst.
  auto* ws = detail::consumeLoad(wakeState_);
  if (enableEpochWaiter_.load(std::memory_order_acquire) && ws) {
    int32_t sleeping = ws->totalSleeping();
    if (sleeping > 0) {
      ssize_t pending = workRemaining_.load(std::memory_order_relaxed);
      ssize_t numT = numThreads_.load(std::memory_order_relaxed);
      ssize_t awake = numT - static_cast<ssize_t>(sleeping);
      if (pending > awake) {
        ws->claimAndWakeOne();
      }
    }
  }
}

DISPENSO_INLINE void ThreadPool::scheduleImplPlaced(
    OnceFunction task,
    moodycamel::ProducerToken* token) {
  // The task always goes to the central queue, where whichever thread is free first (a spinner,
  // the producer, or a helper we wake) takes it. Reserving it for the woken thread (on per-group
  // steal rings, as dispenso once did) made it wait for that thread's futex wake and ramp-up (~10
  // us) even when the producer or a spinner was free sooner, and serialized every link of a task
  // chain behind a wake.
  enqueueToCentralQueue(std::move(task), token);

  // Proactive wake: with few threads searching, claim a wake in a group with sleepers to spare.
  // Deeper backlogs are left to the wake chain (chainWake): waking on queue depth here woke
  // threads that arrived ~10 us later to find the work already taken, spun, and parked again.
  auto* ws = detail::consumeLoad(wakeState_);
  if (enableEpochWaiter_.load(std::memory_order_acquire) && ws) {
    int32_t sleeping = ws->totalSleeping();
    if (sleeping > 0 && searchingThreads(*ws, sleeping) < kSpinnerWakeThreshold) {
      ws->claimAndWakeOne();
    }
  }
}

inline bool ThreadPool::tryExecuteNext() {
  OnceFunction next;
  DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
  bool dequeued = work_.try_dequeue(next);
  DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
  if (dequeued) {
    executeNext(std::move(next));
    return true;
  }
  return false;
}

inline bool ThreadPool::tryExecuteNextFromProducerToken(moodycamel::ProducerToken& token) {
  OnceFunction next;
  if (work_.try_dequeue_from_producer(token, next)) {
    executeNext(std::move(next));
    return true;
  }
  return false;
}

inline bool ThreadPool::tryExecuteNextFromRings(size_t& startRing) {
  OnceFunction task;
  // Acquire pairs with resizeLocked's numRings_.store(release), which is published
  // only after the new rings are fully constructed in the arena. A relaxed load
  // could observe the grown count without the rings' construction being visible,
  // letting us index a not-yet-constructed ring (UB; SIGILL on weak-memory targets
  // like arm64).
  size_t n = numRings_.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    size_t idx = (startRing + i) % n;
    if (rings_[idx].try_pop(task)) {
      startRing = idx;
      executeNext(std::move(task));
      return true;
    }
  }
  startRing = 0;
  return false;
}

inline void ThreadPool::executeNext(OnceFunction next) {
  next();
  workRemaining_.fetch_add(-1, std::memory_order_relaxed);
}

DISPENSO_INLINE bool ThreadPool::tryFindAndExecuteWork(
    Ring& myRing,
    moodycamel::ConsumerToken& ctoken,
    bool& preferRing,
    bool& isWorking,
    bool checkQueue) {
  OnceFunction task;
  if (preferRing) {
    bool fromRing = myRing.try_pop(task);
    if (fromRing) {
      startWork(isWorking, false);
      task();
      return true;
    }
    if (checkQueue && centralQueueNonEmpty_.load(std::memory_order_relaxed)) {
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
      bool got = work_.try_dequeue(ctoken, task);
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
      if (got) {
        preferRing = false;
        startWork(isWorking, true);
        task();
        return true;
      }
      clearQueueHint();
    }
  } else {
    if (checkQueue && centralQueueNonEmpty_.load(std::memory_order_relaxed)) {
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
      bool got = work_.try_dequeue(ctoken, task);
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
      if (got) {
        startWork(isWorking, true);
        task();
        return true;
      }
      clearQueueHint();
    }
    bool fromRing = myRing.try_pop(task);
    if (fromRing) {
      preferRing = true;
      startWork(isWorking, false);
      task();
      return true;
    }
  }

  return false;
}

template <typename Generator>
DISPENSO_INLINE void ThreadPool::scheduleBulkToRingsFastPath(
    size_t count,
    size_t ringCount,
    Generator&& gen,
    moodycamel::ProducerToken* fallbackToken,
    size_t& done) {
#if !defined(DISPENSO_DISABLE_CASCADE_WAKERANGE)
  // Pattern C cascade: wrap each cascade-host thread's task in a lambda
  // that wakes its target group BEFORE running user work. Producer issues
  // one wake-all on the seed group; the woken threads cascade in parallel
  // to all other groups, then run their own user work.
  auto* wsCascade = detail::consumeLoad(wakeState_);
  bool useCascade = enableEpochWaiter_.load(std::memory_order_acquire) && wsCascade &&
      wsCascade->totalSleeping() > 0;
  for (size_t ring = 0; ring < count && ring < ringCount; ++ring) {
    OnceFunction task = gen(ring);
    int32_t target = useCascade
        ? wsCascade->cascadeTargetFor(static_cast<int32_t>(ring), static_cast<int32_t>(count))
        : -1;
    if (target >= 0) {
      OnceFunction wrapped = [wsCascade, target, inner = std::move(task)]() mutable {
        wsCascade->cascadeWake(target);
        inner();
      };
      if (!rings_[ring].try_push(std::move(wrapped))) {
        enqueueToCentralQueue(std::move(wrapped), fallbackToken);
      }
    } else {
      if (!rings_[ring].try_push(std::move(task))) {
        enqueueToCentralQueue(std::move(task), fallbackToken);
      }
    }
    ++done;
  }
#else
  for (size_t ring = 0; ring < count && ring < ringCount; ++ring) {
    OnceFunction task = gen(ring);
    if (!rings_[ring].try_push(std::move(task))) {
      enqueueToCentralQueue(std::move(task), fallbackToken);
    }
    ++done;
  }
#endif
}

template <typename Generator>
DISPENSO_INLINE void ThreadPool::scheduleBulkToRingsBatched(
    size_t count,
    size_t ringCount,
    size_t tasksPerRing,
    Generator&& gen,
    moodycamel::ProducerToken* fallbackToken,
    size_t& done) {
  constexpr size_t kMaxStage = Ring::capacity();
  size_t taskIdx = 0;
  for (size_t ring = 0; ring < ringCount && taskIdx < count; ++ring) {
    size_t blockEnd = std::min(taskIdx + tasksPerRing, count);
    size_t blockSize = blockEnd - taskIdx;

    size_t toStage = std::min(blockSize, kMaxStage);
    OnceFunction staged[kMaxStage];
    for (size_t j = 0; j < toStage; ++j) {
      staged[j] = gen(taskIdx + j);
    }

    size_t pushed = rings_[ring].try_push_batch(staged, toStage);
    done += pushed;

    for (size_t j = pushed; j < toStage; ++j) {
      enqueueToCentralQueue(std::move(staged[j]), fallbackToken);
      ++done;
    }

    for (size_t j = taskIdx + toStage; j < blockEnd; ++j) {
      enqueueToCentralQueue(gen(j), fallbackToken);
      ++done;
    }
    taskIdx += blockSize;
  }
}

template <typename Generator>
void ThreadPool::scheduleBulkToRings(
    size_t count,
    Generator&& gen,
    moodycamel::ProducerToken* fallbackToken,
    size_t* published) {
  if (count == 0) {
    return;
  }
  // count may exceed the rings: the caller chose this path from a ring count a concurrent resize
  // can shrink. The batched path below handles more tasks than rings.

  workRemaining_.fetch_add(static_cast<ssize_t>(count), std::memory_order_release);

  // Acquire: see tryExecuteNextFromRings. Pairs with the release store in
  // resizeLocked so we observe the freshly-constructed rings, not merely the
  // updated count.
  size_t ringCount = numRings_.load(std::memory_order_acquire);
  size_t tasksPerRing = (count + ringCount - 1) / ringCount;

  size_t done = 0;
#if defined(__cpp_exceptions)
  try {
#endif // __cpp_exceptions
    if (tasksPerRing <= 1) {
      scheduleBulkToRingsFastPath(
          count, ringCount, std::forward<Generator>(gen), fallbackToken, done);
    } else {
      scheduleBulkToRingsBatched(
          count, ringCount, tasksPerRing, std::forward<Generator>(gen), fallbackToken, done);
    }
#if defined(__cpp_exceptions)
  } catch (...) {
    workRemaining_.fetch_sub(static_cast<ssize_t>(count - done), std::memory_order_relaxed);
    if (published != nullptr) {
      *published = done;
    }
    wakeForRingBulk(done);
    enqueueFence_.light();
    runIfStranded(std::min(done, ringCount));
    throw;
  }
#endif // __cpp_exceptions
  if (published != nullptr) {
    *published = done;
  }
  wakeForRingBulk(count);
  enqueueFence_.light();
  runIfStranded(std::min(count, ringCount));
}

inline void ThreadPool::wakeForRingBulk(size_t count) {
  if (count == 0) {
    return;
  }
  auto* ws = detail::consumeLoad(wakeState_);
  if (enableEpochWaiter_.load(std::memory_order_acquire) && ws) {
#if !defined(DISPENSO_DISABLE_CASCADE_WAKERANGE)
    ws->cascadeWakeSeed(static_cast<int32_t>(count));
#else
    ws->wakeRange(static_cast<int32_t>(count));
#endif
  }
}

namespace detail {
// Where a BulkGenIter records that the generator threw.
struct BulkGenState {
#if defined(__cpp_exceptions)
  std::exception_ptr error;
  size_t failedAt = 0;
  bool failed = false;
#endif // __cpp_exceptions
};

// Generating iterator for scheduleBulkEnqueue. Produces OnceFunction objects
// on-the-fly during enqueue_bulk, avoiding the need for a staging buffer.
// moodycamel's enqueue_bulk uses single-pass input iterator semantics.
//
// Dereferencing never throws: moodycamel takes its no-rollback path for an element type that is
// nothrow movable (OnceFunction), so a throw from inside enqueue_bulk would leave the queue with
// elements reserved but not made, which consumers then wait on forever, and leak the tasks already
// made. Instead the first throw is recorded and that element and the rest become no-ops, which run
// like any task (so the pool's work count stays exact); scheduleBulkEnqueue rethrows afterwards.
template <typename Generator>
struct BulkGenIter {
  using difference_type = std::ptrdiff_t;
  using value_type = OnceFunction;
  using pointer = OnceFunction*;
  using reference = OnceFunction&;
  using iterator_category = std::input_iterator_tag;

  Generator* gen;
  size_t index;
  BulkGenState* state;
  OnceFunction operator*() {
#if defined(__cpp_exceptions)
    if (DISPENSO_EXPECT(!state->failed, true)) {
      try {
        return (*gen)(index);
      } catch (...) {
        state->error = std::current_exception();
        state->failedAt = index;
        state->failed = true;
      }
    }
    // Stored inline (an empty lambda), so making it allocates nothing and cannot throw.
    return OnceFunction([]() {});
#else
    return (*gen)(index);
#endif // __cpp_exceptions
  }
  BulkGenIter& operator++() {
    ++index;
    return *this;
  }
  BulkGenIter operator++(int) {
    BulkGenIter tmp = *this;
    ++index;
    return tmp;
  }
};
} // namespace detail

template <typename Generator>
void ThreadPool::scheduleBulkEnqueue(
    size_t count,
    Generator&& gen,
    moodycamel::ProducerToken* token,
    size_t* published) {
  detail::BulkGenState genState;
  detail::BulkGenIter<typename std::remove_reference<Generator>::type> it{&gen, 0, &genState};

  // Single atomic update + bulk enqueue
  workRemaining_.fetch_add(static_cast<ssize_t>(count), std::memory_order_release);

  DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
  bool enqueued;
#if defined(__cpp_exceptions)
  try {
#endif // __cpp_exceptions
    // A token whose producer could not be allocated is invalid; enqueueing through it would
    // dereference a null producer.  Checking also tells GCC the producer is non-null, which
    // otherwise reports -Wstringop-overflow on that path inside moodycamel.
    if (token && DISPENSO_EXPECT(token->valid(), true)) {
      enqueued = work_.enqueue_bulk(*token, it, count);
    } else {
      enqueued = work_.enqueue_bulk(it, count);
    }
#if defined(__cpp_exceptions)
  } catch (...) {
    // The queue threw before making any element (BulkGenIter itself never throws), so none of the
    // batch is queued.
    DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
    workRemaining_.fetch_sub(static_cast<ssize_t>(count), std::memory_order_relaxed);
    throw;
  }
#endif // __cpp_exceptions
  DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
  if (DISPENSO_EXPECT(!enqueued, false)) {
    workRemaining_.fetch_sub(static_cast<ssize_t>(count), std::memory_order_relaxed);
#if defined(__cpp_exceptions)
    throw std::bad_alloc();
#else
    std::abort();
#endif
  }
  // Mark queue as possibly-non-empty so spinning workers will try_dequeue.
  setQueueHint();

  // Proactive wake, as for a single task: with few threads searching, claim wakes in groups with
  // sleepers to spare, wherever they are (central-queue work runs on any thread), at most the
  // branch factor of them. Deeper backlogs are left to the wake chain (chainWake), which ramps up
  // through the threads that find work and stops once a woken thread finds none. Waking a sleeper
  // per queued task instead woke nearly every sleeper for each chunk of a large bulk: for short
  // tasks they arrived to an empty queue and parked again, and the producer paid for the wakes
  // (10000 short tasks on 112 threads: ~4200 context switches per call, 2.4x slower).
  auto* ws = detail::consumeLoad(wakeState_);
  if (enableEpochWaiter_.load(std::memory_order_acquire) && ws) {
    int32_t sleeping = ws->totalSleeping();
    if (sleeping > 0 && searchingThreads(*ws, sleeping) < kSpinnerWakeThreshold) {
      int32_t toWake = std::min(
          std::min(static_cast<int32_t>(std::min<size_t>(count, INT32_MAX)), ws->branchFactor()),
          sleeping);
      for (int32_t i = 0; i < toWake; ++i) {
        if (ws->claimAndWakeOne() < 0) {
          break;
        }
      }
    }
  }
  runIfStranded(0);
#if defined(__cpp_exceptions)
  if (DISPENSO_EXPECT(genState.failed, false)) {
    if (published != nullptr) {
      *published += genState.failedAt;
    }
    std::rethrow_exception(genState.error);
  }
#endif // __cpp_exceptions
  if (published != nullptr) {
    *published += count;
  }
}

template <bool kPlaced, typename Generator>
void ThreadPool::scheduleBulkImpl(size_t count, Generator&& gen, size_t* published) {
  if (published != nullptr) {
    *published = 0;
  }
  if (count == 0) {
    return;
  }

  ssize_t numPool = numThreads_.load(std::memory_order_relaxed);
  if (!numPool) {
    for (size_t i = 0; i < count; ++i) {
      gen(i)();
      if (published != nullptr) {
        ++*published;
      }
    }
    return;
  }

  // Process in chunks, interleaving enqueue and inline execution based on load.
  size_t chunkSize = static_cast<size_t>(numPool) + static_cast<size_t>(numPool) / 2;
  size_t i = 0;
  while (i < count) {
    ssize_t curWork = workRemaining_.load(std::memory_order_relaxed);
    ssize_t loadFactor = poolLoadFactor_.load(std::memory_order_relaxed);
    if (curWork > loadFactor) {
      gen(i)();
      ++i;
      if (published != nullptr) {
        ++*published;
      }
    } else {
      ssize_t room = loadFactor - curWork;
      size_t toEnqueue = std::min({count - i, chunkSize, static_cast<size_t>(room)});
      if (toEnqueue == 0) {
        toEnqueue = 1;
      }
      size_t base = i;
      if (kPlaced) {
        workRemaining_.fetch_add(static_cast<ssize_t>(toEnqueue), std::memory_order_release);
        size_t j = 0;
#if defined(__cpp_exceptions)
        try {
#endif // __cpp_exceptions
          for (; j < toEnqueue; ++j) {
            scheduleImplPlaced({gen(base + j)}, nullptr);
          }
#if defined(__cpp_exceptions)
        } catch (...) {
          workRemaining_.fetch_sub(static_cast<ssize_t>(toEnqueue - j), std::memory_order_relaxed);
          if (published != nullptr) {
            *published += j;
          }
          throw;
        }
#endif // __cpp_exceptions
        if (published != nullptr) {
          *published += toEnqueue;
        }
      } else {
        scheduleBulkEnqueue(
            toEnqueue, [&gen, base](size_t j) { return gen(base + j); }, nullptr, published);
      }
      i += toEnqueue;
    }
  }
}

template <typename Generator>
void ThreadPool::scheduleBulk(size_t count, Generator&& gen) {
  scheduleBulkImpl<false>(count, std::forward<Generator>(gen));
}

template <typename Generator>
void ThreadPool::scheduleBulkPlaced(size_t count, Generator&& gen) {
  scheduleBulkImpl<true>(count, std::forward<Generator>(gen));
}

} // namespace dispenso
