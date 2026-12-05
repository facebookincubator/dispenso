/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "task_set.h"

#include <algorithm>
#include <cstdio>
#include <new>

#include <dispenso/detail/isolated_memory.h>
#include <dispenso/detail/thread_state.h>
#include <dispenso/detail/timestamp.h>
#include <dispenso/detail/weyl_probe.h>

namespace dispenso {

namespace detail {
namespace {
// Where the counters sit in their isolation block: mid-block rather than at its start, since the
// pool's other block-aligned data (job entries, region records) starts at offset 0, which maps to
// the same L1 set in every block.
constexpr size_t kCounterOffset = kIsolationBytes / 2;
static_assert(
    kCounterOffset + sizeof(TaskSetCounters) <= kIsolationBytes,
    "counters must fit in their block past the offset");

// Each thread reuses the blocks it released itself first: warm in its cache and on its NUMA node,
// as counters inline in a set on its stack would be. Other blocks come from and go to
// allocIsolated's central cache, as do the blocks a thread still holds when it exits.
} // namespace
struct ThreadCounterPages {
  static constexpr size_t kPages = 2;
  TaskSetCounters* pages[kPages] = {};
  ~ThreadCounterPages();
};
namespace {

// Once the thread's cache is destroyed (thread exit), later task sets on this thread go to
// allocIsolated directly.
ThreadCounterPages* threadCounterPages() {
  ThreadState& s = threadState();
  if (s.counterPages == nullptr && !s.counterPagesGone) {
    static thread_local ThreadCounterPages holder;
    s.counterPages = &holder;
  }
  return s.counterPages;
}

void freeCounterPage(TaskSetCounters* counters) {
  freeIsolated(IsolatedSpan{reinterpret_cast<char*>(counters) - kCounterOffset, 1});
}

} // namespace

ThreadCounterPages::~ThreadCounterPages() {
  for (TaskSetCounters*& c : pages) {
    if (c != nullptr) {
      freeCounterPage(c);
      c = nullptr;
    }
  }
  ThreadState& s = threadState();
  s.counterPages = nullptr;
  s.counterPagesGone = true;
}

TaskSetCounters* acquireTaskSetCounters() {
  if (ThreadCounterPages* mine = threadCounterPages()) {
    for (TaskSetCounters*& c : mine->pages) {
      if (c != nullptr) {
        TaskSetCounters* page = c;
        c = nullptr;
        return new (page) TaskSetCounters();
      }
    }
  }
  char* block = static_cast<char*>(allocIsolated(1).data);
  return new (block + kCounterOffset) TaskSetCounters();
}

void releaseTaskSetCounters(TaskSetCounters* counters) {
  counters->~TaskSetCounters();
  if (ThreadCounterPages* mine = threadCounterPages()) {
    for (TaskSetCounters*& c : mine->pages) {
      if (c == nullptr) {
        c = counters;
        return;
      }
    }
  }
  freeCounterPage(counters);
}

ThreadTaskStack& threadTaskStackImpl() {
  return threadState().taskStack;
}

void pushThreadTaskSet(TaskSetBase* t) {
  threadState().taskStack.push(t);
}
void popThreadTaskSet() {
  ThreadTaskStack& stack = threadState().taskStack;
#ifndef NDEBUG
  if (stack.size <= 0) {
    fprintf(stderr, "TaskSet parent stack index is invalid when popping: %d\n", stack.size);
    std::abort();
  }
#endif // NDEBUG
  --stack.size;
}
} // namespace detail

TaskSetBase* parentTaskSet() {
  // Past kMaxSize the innermost set is not recorded. Report no parent rather than an older entry:
  // the stack records what this thread is running, which past a wait need not be an ancestor, so
  // an older entry could cascade cancellation from an unrelated set.
  return detail::threadState().taskStack.top();
}

void TaskSetBase::trySetCurrentException(std::exception_ptr e) {
#if defined(__cpp_exceptions)
  // `e` is captured by the caller, at its own catch site, rather than by
  // calling std::current_exception() here. This function is compiled into the
  // dispenso library; every caller's catch block is header code compiled into
  // the caller's module. Under clang on Windows, std::current_exception()
  // called from a DLL for an exception thrown in the executable returns null,
  // so capturing here silently dropped the exception and left a null
  // exception_ptr behind. Nothing reported it; the failure surfaced much later,
  // as a std::bad_exception out of wait().
  auto status = kUnset;
  if (guardException_.compare_exchange_strong(status, kSetting, std::memory_order_acq_rel)) {
    exception_ = std::move(e);
    guardException_.store(kSet, std::memory_order_release);
    canceled_.store(true, std::memory_order_release);
  }
#else
  // Nothing can throw, so nothing is ever captured. The parameter stays in the
  // signature so the header's call sites need no second spelling.
  (void)e;
#endif // __cpp_exceptions
}

inline bool TaskSetBase::testAndResetException() {
  // Every task has finished: the set is reset for what is scheduled next, whether we return or
  // rethrow a task's exception (see takeCanceled).
  const bool wasCanceled = takeCanceled();
#if defined(__cpp_exceptions)
  if (guardException_.load(std::memory_order_acquire) == kSet) {
    auto exception = std::move(exception_);
    guardException_.store(kUnset, std::memory_order_release);
    // A null pointer here means a task threw but the exception could not be
    // captured. Rethrowing null is undefined behaviour -- in practice the MSVC
    // runtime turns it into a std::bad_exception, which is what an earlier
    // version of this code produced and which tells the caller nothing. The
    // set was cancelled, so report that instead of inventing an exception.
    if (exception) {
      std::rethrow_exception(exception);
    }
  }
#endif // __cpp_exceptions
  return wasCanceled;
}

namespace {
// Per-thread victim sequence for the shared job's thieves and waiters.
detail::WeylProbe& sharedProbe(int32_t ring) {
  detail::WeylProbe& probe = detail::threadState().probe;
  if (probe.state == 0) {
    probe = detail::WeylProbe(static_cast<uint32_t>(ring + 2)); // distinct start per thread
  }
  return probe;
}
} // namespace

namespace detail {
namespace {
// This thread's record in ws, or numRecords off the pool.
size_t recordOf(ThreadPool& pool, const WsJob* ws) {
  const int32_t ring = PerPoolPerThreadInfo::ringIndex(&pool);
  return ring >= 0 && static_cast<size_t>(ring) < ws->numRecords ? static_cast<size_t>(ring)
                                                                 : ws->numRecords;
}

// Stop conditions for the loops below, checked before each task is taken.
struct NeverStop {
  bool operator()() const {
    return false;
  }
};
// Ticks of detail::timestamp in kIdleBudgetNs; 0 without a usable timestamp.
uint64_t idleBudgetTicks() {
#if defined(DISPENSO_HAS_TIMESTAMP)
  constexpr double kIdleBudgetNs = 100000.0;
  static const uint64_t ticks = static_cast<uint64_t>(kIdleBudgetNs * timestampTicksPerNs());
  return ticks;
#else
  return 0;
#endif // DISPENSO_HAS_TIMESTAMP
}

// An idle thread's run in the shared job: once it has run minRun() tasks or taken kIdleBudgetNs,
// whichever comes first, it stops as soon as the pool's central queue has work, and after kMaxRun
// tasks in any case so fork-join jobs are looked at too. The count keeps runs of tiny tasks
// together (8 cost nested_pool 1.2-1.4x at 56 threads, 16-64 were within noise of each other);
// the time bounds the wait of a task queued behind long ones (24 ms behind 1 ms tasks with a
// count of 24 alone, 1 ms with both; without a timestamp the count is 24). The clock is read after
// the 1st, 2nd, 4th, 8th and 16th task and every 8th after that, so a queued task waits for one
// shared task if that alone outlasts the budget, else for about the budget plus up to 8 tasks, and
// never for more than minRun() (ran counts attempts to take a task, so these counts can be off by
// one or two). The hint is read only once the count or the budget is reached (then before each
// further task): its line is written by every enqueue, and reading it before every task from the
// first cost nested_pool 1.4-1.9x.
struct StopForQueue {
  // With a clock; without one (no timestamp, or one whose calibration failed) only the count
  // bounds the wait, so it is smaller.
  static constexpr int kMinRunTimed = 64;
  static constexpr int kMinRunUntimed = 24;
  static int minRun() {
    static const int n = idleBudgetTicks() != 0 ? kMinRunTimed : kMinRunUntimed;
    return n;
  }
  static constexpr int kMaxRun = 256;
  explicit StopForQueue(const ThreadPool& p) : pool(p), minRunHere(minRun()) {}
  const ThreadPool& pool;
  const int minRunHere;
  int ran = 0;
  bool spent = false;
  uint64_t start = 0;
  // Whether the run has taken kIdleBudgetNs: read after the 1st, 2nd, 4th, 8th and 16th task, then
  // every 8th; once true it stays true.
  bool overBudget() {
#if defined(DISPENSO_HAS_TIMESTAMP)
    if (!spent && (ran < 16 ? (ran & (ran - 1)) == 0 : (ran & 7) == 0)) {
      const uint64_t budget = idleBudgetTicks();
      spent = budget != 0 && timestampRelaxed() - start >= budget;
    }
    return spent;
#else
    return false;
#endif // DISPENSO_HAS_TIMESTAMP
  }
  bool operator()() {
    if (ran == kMaxRun) {
      return true;
    }
    if (ran == 0) {
#if defined(DISPENSO_HAS_TIMESTAMP)
      start = timestampRelaxed();
#endif // DISPENSO_HAS_TIMESTAMP
    } else if ((ran >= minRunHere || overBudget()) && ForkJoinAccess::centralQueueHint(pool)) {
      return true;
    }
    ++ran;
    return false;
  }
};
struct StopWhen {
  bool (*done)(const void*);
  const void* ctx;
  bool operator()() const {
    return done != nullptr && done(ctx);
  }
};

// Runs what this thread's deque holds above `floor`, newest first, until stop() says to.
template <typename Stop = NeverStop>
bool popAndRun(WsJob* ws, size_t own, int64_t floor, Stop&& stop = Stop()) {
  bool ran = false;
  if (own < ws->numRecords) {
    while (!stop()) {
      WsTask* t = ws->popOwnAbove(own, floor);
      if (t == nullptr) {
        break;
      }
      t->runAndFree(t);
      ran = true;
    }
  }
  return ran;
}

// Steals from other threads' deques, a few probes per try from a per-thread start, until a try
// finds nothing (or once, with full scans). Never this thread's own deque.
template <typename Stop = NeverStop>
bool stealAndRun(WsJob* ws, size_t own, size_t minSize, size_t probes, Stop&& stop = Stop()) {
  WeylProbe& probe = sharedProbe(static_cast<int32_t>(own));
  bool ran = false;
  bool moreLeft;
  while (!stop()) {
    WsTask* t = ws->steal(probe.next(ws->numRecords), moreLeft, minSize, probes, own);
    if (t == nullptr) {
      break;
    }
    t->runAndFree(t);
    ran = true;
  }
  return ran;
}
} // namespace

int64_t wsBottom(ThreadPool& pool, WsJob* ws) {
  const size_t own = recordOf(pool, ws);
  return own < ws->numRecords ? ws->record(own).deque.bottomIndex() : INT64_MAX;
}

void wsDrainShared(ThreadPool& pool, WsJob* ws, int64_t mark) {
  popAndRun(ws, recordOf(pool, ws), mark);
}

// This thread's pop floor in the shared job.
int64_t& wsPopFloor() {
  return threadState().popFloor;
}

void wsNoteSharedPush(ThreadPool& pool, WsJob* ws) {
  // Pairs with the fence in wsIdleShared: either it sees our push in its rescan, or we see the
  // hint it cleared and set it again.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (!ws->hint.load(std::memory_order_relaxed)) {
    ws->hint.store(true, std::memory_order_relaxed);
    ForkJoinAccess::wakeOneSleeper(pool);
  }
}

bool wsHelpShared(
    ThreadPool& pool,
    WsJob* ws,
    size_t minSize,
    bool (*done)(const void*),
    const void* doneCtx) {
  if (ws == nullptr) {
    return false;
  }
  const size_t own = recordOf(pool, ws);
  const StopWhen stop{done, doneCtx};
  bool ran = popAndRun(ws, own, threadState().popFloor, stop);
  constexpr size_t kProbes = 16;
  ran |= stealAndRun(ws, own, minSize, kProbes, stop);
  return ran;
}

// Runs a bounded batch per call (see StopForQueue): the caller goes back to its loop between
// batches, so the pool's queue and fork-join jobs are still looked at. Draining here instead let
// a steady stream of pushes keep every idle thread in this job while a task queued on the pool
// waited (84 ms behind 200 us tasks on 3 threads, against none before the shared job).
bool wsIdleShared(ThreadPool& pool, WsJob* ws, bool atTopLevel) {
  const size_t own = recordOf(pool, ws);
  StopForQueue stop(pool);
  if (atTopLevel && popAndRun(ws, own, INT64_MIN, stop)) {
    return true;
  }
  if (!ws->hint.load(std::memory_order_relaxed)) {
    return false;
  }
  constexpr size_t kProbes = 16;
  if (stealAndRun(ws, own, 1, kProbes, stop)) {
    return true;
  }
  // Nothing found by probing: clear the hint only once a full scan, after the clear, finds every
  // deque empty. Pairs with the fence in wsNoteSharedPush: a push we miss sets the hint again.
  ws->hint.store(false, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (ws->anyWork()) {
    ws->hint.store(true, std::memory_order_relaxed);
    return stealAndRun(ws, own, 1, ~size_t{0}, stop);
  }
  return false;
}

void wsMopUp(WsJob* ws) {
  bool moreLeft;
  while (WsTask* t = ws->steal(0, moreLeft)) {
    t->runAndFree(t);
  }
}
} // namespace detail

void ConcurrentTaskSet::armToken(detail::WsJob* ws) {
  ws->tokens.fetch_add(1, std::memory_order_relaxed);
#if defined(__cpp_exceptions)
  try {
#endif // __cpp_exceptions
    publishTask<false>(
        [this, ws]() { runToken(ws); },
        [this](auto&& task) { pool_.schedulePlaced(std::move(task), ForceQueuingTag()); });
#if defined(__cpp_exceptions)
  } catch (...) {
    // A token only invites idle threads: the pushes it was for still run (on their thread, or
    // through the set's waiter), and the push that armed it has already been counted and
    // published, so the schedule must not throw. Uncount the token so later pushes arm again.
    ws->tokens.fetch_sub(1, std::memory_order_relaxed);
  }
#endif // __cpp_exceptions
}

void ConcurrentTaskSet::runToken(detail::WsJob* ws) {
  // No longer queued. Pairs with the fence after a push (see spawnLocal): either the pusher sees
  // no token queued and arms one, or our scans below see its push.
  ws->tokens.fetch_sub(1, std::memory_order_seq_cst);
  const int32_t ring = detail::PerPoolPerThreadInfo::ringIndex(&pool_);
  // Spread thieves: start each scan past this thread's own deque.
  const size_t next = static_cast<size_t>(ring) + 1;
  const size_t from = ring >= 0 && next < ws->numRecords ? next : size_t{0};
  // Off the pool (a waiter took this token from the queue), leave a deque's last task to its owner,
  // which runs it next: stealing it moved a chain off its thread one task at a time. The set's
  // waiter takes it once it stops moving (see waitSlow).
  const size_t minSize = ring >= 0 ? size_t{1} : size_t{2};
  for (;;) {
    bool moreLeft = false;
    detail::WsTask* t = ws->steal(from, moreLeft, minSize);
    if (t == nullptr) {
      break;
    }
    // Work left behind: bring in another thief, so thieves double while the work lasts (each
    // successful thief invites one more). Capped so a burst cannot flood the queue with tokens.
    if (moreLeft &&
        ws->tokens.load(std::memory_order_relaxed) < static_cast<int32_t>(ws->numRecords / 2 + 1)) {
      armToken(ws);
    }
    t->runAndFree(t);
  }
}

bool ConcurrentTaskSet::helpFromDeques(size_t minSize) {
  detail::WsJob* ws = ws_.load(std::memory_order_acquire);
  if (ws == nullptr) {
    return false;
  }
  bool ran = false;
  const int32_t ring = detail::PerPoolPerThreadInfo::ringIndex(&pool_);
  if (ring >= 0 && static_cast<size_t>(ring) < ws->numRecords) {
    while (detail::WsTask* t = ws->popOwn(static_cast<size_t>(ring))) {
      t->runAndFree(t);
      ran = true;
    }
  }
  bool moreLeft;
  while (detail::WsTask* t = ws->steal(0, moreLeft, minSize)) {
    t->runAndFree(t);
    ran = true;
  }
  return ran;
}

bool ConcurrentTaskSet::waitSlow() {
  // Steal work until our set is unblocked.  Note that this is not the
  // fastest possible way to unblock the current set, but it will alleviate
  // deadlock, and should provide decent throughput for all waiters.

  // The deadlock scenario mentioned goes as follows:  N threads in the
  // ThreadPool.  Each thread is running code that is using TaskSets.  No
  // progress could be made without stealing.

  // Work may be in the central queue or in per-thread rings (via proactive
  // wake). Drain each source fully before switching to avoid oscillation.
  size_t startRing = 0;
  // Rounds with nothing to run back off (up to 4 << 6 pauses before each yield), so a waiter
  // polling the counts and deques does not pull their lines from the threads writing them.
  constexpr int kBackoff = 4;
  int idle = 0;
  int64_t lastPushed = -1;
  while (outstandingAll()) {
    // Tasks pushed onto the set's deques. Off the pool, leave a deque's last task to its owner (it
    // runs it next) while its thread keeps pushing; take it once nothing was pushed since our last
    // look (the owner is busy or blocked).
    size_t minSize = 1;
    if (detail::PerPoolPerThreadInfo::ringIndex(&pool_) < 0) {
      if (detail::WsJob* ws = ws_.load(std::memory_order_acquire)) {
        const int64_t pushedNow = ws->sumPushed();
        minSize = pushedNow != lastPushed ? 2 : 1;
        lastPushed = pushedNow;
      }
    }
    bool ran = helpFromDeques(minSize);
    // Drain the central queue, then the rings (work may have been pushed via proactive wake).
    // Recheck after every task: once our set is done, stop. These hold other work too, and a task
    // run here after our work is done can only delay us, or deadlock if it waits for whatever
    // waits on us (see docs/blocking_and_deadlock.md).
    while (anyOutstanding() && pool_.tryExecuteNext()) {
      ran = true;
    }
    while (anyOutstanding() && pool_.tryExecuteNextFromRings(startRing)) {
      ran = true;
    }
    idle = ran ? 0 : idle + 1;
    // If neither had work, yield and retry
    if (outstandingAll()) {
      for (int i = 0, n = kBackoff << std::min(idle, 6); i < n; ++i) {
        cpuRelax();
      }
      std::this_thread::yield();
    }
  }

  return testAndResetException();
}

bool ConcurrentTaskSet::tryWait(size_t maxToExecute) {
  size_t startRing = 0;
  while (outstandingAll() && maxToExecute) {
    detail::WsJob* ws = ws_.load(std::memory_order_acquire);
    bool moreLeft;
    if (detail::WsTask* t = ws != nullptr ? ws->steal(0, moreLeft) : nullptr) {
      t->runAndFree(t);
      --maxToExecute;
    } else if (pool_.tryExecuteNext()) {
      --maxToExecute;
    } else if (pool_.tryExecuteNextFromRings(startRing)) {
      --maxToExecute;
    } else {
      break;
    }
  }

  // Must check completion prior to checking exceptions, otherwise there could be a case where
  // exceptions are checked, then an exception is propagated, and then we return whether all items
  // have been completed, thus dropping the exception.
  if (outstandingAll()) {
    return false;
  }

  return !testAndResetException();
}

moodycamel::ProducerToken TaskSet::makeToken(moodycamel::ConcurrentQueue<OnceFunction>& pool) {
  return moodycamel::ProducerToken(pool);
}

bool TaskSet::waitSlow() {
  // Steal work until our set is unblocked.
  // The deadlock scenario mentioned goes as follows:  N threads in the
  // ThreadPool.  Each thread is running code that is using TaskSets.  No
  // progress could be made without stealing.

  // First drain our own producer token (work we enqueued), if we ever enqueued any.
  if (hasToken_) {
    while (pool_.tryExecuteNextFromProducerToken(token())) {
    }
  }

  // Then drain central queue, rings, repeat until done.
  size_t startRing = 0;
  // This set's tasks may be in the pool's shared job. While we wait, this
  // thread pops its deque only down to the set's first push: tasks below it belong to the sets
  // enclosing this one, and running them here would nest their work inside our wait.
  int64_t& floor = detail::wsPopFloor();
  const int64_t savedFloor = floor;
  if (wsMark_ != kNoMark) {
    floor = detail::PerPoolPerThreadInfo::ringIndex(&pool_) == wsMarkRing_ ? wsMark_ : INT64_MAX;
    floor = std::max(floor, savedFloor);
  }
  // Rounds that find nothing back off (up to 4 << 6 pauses before each yield), so a
  // waiter whose remaining tasks run elsewhere does not keep pulling other threads' deque lines
  // (as ConcurrentTaskSet::waitSlow).
  constexpr int kBackoff = 4;
  int idle = 0;
  while (outstanding()) {
    bool ran = false;
    if (detail::WsJob* ws = pool_.sharedWs_.load(std::memory_order_acquire)) {
      // Stops once the set is done, like the loops below.
      ran = detail::wsHelpShared(
          pool_,
          ws,
          1,
          [](const void* set) { return !static_cast<const TaskSet*>(set)->outstanding(); },
          this);
    }
    // Recheck after every task, as ConcurrentTaskSet::waitSlow does.
    while (outstanding() && pool_.tryExecuteNext()) {
      ran = true;
    }
    while (outstanding() && pool_.tryExecuteNextFromRings(startRing)) {
      ran = true;
    }
    if (outstanding()) {
      idle = ran ? 0 : idle + 1;
      for (int i = 0, n = kBackoff << std::min(idle, 6); i < n; ++i) {
        cpuRelax();
      }
      std::this_thread::yield();
    }
  }
  floor = savedFloor;
  wsMark_ = kNoMark;

  return testAndResetException();
}

bool TaskSet::tryWait(size_t maxToExecute) {
  ssize_t maxToExe = static_cast<ssize_t>(maxToExecute);
  while (outstanding() && maxToExe) {
    if (hasToken_ && pool_.tryExecuteNextFromProducerToken(token())) {
      --maxToExe;
    } else {
      break;
    }
  }

  // Must check completion prior to checking exceptions, otherwise there could be a case where
  // exceptions are checked, then an exception is propagated, and then we return whether all items
  // have been completed, thus dropping the exception.

  // This set's tasks in its owner's deque, newest first and no lower than its first push (as
  // in waitSlow); only the owner thread can pop them.
  if (wsMark_ != kNoMark && maxToExe &&
      detail::PerPoolPerThreadInfo::ringIndex(&pool_) == wsMarkRing_) {
    if (detail::WsJob* ws = pool_.sharedWs_.load(std::memory_order_acquire)) {
      const size_t own = static_cast<size_t>(wsMarkRing_);
      int64_t& floor = detail::wsPopFloor();
      const int64_t savedFloor = floor;
      floor = std::max(wsMark_, savedFloor);
      while (own < ws->numRecords && outstanding() && maxToExe) {
        detail::WsTask* t = ws->popOwnAbove(own, floor);
        if (t == nullptr) {
          break;
        }
        t->runAndFree(t);
        --maxToExe;
      }
      floor = savedFloor;
    }
  }

  size_t startRing = 0;
  while (outstanding() && maxToExe) {
    if (pool_.tryExecuteNext()) {
      --maxToExe;
    } else if (pool_.tryExecuteNextFromRings(startRing)) {
      --maxToExe;
    } else {
      break;
    }
  }

  if (outstanding()) {
    return false;
  }

  wsMark_ = kNoMark;
  return !testAndResetException();
}

} // namespace dispenso
