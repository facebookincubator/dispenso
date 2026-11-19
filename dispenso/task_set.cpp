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

#include <dispenso/detail/mapped_pages.h>
#include <dispenso/detail/weyl_probe.h>

namespace dispenso {

namespace detail {
namespace {
DISPENSO_THREAD_LOCAL ThreadTaskStack g_taskStack;
} // namespace

namespace {
// Where the counters sit in their page: mid-page rather than at its start, since the pool's other
// page-aligned data (job slots, region records) starts at offset 0, which maps to the same L1 set
// on every page.
size_t counterOffset() {
  return MappedPages::pageSize() / 2;
}

// Each thread reuses the pages it released itself first: warm in its cache and on its NUMA node,
// as counters inline in a set on its stack would be. Other pages come from and go to allocPages'
// central cache, as do the pages a thread still holds when it exits.
struct ThreadCounterPages {
  static constexpr size_t kPages = 2;
  TaskSetCounters* pages[kPages] = {};
  ~ThreadCounterPages();
};
DISPENSO_THREAD_LOCAL ThreadCounterPages* g_threadPages = nullptr;
// Set once the thread's cache is destroyed (thread exit): later task sets on this thread go to
// allocPages directly.
DISPENSO_THREAD_LOCAL bool g_threadPagesGone = false;

ThreadCounterPages* threadCounterPages() {
  if (g_threadPages == nullptr && !g_threadPagesGone) {
    static thread_local ThreadCounterPages holder;
    g_threadPages = &holder;
  }
  return g_threadPages;
}

void freeCounterPage(TaskSetCounters* counters) {
  freePages(PageSpan{reinterpret_cast<char*>(counters) - counterOffset(), 1});
}

ThreadCounterPages::~ThreadCounterPages() {
  for (TaskSetCounters*& c : pages) {
    if (c != nullptr) {
      freeCounterPage(c);
      c = nullptr;
    }
  }
  g_threadPages = nullptr;
  g_threadPagesGone = true;
}
} // namespace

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
  static_assert(sizeof(TaskSetCounters) <= 2048, "counters must fit in half of the smallest page");
  char* page = static_cast<char*>(allocPages(1).data);
  return new (page + counterOffset()) TaskSetCounters();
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
  return g_taskStack;
}

void pushThreadTaskSet(TaskSetBase* t) {
  g_taskStack.push(t);
}
void popThreadTaskSet() {
#ifndef NDEBUG
  if (g_taskStack.size <= 0) {
    fprintf(stderr, "TaskSet parent stack index is invalid when popping: %d\n", g_taskStack.size);
    std::abort();
  }
#endif // NDEBUG
  --g_taskStack.size;
}
} // namespace detail

TaskSetBase* parentTaskSet() {
  // Past kMaxSize the innermost set is not recorded. Report no parent rather than an older entry:
  // the stack records what this thread is running, which past a wait need not be an ancestor, so
  // an older entry could cascade cancellation from an unrelated set.
  return detail::g_taskStack.top();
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
// The set whose own deque this thread is draining (a task run from the drain drains nothing more
// of the same set; the outer loop does).
DISPENSO_THREAD_LOCAL const ConcurrentTaskSet* g_drainingSet = nullptr;
// This thread's pop floor in the shared job (see wsPopFloor).
DISPENSO_THREAD_LOCAL int64_t g_popFloor = INT64_MIN;
// Per-thread victim sequence for the shared job's thieves and waiters.
DISPENSO_THREAD_LOCAL detail::WeylProbe g_probe;
detail::WeylProbe& sharedProbe(int32_t ring) {
  if (g_probe.state == 0) {
    g_probe = detail::WeylProbe(static_cast<uint32_t>(ring + 2)); // distinct start per thread
  }
  return g_probe;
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

// Runs what this thread's deque holds above `floor`, newest first.
bool popAndRun(WsJob* ws, size_t own, int64_t floor) {
  bool ran = false;
  if (own < ws->numRecords) {
    while (WsTask* t = ws->popOwnAbove(own, floor)) {
      t->runAndFree(t);
      ran = true;
    }
  }
  return ran;
}

// Steals from other threads' deques, a few probes per try from a per-thread start, until a try
// finds nothing (or once, with full scans). Never this thread's own deque.
bool stealAndRun(WsJob* ws, size_t own, size_t minSize, size_t probes) {
  WeylProbe& probe = sharedProbe(static_cast<int32_t>(own));
  bool ran = false;
  bool moreLeft;
  while (WsTask* t = ws->steal(probe.next(ws->numRecords), moreLeft, minSize, probes, own)) {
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

int64_t& wsPopFloor() {
  return g_popFloor;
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

bool wsHelpShared(ThreadPool& pool, WsJob* ws, size_t minSize) {
  if (ws == nullptr) {
    return false;
  }
  const size_t own = recordOf(pool, ws);
  bool ran = popAndRun(ws, own, g_popFloor);
  constexpr size_t kProbes = 16;
  ran |= stealAndRun(ws, own, minSize, kProbes);
  return ran;
}

bool wsIdleShared(ThreadPool& pool, WsJob* ws, bool atTopLevel) {
  const size_t own = recordOf(pool, ws);
  if (atTopLevel && popAndRun(ws, own, INT64_MIN)) {
    return true;
  }
  if (!ws->hint.load(std::memory_order_relaxed)) {
    return false;
  }
  constexpr size_t kProbes = 16;
  if (stealAndRun(ws, own, 1, kProbes)) {
    return true;
  }
  // Nothing found by probing: clear the hint only once a full scan, after the clear, finds every
  // deque empty. Pairs with the fence in wsNoteSharedPush: a push we miss sets the hint again.
  ws->hint.store(false, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (ws->anyWork()) {
    ws->hint.store(true, std::memory_order_relaxed);
    return stealAndRun(ws, own, 1, ~size_t{0});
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

void ConcurrentTaskSet::drainOwn() {
  if (g_drainingSet == this) {
    return;
  }
  detail::WsJob* ws = ws_.load(std::memory_order_acquire);
  const int32_t ring = detail::PerPoolPerThreadInfo::ringIndex(&pool_);
  if (ws == nullptr || ring < 0 || static_cast<size_t>(ring) >= ws->numRecords) {
    return;
  }
  const ConcurrentTaskSet* saved = g_drainingSet;
  g_drainingSet = this;
  while (detail::WsTask* t = ws->popOwn(static_cast<size_t>(ring))) {
    t->runAndFree(t);
  }
  g_drainingSet = saved;
}

void ConcurrentTaskSet::armToken(detail::WsJob* ws) {
  ws->tokens.fetch_add(1, std::memory_order_relaxed);
  pool_.schedulePlaced(packageTask<false>([this, ws]() { runToken(ws); }), ForceQueuingTag());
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
    // Drain central queue
    while (pool_.tryExecuteNext()) {
      ran = true;
    }
    // Drain rings — work may have been pushed via proactive wake
    while (pool_.tryExecuteNextFromRings(startRing)) {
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
      ran = detail::wsHelpShared(pool_, ws, 1);
    }
    while (pool_.tryExecuteNext()) {
      ran = true;
    }
    while (pool_.tryExecuteNextFromRings(startRing)) {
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
