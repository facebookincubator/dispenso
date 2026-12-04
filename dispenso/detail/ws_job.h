/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A ConcurrentTaskSet's work-stealing job. Not a public header.
//
// A pool thread scheduling into a ConcurrentTaskSet pushes the task onto its own deque in the
// set's job (one Chase-Lev deque per pool thread, keyed by its ring), or runs it inline once
// kSpawnLimit of its pushes are still waiting there (a bound in the spirit of lazy binary
// splitting, Tzannes et al., PPoPP 2010: spawn while thieves keep up). A task of the set, when its
// body returns, runs what its thread pushed, newest first (work-first, as in Cilk-5: Frigo,
// Leiserson and Randall, PLDI 1998; the deques are Chase-Lev deques: Chase and Lev, SPAA 2005).
// Other threads find the work through steal tokens: ordinary tasks of the set, scheduled on the
// pool's queue by pushes (while few are queued) and by thieves that leave work behind, so thieves
// multiply while the work lasts; a token steals from the deques until it finds nothing and leaves.
// Tokens are the set's own tasks, so wait() covers them, and nothing can reach the job once the set
// has waited.
//
// Counting: each record counts the tasks its thread pushed and the tasks its thread finished,
// each written only by that thread, so neither a push nor a finish takes a read-modify-write on a
// line other threads write; the set's waiter sums them (see ConcurrentTaskSet::outstandingAll).
// See docs/development/proposals/work_stealing_jobs.md.
//
// TaskSet uses one job per pool instead (ThreadPool::sharedWsJob), shared by every TaskSet on it:
// a TaskSet is cheap to make and has one owner thread, so it gets no job of its own. Its tasks
// count in the set (pushed by the owner, finished with a plain store on the owner's thread and an
// atomic add elsewhere); a set's wait pops its owner's deque only down to the set's first push, so
// it never runs work of the sets enclosing it, and a task's drain runs only what that task pushed.
// Idle pool threads find the work through the job's hint rather than tokens (see WsJob::hint).
//
// Memory: one block from the job descriptor cache (jd_cache.h): the header on a page of its own,
// then from a page boundary the records, kDestructiveInterferenceSize apart.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>

#include <dispenso/chase_lev_deque.h>
#include <dispenso/detail/jd_cache.h>
#include <dispenso/detail/mapped_pages.h>
#include <dispenso/platform.h>
#include <dispenso/small_buffer_allocator.h>

namespace dispenso {
class ThreadPool;
namespace detail {

struct WsJob;
// TaskSet's pool-wide work-stealing job (ThreadPool::sharedWsJob): helpers in task_set.cpp.
// The calling thread's deque position in the shared job (INT64_MAX off the pool: nothing to pop).
DISPENSO_DLL_ACCESS int64_t wsBottom(ThreadPool& pool, WsJob* ws);
// Runs what this thread pushed onto its deque since position `mark` (wsBottom when a task
// started), newest first: exactly that task's pushes, never older work below them.
DISPENSO_DLL_ACCESS void wsDrainShared(ThreadPool& pool, WsJob* ws, int64_t mark);
// For waiters: runs this thread's deque down to its pop floor, then steals from other threads'
// deques (never its own: its oldest entries belong to the sets enclosing the wait) with a few
// probes per try, until nothing is found. Deques holding fewer than minSize tasks are left to
// their owners. Stops early once done(doneCtx) returns true (checked before each task; a null
// done never stops). Returns whether it ran anything.
DISPENSO_DLL_ACCESS bool wsHelpShared(
    ThreadPool& pool,
    WsJob* ws,
    size_t minSize,
    bool (*done)(const void*) = nullptr,
    const void* doneCtx = nullptr);
// For idle pool threads: while the job's hint is set, runs a bounded batch of tasks found as
// wsHelpShared does (fewer once the pool's central queue has work); when none is found,
// clears the hint exactly (see WsJob::hint). Returns whether it ran a task.
// atTopLevel: the caller runs no task (a pool thread back in its loop), so it may pop its own
// deque too, which a waiter inside a task must not (its oldest entries enclose the wait).
DISPENSO_DLL_ACCESS bool wsIdleShared(ThreadPool& pool, WsJob* ws, bool atTopLevel = false);
// Steals and runs every task left in the job's deques; for a pool stopping or resizing, once its
// threads have stopped.
DISPENSO_DLL_ACCESS void wsMopUp(WsJob* ws);
// After a push onto the shared job: sets its hint if clear and wakes one sleeping pool thread.
DISPENSO_DLL_ACCESS void wsNoteSharedPush(ThreadPool& pool, WsJob* ws);
// This thread's pop floor in the shared job: pops of its own deque (waits, drains) stop at this
// deque position. A waiting TaskSet raises it to the position its first push wrote, so a nested
// wait never runs tasks of the sets enclosing it. INT64_MIN: no floor.
DISPENSO_DLL_ACCESS int64_t& wsPopFloor();

// A task in a deque: a packaged task of the set, allocated from the small-buffer caches.
struct WsTask {
  void (*runAndFree)(WsTask*);
};

template <typename F>
struct WsTaskOf : WsTask {
  F f;
  explicit WsTaskOf(F&& fn) : WsTask{&run}, f(std::move(fn)) {}

  static constexpr size_t block() {
    return sizeof(WsTaskOf) <= 64 ? 64 : (sizeof(WsTaskOf) <= 128 ? 128 : 256);
  }
  static WsTask* make(F&& fn) {
    void* buf = sizeof(WsTaskOf) <= 256 ? allocSmallBuffer<block()>()
                                        : alignedMallocOrThrow(sizeof(WsTaskOf), alignof(WsTaskOf));
#if defined(__cpp_exceptions)
    try {
      return new (buf) WsTaskOf(std::move(fn));
    } catch (...) {
      release(buf);
      throw;
    }
#else
    return new (buf) WsTaskOf(std::move(fn));
#endif
  }

  static void run(WsTask* t) {
    auto* self = static_cast<WsTaskOf*>(t);
    invoke(self, std::is_nothrow_move_constructible<F>{});
  }

  static void invoke(WsTaskOf* self, std::true_type) {
    F fn(std::move(self->f));
    self->~WsTaskOf();
    release(self);
    fn();
  }

  static void invoke(WsTaskOf* self, std::false_type) {
    // A thief must not move a potentially throwing callable on the worker.
    struct Cleanup {
      WsTaskOf* task;
      ~Cleanup() {
        task->~WsTaskOf();
        release(task);
      }
    } cleanup{self};
    self->f();
  }

  static void release(void* buf) {
    if (sizeof(WsTaskOf) <= 256) {
      deallocSmallBuffer<block()>(buf);
    } else {
      alignedFree(buf);
    }
  }
};

struct alignas(kDestructiveInterferenceSize) WsRecord {
  static constexpr size_t kDequeCapacity = 64;
  ChaseLevDeque<WsTask*, kDequeCapacity> deque;
  // Tasks this thread pushed, and tasks this thread finished (wherever they were pushed). Each is
  // written only by the record's thread, so counting needs no read-modify-write; a set's waiter
  // sums them (see ConcurrentTaskSet::outstandingAll).
  alignas(kDestructiveInterferenceSize) std::atomic<int64_t> pushed{0};
  std::atomic<int64_t> finished{0};
};

struct WsJob {
  // Tasks a thread may leave waiting in its deque before it runs new ones inline instead. Measured
  // on the 112-thread Xeon: 4 made mixed_workload's whole frame 2x slower (work run inline cannot
  // be taken by threads that free up later), 64 slowed its trees and graph parts; 16 kept both.
  static constexpr size_t kSpawnLimit = 16;
  // A push arms a steal token when none is queued, and, while its thread's deque holds a backlog,
  // while at most this many are: a burst of spawns brings thieves in at once rather than one hop at
  // a time, and a chain of single tasks wakes no threads it cannot use (arming on every push made
  // idle_pool_benchmark's chains 4-5x slower).
  static constexpr int32_t kPushArmQueued = 8;

  static size_t recordsAt() {
    const size_t page = MappedPages::pageSize();
    return (sizeof(WsJob) + page - 1) / page * page;
  }

  static WsJob* create(size_t numRecords) {
    const size_t at = recordsAt();
    const JdBlock blk = jdAcquire(JdKind::kTaskSet, at + sizeof(WsRecord) * numRecords);
    auto* records = reinterpret_cast<WsRecord*>(blk.data + at);
    const size_t cap = (blk.bytes - at) / sizeof(WsRecord);
    if (blk.fresh) {
      for (size_t i = 0; i < cap; ++i) {
        new (&records[i]) WsRecord();
      }
    }
    // Every deque is empty when a set finishes, so a reused block needs only its counts reset.
    for (size_t i = 0; i < numRecords; ++i) {
      records[i].pushed.store(0, std::memory_order_relaxed);
      records[i].finished.store(0, std::memory_order_relaxed);
    }
    return new (blk.data) WsJob(numRecords, records, blk);
  }
  static void destroy(WsJob* job) {
    const JdBlock blk = job->block;
    job->~WsJob();
    jdRelease(JdKind::kTaskSet, blk);
  }

  WsJob(size_t n, WsRecord* recs, const JdBlock& blk) : numRecords(n), records(recs), block(blk) {}

  // Read by every push and steal.
  size_t numRecords;
  WsRecord* records;
  JdBlock block;
  // Tasks finished by threads with no record (outside the pool: a waiter helping, say).
  alignas(kDestructiveInterferenceSize) std::atomic<int64_t> outsideFinished{0};
  // Steal tokens queued and not yet started (not those running: a thief busy with a long task must
  // not stop pushes from inviting idle threads). Written once per token, not per task.
  alignas(kDestructiveInterferenceSize) std::atomic<int32_t> tokens{0};
  // TaskSet's pool-wide job (ThreadPool::sharedWsJob) is found by idle pool threads directly, not
  // by tokens. A push sets this when it is clear (a plain store, so pushes rarely write it); an
  // idle thread whose probes find nothing clears it. Only a hint: every deque is drained by its
  // owner (after the task that pushed, or in its wait), so a lost hint delays work but strands
  // none.
  alignas(kDestructiveInterferenceSize) std::atomic<bool> hint{false};

  void notePushed(size_t ring) {
    std::atomic<int64_t>& c = records[ring].pushed;
    c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
  }
  // Release: a waiter that reads the count sees the task's effects and every push it made.
  void noteFinished(int32_t ring) {
    if (ring >= 0 && static_cast<size_t>(ring) < numRecords) {
      std::atomic<int64_t>& c = records[ring].finished;
      c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    } else {
      outsideFinished.fetch_add(1, std::memory_order_release);
    }
  }
  int64_t sumFinished() const {
    int64_t s = outsideFinished.load(std::memory_order_acquire);
    for (size_t i = 0; i < numRecords; ++i) {
      s += records[i].finished.load(std::memory_order_acquire);
    }
    return s;
  }
  int64_t sumPushed() const {
    int64_t s = 0;
    for (size_t i = 0; i < numRecords; ++i) {
      s += records[i].pushed.load(std::memory_order_acquire);
    }
    return s;
  }

  WsRecord& record(size_t ring) {
    return records[ring];
  }

  // Whether ring's thread should run a new task inline rather than push it: its earlier pushes
  // are still waiting (nobody needed them).
  bool shouldInline(size_t ring) const {
    return records[ring].deque.size() >= kSpawnLimit;
  }

  bool push(size_t ring, WsTask* t) {
    return records[ring].deque.try_push(t);
  }

  WsTask* popOwn(size_t ring) {
    WsTask* t;
    return records[ring].deque.try_pop(t) ? t : nullptr;
  }

  // popOwn, only while the deque holds tasks pushed at or above position floor.
  WsTask* popOwnAbove(size_t ring, int64_t floor) {
    if (records[ring].deque.bottomIndex() <= floor) {
      return nullptr;
    }
    return popOwn(ring);
  }

  // Takes the oldest task of some other deque, starting the scan at `from` (spread by the caller),
  // skipping deques that hold fewer than minSize tasks. Sets moreLeft if the victim still had work
  // after the steal.
  WsTask* steal(
      size_t from,
      bool& moreLeft,
      size_t minSize = 1,
      size_t maxProbes = ~size_t{0},
      size_t skip = ~size_t{0}) {
    const size_t probes = maxProbes < numRecords ? maxProbes : numRecords;
    for (size_t i = 0; i < probes; ++i) {
      size_t v = from + i;
      v = v >= numRecords ? v - numRecords : v;
      if (v == skip) {
        continue;
      }
      WsTask* t;
      if (minSize > 1 && records[v].deque.size() < minSize) {
        continue;
      }
      if (records[v].deque.try_steal(t)) {
        moreLeft = !records[v].deque.empty();
        return t;
      }
    }
    return nullptr;
  }

  bool anyWork() const {
    for (size_t v = 0; v < numRecords; ++v) {
      if (!records[v].deque.empty()) {
        return true;
      }
    }
    return false;
  }
};

} // namespace detail
} // namespace dispenso
