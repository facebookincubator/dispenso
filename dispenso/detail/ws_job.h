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
namespace detail {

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

  // Takes the oldest task of some other deque, starting the scan at `from` (spread by the caller),
  // skipping deques that hold fewer than minSize tasks. Sets moreLeft if the victim still had work
  // after the steal.
  WsTask* steal(size_t from, bool& moreLeft, size_t minSize = 1) {
    for (size_t i = 0; i < numRecords; ++i) {
      size_t v = from + i;
      v = v >= numRecords ? v - numRecords : v;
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
