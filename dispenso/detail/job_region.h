/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A fork-join job region with non-blocking spawns. Not a public header.
//
// jobRegion(pool, root) publishes one fork-join job and runs root() in the caller's slot; inside
// it, jobSpawn(f) spawns f as a child of the running task and returns at once. jobRegion returns
// once root and everything spawned under it have finished. Nothing waits on a child: each task
// record counts its own body plus its live children, and when the count reaches zero the record
// completes and decrements its parent, up to the root.
//
// Each participant keeps its spawned tasks in a Chase-Lev deque: it pushes and pops its newest
// tasks at the bottom, and idle participants take the oldest (biggest) from the top with one CAS,
// without the owner's help, so a participant that is descheduled cannot strand its queued work
// ("Chase-Lev deque"; "Non-blocking work stealing under multiprogramming"). Victims are chosen
// locality first (the last victim that had work, the slots on our own topology leaf, nearby
// leaves) and then by a Weyl sequence over all slots ("Locality-aware stealing"). A participant
// that keeps finding nothing yields its CPU now and then, so an owner the scheduler put on the
// same CPU gets to run, and after longer parks on the job's epoch (woken by a push, by the end of
// the region, or after 1 ms), so a long serial stretch runs on a quiet core. See
// docs/development/architecture/scheduling_references.md.
//
// Memory: the job's state is in pages of its own (allocPages), and each participant's deque is
// in a page of its own thread's, so nothing a caller keeps nearby (its stack, say) shares a page
// with the lines every participant polls.

#pragma once

#include <atomic>
#include <cstdint>
#include <exception>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>

#include <dispenso/chase_lev_deque.h>
#include <dispenso/detail/adapt_topology.h>
#include <dispenso/detail/epoch_waiter.h>
#include <dispenso/detail/mapped_pages.h>
#include <dispenso/platform.h>
#include <dispenso/small_buffer_allocator.h>
#include <dispenso/thread_pool.h>

namespace dispenso {
namespace detail {

// A task in a region: its body, its parent, and how many units are outstanding (its body plus its
// live children). Allocated from the small-buffer caches (see RegionTaskOf), except the root and
// nested scopes, which live on their owners' stacks (destroy == nullptr).
struct RegionTask {
  void (*body)(RegionTask*);
  void (*destroy)(RegionTask*);
  RegionTask* parent;
  std::atomic<int32_t> pending{1};
};

constexpr size_t regionRecordSize(size_t n) {
  return n <= 64 ? 64 : (n <= 128 ? 128 : (n <= 256 ? 256 : 0));
}

template <typename F>
struct RegionTaskOf : RegionTask {
  F f;

  explicit RegionTaskOf(F&& fn, RegionTask* p) : RegionTask{&run, &free, p}, f(std::move(fn)) {}
  explicit RegionTaskOf(const F& fn, RegionTask* p) : RegionTask{&run, &free, p}, f(fn) {}

  // (A function, not a static member: the class is incomplete inside its own definition.)
  static constexpr size_t block() {
    return regionRecordSize(sizeof(RegionTaskOf));
  }

  template <typename G>
  static RegionTaskOf* make(G&& g, RegionTask* parent) {
    constexpr size_t kBlock = block();
    void* buf = kBlock != 0 ? allocSmallBuffer<kBlock == 0 ? 64 : kBlock>()
                            : alignedMallocOrThrow(sizeof(RegionTaskOf), alignof(RegionTaskOf));
    return new (buf) RegionTaskOf(std::forward<G>(g), parent);
  }
  static void run(RegionTask* t) {
    static_cast<RegionTaskOf*>(t)->f();
  }
  static void free(RegionTask* t) {
    constexpr size_t kBlock = block();
    auto* self = static_cast<RegionTaskOf*>(t);
    self->~RegionTaskOf();
    if (kBlock != 0) {
      deallocSmallBuffer<kBlock == 0 ? 64 : kBlock>(self);
    } else {
      detail::alignedFree(static_cast<void*>(self));
    }
  }
};

// A participant's record: its deque, which other participants steal from. Each thread keeps its
// records in pages of its own (see acquireRegionRecord).
struct alignas(kDestructiveInterferenceSize) RegionRecord {
  static constexpr size_t kDequeCapacity = 64;
  ChaseLevDeque<RegionTask*, kDequeCapacity> deque;
  // Bookkeeping for the record itself, touched only when a job takes or returns it.
  std::atomic<bool> busy{false}; // held by a job until that job is destroyed
  bool cached = false; // one of its thread's reusable records (else freed with the job)
};

// A thread's reusable records, a page each, up to kCachedRecords. A record belongs to the job it
// serves until that job is destroyed (a thief of that job may reach it until then). A thread in
// several live jobs at once (a caller runs other pool work while its job finishes, and that work
// may open a region) takes another; beyond the cached ones, records are allocated for the job and
// freed with it.
struct RegionRecordCache {
  static constexpr size_t kCachedRecords = 4;
  RegionRecord* records[kCachedRecords] = {};
  ~RegionRecordCache() {
    for (RegionRecord* r : records) {
      if (r != nullptr && !r->busy.load(std::memory_order_acquire)) {
        r->~RegionRecord();
        freePages(PageSpan{r, pagesFor(sizeof(RegionRecord))});
      }
    }
  }
};

inline RegionRecord* newRegionRecord(bool cached) {
  auto* r = static_cast<RegionRecord*>(allocPages(pagesFor(sizeof(RegionRecord))).data);
  new (r) RegionRecord();
  r->cached = cached;
  return r;
}

inline RegionRecord* acquireRegionRecord() {
  static thread_local RegionRecordCache cache;
  RegionRecord* r = nullptr;
  for (RegionRecord*& c : cache.records) {
    if (c == nullptr) {
      c = newRegionRecord(true);
    }
    if (!c->busy.load(std::memory_order_acquire)) {
      r = c;
      // Fresh state for the new job (the last one left its deque empty; start from scratch).
      r->~RegionRecord();
      new (r) RegionRecord();
      r->cached = true;
      break;
    }
  }
  if (r == nullptr) {
    r = newRegionRecord(false);
  }
  r->busy.store(true, std::memory_order_relaxed);
  return r;
}

inline void releaseRegionRecord(RegionRecord* r) {
  if (r == nullptr) {
    return;
  }
  if (r->cached) {
    r->busy.store(false, std::memory_order_release);
  } else {
    r->~RegionRecord();
    freePages(PageSpan{r, pagesFor(sizeof(RegionRecord))});
  }
}

struct RegionJob;
struct RegionContext {
  RegionJob* job = nullptr;
  size_t slot = 0;
  RegionRecord* me = nullptr;
  RegionTask* current = nullptr;
  int32_t leaf = 0;
  int64_t lastVictim = -1;
  uint32_t probe = 0;
};
inline RegionContext& regionContext() {
  static DISPENSO_THREAD_LOCAL RegionContext c;
  return c;
}

struct RegionJob : JobDescriptor {
  // A job lives in a block of pages of its own (allocPages), with its record pointers and leaf
  // membership carved from the same block, each starting on its own interference region.
  static RegionJob* create(ThreadPool& p, size_t n) {
    const AdaptTopology* topo = &adaptTopology();
    const size_t numMembers =
        static_cast<size_t>(topo->numLeaves) * static_cast<size_t>(topo->leafCapacity);
    // static: usable in the lambda without a capture (MSVC before C++17 requires one otherwise).
    static constexpr size_t kAlign = kDestructiveInterferenceSize;
    auto up = [](size_t x) { return (x + kAlign - 1) / kAlign * kAlign; };
    const size_t slotsAt = up(sizeof(RegionJob));
    const size_t membersAt = up(slotsAt + sizeof(std::atomic<RegionRecord*>) * n);
    const PageSpan span =
        allocPages(pagesFor(membersAt + sizeof(std::atomic<int32_t>) * numMembers));
    char* block = static_cast<char*>(span.data);
    return new (block) RegionJob(p, n, topo, block + slotsAt, block + membersAt, numMembers, span);
  }
  static void destroy(RegionJob* job) {
    const PageSpan span = job->block;
    job->~RegionJob();
    freePages(span);
  }

  RegionJob(
      ThreadPool& p,
      size_t n,
      const AdaptTopology* t,
      char* slotMem,
      char* memberMem,
      size_t nMembers,
      PageSpan blk)
      : JobDescriptor{&runSlot},
        pool(&p),
        numSlots(n),
        topo(t),
        slots(reinterpret_cast<std::atomic<RegionRecord*>*>(slotMem)),
        members(reinterpret_cast<std::atomic<int32_t>*>(memberMem)),
        numMembers(nMembers),
        block(blk) {
    for (size_t i = 0; i < numSlots; ++i) {
      new (&slots[i]) std::atomic<RegionRecord*>(nullptr);
    }
    for (size_t i = 0; i < numMembers; ++i) {
      new (&members[i]) std::atomic<int32_t>(-1);
    }
  }
  // Every participant has left by now (the job has joined), so no thief can still reach the
  // records: hand them back to their threads.
  ~RegionJob() {
    for (size_t i = 0; i < numSlots; ++i) {
      releaseRegionRecord(slots[i].load(std::memory_order_acquire));
    }
  }
  RegionJob(const RegionJob&) = delete;
  RegionJob& operator=(const RegionJob&) = delete;

  ThreadPool* pool;
  size_t numSlots;
  const AdaptTopology* topo;
  // Each participant's record (null until its runner arrives).
  std::atomic<RegionRecord*>* slots;
  // The slots running on each topology leaf, leafCapacity entries per leaf (-1 = none).
  std::atomic<int32_t>* members;
  size_t numMembers;
  PageSpan block;
  size_t callerSlot = 0;
  RegionTask root{nullptr, nullptr, nullptr};
  void (*rootBody)(void*) = nullptr;
  void* rootCtx = nullptr;
  std::atomic<bool> done{false};
  std::atomic<bool> failed{false};
  std::exception_ptr exception;
  // Parked participants (asleep on waiter). Read by every push; written only when someone parks or
  // wakes, so the read stays a cache hit while nobody parks.
  struct alignas(kDestructiveInterferenceSize) IdleCounts {
    std::atomic<int32_t> parked{0};
  } idle;
  alignas(kDestructiveInterferenceSize) EpochWaiter waiter;
  static constexpr uint32_t kParkAfter = 64; // attempts at full backoff before parking
  static constexpr uint64_t kParkTimeoutUs = 1000;

  // After a push: wake one parked participant, if any. Not fenced against a participant that is
  // just parking, which can therefore sleep through this push; the timeout bounds that, and the
  // participants still awake see the task.
  void notePush() {
    if (idle.parked.load(std::memory_order_relaxed) > 0) {
      waiter.bumpAndWake();
    }
  }

  // Ends the region for parked participants. Exact: done and the parked count are both seq_cst,
  // and a parker counts itself before checking done, so one of us sees the other.
  void wakeAllParked() {
    if (idle.parked.load(std::memory_order_seq_cst) > 0) {
      waiter.bumpAndWakeAll();
    }
  }

  // Parks until woken, the timeout, or the end of the region. Returns whether it found work on
  // the way (and ran it).
  bool park(RegionContext& ctx) {
    const uint32_t epoch = waiter.current();
    idle.parked.fetch_add(1, std::memory_order_seq_cst);
    // A last look, after being counted (so a push or the end of the region from here on knows
    // to wake us).
    bool ran = false;
    if (!done.load(std::memory_order_seq_cst)) {
      ran = runOne(ctx) ||
          (ctx.slot != callerSlot && ForkJoinAccess::helpOpenJobs(*pool, ctx.slot) > 0);
      if (!ran && !done.load(std::memory_order_seq_cst)) {
        waiter.waitFor(epoch, kParkTimeoutUs);
      }
    }
    idle.parked.fetch_sub(1, std::memory_order_relaxed);
    return ran;
  }

  // Idle participants back off up to kMaxBackoff cpuRelax()es between attempts; after
  // kYieldAfter attempts at full backoff they yield their CPU on every kYieldEvery-th further
  // attempt (often enough to let an owner sharing the CPU run, rarely enough that the syscalls do
  // not slow a lone thread doing serial work on the same core).
  static constexpr uint32_t kMaxBackoff = 32;
  static constexpr uint32_t kYieldAfter = 8;
  static constexpr uint32_t kYieldEvery = 4;
  static constexpr int kProbes = 4;

  RegionRecord* recordAt(size_t i) const {
    return slots[i].load(std::memory_order_acquire);
  }

  void capture(std::exception_ptr e) {
    if (!failed.exchange(true, std::memory_order_acq_rel)) {
      exception = std::move(e);
    }
  }

  // Runs t and completes it: one unit off its count, rippling up through parents that reach zero.
  void runTask(RegionContext& ctx, RegionTask* t) {
    RegionTask* saved = ctx.current;
    ctx.current = t;
#if defined(__cpp_exceptions)
    try {
      t->body(t);
    } catch (...) {
      capture(std::current_exception());
    }
#else
    t->body(t);
#endif // __cpp_exceptions
    ctx.current = saved;
    finish(t);
  }

  void finish(RegionTask* t) {
    while (t != nullptr) {
      // Read before the decrement: once the count reaches zero, a record on someone's stack (a
      // nested region's scope) may be gone, its owner having seen the zero and returned.
      RegionTask* parent = t->parent;
      void (*destroy)(RegionTask*) = t->destroy;
      const bool isRoot = t == &root;
      if (t->pending.fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return;
      }
      if (destroy == nullptr) {
        // A record on someone's stack (the root, or a nested region's scope): its owner sees the
        // count reach zero; the root's completion ends the region.
        if (isRoot) {
          done.store(true, std::memory_order_seq_cst);
          wakeAllParked();
        }
        return;
      }
      destroy(t);
      t = parent;
    }
  }

  bool stealFrom(RegionContext& ctx, size_t victim) {
    if (victim == ctx.slot) {
      return false;
    }
    RegionRecord* v = recordAt(victim);
    if (v == nullptr) {
      return false; // its runner has not arrived
    }
    RegionTask* t;
    if (!v->deque.try_steal(t)) {
      return false;
    }
    ctx.lastVictim = static_cast<int64_t>(victim);
    runTask(ctx, t);
    return true;
  }

  bool stealFromLeaf(RegionContext& ctx, int32_t leaf) {
    const size_t cap = static_cast<size_t>(topo->leafCapacity);
    std::atomic<int32_t>* m = members + static_cast<size_t>(leaf) * cap;
    for (size_t i = 0; i < cap; ++i) {
      const int32_t v = m[i].load(std::memory_order_relaxed);
      if (v < 0) {
        break;
      }
      if (stealFrom(ctx, static_cast<size_t>(v))) {
        return true;
      }
    }
    return false;
  }

  // Locality first: the last victim that had work, our leaf, nearby leaves (nearest first), then
  // a few probes of a Weyl (golden-ratio) sequence over all slots, which spreads thieves out and
  // eventually reaches every slot.
  bool steal(RegionContext& ctx) {
    if (ctx.lastVictim >= 0 && stealFrom(ctx, static_cast<size_t>(ctx.lastVictim))) {
      return true;
    }
    if (stealFromLeaf(ctx, ctx.leaf)) {
      return true;
    }
    const size_t l = static_cast<size_t>(ctx.leaf);
    for (uint32_t i = topo->triesBegin[l]; i < topo->triesBegin[l + 1]; ++i) {
      if (stealFromLeaf(ctx, topo->tries[i])) {
        return true;
      }
    }
    for (int p = 0; p < kProbes; ++p) {
      ctx.probe += 0x9E3779B9u;
      const size_t v = static_cast<size_t>((static_cast<uint64_t>(ctx.probe) * numSlots) >> 32);
      if (stealFrom(ctx, v)) {
        return true;
      }
    }
    ctx.lastVictim = -1;
    return false;
  }

  // One scheduling step: run our newest task, else steal.
  bool runOne(RegionContext& ctx) {
    RegionTask* t;
    if (ctx.me->deque.try_pop(t)) {
      runTask(ctx, t);
      return true;
    }
    return steal(ctx);
  }

  bool registerOnLeaf(size_t slot, int32_t leaf) {
    const size_t cap = static_cast<size_t>(topo->leafCapacity);
    std::atomic<int32_t>* m = members + static_cast<size_t>(leaf) * cap;
    for (size_t i = 0; i < cap; ++i) {
      int32_t none = -1;
      if (m[i].compare_exchange_strong(
              none, static_cast<int32_t>(slot), std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  // Lists our slot on the leaf of the CPU we run on, so thieves nearby find us first. Threads can
  // arrive doubled up on a core (the scheduler places wakees near their waker before balancing),
  // which can fill a leaf: then the nearest leaf with room (in that leaf's steal order, then any
  // leaf), since an unlisted slot is reached only by random probes. Returns the leaf we run on,
  // which our own steals start from.
  int32_t registerSlot(size_t slot) {
    const int32_t leaf = topo->currentLeaf();
    if (registerOnLeaf(slot, leaf)) {
      return leaf;
    }
    const size_t l = static_cast<size_t>(leaf);
    for (uint32_t i = topo->triesBegin[l]; i < topo->triesBegin[l + 1]; ++i) {
      if (registerOnLeaf(slot, topo->tries[i])) {
        return leaf;
      }
    }
    for (int32_t other = 0; other < topo->numLeaves; ++other) {
      if (registerOnLeaf(slot, other)) {
        return leaf;
      }
    }
    return leaf;
  }

  // Loops until the region is done: runs work while there is some, backs off when there is not.
  void participate(RegionContext& ctx) {
    uint32_t backoff = 1;
    uint32_t saturated = 0;
    // The caller's slot does not help other jobs: its thread is waiting for the region, and a
    // job it took on could hold that wait up.
    const bool mayHelp = ctx.slot != callerSlot;
    while (!done.load(std::memory_order_acquire)) {
      if (runOne(ctx) || (mayHelp && ForkJoinAccess::helpOpenJobs(*pool, ctx.slot) > 0)) {
        backoff = 1;
        saturated = 0;
        continue;
      }
      for (uint32_t i = 0; i < backoff; ++i) {
        cpuRelax();
      }
      if (backoff < kMaxBackoff) {
        backoff *= 2;
      } else {
        ++saturated;
        if (saturated >= kParkAfter) {
          if (park(ctx)) {
            backoff = 1;
          }
          saturated = 0;
          continue;
        }
        if (saturated >= kYieldAfter && (saturated - kYieldAfter) % kYieldEvery == 0) {
          std::this_thread::yield();
        }
      }
    }
  }

  static void runSlot(JobDescriptor& d, size_t slot, size_t /*numSlots*/) {
    RegionJob& job = static_cast<RegionJob&>(d);
    RegionContext& ctx = regionContext();
    const RegionContext saved = ctx;
    ctx.job = &job;
    ctx.slot = slot;
    ctx.me = acquireRegionRecord();
    job.slots[slot].store(ctx.me, std::memory_order_release);
    ctx.current = nullptr;
    ctx.lastVictim = -1;
    ctx.probe = static_cast<uint32_t>(slot) * 0x9E3779B9u;
    ctx.leaf = job.registerSlot(slot);
    if (slot == job.callerSlot) {
      ctx.current = &job.root;
#if defined(__cpp_exceptions)
      try {
        job.rootBody(job.rootCtx);
      } catch (...) {
        job.capture(std::current_exception());
      }
#else
      job.rootBody(job.rootCtx);
#endif // __cpp_exceptions
      ctx.current = nullptr;
      job.finish(&job.root);
    }
    job.participate(ctx);
    ctx = saved;
  }
};

// Spawns f as a child of the running task, inside a jobRegion; outside one, runs f now.
template <typename F>
void jobSpawn(F&& f) {
  RegionContext& ctx = regionContext();
  RegionJob* job = ctx.job;
  if (job == nullptr || ctx.current == nullptr) {
    std::forward<F>(f)();
    return;
  }
  using Rec = RegionTaskOf<std::decay_t<F>>;
  Rec* rec = Rec::make(std::forward<F>(f), ctx.current);
  ctx.current->pending.fetch_add(1, std::memory_order_relaxed);
  if (!ctx.me->deque.try_push(rec)) {
    job->runTask(ctx, rec); // deque full: run it now
    return;
  }
  job->notePush();
}

// Runs root() as a region on pool and returns once it and everything it spawned have finished.
template <typename F>
void jobRegion(ThreadPool& pool, F&& root) {
  RegionContext& ctx = regionContext();
  if (ctx.job != nullptr && ctx.current != nullptr && ctx.job->pool == &pool) {
    // Nested in a region on the same pool: a scope that waits for its own spawns, helping
    // meanwhile. A region on another pool starts its own job below (enter() saves and restores
    // this thread's context around it), so the work runs where the caller asked.
    // If root throws, the scope's spawns (which point at scope) still finish before the exception
    // leaves.
    RegionTask scope{nullptr, nullptr, nullptr};
    RegionTask* saved = ctx.current;
    ctx.current = &scope;
#if defined(__cpp_exceptions)
    std::exception_ptr thrown;
    try {
      std::forward<F>(root)();
    } catch (...) {
      thrown = std::current_exception();
    }
#else
    std::forward<F>(root)();
#endif // __cpp_exceptions
    ctx.current = saved;
    scope.pending.fetch_sub(1, std::memory_order_acq_rel);
    while (scope.pending.load(std::memory_order_acquire) != 0) {
      if (!ctx.job->runOne(ctx)) {
        cpuRelax();
      }
    }
#if defined(__cpp_exceptions)
    if (thrown) {
      std::rethrow_exception(thrown);
    }
#endif // __cpp_exceptions
    return;
  }
  const size_t numSlots = pool.numThreads() + 1;
  if (numSlots < 2) {
    std::forward<F>(root)();
    return;
  }
  struct JobHolder {
    RegionJob* job;
    ~JobHolder() {
      RegionJob::destroy(job);
    }
  } holder{RegionJob::create(pool, numSlots)};
  RegionJob& job = *holder.job;
  auto rootFn = [&]() { root(); };
  using RootFn = decltype(rootFn);
  job.rootBody = [](void* p) { (*static_cast<RootFn*>(p))(); };
  job.rootCtx = &rootFn;
  const int32_t ring = PerPoolPerThreadInfo::ringIndex(&pool);
  job.callerSlot =
      ring >= 0 && static_cast<size_t>(ring) < numSlots ? static_cast<size_t>(ring) : numSlots - 1;
  // Shared: the slots are interchangeable (a slot only says where its runner registers), so a
  // participant takes any unclaimed one at once, and slots of threads still asleep when the work
  // is done are closed right away instead of after the steal grace. Threads waiting to join other
  // fork-join jobs never help with a region (see kSharedNoHelpers).
  if (!ForkJoinAccess::runJob(
          pool, job, numSlots, numSlots, job.callerSlot, JobOwnership::kSharedNoHelpers)) {
    // No job slot free: run it on this thread (spawns run inline outside a region).
    rootFn();
    return;
  }
#if defined(__cpp_exceptions)
  if (job.failed.load(std::memory_order_acquire)) {
    std::rethrow_exception(job.exception);
  }
#endif // __cpp_exceptions
}

} // namespace detail
} // namespace dispenso
