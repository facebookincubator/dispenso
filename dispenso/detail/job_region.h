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
// same CPU gets to run. After longer it leaves the region (sooner if the pool has other work
// queued), free to run other pool work; how long it waits is learned per thread: a thread brought
// back into the region it left waits twice as long next time (the ski-rental rule, with the cost
// of coming back measured by experience). Threads come back through rejoin tokens, tasks on the
// pool's queue armed by a push onto a backlog and by a thief that leaves work behind (as
// ConcurrentTaskSet's steal tokens, ws_job.h). The caller never leaves; it parks on the job's epoch
// (woken by a push, by the end of the region, or after 1 ms). Tokens hold the region's small
// ticket, not its block, so the block returns to the cache when the region closes (RegionTicket).
// See
// docs/development/proposals/work_stealing_jobs.md and
// docs/development/architecture/scheduling_references.md.
//
// Memory: a job is one run of isolation blocks of its own from the job descriptor cache
// (jd_cache.h, isolated_memory.h): its header and leaf membership, then, from a block boundary, a
// record for every slot, each record's written lines kDestructiveInterferenceSize apart. Nothing a
// caller keeps nearby (its stack, say) shares a 4K block with the lines every participant polls,
// and a region of a steady size reuses a block already laid out.

#pragma once

#include <algorithm>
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
#include <dispenso/detail/isolated_memory.h>
#include <dispenso/detail/jd_cache.h>
#include <dispenso/detail/module_slot.h>
#include <dispenso/detail/weyl_probe.h>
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

// A participant's record: its deque, which other participants steal from. Records live in their
// job's block (see RegionJob::create); a record's deque is empty whenever no region is running in
// the block, so a reused block needs no reset.
struct DISPENSO_INTERFERENCE_ALIGNED RegionRecord {
  static constexpr size_t kDequeCapacity = 64;
  ChaseLevDeque<RegionTask*, kDequeCapacity> deque;
  // Owner-only: whether the record's thread is inside the region now (a rejoin token it picks up
  // while waiting deeper in its stack must not enter twice), and the region generation it last
  // listed itself on a leaf for.
  bool inUse = false;
  uint64_t listedGen = 0;
  // Owner-only: pushes since the owner last popped its own deque, a backlog estimate that reads
  // no line thieves write (it overstates while thieves are taking work, when more threads help).
  uint32_t pushedSincePop = 0;
  // Owner-only: idle rounds at full backoff before this thread leaves, learned from rejoins (a
  // thread brought back into the region it left waits longer next time, ski-rental style), and the
  // region it last left.
  uint32_t leaveAfter = 64;
  uint64_t leftGen = 0;
};

// The part of a region's block that outlives each region in it: a count of the regions it has
// held, which tells a record whether its owner-only notes are about this region.
struct DISPENSO_INTERFERENCE_ALIGNED RegionBlockState {
  std::atomic<uint64_t> gen{0};
};

struct RegionJob;

// What a region's rejoin tokens hold on to: a small object of its own, so the region's block goes
// back to the cache as soon as the region closes, however long its tokens wait in the queue.
// Freed by whichever of the region and its tokens lets go last.
struct alignas(64) RegionTicket {
  RegionJob* job;
  // The region and its tokens not yet finished.
  std::atomic<int32_t> refs{1};
  std::atomic<bool> open{true};
  // Threads that joined through a token and have not left.
  std::atomic<int32_t> guests{0};
  // Tokens queued and not yet started.
  std::atomic<int32_t> queued{0};

  explicit RegionTicket(RegionJob* j) : job(j) {}
  static RegionTicket* make(RegionJob* j) {
    return new (allocSmallBuffer<64>()) RegionTicket(j);
  }
  void drop() {
    if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      this->~RegionTicket();
      deallocSmallBuffer<64>(this);
    }
  }
};
static_assert(sizeof(RegionTicket) <= 64, "a ticket is one small buffer");
struct RegionContext {
  RegionJob* job = nullptr;
  size_t slot = 0;
  RegionRecord* me = nullptr;
  RegionTask* current = nullptr;
  int32_t leaf = 0;
  int64_t lastVictim = -1;
  WeylProbe probe;
  // Set while a region's root runs serially (see SerialRegion): where a spawn, run inline, leaves
  // its exception so the root's other spawns still run. Declared whether or not exceptions are
  // enabled, so every module sees the same layout.
  std::exception_ptr* serialError = nullptr;
};
// The calling thread's context, which the library owns (one per thread across all modules).
DISPENSO_DLL_ACCESS RegionContext& regionContextImpl();
// Through this module's slot (see ModuleSlot): read around every region task.
DISPENSO_INLINE RegionContext& regionContext() {
  RegionContext* c = ModuleSlot<RegionContext>::get();
  if (DISPENSO_EXPECT(c == nullptr, false)) {
    c = &regionContextImpl();
    ModuleSlot<RegionContext>::get() = c;
  }
  return *c;
}

struct RegionJob : JobDescriptor {
  // The block's layout depends only on the topology and the block's capacity, so a reused block
  // is already laid out: the header and leaf membership, then the records from a block boundary
  // (records are written by their owners; the header and membership are read by every thief).
  static size_t jobAt() {
    return sizeof(RegionBlockState);
  }
  static size_t membersAt() {
    constexpr size_t kAlign = kDestructiveInterferenceSize;
    return (jobAt() + sizeof(RegionJob) + kAlign - 1) / kAlign * kAlign;
  }
  static size_t recordsAt(size_t numMembers) {
    return isolationRoundUp(membersAt() + sizeof(std::atomic<int32_t>) * numMembers);
  }

  static RegionJob* create(ThreadPool& p, size_t n) {
    const AdaptTopology* topo = &adaptTopology();
    const size_t numMembers =
        static_cast<size_t>(topo->numLeaves) * static_cast<size_t>(topo->leafCapacity);
    const size_t at = recordsAt(numMembers);
    const JdBlock blk = jdAcquire(JdKind::kRegion, at + sizeof(RegionRecord) * (n + 1));
    auto* records = reinterpret_cast<RegionRecord*>(blk.data + at);
    auto* state = reinterpret_cast<RegionBlockState*>(blk.data);
    if (blk.fresh) {
      new (state) RegionBlockState();
      for (size_t i = 0, cap = (blk.bytes - at) / sizeof(RegionRecord); i < cap; ++i) {
        new (&records[i]) RegionRecord();
      }
    }
    const uint64_t gen = state->gen.fetch_add(1, std::memory_order_relaxed) + 1;
    auto* job = new (blk.data + jobAt())
        RegionJob(p, n, topo, blk.data + membersAt(), numMembers, records, blk, state, gen);
    job->ticket = RegionTicket::make(job);
    return job;
  }

  // Closes the region once its root and the fork-join job have finished: shuts its ticket, waits
  // for guests to leave, and returns the block to the cache. Tokens still queued find the ticket
  // shut and do nothing.
  static void close(RegionJob* job) {
    RegionTicket* ticket = job->ticket;
    const JdBlock blk = job->block;
    // Pairs with a joining token's seq_cst guests increment and open check: either it sees the
    // ticket shut and backs out, or we see it counted and wait for it to leave (the region is
    // done, so it leaves at once).
    ticket->open.store(false, std::memory_order_seq_cst);
    while (ticket->guests.load(std::memory_order_seq_cst) != 0) {
      std::this_thread::yield();
    }
    job->~RegionJob();
    jdRelease(JdKind::kRegion, blk);
    ticket->drop();
  }

  RegionJob(
      ThreadPool& p,
      size_t n,
      const AdaptTopology* t,
      char* memberMem,
      size_t nMembers,
      RegionRecord* recs,
      const JdBlock& blk,
      RegionBlockState* st,
      uint64_t g)
      : JobDescriptor{&runSlot},
        pool(&p),
        numSlots(n),
        topo(t),
        records(recs),
        members(reinterpret_cast<std::atomic<int32_t>*>(memberMem)),
        numMembers(nMembers),
        block(blk),
        state(st),
        gen(g) {
    for (size_t i = 0; i < numMembers; ++i) {
      new (&members[i]) std::atomic<int32_t>(-1);
    }
  }
  RegionJob(const RegionJob&) = delete;
  RegionJob& operator=(const RegionJob&) = delete;

  ThreadPool* pool;
  // Fork-join slots: one per pool thread when the region opened, and one for the caller.
  size_t numSlots;
  const AdaptTopology* topo;
  // Each thread's record (its deque stays empty until the thread arrives): numSlots + 1 of them,
  // record r for the pool thread with ring r and the last (numSlots) for a caller from outside the
  // pool. A thread a resize starts while the region runs can have ring numSlots - 1 and still take
  // a slot (the fork-join job counts numSlots owners), so that ring needs a record of its own too:
  // sharing the caller's would give one deque two owners.
  RegionRecord* records;
  // The slots running on each topology leaf, leafCapacity entries per leaf (-1 = none).
  std::atomic<int32_t>* members;
  size_t numMembers;
  JdBlock block;
  RegionBlockState* state;
  uint64_t gen;
  RegionTicket* ticket = nullptr;
  // The caller's record; the caller's thread never leaves (it waits for the region).
  size_t callerSlot = 0;
  // The record for the calling thread: its ring's in the pool, else the outside caller's.
  size_t recordFor(int32_t ring) const {
    return ring >= 0 && static_cast<size_t>(ring) < numSlots ? static_cast<size_t>(ring) : numSlots;
  }
  // The fork-join slot whose runner runs the root.
  size_t rootSlot = 0;
  RegionTask root{nullptr, nullptr, nullptr};
  void (*rootBody)(void*) = nullptr;
  void* rootCtx = nullptr;
  std::atomic<bool> done{false};
  std::atomic<bool> failed{false};
  std::exception_ptr exception;
  // Parked participants (asleep on waiter). Read by every push; written only when someone parks or
  // wakes, so the read stays a cache hit while nobody parks.
  struct DISPENSO_INTERFERENCE_ALIGNED IdleCounts {
    std::atomic<int32_t> parked{0};
  } idle;
  alignas(kDestructiveInterferenceSize) EpochWaiter waiter;
  static constexpr uint32_t kParkAfter = 64; // attempts at full backoff before parking
  static constexpr uint32_t kMaxLeaveAfter = 1024;
  static constexpr uint64_t kParkTimeoutUs = 1000;

  // Participants that run out of work leave the region (only the caller parks), and threads come
  // back through rejoin tokens: tasks on the pool's queue that enter the region as guests. Tokens
  // are armed like ConcurrentTaskSet's steal tokens (see ws_job.h): by a push when none is queued,
  // or while the pusher's deque holds a backlog and few are queued, and by a thief that leaves
  // work behind.
  static constexpr int32_t kPushArmQueued = 8;

  // After a push: wake the parked caller, if it is parked, and bring in another thread if the
  // work may want one. Not fenced against a caller that is just parking, which can therefore sleep
  // through this push; the timeout bounds that.
  void notePush(RegionRecord& me) {
    if (idle.parked.load(std::memory_order_relaxed) > 0) {
      waiter.bumpAndWake();
    }
    // Tokens only add threads: the caller never leaves, so no work is stranded without them, and
    // no fence is needed. A push looks at shared state only once its own deque holds a backlog.
    if (++me.pushedSincePop >= 2 &&
        ticket->queued.load(std::memory_order_relaxed) <= kPushArmQueued) {
      armRejoin();
    }
  }

  // Whether the pool holds queued work other than our own rejoin tokens.
  bool otherQueuedWork() const {
    return ForkJoinAccess::queuedWork(*pool) > ticket->queued.load(std::memory_order_relaxed);
  }

  void armRejoin() {
    ticket->queued.fetch_add(1, std::memory_order_relaxed);
    ticket->refs.fetch_add(1, std::memory_order_relaxed);
    RegionTicket* t = ticket;
    pool->schedule([t]() { rejoin(t); }, ForceQueuingTag());
  }

  // A rejoin token: enters the region as a guest if it is still open and running, and this thread
  // is not inside it already.
  static void rejoin(RegionTicket* t) {
    t->queued.fetch_sub(1, std::memory_order_relaxed);
    if (t->open.load(std::memory_order_acquire)) {
      t->guests.fetch_add(1, std::memory_order_seq_cst);
      // Pairs with close: the region (and its block) stays alive while we are counted.
      if (t->open.load(std::memory_order_seq_cst)) {
        RegionJob* self = t->job;
        const int32_t ring = PerPoolPerThreadInfo::ringIndex(self->pool);
        if (!self->done.load(std::memory_order_acquire) && ring >= 0 &&
            static_cast<size_t>(ring) < self->numSlots &&
            !self->recordAt(static_cast<size_t>(ring))->inUse) {
          self->enter(static_cast<size_t>(ring), /*runRoot=*/false);
        }
      }
      t->guests.fetch_sub(1, std::memory_order_seq_cst);
    }
    t->drop();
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
    return &records[i];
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
    RegionTask* t;
    if (!v->deque.try_steal(t)) {
      return false;
    }
    // Work left behind: bring in another thread, so participants multiply while the work lasts.
    if (!v->deque.empty() && ticket->queued.load(std::memory_order_relaxed) == 0) {
      armRejoin();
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
      if (stealFrom(ctx, ctx.probe.next(numSlots + 1))) {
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
      ctx.me->pushedSincePop = 0;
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

  // Loops until the region is done, or, for any thread but the caller, until it finds no work for
  // a while: runs work while there is some, backs off when there is not, then leaves (sooner when
  // the pool has other work queued), free to run other pool work; tokens bring threads back.
  void participate(RegionContext& ctx) {
    uint32_t backoff = 1;
    uint32_t saturated = 0;
    // The caller's thread is waiting for the region: it never leaves, parks instead, and does not
    // help other jobs, since a job it took on could hold that wait up.
    const bool isCaller = ctx.slot == callerSlot;
    const bool mayHelp = !isCaller;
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
        if (!isCaller &&
            (saturated >= ctx.me->leaveAfter || (saturated >= kYieldAfter && otherQueuedWork()))) {
          ctx.me->leftGen = gen;
          return; // leave (our deque is empty)
        }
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

  // A fork-join slot's runner: enters with its thread's record (the root runs in rootSlot).
  static void runSlot(JobDescriptor& d, size_t slot, size_t /*numSlots*/) {
    RegionJob& job = static_cast<RegionJob&>(d);
    const int32_t ring = PerPoolPerThreadInfo::ringIndex(job.pool);
    job.enter(job.recordFor(ring), slot == job.rootSlot);
  }

  // The fork-join job's waitHelp: while its caller waits for slots other threads run (the root's,
  // if one took it), it works on the region as its caller, parking when there is nothing to do,
  // until the region is done, rather than spinning or taking on other pool work.
  static void waitAsCaller(JobDescriptor& d) {
    RegionJob& job = static_cast<RegionJob&>(d);
    if (!job.done.load(std::memory_order_acquire) && !job.recordAt(job.callerSlot)->inUse) {
      job.enter(job.callerSlot, /*runRoot=*/false);
    }
  }

  void enter(size_t rec, bool runRoot) {
    RegionJob& job = *this;
    RegionContext& ctx = regionContext();
    const RegionContext saved = ctx;
    RegionRecord* me = job.recordAt(rec);
    me->inUse = true;
    ctx.job = &job;
    ctx.slot = rec;
    ctx.me = me;
    ctx.current = nullptr;
    ctx.serialError = nullptr;
    ctx.lastVictim = -1;
    ctx.probe = WeylProbe(static_cast<uint32_t>(rec));
    if (me->listedGen != job.gen) {
      me->listedGen = job.gen;
      ctx.leaf = job.registerSlot(rec);
      // A new region: forget part of what the last one taught.
      me->leaveAfter =
          std::max<uint32_t>(uint32_t{kParkAfter}, me->leaveAfter - me->leaveAfter / 4);
    } else {
      ctx.leaf = topo->currentLeaf();
      if (me->leftGen == job.gen) {
        // Brought back into the region we left: we left too early.
        me->leaveAfter = std::min<uint32_t>(uint32_t{kMaxLeaveAfter}, me->leaveAfter * 2);
      }
    }
    if (runRoot) {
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
    me->inUse = false;
    ctx = saved;
  }
};

// Spawns f as a child of the running task, inside a jobRegion; outside one, runs f now.
template <typename F>
void jobSpawn(F&& f) {
  RegionContext& ctx = regionContext();
  RegionJob* job = ctx.job;
  if (job == nullptr || ctx.current == nullptr) {
#if defined(__cpp_exceptions)
    if (ctx.serialError != nullptr) {
      try {
        std::forward<F>(f)();
      } catch (...) {
        if (!*ctx.serialError) {
          *ctx.serialError = std::current_exception();
        }
      }
      return;
    }
#endif // __cpp_exceptions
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
  job->notePush(*ctx.me);
}

// Runs a region's root on the calling thread, outside any region: its spawns then run inline, so
// the call returns only after they have. Without this a root run serially inside another region
// (an outer region on another pool, or one that took every job entry) would spawn into that region,
// and its children could run after the call returned, past the lifetime of what they reference.
// A spawn that throws does not stop the others: finish() rethrows the first exception once the root
// has returned, as a region does once its work has finished. Restores the caller's context
// afterwards, also when the root throws.
class SerialRegion {
 public:
  explicit SerialRegion(RegionContext& ctx) : ctx_(ctx), saved_(ctx) {
    ctx_.job = nullptr;
    ctx_.current = nullptr;
    ctx_.serialError = &error_;
  }
  SerialRegion(const SerialRegion&) = delete;
  SerialRegion& operator=(const SerialRegion&) = delete;
  ~SerialRegion() {
    ctx_ = saved_;
  }
  // Called once the root has returned.
  void finish() {
    ctx_ = saved_;
#if defined(__cpp_exceptions)
    if (error_) {
      std::rethrow_exception(error_);
    }
#endif // __cpp_exceptions
  }

 private:
  RegionContext& ctx_;
  RegionContext saved_;
  std::exception_ptr error_;
};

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
    SerialRegion serial(ctx);
    std::forward<F>(root)();
    serial.finish();
    return;
  }
  struct JobHolder {
    RegionJob* job;
    ~JobHolder() {
      RegionJob::close(job);
    }
  } holder{RegionJob::create(pool, numSlots)};
  RegionJob& job = *holder.job;
  auto rootFn = [&]() { root(); };
  using RootFn = decltype(rootFn);
  job.rootBody = [](void* p) { (*static_cast<RootFn*>(p))(); };
  job.rootCtx = &rootFn;
  const int32_t ring = PerPoolPerThreadInfo::ringIndex(&pool);
  job.callerSlot = job.recordFor(ring);
  // The region opens as a fork-join job with a slot for every thread, so warm threads join at once
  // (opening with fewer slots and recruiting the rest through tokens ramped too slowly for long
  // builds); threads that leave come back through rejoin tokens. The root runs in the caller's
  // slot. Shared: the slots are interchangeable, so a participant takes any unclaimed one at once,
  // and slots of threads still asleep when the work is done are closed right away instead of after
  // the steal grace. Threads waiting to join other fork-join jobs never help with a region (see
  // kSharedNoHelpers).
  job.rootSlot = job.callerSlot < numSlots ? job.callerSlot : numSlots - 1;
  if (!ForkJoinAccess::runJob(
          pool,
          job,
          numSlots,
          numSlots,
          job.rootSlot,
          JobOwnership::kSharedNoHelpers,
          &RegionJob::waitAsCaller)) {
    // No job entry free: run it on this thread (spawns run inline outside a region).
    SerialRegion serial(ctx);
    rootFn();
    serial.finish();
    return;
  }
  // The fork-join job can end before the region does: another thread may have taken the root's
  // slot (the slots are shared), and participants other than the caller leave when they find no
  // work, so every slot can finish while spawned work still runs on threads that came back
  // through tokens. Wait for the region as its caller (if the caller has not already, while it
  // waited for the fork-join job's slots): the caller's record never leaves.
  if (!job.done.load(std::memory_order_acquire)) {
    job.enter(job.callerSlot, /*runRoot=*/false);
  }
#if defined(__cpp_exceptions)
  if (job.failed.load(std::memory_order_acquire)) {
    std::rethrow_exception(job.exception);
  }
#endif // __cpp_exceptions
}

} // namespace detail
} // namespace dispenso
