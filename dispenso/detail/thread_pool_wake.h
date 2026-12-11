/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Wake infrastructure for ThreadPool's fork-join and central queue scheduling.
//
// Threads are partitioned into wake groups of groupSize consecutive threads.
// Each group shares one EpochWaiter (one futex address), one atomic sleep mask
// and a count of wakes in flight. Small wakes claim a wake in a group with
// sleepers to spare (claimAndWakeOne). Large wakes
// (cascadeWakeSeed) bump and wake every affected group directly; on the
// fork-join ring path, woken cascade-host threads additionally run pre-staged
// cascadeWake tasks for further groups (see "Pattern C cascade" below).
//
// Invariants the wake paths rely on:
//  - A sleeping thread's bit is set only by that thread (enterSleep), and only
//    that thread clears it, on every return from its wait (exitSleep),
//    including timeouts. So the mask always holds exactly the group's sleepers.
//  - A claim (claimAndWakeOne) takes one of a group's pending wakes while the
//    group has more sleepers than wakes in flight, then wakes one waiter of the
//    group's futex. The sleep mask and the pending count share one word, so a
//    claim compares against the sleepers it saw and fails if any of them left
//    meanwhile, and a sleeper leaving gives back a pending wake in the same
//    step: pending never exceeds the group's sleepers. (With the two kept
//    apart, a claim could count a sleeper that had just timed out and leave a
//    wake that nobody takes up, after which the group looked woken already and
//    its next sleeper could not be claimed.) The futex picks the waiter, so a claim is for the
//    group, not for a thread: whichever sleeper wakes serves it. Every exitSleep gives back one
//    pending wake (if any), and every claim is followed by an epoch bump that makes at least one
//    sleeper exit, so the pending count drains to zero and no sleeper is left unclaimable.
//    (Claiming one thread's bit instead strands it: the futex may wake a different waiter, and the
//    claimed thread sleeps on, invisible to later claims, until its wait times out.)
//  - Every wake path bumps the target group's epoch, even when no bit is set.
//    A worker samples the epoch before it marks itself asleep and waits on
//    that value, so a bump that races with it going to sleep makes its wait
//    return at once instead of being lost. The EpochWaiter's timeout is a
//    backstop, not the mechanism.
//  - The cascade terminates: cascadeTargets_ is built once, assigns each
//    group other than g0 to at most one host thread, and a host wakes only
//    its one target, so a dispatch issues at most numGroups - 1 cascade
//    wakes.
//  - wakeAll (shutdown) bumps every group's epoch and wakes every group with
//    a set bit, so no worker can stay parked past shutdown beyond the
//    timeout backstop.
//
// Tuning knobs and how their defaults were chosen are in
// docs/development/architecture/wake_tuning.md.

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include <dispenso/detail/epoch_waiter.h>
#include <dispenso/detail/math.h>
#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

// Platform-tunable wake parameters.
// BranchFactor: the most wakes a central-queue bulk schedule claims directly
// (claimAndWakeOne); the wake chain takes a deeper backlog from there. Ring
// schedules wake the threads they placed work for (cascadeWakeSeed).
// Override via -DDISPENSO_TUNE_WAKE_BRANCH_FACTOR=N for cross-platform tuning.
#if defined(DISPENSO_TUNE_WAKE_BRANCH_FACTOR)
constexpr int32_t kDefaultWakeBranchFactor = DISPENSO_TUNE_WAKE_BRANCH_FACTOR;
#elif defined(_WIN32)
// Windows: 8. Chosen when this knob set cascade fan-out; the Windows tuning
// sweep found results flat across the values tried.
constexpr int32_t kDefaultWakeBranchFactor = 8;
#else
// Linux/macOS: 4.
constexpr int32_t kDefaultWakeBranchFactor = 4;
#endif

// Maximum number of threads that share a single wake group (one futex address). Set by the layout
// of GroupWakeState's one 64-bit word, not by any machine: one sleep-mask bit per thread in the
// low 56 bits (7 whole bytes), and the top byte for the pending-wake count, which never exceeds the
// number of sleepers and so fits in 8 bits. The default group size is 8 (kGroupSize); a group of
// up to 56 is for tuning sweeps (DISPENSO_TUNE_WAKE_GROUP_SIZE, see
// docs/development/architecture/wake_tuning.md).
static constexpr int32_t kMaxThreadsPerWakeGroup = 56;

// Per-group state, one word: the low kMaxThreadsPerWakeGroup bits are the sleep mask (bit i set
// while thread i in the group is sleeping on the group's EpochWaiter, set and cleared only by that
// thread), the bits above count pending wakes (claimed, not yet taken up by a sleeper leaving its
// wait). Never more pending wakes than sleepers.
struct DISPENSO_INTERFERENCE_ALIGNED GroupWakeState {
  static constexpr int kPendingShift = kMaxThreadsPerWakeGroup;
  static constexpr uint64_t kSleepBits = (uint64_t{1} << kPendingShift) - 1;
  static constexpr uint64_t kOnePending = uint64_t{1} << kPendingShift;

  std::atomic<uint64_t> word{0};

  uint64_t sleepMask(std::memory_order order = std::memory_order_relaxed) const {
    return word.load(order) & kSleepBits;
  }
  static int32_t pending(uint64_t w) {
    return static_cast<int32_t>(w >> kPendingShift);
  }
};

// Cache-line-aligned block of EpochWaiters for one group. Each group shares one
// EpochWaiter (one futex address); the block is cache-line aligned to prevent
// inter-group false sharing.
//
// A single futex_wake(addr, K) wakes K arbitrary threads from the group;
// futex_wake(addr, 1) wakes one. Bulk wakes for K > groupSize fan out across
// groups via the Pattern C cascade — workers in the seed group each carry a
// pre-staged lambda that wakes one target group; level-2 cascade hosts in
// those groups wake the remaining groups in parallel.
struct DISPENSO_INTERFERENCE_ALIGNED WaiterBlock {
  detail::EpochWaiter waiter;
};

// Wake infrastructure for a ThreadPool.
//
// Manages per-group EpochWaiters and sleep masks, and a static
// 1-seed 2-level cascade table for fan-out wakes. Used by ThreadPool for both
// fork-join (per-thread ring dispatch via cascadeWakeSeed + cascade lambdas)
// and central queue (also via cascadeWakeSeed) work dispatch.
//
// Thread safety:
//  - enterSleep / exitSleep: called only by the owning thread
//  - claimAndWakeOne / wakeRange / cascadeWakeSeed / wakeAll: safe from any
//    thread
//  - cascadeWake: called only from cascade-host lambdas (one per cascade slot
//    per dispatch)
class PoolWakeState {
 public:
  // Construct wake state for a pool with the given number of threads.
  //  - numThreads: total number of pool worker threads.
  //  - groupSize: number of threads per wake group (typically matching CpuSet
  //    topology groups).
  //  - branchFactor: most wakes a central-queue bulk schedule claims directly
  //    (the wake chain takes a deeper backlog from there).
  DISPENSO_DLL_ACCESS PoolWakeState(
      int32_t numThreads,
      int32_t branchFactor = kDefaultWakeBranchFactor);

  // Threads per wake group, fixed at build time so indexing divides by a constant. 8 on all
  // platforms by default: it won the Linux group-size sweep (smaller groups reduce group-futex
  // contention), and the Windows sweep was flat across group sizes; see
  // docs/development/architecture/wake_tuning.md. A pool whose size is not a multiple has a
  // smaller last group; the wake paths mask that group's bits by the thread count.
#if defined(DISPENSO_TUNE_WAKE_GROUP_SIZE)
  static constexpr int32_t kGroupSize = DISPENSO_TUNE_WAKE_GROUP_SIZE;
#else
  static constexpr int32_t kGroupSize = 8;
#endif
  static_assert(
      kGroupSize > 0 && kGroupSize <= kMaxThreadsPerWakeGroup,
      "a wake group's sleep mask holds at most kMaxThreadsPerWakeGroup threads");

  DISPENSO_DLL_ACCESS ~PoolWakeState();

  // Non-copyable, non-movable
  PoolWakeState(const PoolWakeState&) = delete;
  PoolWakeState& operator=(const PoolWakeState&) = delete;

  // Get the EpochWaiter for a specific thread's group. All threads in a group
  // share one EpochWaiter (one futex address); bumpAndWakeN on this waiter
  // wakes K arbitrary threads from the group with one syscall.
  detail::EpochWaiter& waiterFor(int32_t threadIdx) {
    return waiterBlocks_[static_cast<size_t>(threadIdx / kGroupSize)].waiter;
  }

  // Whether a thread is parked (its sleep bit is set). A hint: the thread may be waking.
  bool isSleeping(int32_t threadIdx) const {
    int32_t group = threadIdx / kGroupSize;
    int32_t bit = threadIdx % kGroupSize;
    return (groupStates_[static_cast<size_t>(group)].sleepMask() & (uint64_t{1} << bit)) != 0;
  }

  // Mark a thread as sleeping. Called before entering EpochWaiter sleep. Sets
  // the thread's bit in its group's sleep mask.
  void enterSleep(int32_t threadIdx) {
    int32_t group = threadIdx / kGroupSize;
    int32_t bit = threadIdx % kGroupSize;
    groupStates_[static_cast<size_t>(group)].word.fetch_or(
        uint64_t{1} << bit, std::memory_order_release);
    totalSleeping_.fetch_add(1, std::memory_order_relaxed);
  }

  // Mark a thread as awake. Called after returning from EpochWaiter sleep, for
  // whatever reason it returned (a wake, a timeout, or never waiting). Clears
  // the thread's bit and takes up one of its group's pending wakes, if any.
  void exitSleep(int32_t threadIdx) {
    int32_t group = threadIdx / kGroupSize;
    int32_t bit = threadIdx % kGroupSize;
    GroupWakeState& gs = groupStates_[static_cast<size_t>(group)];
    // Clear our bit and take up one pending wake, if any, in one step.
    uint64_t w = gs.word.load(std::memory_order_relaxed);
    uint64_t next;
    do {
      next = (w & ~(uint64_t{1} << bit)) -
          (GroupWakeState::pending(w) > 0 ? GroupWakeState::kOnePending : 0);
    } while (!gs.word.compare_exchange_weak(
        w, next, std::memory_order_acq_rel, std::memory_order_relaxed));
    totalSleeping_.fetch_sub(1, std::memory_order_relaxed);
    if (GroupWakeState::pending(w) > 0) {
      wakesInFlight_.fetch_sub(1, std::memory_order_relaxed);
    }
  }

  // Claim a wake in a group that has more sleepers than wakes in flight, wake
  // one of its waiters, and return the index of a sleeper in that group. The
  // futex chooses which waiter wakes, so the index says which group was woken,
  // not which thread; don't reserve work for that thread. Returns -1 if no
  // group has a sleeper to spare. First fit: the waker's NUMA node first, from
  // its first group, then the other nodes, so light work keeps landing on the
  // same few threads near the waker while the rest stay asleep.
  DISPENSO_DLL_ACCESS int32_t claimAndWakeOne();

  // Wake threads in range [0, count) that are sleeping. Serial fork-join wake:
  // for each affected group, bumps the epoch and issues a futex syscall iff
  // sleepers exist in that group. O(numGroups) syscalls in the worst case;
  // superseded by cascadeWakeSeed for the default scheduleBulkToRings path.
  // Kept as a fallback when cascade is disabled at compile time
  // (-DDISPENSO_DISABLE_CASCADE_WAKERANGE).
  DISPENSO_DLL_ACCESS void wakeRange(int32_t count);

  // Wake all sleeping threads. Used during shutdown.
  DISPENSO_DLL_ACCESS void wakeAll();

  // Total number of threads managed by this wake state.
  int32_t numThreads() const {
    return numThreads_;
  }
  // Number of wake groups.
  int32_t numGroups() const {
    return numGroups_;
  }
  // Threads per wake group.
  int32_t groupSize() const {
    return kGroupSize;
  }
  // Largest wake count served by direct claimAndWakeOne calls.
  int32_t branchFactor() const {
    return branchFactor_;
  }
  // Number of threads currently sleeping across all groups.
  int32_t totalSleeping() const {
    return totalSleeping_.load(std::memory_order_relaxed);
  }
  // Claimed wakes not yet taken up by a sleeper leaving its wait, across all
  // groups: threads on their way to look for work. A hint for wake policy;
  // it can briefly disagree with the per-group pending counts it sums.
  int32_t wakesInFlight() const {
    return wakesInFlight_.load(std::memory_order_relaxed);
  }

  // ---- Pattern C cascade for scheduleBulkToRings ----
  //
  // 1-seed 2-level static cascade tree:
  //   Producer wakes seed group (g0) with one bumpAndWakeN.
  //   g0's threads each have a cascade-host slot; on wake they execute a
  //   lambda that wakes one level-2 target group, then runs their own user
  //   work.
  //   level-2 groups' threads each have cascade-host slots that wake one
  //   level-3 target group.
  //
  // Tree shape for N threads (groupSize=G):
  //   level 1: 1 group  (g0)                covers G threads
  //   level 2: G groups                     covers G*G threads
  //   level 3: G*G groups (when needed)     covers G*G*G threads
  //
  // 192 threads / G=8 = 24 groups: levels 1+2 cover 1+8 = 9 groups (72
  // threads). Need level 3 for the remaining 15 groups.

  // Returns the level-2/3 target group for a cascade-host thread, or -1 if
  // this thread is not a cascade host OR if the target group lies outside
  // the wake range [0, count). The count gate matches scheduleBulkToRings's
  // "wake only threads with work" contract: for partial-pool dispatch we
  // don't want cascade hosts firing wakes into empty groups.
  int32_t cascadeTargetFor(int32_t threadIdx, int32_t count) const {
    if (threadIdx < 0 || static_cast<size_t>(threadIdx) >= cascadeTargets_.size()) {
      return -1;
    }
    int32_t target = cascadeTargets_[static_cast<size_t>(threadIdx)];
    int32_t lastGroup = (count - 1) / kGroupSize;
    return (target <= lastGroup) ? target : -1;
  }

  // Wakes one target group: bumps the group's epoch and issues bumpAndWakeN
  // only if the sleepMask is non-zero. Called by cascade-host lambdas.
  void cascadeWake(int32_t targetGroup) {
    uint64_t mask = groupStates_[static_cast<size_t>(targetGroup)].sleepMask();
    auto& waiter = waiterFor(targetGroup * kGroupSize);
    if (mask == 0) {
      waiter.bump();
    } else {
      int32_t numSleepers = detail::countSetBits(mask);
      waiter.bumpAndWakeN(numSleepers, kGroupSize);
    }
  }

  // Single-pass wake for [0, count). Bumps every affected group's epoch and
  // wakes the sleepers in each affected group directly (the central-queue
  // path has no cascade-host lambdas to do it). Returns false on the
  // no-sleepers fast path, true otherwise.
  DISPENSO_DLL_ACCESS bool cascadeWakeSeed(int32_t count);

  // The NUMA node of each wake group's threads (consecutive groups on a node). Set before the
  // state is published; without it all groups count as one node.
  DISPENSO_DLL_ACCESS void setGroupNodes(const std::vector<int32_t>& groupNodes);

 private:
  // Per node (in binding order) its groups [nodeBegin_, nodeEnd_); nodeIndex_ maps a NUMA node
  // number to that order, -1 for nodes without pool threads.
  int32_t numNodes_ = 1;
  std::vector<int32_t> nodeBegin_;
  std::vector<int32_t> nodeEnd_;
  std::vector<int32_t> nodeIndex_;

  decltype(detail::makeAlignedArray<WaiterBlock>(0)) waiterBlocks_;
  decltype(detail::makeAlignedArray<GroupWakeState>(0)) groupStates_;

  // Total sleeping threads. Incremented in enterSleep, decremented in
  // exitSleep (always by the sleeping thread itself — never by claimers).
  // Provides O(1) "no sleepers" fast path for claimAndWakeOne /
  // cascadeWakeSeed, avoiding the O(numGroups) sleep mask scan during
  // sustained bursts.
  alignas(kDestructiveInterferenceSize) std::atomic<int32_t> totalSleeping_{0};
  // Sum of the groups' pending wakes (see wakesInFlight()). Read with
  // totalSleeping_ by the same wake decisions, so it shares its line.
  std::atomic<int32_t> wakesInFlight_{0};

  // Pattern C cascade: cascadeTargets_[threadIdx] = group this thread cascades
  // to on wake, or -1 if not a cascade host. Built at construction.
  std::vector<int32_t> cascadeTargets_;

  int32_t numThreads_;
  int32_t numGroups_;
  int32_t branchFactor_;
};

} // namespace detail
} // namespace dispenso
