/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Wake infrastructure for ThreadPool's fork-join and central queue scheduling.
//
// Threads are partitioned into wake groups of groupSize consecutive threads.
// Each group shares one EpochWaiter (one futex address) and one atomic sleep
// mask. Small wakes claim individual sleepers (claimAndWakeOne). Large wakes
// (cascadeWakeSeed) bump and wake every affected group directly; on the
// fork-join ring path, woken cascade-host threads additionally run pre-staged
// cascadeWake tasks for further groups (see "Pattern C cascade" below).
//
// Invariants the wake paths rely on:
//  - A sleeping thread's bit is set only by that thread (enterSleep), and the
//    thread clears it again itself on every return from its wait (exitSleep),
//    including timeouts. Wakers may also clear a bit early (tryClaimSleeper)
//    to claim the wake; the atomic test-and-clear lets exactly one waker win.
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
// BranchFactor: the largest wake count ThreadPool serves with direct
// claimAndWakeOne calls; larger wakes go through cascadeWakeSeed.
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

// Per-group state. sleepMask: bit i set when thread i in the group is sleeping
// on the group's EpochWaiter. Wakers may atomically test-and-clear bits to
// claim exclusive wake responsibility (e.g. for targeted wakes via
// claimAndWakeOne).
struct DISPENSO_INTERFERENCE_ALIGNED GroupWakeState {
  std::atomic<uint64_t> sleepMask{0};
};

// Maximum number of threads that share a single wake group (one futex address).
static constexpr int32_t kMaxThreadsPerWakeGroup = 64;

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
//  - tryClaimSleeper: safe to call from any thread (atomic test-and-clear)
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
  //  - branchFactor: largest wake count served by direct claimAndWakeOne calls;
  //    larger wakes go through the cascade (ThreadPool's bulk-enqueue path).
  DISPENSO_DLL_ACCESS PoolWakeState(
      int32_t numThreads,
#if defined(DISPENSO_TUNE_WAKE_GROUP_SIZE)
      int32_t groupSize = DISPENSO_TUNE_WAKE_GROUP_SIZE,
#else
      // Default G=8 on all platforms. It won the Linux group-size sweep
      // (smaller groups reduce steal-ring and group-futex contention), and the
      // Windows sweep was flat across group sizes; see
      // docs/development/architecture/wake_tuning.md.
      int32_t groupSize = 8,
#endif
      int32_t branchFactor = kDefaultWakeBranchFactor);

  DISPENSO_DLL_ACCESS ~PoolWakeState();

  // Non-copyable, non-movable
  PoolWakeState(const PoolWakeState&) = delete;
  PoolWakeState& operator=(const PoolWakeState&) = delete;

  // Get the EpochWaiter for a specific thread's group. All threads in a group
  // share one EpochWaiter (one futex address); bumpAndWakeN on this waiter
  // wakes K arbitrary threads from the group with one syscall.
  detail::EpochWaiter& waiterFor(int32_t threadIdx) {
    return waiterBlocks_[static_cast<size_t>(threadIdx / groupSize_)].waiter;
  }

  // Whether a thread is parked (its sleep bit is set). A hint: the thread may be waking.
  bool isSleeping(int32_t threadIdx) const {
    int32_t group = threadIdx / groupSize_;
    int32_t bit = threadIdx % groupSize_;
    return (groupStates_[static_cast<size_t>(group)].sleepMask.load(std::memory_order_relaxed) &
            (uint64_t{1} << bit)) != 0;
  }

  // Mark a thread as sleeping. Called before entering EpochWaiter sleep. Sets
  // the thread's bit in its group's sleep mask.
  void enterSleep(int32_t threadIdx) {
    int32_t group = threadIdx / groupSize_;
    int32_t bit = threadIdx % groupSize_;
    groupStates_[static_cast<size_t>(group)].sleepMask.fetch_or(
        uint64_t{1} << bit, std::memory_order_release);
    totalSleeping_.fetch_add(1, std::memory_order_relaxed);
  }

  // Mark a thread as awake. Called after returning from EpochWaiter sleep.
  // Clears the thread's bit in its group's sleep mask. This handles the
  // timeout-wake case where no waker cleared the bit.
  void exitSleep(int32_t threadIdx) {
    int32_t group = threadIdx / groupSize_;
    int32_t bit = threadIdx % groupSize_;
    groupStates_[static_cast<size_t>(group)].sleepMask.fetch_and(
        ~(uint64_t{1} << bit), std::memory_order_relaxed);
    totalSleeping_.fetch_sub(1, std::memory_order_relaxed);
  }

  // Atomically try to claim a sleeping thread for waking. Returns true if we
  // cleared the bit (we own the wake and should call bumpAndWake on the
  // thread's waiter); false if the thread was already awake or claimed by
  // another waker.
  bool tryClaimSleeper(int32_t threadIdx) {
    int32_t group = threadIdx / groupSize_;
    int32_t bit = threadIdx % groupSize_;
    uint64_t bitMask = uint64_t{1} << bit;
    uint64_t prev = groupStates_[static_cast<size_t>(group)].sleepMask.fetch_and(
        ~bitMask, std::memory_order_acq_rel);
    return (prev & bitMask) != 0;
  }

  // Claim a sleeping thread, wake it, and return its index. Proactive wake:
  // atomically claims the sleeper (clears its bit so subsequent callers see
  // fewer sleepers), bumps its waiter, and returns the thread index. The
  // caller can then push work directly to that thread's ring so it's waiting
  // when the thread wakes. Returns -1 if no sleeping threads.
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
    return groupSize_;
  }
  // Largest wake count served by direct claimAndWakeOne calls.
  int32_t branchFactor() const {
    return branchFactor_;
  }
  // Number of threads currently sleeping across all groups.
  int32_t totalSleeping() const {
    return totalSleeping_.load(std::memory_order_relaxed);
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
    int32_t lastGroup = (count - 1) / groupSize_;
    return (target <= lastGroup) ? target : -1;
  }

  // Wakes one target group: bumps the group's epoch and issues bumpAndWakeN
  // only if the sleepMask is non-zero. Called by cascade-host lambdas.
  void cascadeWake(int32_t targetGroup) {
    uint64_t mask =
        groupStates_[static_cast<size_t>(targetGroup)].sleepMask.load(std::memory_order_relaxed);
    auto& waiter = waiterFor(targetGroup * groupSize_);
    if (mask == 0) {
      waiter.bump();
    } else {
      int32_t numSleepers = detail::countSetBits(mask);
      waiter.bumpAndWakeN(numSleepers, groupSize_);
    }
  }

  // Single-pass wake for [0, count). Bumps every affected group's epoch and
  // wakes the sleepers in each affected group directly (the central-queue
  // path has no cascade-host lambdas to do it). Returns false on the
  // no-sleepers fast path, true otherwise.
  DISPENSO_DLL_ACCESS bool cascadeWakeSeed(int32_t count);

 private:
  decltype(detail::makeAlignedArray<WaiterBlock>(0)) waiterBlocks_;
  decltype(detail::makeAlignedArray<GroupWakeState>(0)) groupStates_;

  // Round-robin hint for single-wake: avoids scanning all groups when only
  // one thread needs waking (schedule, Future). Relaxed — no correctness
  // concern if stale, just a perf hint.
  alignas(kDestructiveInterferenceSize) std::atomic<int32_t> nextWakeGroup_{0};

  // Total sleeping threads. Incremented in enterSleep, decremented in
  // exitSleep (always by the sleeping thread itself — never by claimers).
  // Provides O(1) "no sleepers" fast path for claimAndWakeOne /
  // cascadeWakeSeed, avoiding the O(numGroups) sleep mask scan during
  // sustained bursts.
  alignas(kDestructiveInterferenceSize) std::atomic<int32_t> totalSleeping_{0};

  // Precomputed wrap-around table: nextGroupTable_[i] = (i + 1) % numGroups_.
  // Avoids modulo in the hot path.
  std::unique_ptr<int32_t[]> nextGroupTable_;

  // Pattern C cascade: cascadeTargets_[threadIdx] = group this thread cascades
  // to on wake, or -1 if not a cascade host. Built at construction.
  std::vector<int32_t> cascadeTargets_;

  int32_t numThreads_;
  int32_t numGroups_;
  int32_t groupSize_;
  int32_t branchFactor_;
};

} // namespace detail
} // namespace dispenso
