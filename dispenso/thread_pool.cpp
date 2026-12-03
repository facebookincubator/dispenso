/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/quanta.h>
#include <dispenso/detail/timestamp.h>
#include <dispenso/thread_pool.h>

#include <chrono>
#include <new>

#if defined DISPENSO_DEBUG
#include <iostream>
#endif // DISPENSO_DEBUG

namespace dispenso {

namespace {
// Fork-join's clock, for the steal grace and the warm window, which only need rough intervals:
// the timestamp counter read without ordering where it advances at a fixed rate, the C++ clock in
// nanoseconds otherwise. Times stay in its ticks; the limits below are converted to ticks once.
struct ForkJoinClock {
  bool counter;
  double ticksPerNs;
  // How long a job is open before waiters take over slots whose awake owners have not claimed
  // them yet: taking them early only serializes the work on the taker.
  int64_t stealGrace;
  // Workers stay warm only for jobs that average at most this long and this far apart.
  int64_t maxWarmGap;
  int64_t maxWarmLen;
};

const ForkJoinClock& forkJoinClock() {
  static const ForkJoinClock clock = [] {
    ForkJoinClock c{false, 1.0, 0, 0, 0};
#if defined(DISPENSO_HAS_TIMESTAMP)
    double ticksPerNs = detail::timestampTicksPerNs();
    if (ticksPerNs > 0) {
      c.counter = true;
      c.ticksPerNs = ticksPerNs;
    }
#endif // DISPENSO_HAS_TIMESTAMP
    c.stealGrace = static_cast<int64_t>(4000 * c.ticksPerNs);
    c.maxWarmGap = static_cast<int64_t>(300000 * c.ticksPerNs);
    c.maxWarmLen = static_cast<int64_t>(300000 * c.ticksPerNs);
    return c;
  }();
  return clock;
}

inline int64_t forkJoinNow() {
#if defined(DISPENSO_HAS_TIMESTAMP)
  if (forkJoinClock().counter) {
    return static_cast<int64_t>(detail::timestampRelaxed());
  }
#endif // DISPENSO_HAS_TIMESTAMP
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

size_t getAdjustedThreadCount(size_t requested) {
  static const size_t maxThreads = []() {
    size_t maxT = std::numeric_limits<size_t>::max();

#if defined(_WIN32) && !defined(__MINGW32__)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif

    char* envThreads = std::getenv("DISPENSO_MAX_THREADS_PER_POOL");

#if defined(_WIN32) && !defined(__MINGW32__)
#pragma warning(pop)
#endif

    if (envThreads) {
      char* end = nullptr;
      maxT = std::strtoul(envThreads, &end, 10);
#if defined DISPENSO_DEBUG
      std::cout << "DISPENSO_MAX_THREADS_PER_POOL = " << maxT << std::endl;
#endif // DISPENSO_DEBUG
    }
    return maxT;
  }();

  return std::min(requested, maxThreads);
}
} // namespace

// Compile-time override: forces all pools to use a fixed spin count.
// When not set, the platform default below is used.
#if defined(DISPENSO_TUNE_FIXED_SPIN_ITERS)
static constexpr int32_t kDefaultSpinLimit = DISPENSO_TUNE_FIXED_SPIN_ITERS;
#elif defined(_WIN32)
// Windows: spin_fixed_200 was ~6% faster (geomean across the tuning set)
// than the adaptive baseline on a 48-thread Xeon Platinum 8259CL Windows
// sweep. WakeByAddressSingle is expensive enough that even a small fixed
// spin is preferable to the adaptive time-based backoff, which tended to
// sleep too aggressively between parallel_for iterations.
static constexpr int32_t kDefaultSpinLimit = 200;
#else
// Linux/macOS: futex/os_sync wake is cheap (~3-5μs per group). Sleep
// aggressively to free SMT siblings for workers. Multiple pools may
// coexist and none has visibility into total system load, so
// conservative sleeping is the safe default.
static constexpr int32_t kDefaultSpinLimit = 400;
#endif

void ThreadPool::PerThreadData::setThread(std::thread&& t) {
  thread_ = std::move(t);
}

void ThreadPool::PerThreadData::stop() {
  running_.store(false, std::memory_order_release);
}

// Per-thread wait using PoolWakeState's per-thread EpochWaiter.
uint32_t ThreadPool::waitOnThread(int32_t threadIdx, uint32_t currentEpoch) {
  auto* ws = detail::consumeLoad(wakeState_);
  assert(ws && "wakeState_ null — threads must not outlive their PoolWakeState");
  if (sleepLengthUs_ > 0) {
    return ws->waiterFor(threadIdx).waitFor(
        currentEpoch, sleepLengthUs_.load(std::memory_order_acquire));
  } else {
    return ws->waiterFor(threadIdx).current();
  }
}

inline bool ThreadPool::PerThreadData::running() {
  return running_.load(std::memory_order_acquire);
}

ThreadPool::ThreadPool(size_t n, size_t poolLoadMultiplier)
    : poolLoadMultiplier_(poolLoadMultiplier),
      poolLoadFactor_(static_cast<ssize_t>(getAdjustedThreadCount(n) * poolLoadMultiplier)),
      numThreads_(static_cast<ssize_t>(getAdjustedThreadCount(n))),
      fjPages_(sizeof(ForkJoinState)),
      fj_(new(fjPages_.data()) ForkJoinState()),
      rings_(std::max(getAdjustedThreadCount(n), size_t{1}), getAdjustedThreadCount(n)),
      stealRings_(
          std::max(
              (getAdjustedThreadCount(n) + kStealRingSharing - 1) / kStealRingSharing,
              size_t{1}),
          (getAdjustedThreadCount(n) + kStealRingSharing - 1) / kStealRingSharing) {
  detail::registerFineSchedulerQuanta();
#if defined DISPENSO_DEBUG
  assert(poolLoadMultiplier > 0);
#endif // DISPENSO_DEBUG

  size_t adjustedN = static_cast<size_t>(numThreads_);
  // Set up per-thread ring counts and wake state.
  if (adjustedN > 0) {
    numRings_.store(adjustedN, std::memory_order_release);
    numStealRings_.store(
        (adjustedN + stealRingSharing_ - 1) / stealRingSharing_, std::memory_order_release);
    auto ws = detail::makeAligned<detail::PoolWakeState>(static_cast<int32_t>(adjustedN));
    auto* rawWs = ws.get();
    wakeStateGraveyard_.push_back(std::move(ws));
    DISPENSO_TSAN_ANNOTATE_HAPPENS_BEFORE(&wakeState_);
    wakeState_.store(rawWs, std::memory_order_release);
  }

  // All threads start as "not working" — they haven't entered their work loops yet.
  numNotWorking_.store(static_cast<int32_t>(adjustedN), std::memory_order_relaxed);

  for (size_t i = 0; i < adjustedN; ++i) {
    threads_.emplace_back();
    int32_t ringIdx = static_cast<int32_t>(i);
    if (enableEpochWaiter_) {
      threads_.back().setThread(std::thread([this, &back = threads_.back(), ringIdx]() {
        threadLoopWake(back, ringIdx);
      }));
    } else {
      threads_.back().setThread(std::thread([this, &back = threads_.back(), ringIdx]() {
        threadLoopPoll(back, ringIdx);
      }));
    }
  }
}

ThreadPool::PerThreadData::~PerThreadData() {}

// Fixed-spin sleep strategy: workers iterate the work-finding loop up to
// kSpinLimit times before parking. kSpinCheckInterval bounds the "lean
// spin" warmup phase where threads only check their own ring (no central
// queue).
// Override via -DDISPENSO_TUNE_SPIN_CHECK_INTERVAL / -DDISPENSO_TUNE_FIXED_SPIN_ITERS.
#if defined(DISPENSO_TUNE_SPIN_CHECK_INTERVAL)
static constexpr int kSpinCheckInterval = DISPENSO_TUNE_SPIN_CHECK_INTERVAL;
#elif defined(__APPLE__)
// macOS: os_sync wake is faster than Linux futex, so threads can sleep/wake
// more quickly. Check more frequently to keep spin duration accurate.
static constexpr int kSpinCheckInterval = 32;
#elif defined(_WIN32)
// Windows: WaitOnAddress is expensive per-call. Spin longer between checks
// to reduce sleep/wake transitions.
static constexpr int kSpinCheckInterval = 256;
#else
static constexpr int kSpinCheckInterval = 64;
#endif

// How often idle threads check the central queue during the spin phase.
// Between checks, threads only inspect their ring (no CAS contention).
// Staggered by thread index so ~1/kQueueCheckInterval threads check
// per iteration, reducing try_dequeue contention from idle threads.
// Must be a power of 2 for fast bitmask check.
#if defined(DISPENSO_TUNE_QUEUE_CHECK_INTERVAL)
static constexpr int kQueueCheckInterval = DISPENSO_TUNE_QUEUE_CHECK_INTERVAL;
#else
static constexpr int kQueueCheckInterval = 8;
#endif

// How often an idle worker looks for a fork-join job: on its first idle iteration and then
// every this many. Checking on every iteration made each spin iteration about 45 ns slower on
// a 112-thread Xeon; workers then spun longer before parking, producers more often relied on
// those spinners instead of waking sleepers, and a heavy-work TaskSet tree ran 5-8% slower.
// Every 8th iteration costs nothing measurable and still notices a job within a microsecond.
static constexpr int kForkJoinCheckInterval = 8;
static_assert(
    (kForkJoinCheckInterval & (kForkJoinCheckInterval - 1)) == 0,
    "kForkJoinCheckInterval must be a power of 2");

static_assert(
    (kSpinCheckInterval & (kSpinCheckInterval - 1)) == 0,
    "kSpinCheckInterval must be a power of 2");
static_assert(
    (kQueueCheckInterval & (kQueueCheckInterval - 1)) == 0,
    "kQueueCheckInterval must be a power of 2");

void ThreadPool::markWorkDone(bool& isWorking) {
  if (!isWorking) {
    numNotWorking_.fetch_sub(1, std::memory_order_relaxed);
    isWorking = true;
  }
}

void ThreadPool::markIdle(bool& isWorking) {
  if (isWorking) {
    numNotWorking_.fetch_add(1, std::memory_order_relaxed);
    isWorking = false;
  }
}

template <bool kUseWakeSleep>
void ThreadPool::threadLoopImpl(PerThreadData& data, int32_t ringIndex) {
  moodycamel::ConsumerToken ctoken(work_);
  moodycamel::ProducerToken ptoken(work_);

  bool preferRing = false;

  detail::PerPoolPerThreadInfo::registerPool(this, &ptoken, ringIndex);
  auto* ws = detail::consumeLoad(wakeState_);
  assert(ws && "wakeState_ null — threads must not outlive their PoolWakeState");
  // Like wakeState_, the ring count changes only while every worker is stopped (resizeLocked).
  const size_t myRings = numRings_.load(std::memory_order_acquire);
  uint32_t epoch = ws->waiterFor(ringIndex).current();
  size_t myRingIndex = static_cast<size_t>(ringIndex);
  Ring& myRing = rings_[myRingIndex];
  size_t myStealIdx = static_cast<size_t>(ringIndex) / stealRingSharing_;
  StealRing& myStealRing = stealRings_[myStealIdx];

  int failCount = 0;
  bool isWorking = false;
  uint64_t fjSeen = 0;
  ForkJoinState& fj = *fj_;
  int64_t fjWarmUntil = 0;

  while (data.running()) {
    // While warm (closely spaced jobs) look on every iteration: the next job is what we wait for.
    int fjCheckMask = fjWarmUntil != 0 ? 0 : kForkJoinCheckInterval - 1;
    if ((failCount & fjCheckMask) == 0 && fj.gen.load(std::memory_order_relaxed) != fjSeen &&
        forkJoinParticipate(ringIndex, fjSeen, ws, myRings)) {
      markWorkDone(isWorking);
      failCount = 0;
      int64_t warm = fj.warmTicks.load(std::memory_order_relaxed);
      fjWarmUntil = warm > 0 ? forkJoinNow() + warm : 0;
      continue;
    }
    int localWorkDone = 0;
    bool checkQueue = (failCount < kSpinCheckInterval) ||
        (((failCount + ringIndex) & (kQueueCheckInterval - 1)) == 0);
    while (tryFindAndExecuteWork(
        myRing, myStealRing, myStealIdx, ctoken, preferRing, failCount, checkQueue)) {
      ++localWorkDone;
      if (localWorkDone >= kWorkBatchSize) {
        workRemaining_.fetch_sub(localWorkDone, std::memory_order_relaxed);
        localWorkDone = 0;
      }
      failCount = 0;
      checkQueue = true;
    }
    if (localWorkDone > 0) {
      markWorkDone(isWorking);
      workRemaining_.fetch_sub(localWorkDone, std::memory_order_relaxed);
      failCount = 0;
      continue;
    }

    ++failCount;

    if (failCount < kSpinCheckInterval) {
      detail::cpuRelax();
      continue;
    }

    // Steal ring check (deferred from lean phase).
    {
      OnceFunction stealTask;
      if (myStealRing.try_pop(stealTask)) {
        markWorkDone(isWorking);
        executeNext(std::move(stealTask));
        failCount = 0;
        continue;
      }
    }

    // Intentional second increment: lean-phase failures (above) count once,
    // full-phase failures count twice. kDefaultSpinLimit is tuned assuming
    // this two-rate progression.
    ++failCount;

    detail::cpuRelax();

    if (failCount >= kDefaultSpinLimit) {
      if (fjWarmUntil != 0) {
        // Closely spaced fork-join jobs: keep spinning so the next one finds us awake.
        if (forkJoinNow() < fjWarmUntil) {
          failCount = kSpinCheckInterval;
          continue;
        }
        fjWarmUntil = 0;
      }
      markIdle(isWorking);
      if (kUseWakeSleep) {
        ws->enterSleep(ringIndex);
        if (!data.running()) {
          ws->exitSleep(ringIndex);
          break;
        }
        // A fork-join producer bumps sleepers' epochs only if it sees them asleep after it
        // publishes the job (see tryForkJoin). Pairs with its fence there: either it sees our
        // sleep bit, or we see its job here and do not park through it.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (fj.gen.load(std::memory_order_relaxed) != fjSeen) {
          ws->exitSleep(ringIndex);
          failCount = 0;
          continue;
        }
      }
      const uint32_t preWaitEpoch = epoch;
      epoch = waitOnThread(ringIndex, epoch);
      if (kUseWakeSleep) {
        ws->exitSleep(ringIndex);
      }
      // centralQueueNonEmpty_ is a cheap hint and is allowed to be wrong: a
      // worker clearing it after a failed dequeue can overwrite a concurrent
      // producer's store, leaving a task queued while the hint reads empty.
      // Nothing on the normal path looks at the queue once the hint is clear,
      // so this probe is what bounds how long such a task can sit there.
      //
      // An unchanged epoch means no producer signalled us, which is exactly
      // when the hint may be stale, so consult the queue directly and repair
      // it. A signalled wake needs no probe -- the producer that signalled also
      // set the hint -- and confining it to timeout wakes, storing only when
      // the queue is genuinely non-empty, keeps it off the busy path.
      if (epoch == preWaitEpoch && work_.size_approx() != 0) {
        centralQueueNonEmpty_.store(true, std::memory_order_relaxed);
      }
      failCount = 0;
    }
  }

  markIdle(isWorking);
}

void ThreadPool::forkJoinRun(size_t slot) {
  ForkJoinState& fj = *fj_;
#if defined(__cpp_exceptions)
  try {
    fj.run(fj.ctx, slot);
  } catch (...) {
    if (!fj.failed.exchange(true, std::memory_order_acq_rel)) {
      fj.exception = std::current_exception();
    }
  }
#else
  fj.run(fj.ctx, slot);
#endif // __cpp_exceptions
}

struct ThreadPool::ForkJoinPolicy {
  ThreadPool& pool;
  size_t numSlots;
  size_t owners;
  detail::PoolWakeState* ws;
  size_t rings;
  size_t startRing = 0;
  // Whether the job is old enough that an owner that has not claimed its slot yet is late.
  bool late = false;

  // wakeState and numRings are the participant's own copies of the pool's (see
  // forkJoinParticipate and tryForkJoin), so a job does not read those lines again.
  ForkJoinPolicy(
      ThreadPool& p,
      const detail::ForkJoinTree::View& job,
      size_t numOwners,
      detail::PoolWakeState* wakeState,
      size_t numRings)
      : pool(p), numSlots(job.shape.numSlots), owners(numOwners), ws(wakeState), rings(numRings) {}

  // The grace is the job's age, not a waiter's: when a whole group is late, its slots are then
  // taken back to back, by several takers, instead of each costing another grace period.
  bool isLate() {
    if (!late) {
      late = forkJoinNow() - pool.fj_->startTicks.load(std::memory_order_relaxed) >=
          forkJoinClock().stealGrace;
    }
    return late;
  }
  // Helping (as opposed to waiting) only pays once owners are late.
  bool shouldHelp() {
    return isLate();
  }
  // Take an unclaimed slot when its owner cannot claim it soon: no pool thread owns it, the
  // owner is parked, or the owner is late.
  bool mayTake(size_t slot) {
    if (isLate()) {
      return true;
    }
    // Inverse of the owner ranges [r * n / owners, (r + 1) * n / owners).
    size_t owner = ((slot + 1) * owners - 1) / numSlots;
    return owner >= rings || ws->isSleeping(static_cast<int32_t>(owner));
  }
  void run(size_t slot) {
    pool.forkJoinRun(slot);
  }
  // A slot we wait on may be blocked on other pool work (e.g. a task that releases a latch), so
  // look for some now and then, as TaskSet::wait does. The workRemaining_ check keeps the ring
  // scan off the path when the pool has no tasks.
  void idle(size_t spins) {
    if ((spins & (kForkJoinPoolWorkInterval - 1)) == kForkJoinPoolWorkInterval - 1 &&
        pool.workRemaining_.load(std::memory_order_relaxed) > 0 &&
        (pool.tryExecuteNext() || pool.tryExecuteNextFromRings(startRing))) {
      return;
    }
    detail::cpuRelax();
  }
};

bool ThreadPool::forkJoinParticipate(
    int32_t ringIndex,
    uint64_t& seenGen,
    detail::PoolWakeState* ws,
    size_t rings) {
  ForkJoinState& fj = *fj_;
  uint64_t gen = fj.gen.load(std::memory_order_acquire);
  seenGen = gen;
  if (!(gen & 1)) {
    return false;
  }
  // Acquire pairs with tryForkJoin's release store of fj.slots; if fj.gen has moved on since,
  // the slot count may belong to a later job, so leave this one (we will see the new one).
  size_t numSlots = fj.slots.load(std::memory_order_acquire);
  if (fj.gen.load(std::memory_order_relaxed) != gen) {
    return false;
  }
  size_t owner = static_cast<size_t>(ringIndex);
  size_t owners = fj.owners.load(std::memory_order_relaxed);
  if (owner >= owners) {
    // Not a participant (e.g. the loop's maxThreads leaves us out).
    return false;
  }
  if (fj.cascade.load(std::memory_order_relaxed)) {
    // Wake our cascade target group before starting our own slots.
    int32_t wakeCount = static_cast<int32_t>(std::min(owners, rings));
    int32_t target = ws->cascadeTargetFor(ringIndex, wakeCount);
    if (target >= 0) {
      ws->cascadeWake(target);
    }
  }
  auto job = fj.tree.view(gen, numSlots, fj.gen);
  ForkJoinPolicy policy(*this, job, owners, ws, rings);
  size_t ran =
      fj.tree.participate(job, owner * numSlots / owners, (owner + 1) * numSlots / owners, policy);
  return ran > 0;
}

bool ThreadPool::tryForkJoin(
    size_t numSlots,
    size_t numOwners,
    size_t callerOwner,
    void (*run)(void*, size_t),
    void* ctx) {
  ForkJoinState& fj = *fj_;
  if (numSlots < 2 || numSlots > detail::ForkJoinTree::kMaxSlots || numOwners == 0 ||
      numOwners > numSlots || callerOwner >= numOwners) {
    return false;
  }
  auto* ws = detail::consumeLoad(wakeState_);
  if (!ws) {
    return false;
  }
  bool expected = false;
  if (fj.busy.load(std::memory_order_relaxed) ||
      !fj.busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
    return false;
  }
  // Keep workers warm for about twice the recent gap between jobs plus a job's length (a worker
  // that finishes early also waits out the rest of the job), but only for jobs that come at
  // least as close together as they are long: then the spinning costs at most about three times
  // the job's own CPU, and a wake (tens of us) is a real part of each job. For long jobs it is
  // not, and workers spinning through the rest of the job slow their SMT siblings that are
  // still working.
  int64_t start = forkJoinNow();
  // Clamp the gap so a long idle period is forgotten after a few close jobs.
  const ForkJoinClock& clock = forkJoinClock();
  int64_t gap =
      fj.endTicks != 0 ? std::min(start - fj.endTicks, 4 * clock.maxWarmGap) : clock.maxWarmGap;
  fj.gapAvgTicks = fj.gapAvgTicks != 0 ? (3 * fj.gapAvgTicks + gap) / 4 : gap;
  bool warm = fj.gapAvgTicks <= clock.maxWarmGap && fj.lenAvgTicks <= clock.maxWarmLen &&
      fj.gapAvgTicks <= fj.lenAvgTicks;
  // Workers read the window after each job; move it only when it changes by more than an
  // eighth, so steady jobs do not invalidate the line every time.
  int64_t warmTicks = warm ? 2 * fj.gapAvgTicks + fj.lenAvgTicks : 0;
  int64_t oldWarmTicks = fj.warmTicks.load(std::memory_order_relaxed);
  int64_t warmDiff = warmTicks > oldWarmTicks ? warmTicks - oldWarmTicks : oldWarmTicks - warmTicks;
  if ((warmTicks == 0) != (oldWarmTicks == 0) || warmDiff > oldWarmTicks / 8) {
    fj.warmTicks.store(warmTicks, std::memory_order_relaxed);
  }
  if (fj.run != run) {
    fj.run = run;
  }
  if (fj.ctx != ctx) {
    fj.ctx = ctx;
  }
  if (fj.owners.load(std::memory_order_relaxed) != numOwners) {
    fj.owners.store(numOwners, std::memory_order_relaxed);
  }
  uint64_t closed = fj.gen.load(std::memory_order_relaxed);
  fj.tree.reserve(numSlots, closed);
  // Release: a reader that sees this count also sees the previous job closed (see
  // forkJoinParticipate).
  if (fj.slots.load(std::memory_order_relaxed) != numSlots) {
    fj.slots.store(numSlots, std::memory_order_release);
  }
  const size_t rings = numRings_.load(std::memory_order_acquire);
  int32_t wakeCount = static_cast<int32_t>(std::min(numOwners, rings));
  bool cascade = enableEpochWaiter_.load(std::memory_order_acquire) && ws->totalSleeping() > 0;
  if (fj.cascade.load(std::memory_order_relaxed) != cascade) {
    fj.cascade.store(cascade, std::memory_order_relaxed);
  }
  fj.startTicks.store(start, std::memory_order_relaxed);
  // Release: a reader that sees the job sees its fields and the tree storage.
  fj.gen.store(closed + 1, std::memory_order_release);

  // Spinning owners see fj.gen change. Parked ones are woken as a tree: the caller bumps every
  // owner group's epoch (so nobody parks on a stale one) and wakes group 0, and each cascade
  // host wakes its target group as it joins, so the futex wakes happen in parallel instead of
  // one after another here. A host that is busy elsewhere delays its target group, and the
  // slots of threads that stay parked are taken by the other participants.
  int32_t lastGroup = (wakeCount - 1) / ws->groupSize();
  if (cascade) {
    for (int32_t g = 1; g <= lastGroup; ++g) {
      ws->waiterFor(g * ws->groupSize()).bump();
    }
    ws->cascadeWake(0);
  } else if (enableEpochWaiter_.load(std::memory_order_relaxed)) {
    // Nobody was asleep when we looked, but a worker may have been about to park, having last
    // looked at fj.gen before we stored it. Pairs with the fence after a worker's enterSleep:
    // either it sees the job, or we see it asleep now and wake its group. That takes a narrow
    // window, so the groups are simply woken one after another.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (ws->totalSleeping() > 0) {
      for (int32_t g = 0; g <= lastGroup; ++g) {
        ws->waiterFor(g * ws->groupSize()).bumpAndWakeAll();
      }
    }
  }

  auto job = fj.tree.view(closed + 1, numSlots, fj.gen);
  ForkJoinPolicy policy(*this, job, numOwners, ws, rings);
  fj.tree.runOwned(
      job, callerOwner * numSlots / numOwners, (callerOwner + 1) * numSlots / numOwners, policy);
  fj.tree.joinAll(job, policy);
  std::exception_ptr failure;
  if (fj.failed.load(std::memory_order_acquire)) {
    failure = std::move(fj.exception);
    fj.exception = nullptr;
    fj.failed.store(false, std::memory_order_relaxed);
  }
  fj.endTicks = forkJoinNow();
  int64_t len = fj.endTicks - start;
  fj.lenAvgTicks = fj.lenAvgTicks != 0 ? (3 * fj.lenAvgTicks + len) / 4 : len;
  // Every slot is claimed and finished, so no further claim can succeed; close the job.
  fj.gen.store(closed + 2, std::memory_order_release);
  fj.busy.store(false, std::memory_order_release);
#if defined(__cpp_exceptions)
  if (failure) {
    std::rethrow_exception(failure);
  }
#endif // __cpp_exceptions
  return true;
}

// Explicit instantiations so the linker finds them.
template void ThreadPool::threadLoopImpl<true>(PerThreadData&, int32_t);
template void ThreadPool::threadLoopImpl<false>(PerThreadData&, int32_t);

void ThreadPool::resizeLocked(ssize_t sn) {
  sn = getAdjustedThreadCount(sn);

  assert(sn >= 0);
  size_t n = static_cast<size_t>(sn);

  if (n == threads_.size()) {
    return;
  }

  // Stop ALL threads, drain work, rebuild wake state, restart.
  // Resize is a rare operation; correctness and simplicity take priority
  // over performance here. We must stop all threads before rebuilding
  // wakeState_ because sleeping threads hold references to EpochWaiters
  // inside the wake state — replacing it while threads sleep would
  // invalidate those futex addresses.
  for (auto& t : threads_) {
    t.stop();
  }
  {
    auto* ws = detail::consumeLoad(wakeState_);
    if (ws) {
      ws->wakeAll();
    }
  }

  // Drain central queue while threads are stopping
  while (tryExecuteNext()) {
  }

  for (auto& t : threads_) {
    t.thread_.join();
  }
  threads_.clear();

  // Drain all rings in the arena (including shadow entries from prior resize-up)
  for (size_t i = 0; i < rings_.size(); ++i) {
    OnceFunction task;
    while (rings_[i].try_pop(task)) {
      task();
    }
  }
  for (size_t i = 0; i < stealRings_.size(); ++i) {
    OnceFunction task;
    while (stealRings_[i].try_pop(task)) {
      task();
    }
  }

  // Rebuild infrastructure for new size — no lock needed.
  // Pool threads are stopped. External schedule() calls use atomic loads
  // and ConcurrentObjectArena (stable pointers) — safe to race.
  if (n > 0) {
    if (n > rings_.size()) {
      rings_.grow_by(n - rings_.size());
    }
    numRings_.store(n, std::memory_order_release);

    size_t newNumSteal = (n + stealRingSharing_ - 1) / stealRingSharing_;
    if (newNumSteal > stealRings_.size()) {
      stealRings_.grow_by(newNumSteal - stealRings_.size());
    }
    numStealRings_.store(newNumSteal, std::memory_order_release);

    auto newWake = detail::makeAligned<detail::PoolWakeState>(static_cast<int32_t>(n));
    auto* rawNewWake = newWake.get();
    // Retained for the lifetime of the pool — never freed here. Freeing a retired
    // PoolWakeState would race a concurrent lock-free schedule() that still holds
    // the old wakeState_ pointer (use-after-free). See wakeStateGraveyard_ docs.
    wakeStateGraveyard_.push_back(std::move(newWake));
    DISPENSO_TSAN_ANNOTATE_HAPPENS_BEFORE(&wakeState_);
    wakeState_.store(rawNewWake, std::memory_order_release);
  } else {
    numStealRings_.store(0, std::memory_order_release);
    wakeState_.store(nullptr, std::memory_order_release);
  }

  poolLoadFactor_.store(static_cast<ssize_t>(n * poolLoadMultiplier_), std::memory_order_relaxed);
  numThreads_.store(sn, std::memory_order_relaxed);
  numNotWorking_.store(static_cast<int32_t>(n), std::memory_order_relaxed);

  // Start new threads (after counter setup so a thread that immediately finds
  // work can safely decrement numNotWorking_ without being overwritten).
  for (size_t i = 0; i < n; ++i) {
    threads_.emplace_back();
    int32_t ringIdx = static_cast<int32_t>(i);
    if (enableEpochWaiter_.load(std::memory_order_acquire)) {
      threads_.back().setThread(std::thread([this, &back = threads_.back(), ringIdx]() {
        threadLoopWake(back, ringIdx);
      }));
    } else {
      threads_.back().setThread(std::thread([this, &back = threads_.back(), ringIdx]() {
        threadLoopPoll(back, ringIdx);
      }));
    }
  }

  if (!sn) {
    // Pool will run future tasks inline since we have no threads, but we still need to empty
    // current set of tasks
    while (tryExecuteNext()) {
    }
  }
}

ThreadPool::~ThreadPool() {
#if defined DISPENSO_DEBUG
  assert(outstandingTaskSets_.load(std::memory_order_acquire) == 0);
#endif // DISPENSO_DEBUG

  // Strictly speaking, it is unnecessary to lock this in the destructor; however, it could be a
  // useful diagnostic to learn that the mutex is already locked when we reach this point.
  std::unique_lock<std::mutex> lk(threadsMutex_, std::try_to_lock);
  assert(lk.owns_lock());

  // Mark all threads as stopped first, then wake them all at once.
  // One-at-a-time stop+wake is fragile: a wake() can reach an already-awake
  // thread while another remains sleeping, forcing it to wait for the epoch
  // timeout to notice the stop flag.
  for (auto& t : threads_) {
    t.stop();
  }
  {
    auto* ws = detail::consumeLoad(wakeState_);
    if (ws) {
      ws->wakeAll();
    }
  }

  while (tryExecuteNext()) {
  }

  for (auto& t : threads_) {
    t.thread_.join();
  }
  threads_.clear();

  // Drain central queue
  while (tryExecuteNext()) {
  }

  // Drain all rings in the arena (including shadow entries)
  for (size_t i = 0; i < rings_.size(); ++i) {
    OnceFunction task;
    while (rings_[i].try_pop(task)) {
      task();
    }
  }
  for (size_t i = 0; i < stealRings_.size(); ++i) {
    OnceFunction task;
    while (stealRings_[i].try_pop(task)) {
      task();
    }
  }
  // wakeState_ graveyard freed by RAII (vector destructor)
  fj_->~ForkJoinState();
}
ThreadPool& globalThreadPool() {
  // It should be illegal to access globalThreadPool after exiting main.
  // We default to hardware threads minus one because the calling thread usually is involved in
  // computation.
  static ThreadPool pool(std::thread::hardware_concurrency() - 1);
  return pool;
}

void resizeGlobalThreadPool(size_t numThreads) {
  globalThreadPool().resize(static_cast<ssize_t>(numThreads));
}

} // namespace dispenso
