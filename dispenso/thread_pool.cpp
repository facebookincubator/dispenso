/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/cpu_set.h>
#include <dispenso/detail/adapt_topology.h>
#include <dispenso/detail/buffer_cache.h>
#include <dispenso/detail/quanta.h>
#include <dispenso/detail/thread_state.h>
#include <dispenso/detail/timestamp.h>
#include <dispenso/detail/ws_job.h>
#include <dispenso/thread_pool.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <new>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif // __linux__

#if defined DISPENSO_DEBUG
#include <iostream>
#endif // DISPENSO_DEBUG

// Pool threads are bound to the NUMA nodes the process may run on, each thread to the CPUs of one
// node (free to move within it). A pool of up to 8 threads stays on its creator's node, beside the
// thread that feeds it and the data that thread touched (spread over both sockets of a two-socket
// Xeon, such pools ran queue-fed work 1.4-2x slower); a larger one spreads over the nodes, which
// gives memory-bound loops over data the pool touches the bandwidth of every node (13-37% faster at
// 32-64 threads than filling one node first). Left alone, Linux starts new threads near their
// creator and moves the excess to other nodes only over most of a second; until then threads pile
// up on shared CPUs, and a job's caller waits up to a scheduler tick for a participant that is
// runnable but not running. Define DISPENSO_POOL_NUMA_SPREAD=0 to leave placement to the OS.
#if !defined(DISPENSO_POOL_NUMA_SPREAD)
#define DISPENSO_POOL_NUMA_SPREAD 1
#endif // DISPENSO_POOL_NUMA_SPREAD

namespace {
// The node sets in binding order, and each set's NUMA node number.
struct NodeSets {
  std::vector<dispenso::CpuSet> sets;
  std::vector<int32_t> nodes;
};

// The CPUs of each NUMA node the process may run on (its affinity mask, so taskset and cgroup
// limits hold), one set per node that has any, the creating thread's node first. Empty when that is
// one node or fewer, or where binding is not supported, so threads stay where the OS puts them. The
// mask is the process's, not the creating thread's, so a pool created from another pool's (bound)
// thread can still use every node.
std::shared_ptr<const NodeSets> processNodeSets() {
  auto sets = std::make_shared<NodeSets>();
#if DISPENSO_POOL_NUMA_SPREAD && defined(__linux__)
  const int32_t nodes = dispenso::CpuSet::totalNumaNodes();
  if (nodes < 2) {
    return sets;
  }
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(getpid(), sizeof(allowed), &allowed) != 0) {
    return sets;
  }
  const int32_t home = dispenso::CpuSet::currentNumaNode();
  for (int32_t i = 0; i < nodes; ++i) {
    // The creator's node first, then the others in order.
    const int32_t node = home >= 0 && home < nodes ? (home + i) % nodes : i;
    const dispenso::CpuSet& nodeSet = dispenso::CpuSet::node(node);
    dispenso::CpuSet set;
    for (int32_t c = 0; c < CPU_SETSIZE; ++c) {
      if (CPU_ISSET(c, &allowed) && nodeSet.contains(c)) {
        set.add(c);
      }
    }
    if (set.count() > 0) {
      sets->sets.push_back(set);
      sets->nodes.push_back(node);
    }
  }
  if (sets->sets.size() < 2) {
    sets->sets.clear();
    sets->nodes.clear();
  }
#endif // DISPENSO_POOL_NUMA_SPREAD && __linux__
  return sets;
}

// Pools of at most this many threads stay on their creator's node when it has room for them and
// the creator; larger pools spread over the nodes.
constexpr size_t kCompactPoolThreads = 8;

// Binds pool thread `ring` of `n` to its node. A small pool (see kCompactPoolThreads) takes the
// creator's node; a larger one spreads in contiguous blocks of threads sized by each node's CPUs,
// so a wake group (consecutive threads) shares a node.
// The index in `nodeSets.sets` of the node pool thread `ring` of `n` is bound to; requires a
// non-empty set list.
size_t nodeIndexOfRing(const NodeSets& nodeSets, size_t ring, size_t n) {
  const auto& sets = nodeSets.sets;
  if (n <= kCompactPoolThreads && n < static_cast<size_t>(sets.front().count())) {
    return 0;
  }
  size_t total = 0;
  for (const auto& set : sets) {
    total += static_cast<size_t>(set.count());
  }
  size_t cumulative = 0;
  for (size_t i = 0; i < sets.size(); ++i) {
    cumulative += static_cast<size_t>(sets[i].count());
    if (ring < n * cumulative / total) {
      return i;
    }
  }
  return sets.size() - 1;
}

void bindToNode(const NodeSets& nodeSets, size_t ring, size_t n) {
  if (nodeSets.sets.empty() || n == 0) {
    return;
  }
  nodeSets.sets[nodeIndexOfRing(nodeSets, ring, n)].bindCurrentThread();
}

// Tells the wake state which node each wake group's threads are bound to (a group's first thread's
// node), so wakes try the waker's node first.
void setWakeNodes(dispenso::detail::PoolWakeState& ws, const NodeSets& nodeSets, size_t n) {
  if (nodeSets.sets.empty() || n == 0) {
    return;
  }
  std::vector<int32_t> groupNodes;
  for (int32_t g = 0; g < ws.numGroups(); ++g) {
    const size_t ring = static_cast<size_t>(g) * static_cast<size_t>(ws.groupSize());
    groupNodes.push_back(nodeSets.nodes[nodeIndexOfRing(nodeSets, ring, n)]);
  }
  ws.setGroupNodes(groupNodes);
}
} // namespace

namespace dispenso {

namespace {
// Fork-join's clock, for the steal grace and the warm window, which only need rough intervals:
// the timestamp counter read without ordering where it advances at a fixed rate, the C++ clock in
// nanoseconds otherwise. Times stay in its ticks; the limits below are converted to ticks once.
// The fork-join clock's limits, in nanoseconds (converted to ticks once, below).
//
// How long a job is open before waiters take over slots whose awake owners have not claimed them
// yet: taking them early only serializes the work on the taker. Long enough for a spinning owner to
// see the job and claim; parked owners' slots do not wait for it (see ForkJoinPolicy::mayTake).
constexpr int64_t kStealGraceNs = 4000;
// Workers stay warm (spin instead of parking) only for jobs that average at most this far apart
// and this long (see tryForkJoin).
constexpr int64_t kMaxWarmGapNs = 300000;
constexpr int64_t kMaxWarmLenNs = 300000;
// How long a region's caller spins on the region's last slots before it starts yielding its CPU
// (see ForkJoinPolicy::idle).
constexpr int64_t kRegionYieldAfterNs = 8000;

struct ForkJoinClock {
  bool counter;
  double ticksPerNs;
  // The limits above, in ticks.
  int64_t stealGrace;
  int64_t maxWarmGap;
  int64_t maxWarmLen;
  int64_t regionYieldAfter;
};

const ForkJoinClock& forkJoinClock() {
  static const ForkJoinClock clock = [] {
    ForkJoinClock c{false, 1.0, 0, 0, 0, 0};
#if defined(DISPENSO_HAS_TIMESTAMP)
    double ticksPerNs = detail::timestampTicksPerNs();
    if (ticksPerNs > 0) {
      c.counter = true;
      c.ticksPerNs = ticksPerNs;
    }
#endif // DISPENSO_HAS_TIMESTAMP
    c.stealGrace = static_cast<int64_t>(kStealGraceNs * c.ticksPerNs);
    c.maxWarmGap = static_cast<int64_t>(kMaxWarmGapNs * c.ticksPerNs);
    c.maxWarmLen = static_cast<int64_t>(kMaxWarmLenNs * c.ticksPerNs);
    c.regionYieldAfter = static_cast<int64_t>(kRegionYieldAfterNs * c.ticksPerNs);
    return c;
  }();
  return clock;
}

// The producer's view of its job entry's pace: moving averages of the gap between jobs and of their
// length, which set the warm window (see tryForkJoin).
//
// An exponential moving average giving the new sample a quarter of the weight: avg' = (3 avg + x)
// / 4, in integer ticks. It follows a change of pace within a few jobs, while one odd gap or job
// moves it by only a quarter of the difference. Zero means no sample yet; the first one seeds it.
inline int64_t movingAverage(int64_t avg, int64_t sample) {
  return avg != 0 ? (3 * avg + sample) / 4 : sample;
}

// Whether a newly computed warm window should be published. Every worker reads it after every
// job, so a store invalidates that line in every worker's cache: it is stored only when it
// switches between off (zero) and on, or moves by more than an eighth of its current value, so a
// steady stream of similar jobs leaves the line shared.
inline bool warmWindowChanged(int64_t oldTicks, int64_t newTicks) {
  if ((oldTicks == 0) != (newTicks == 0)) {
    return true;
  }
  int64_t diff = newTicks > oldTicks ? newTicks - oldTicks : oldTicks - newTicks;
  return diff > oldTicks / 8;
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

namespace {
// The machine's topology is read once per process (from sysfs on Linux: about 850 file reads and
// 8-15 ms on a two-socket 112-thread Xeon). The first pool's first thread reads it while the
// constructor starts the other threads, and the constructor then waits for the read, so that a
// constructed pool is ready: a 111-thread pool constructs in 20 ms (15 ms without the read, 30 ms
// reading it before starting the threads). Left to the first thread alone, the read delayed the
// first task by that much when the thread was the pool's only one (12 ms on 2 CPUs,
// TimedTaskTest.RunDetach).
void readTopologyOnFirstThread(int32_t ringIdx) {
  if (ringIdx == 0) {
    (void)dispenso::detail::adaptTopology();
  }
}
} // namespace

ThreadPool::ThreadPool(size_t n, size_t poolLoadMultiplier)
    : poolLoadMultiplier_(poolLoadMultiplier),
      poolLoadFactor_(static_cast<ssize_t>(getAdjustedThreadCount(n) * poolLoadMultiplier)),
      numThreads_(static_cast<ssize_t>(getAdjustedThreadCount(n))),
      fjBlock_(sizeof(ForkJoinState)),
      fj_(new(fjBlock_.data()) ForkJoinState()),
      rings_(std::max(getAdjustedThreadCount(n), size_t{1}), getAdjustedThreadCount(n)) {
  detail::registerFineSchedulerQuanta();
#if defined DISPENSO_DEBUG
  assert(poolLoadMultiplier > 0);
#endif // DISPENSO_DEBUG

  size_t adjustedN = static_cast<size_t>(numThreads_);
  strandCheckThreads_.store(numThreads_.load(std::memory_order_relaxed), std::memory_order_relaxed);
  // Set up per-thread ring counts and wake state.
  if (adjustedN > 0) {
    numRings_.store(adjustedN, std::memory_order_release);
    auto ws = detail::makeAligned<detail::PoolWakeState>(static_cast<int32_t>(adjustedN));
    setWakeNodes(*ws, *processNodeSets(), adjustedN);
    auto* rawWs = ws.get();
    wakeStateGraveyard_.push_back(std::move(ws));
    DISPENSO_TSAN_ANNOTATE_HAPPENS_BEFORE(&wakeState_);
    wakeState_.store(rawWs, std::memory_order_release);
  }

  // All threads start as "not working" — they haven't entered their work loops yet.
  numNotWorking_.store(static_cast<int32_t>(adjustedN), std::memory_order_relaxed);

  const std::shared_ptr<const NodeSets> nodeSets = processNodeSets();
  for (size_t i = 0; i < adjustedN; ++i) {
    threads_.emplace_back();
    int32_t ringIdx = static_cast<int32_t>(i);
    if (enableEpochWaiter_) {
      threads_.back().setThread(
          std::thread([this, &back = threads_.back(), ringIdx, nodeSets, numThreads = adjustedN]() {
            bindToNode(*nodeSets, static_cast<size_t>(ringIdx), numThreads);
            readTopologyOnFirstThread(ringIdx);
            threadLoopWake(back, ringIdx);
          }));
    } else {
      threads_.back().setThread(
          std::thread([this, &back = threads_.back(), ringIdx, nodeSets, numThreads = adjustedN]() {
            bindToNode(*nodeSets, static_cast<size_t>(ringIdx), numThreads);
            readTopologyOnFirstThread(ringIdx);
            threadLoopPoll(back, ringIdx);
          }));
    }
  }

  // Wait for the first thread to finish reading the topology (adaptTopology() blocks until it has),
  // so that a constructed pool is ready; see readTopologyOnFirstThread.
  if (adjustedN > 0) {
    (void)detail::adaptTopology();
  }
}

ThreadPool::PerThreadData::~PerThreadData() {}

// Fixed-spin sleep strategy: workers iterate the work-finding loop up to
// kSpinLimit times before parking. For the first kSpinCheckInterval failed
// iterations (the "lean spin" warmup) a worker checks its own ring and the
// central queue on every iteration and each failure counts once; after that
// each failure counts twice, and the central queue is checked only every
// kQueueCheckInterval iterations (staggered by ring), the ring every time.
//
// Counting twice keeps failCount odd through the full phase, and the checks
// below mask it as it is. So in that phase only odd-numbered rings poll the
// central queue (every fourth iteration, as (odd + odd) & 7 cycles through
// 0, 2, 4, 6), and no thread looks for a cold fork-join job: a spinner finds
// one as it parks (the job check before waitOnThread). Halving failCount for
// the masks, so every ring polls every eighth iteration and fork-join jobs are
// seen while spinning, was tried on a 112-thread Xeon (2026-11): mostly-idle
// pools took 25-30% longer and used 18-37% more CPU, small task sets on two
// threads ran 16-30% slower, and nothing gained consistently. Half the
// threads polling the shared queue, half as often each, is the faster policy;
// keep it in mind when changing any of these intervals.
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

void ThreadPool::chainWake() {
  // Wake chain after the Go runtime scheduler's spinning threads (runtime/proc.go, "Worker thread
  // parking/unparking"; see scheduling_references.md).
  auto* ws = detail::consumeLoad(wakeState_);
  if (!enableEpochWaiter_.load(std::memory_order_relaxed) || !ws) {
    return;
  }
  int32_t sleeping = ws->totalSleeping();
  if (sleeping <= 0 || searchingThreads(*ws, sleeping) > 0) {
    return;
  }
  ssize_t pending = workRemaining_.load(std::memory_order_relaxed);
  ssize_t awake = numThreads_.load(std::memory_order_relaxed) - static_cast<ssize_t>(sleeping);
  // Branch the chain on a deep backlog: each hop waking two lets a burst reach its threads in
  // logarithmically many hops rather than one futex wake latency per task.
  ssize_t backlog = pending - awake;
  if (backlog > 0) {
    ws->claimAndWakeOne();
    if (backlog > 1 && sleeping > 1) {
      ws->claimAndWakeOne();
    }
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

  int failCount = 0;
  bool isWorking = false;
  uint64_t fjSeen[kJobEntries] = {};
  ForkJoinState& fjs = fj();
  int64_t fjWarmUntil = 0;

  while (data.running()) {
    // While warm (closely spaced jobs) look on every iteration: the next job is what we wait for.
    int fjCheckMask = fjWarmUntil != 0 ? 0 : kForkJoinCheckInterval - 1;
    bool ranJob = false;
    if ((failCount & fjCheckMask) == 0) {
      for (size_t k = 0; k < kJobEntries; ++k) {
        JobEntry& js = fjs.jobs[k];
        if (js.gen.load(std::memory_order_relaxed) != fjSeen[k] &&
            forkJoinParticipate(js, ringIndex, fjSeen[k], ws, myRings, isWorking)) {
          ranJob = true;
        }
      }
    }
    if (ranJob) {
      markWorkDone(isWorking);
      failCount = 0;
      int64_t warm = fjs.warmTicks.load(std::memory_order_relaxed);
      fjWarmUntil = warm > 0 ? forkJoinNow() + warm : 0;
      continue;
    }
    int localWorkDone = 0;
    bool checkQueue = (failCount < kSpinCheckInterval) ||
        (((failCount + ringIndex) & (kQueueCheckInterval - 1)) == 0);
    while (tryFindAndExecuteWork(myRing, ctoken, preferRing, isWorking, checkQueue)) {
      ++localWorkDone;
      if (localWorkDone >= kWorkBatchSize) {
        workRemaining_.fetch_sub(localWorkDone, std::memory_order_relaxed);
        localWorkDone = 0;
      }
      failCount = 0;
      checkQueue = true;
    }
    if (localWorkDone > 0) {
      workRemaining_.fetch_sub(localWorkDone, std::memory_order_relaxed);
      failCount = 0;
      continue;
    }

    // Steal from the task sets' shared job while its hint says it may
    // hold work; clear the hint when a round of probes finds none.
    if (detail::WsJob* sws = sharedWs_.load(std::memory_order_acquire)) {
      if (detail::wsIdleShared(*this, sws, /*atTopLevel=*/true)) {
        markWorkDone(isWorking);
        failCount = 0;
        continue;
      }
    }

    ++failCount;

    if (failCount < kSpinCheckInterval) {
      detail::cpuRelax();
      continue;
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
        bool jobAppeared = false;
        for (size_t k = 0; k < kJobEntries; ++k) {
          jobAppeared |= fjs.jobs[k].gen.load(std::memory_order_relaxed) != fjSeen[k];
        }
        // Likewise for queued tasks, after the Go scheduler's rule: the last thread to stop
        // searching looks at the queue once more after it stops counting as searching. A producer
        // that saw threads searching may have woken nobody, and the queue hint may have been
        // cleared over its task; it fences after its enqueue (setQueueHint) before reading the
        // sleep counts, and we fence before looking, so either it sees us asleep or we see its task
        // here. Its fence is the light side of an asymmetric pair and ours the heavy one (a
        // membarrier where the OS has one), so only this path, once per idle spell, pays. While
        // others still search, the last of them looks (size_approx reads every producer's queue,
        // too costly for every thread that parks).
        bool queued = false;
        if (searchingThreads(*ws, ws->totalSleeping()) <= 0) {
          // Pairs with producers' light enqueue fence: either they see our sleep bit or we see
          // their task.
          enqueueFence_.heavy();
          if (work_.size_approx() != 0) {
            centralQueueNonEmpty_.store(true, std::memory_order_relaxed);
            queued = true;
          }
        }
        if (jobAppeared || queued) {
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
      // A backstop: the check before sleeping keeps queued work from waiting for
      // a timeout, but a timeout wake costs little to check, and an unchanged
      // epoch means no producer signalled us.
      if (epoch == preWaitEpoch) {
        if (work_.size_approx() != 0) {
          centralQueueNonEmpty_.store(true, std::memory_order_relaxed);
        }
        // Nothing woke us for a whole sleep: a quiet moment to return long-idle cached buffers.
        detail::bufferCacheTrimIdle();
      }
      failCount = 0;
    }
  }

  markIdle(isWorking);
}

namespace {
// The fork-join job whose slot this thread is running, innermost (null and 0 outside any): its
// job entry and generation. A job opened meanwhile records it as its parent (JobEntry::parent).
struct RunningJob {
  const void* slot;
  uint64_t gen;
};
DISPENSO_THREAD_LOCAL RunningJob g_runningJob = {nullptr, 0};
} // namespace

void ThreadPool::forkJoinRun(
    JobEntry& js,
    detail::JobDescriptor& job,
    size_t slot,
    size_t numSlots) {
  // The job cannot close while one of its slots runs, so js.gen is the job's generation.
  const RunningJob outer = g_runningJob;
  g_runningJob = {&js, js.gen.load(std::memory_order_relaxed)};
#if defined(__cpp_exceptions)
  try {
    job.run(job, slot, numSlots);
  } catch (...) {
    if (!js.failed.exchange(true, std::memory_order_acq_rel)) {
      js.exception = std::current_exception();
    }
  }
#else
  job.run(job, slot, numSlots);
#endif // __cpp_exceptions
  g_runningJob = outer;
}

struct ThreadPool::ForkJoinPolicy {
  ThreadPool& pool;
  JobEntry& js;
  detail::JobDescriptor* job;
  bool shared;
  // A region's (kSharedNoHelpers job's) own work beyond its slots, which its caller runs while it
  // waits for them (see idle).
  void (*waitHelp)(detail::JobDescriptor&);
  // Whether the job is a region, whose caller yields its CPU once it has waited a while (see idle).
  bool region;
  // When the caller started waiting for slots other threads run (0: not yet).
  int64_t waitStart = 0;
  // The job's generation.
  uint64_t gen;
  size_t numSlots;
  size_t owners;
  detail::PoolWakeState* ws;
  size_t rings;
  // Whether the job is old enough that an owner that has not claimed its slot yet is late.
  bool late = false;
  // A pool worker's working flag (see startWork), for a worker taking part from its thread loop:
  // it counts as working from its first slot on, not once the job is over. Wake decisions count
  // the threads not working as searching for work, and a worker inside a job is not, so pushes
  // made meanwhile (from the job's slots, a region's tasks, or other threads) woke no sleeper
  // while every awake thread was in the job (the tasks waited for a thread to leave it).
  bool* isWorking = nullptr;

  // wakeState and numRings are the participant's own copies of the pool's (see
  // forkJoinParticipate and tryForkJoin), so a job does not read those lines again.
  ForkJoinPolicy(
      ThreadPool& p,
      JobEntry& slot,
      detail::JobDescriptor* jobDesc,
      detail::JobOwnership ownership,
      const detail::ForkJoinTree::View& view,
      size_t numOwners,
      detail::PoolWakeState* wakeState,
      size_t numRings,
      void (*help)(detail::JobDescriptor&))
      : pool(p),
        js(slot),
        job(jobDesc),
        shared(ownership != detail::JobOwnership::kOwned),
        waitHelp(ownership == detail::JobOwnership::kSharedNoHelpers ? help : nullptr),
        region(ownership == detail::JobOwnership::kSharedNoHelpers),
        gen(view.gen),
        numSlots(view.shape.numSlots),
        owners(numOwners),
        ws(wakeState),
        rings(numRings) {}

  // The grace is the job's age, not a waiter's: when a whole group is late, its slots are then
  // taken back to back, by several takers, instead of each costing another grace period.
  bool isLate() {
    if (!late) {
      late = forkJoinNow() - js.startTicks.load(std::memory_order_relaxed) >=
          forkJoinClock().stealGrace;
    }
    return late;
  }
  // Helping (as opposed to waiting) only pays once owners are late, or at once in a shared job.
  bool shouldHelp() {
    return shared || isLate();
  }
  // Take an unclaimed slot when its owner cannot claim it soon: no pool thread owns it, the
  // owner is parked, or the owner is late.
  bool mayTake(size_t slot) {
    if (shared || isLate()) {
      return true;
    }
    // Inverse of the owner ranges [r * n / owners, (r + 1) * n / owners).
    size_t owner = ((slot + 1) * owners - 1) / numSlots;
    return owner >= rings || ws->isSleeping(static_cast<int32_t>(owner));
  }
  void run(size_t slot) {
    if (isWorking != nullptr && !*isWorking) {
      pool.markWorkDone(*isWorking);
    }
    pool.forkJoinRun(js, *job, slot, numSlots);
  }
  // The caller waits for slots running on other threads. Meanwhile it runs only work its job
  // already depends on: work the caller's job does not wait for could keep it from returning for
  // as long as that work runs, and work that waits for something the caller does after this job
  // never returns at all (a background loop that a region's caller stopped after the region hung
  // in it, 2026-11). Work the job does depend on adds no wait the caller did not already have, so
  // it can deadlock only where waiting alone would (docs/blocking_and_deadlock.md). That is the
  // unclaimed slots of jobs opened from inside the job's own slots (a parallel_for nested in it:
  // its caller holds one of the job's slots until it is done), which a plain job's caller helps
  // with every kForkJoinHelpInterval spins, and a kSharedNoHelpers job's (a region's) own work
  // beyond its slots, which its caller runs through waitHelp. Every job can be finished by its
  // caller alone (it takes unclaimed slots in waitSlot), so no other work is needed for progress.
  void idle(size_t spins) {
    if (waitHelp) {
      // Work on the job itself (a region's tasks) until it has none left; once only, since what is
      // left then is slots finishing.
      auto* help = waitHelp;
      waitHelp = nullptr;
      help(*job);
      return;
    }
    if (!region && (spins & (kForkJoinHelpInterval - 1)) == kForkJoinHelpInterval - 1 &&
        pool.helpDependentJobs(js, gen, ws, rings)) {
      return;
    }
    // A region's last slots belong to participants leaving it, which may be preempted when the
    // machine is oversubscribed (callers outside the pool); spinning on, the caller would hold the
    // CPU one of them needs. So after spinning regionYieldAfter (8 us), timed rather than counted
    // since a cpuRelax() takes ~50 ns on a Xeon and ~1 ns on Apple silicon, it yields on every
    // check. Other jobs' callers only spin: yielding there, even after 28 us, made parallel_for
    // from 8 threads at once 1.85x slower on a 10-core Mac (the caller lost its CPU for long).
    if (region && (spins & (kForkJoinYieldCheckInterval - 1)) == kForkJoinYieldCheckInterval - 1) {
      int64_t now = forkJoinNow();
      if (waitStart == 0) {
        waitStart = now;
      } else if (now - waitStart >= forkJoinClock().regionYieldAfter) {
        std::this_thread::yield();
        return;
      }
    }
    detail::cpuRelax();
  }
};

namespace {
// Whether the job open in slot `job` at generation `gen` was opened, directly or through other
// open jobs, from inside a slot of the job open in `self` at `selfGen`. Each step reads a slot's
// parent fields between two reads of its generation, so fields of a later job in that slot are
// not taken for the open job's. Open jobs nest strictly (a job's parent stays open while it is),
// so the chain has no cycles; the bound only guards against reading a chain that is changing.
template <typename Slot>
bool opensUnder(const Slot& job, uint64_t gen, const Slot& self, uint64_t selfGen) {
  const Slot* s = &job;
  uint64_t sGen = gen;
  for (size_t depth = 0; depth < 64; ++depth) {
    const Slot* p = s->parent.load(std::memory_order_acquire);
    uint64_t pGen = s->parentGen.load(std::memory_order_acquire);
    if (s->gen.load(std::memory_order_acquire) != sGen || p == nullptr) {
      return false;
    }
    if (p == &self) {
      return pGen == selfGen;
    }
    if (p->gen.load(std::memory_order_acquire) != pGen) {
      return false;
    }
    s = p;
    sGen = pGen;
  }
  return false;
}
} // namespace

bool ThreadPool::helpDependentJobs(
    JobEntry& self,
    uint64_t gen,
    detail::PoolWakeState* ws,
    size_t rings) {
  bool helped = false;
  for (size_t k = 0; k < kJobEntries; ++k) {
    JobEntry& o = fj().jobs[k];
    if (&o == &self) {
      continue;
    }
    uint64_t oGen = o.gen.load(std::memory_order_acquire);
    if (!(oGen & 1) || !opensUnder(o, oGen, self, gen)) {
      continue;
    }
    detail::JobDescriptor* job = o.job.load(std::memory_order_acquire);
    size_t numSlots = o.numSlots.load(std::memory_order_acquire);
    size_t owners = o.numOwners.load(std::memory_order_acquire);
    detail::JobOwnership ownership = o.ownership.load(std::memory_order_acquire);
    // A region takes no helpers (its slots are its participants' entries).
    if (o.gen.load(std::memory_order_relaxed) != oGen ||
        ownership == detail::JobOwnership::kSharedNoHelpers) {
      continue;
    }
    auto view = o.tree.view(oGen, numSlots, o.gen);
    ForkJoinPolicy policy(*this, o, job, ownership, view, owners, ws, rings, nullptr);
    o.tree.helpAll(view, policy);
    helped = true;
  }
  return helped;
}

size_t ThreadPool::helpOpenJobs(size_t hint) {
  auto* ws = detail::consumeLoad(wakeState_);
  if (!ws) {
    return 0;
  }
  const size_t rings = static_cast<size_t>(ws->numThreads());
  // The shared jobs this thread found nothing to take in: their slots only go from unclaimed to
  // claimed, so a later look at the same job finds nothing either. Each job's scan reads a line
  // per slot, and every idle participant of a region scans, so this keeps them off those lines.
  detail::ThreadState& state = detail::threadState();
  static_assert(
      sizeof(state.openJobsSeen) / sizeof(state.openJobsSeen[0]) == kJobEntries,
      "one generation per fork-join job entry");
  uint64_t* seenGen = state.openJobsSeen;
  if (state.openJobsPool != this) {
    std::fill(seenGen, seenGen + kJobEntries, uint64_t{0});
    state.openJobsPool = this;
  }
  size_t ran = 0;
  for (size_t k = 0; k < kJobEntries; ++k) {
    JobEntry& o = fj().jobs[k];
    uint64_t gen = o.gen.load(std::memory_order_acquire);
    if (!(gen & 1) || seenGen[k] == gen) {
      continue;
    }
    detail::JobDescriptor* job = o.job.load(std::memory_order_acquire);
    size_t numSlots = o.numSlots.load(std::memory_order_acquire);
    size_t owners = o.numOwners.load(std::memory_order_acquire);
    detail::JobOwnership ownership = o.ownership.load(std::memory_order_acquire);
    // Never another region: a region participant inside another region's participation would
    // hold that region open until its own ends.
    if (o.gen.load(std::memory_order_relaxed) != gen ||
        ownership == detail::JobOwnership::kSharedNoHelpers) {
      continue;
    }
    auto view = o.tree.view(gen, numSlots, o.gen);
    ForkJoinPolicy policy(*this, o, job, ownership, view, owners, ws, rings, nullptr);
    // One group's worth of slots, at a place that depends on the helper (hint), so that many
    // helpers spread over the job rather than all reading every slot's line.
    const size_t took = o.tree.helpSome(
        view, policy, hint * detail::ForkJoinTree::kFanout, detail::ForkJoinTree::kFanout);
    if (took == 0 && ownership != detail::JobOwnership::kOwned) {
      // (In an owned job, slots refused before the owners were late may be taken later.)
      seenGen[k] = gen;
    }
    ran += took;
  }
  return ran;
}

bool ThreadPool::forkJoinParticipate(
    JobEntry& js,
    int32_t ringIndex,
    uint64_t& seenGen,
    detail::PoolWakeState* ws,
    size_t rings,
    bool& isWorking) {
  uint64_t gen = js.gen.load(std::memory_order_acquire);
  seenGen = gen;
  if (!(gen & 1)) {
    return false;
  }
  // Each description field publishes independently. Seeing a field from a later job makes
  // the older generation's close happen before the validation load below.
  detail::JobDescriptor* job = js.job.load(std::memory_order_acquire);
  size_t numSlots = js.numSlots.load(std::memory_order_acquire);
  size_t owners = js.numOwners.load(std::memory_order_acquire);
  detail::JobOwnership ownership = js.ownership.load(std::memory_order_acquire);
  bool cascade = js.cascade.load(std::memory_order_acquire);
  if (js.gen.load(std::memory_order_relaxed) != gen) {
    return false;
  }
  size_t owner = static_cast<size_t>(ringIndex);
  if (owner >= owners) {
    // Not a participant (e.g. the loop's maxThreads leaves us out).
    return false;
  }
  if (cascade) {
    // Wake our cascade target group before starting our own slots.
    int32_t wakeCount = static_cast<int32_t>(std::min(owners, rings));
    int32_t target = ws->cascadeTargetFor(ringIndex, wakeCount);
    if (target >= 0) {
      ws->cascadeWake(target);
    }
  }
  auto view = js.tree.view(gen, numSlots, js.gen);
  ForkJoinPolicy policy(*this, js, job, ownership, view, owners, ws, rings, nullptr);
  policy.isWorking = &isWorking;
  size_t ran =
      js.tree.participate(view, owner * numSlots / owners, (owner + 1) * numSlots / owners, policy);
  return ran > 0;
}

bool ThreadPool::tryForkJoin(
    detail::JobDescriptor& jobDesc,
    size_t numSlots,
    size_t numOwners,
    size_t callerOwner,
    detail::JobOwnership ownership,
    void (*waitHelp)(detail::JobDescriptor&)) {
  if (numSlots < 2 || numSlots > detail::ForkJoinTree::kMaxSlots || numOwners == 0 ||
      numOwners > numSlots || callerOwner >= numOwners) {
    return false;
  }
  auto* ws = detail::consumeLoad(wakeState_);
  if (!ws) {
    return false;
  }
  ForkJoinState& fjs = fj();
  // Take the first free job entry.
  size_t entryIndex = 0;
  for (;; ++entryIndex) {
    if (entryIndex == kJobEntries) {
      return false;
    }
    bool expected = false;
    std::atomic<bool>& busy = fjs.jobs[entryIndex].busy;
    if (!busy.load(std::memory_order_relaxed) &&
        busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
      break;
    }
  }
  JobEntry& js = fjs.jobs[entryIndex];
  // The other entries open only while entry 0 is busy, so their owners may well be busy too: let
  // every participant take any unclaimed slot at once.
  if (entryIndex > 0 && ownership == detail::JobOwnership::kOwned) {
    ownership = detail::JobOwnership::kShared;
  }
  const ForkJoinClock& clock = forkJoinClock();
  int64_t start = forkJoinNow();
  // Clamp the gap so a long idle period is forgotten after a few close jobs.
  int64_t gap =
      js.endTicks != 0 ? std::min(start - js.endTicks, 4 * clock.maxWarmGap) : clock.maxWarmGap;
  js.gapAvgTicks = movingAverage(js.gapAvgTicks, gap);
  if (entryIndex == 0) {
    // Keep workers warm for about twice the recent gap between jobs plus a job's length (a worker
    // that finishes early also waits out the rest of the job), but only for jobs that come at
    // least as close together as they are long: then the spinning costs at most about three
    // times the job's own CPU, and a wake (tens of us) is a real part of each job. For long jobs
    // it is not, and workers spinning through the rest of the job slow their SMT siblings that
    // are still working. Entry 0's jobs set the pace; the others open only while it is busy.
    bool warm = js.gapAvgTicks <= clock.maxWarmGap && js.lenAvgTicks <= clock.maxWarmLen &&
        js.gapAvgTicks <= js.lenAvgTicks;
    int64_t warmTicks = warm ? 2 * js.gapAvgTicks + js.lenAvgTicks : 0;
    if (warmWindowChanged(fjs.warmTicks.load(std::memory_order_relaxed), warmTicks)) {
      fjs.warmTicks.store(warmTicks, std::memory_order_relaxed);
    }
  }
  uint64_t closed = js.gen.load(std::memory_order_relaxed);
#if defined(__cpp_exceptions)
  try {
    js.tree.reserve(numSlots, closed);
  } catch (...) {
    js.busy.store(false, std::memory_order_release);
    throw;
  }
#else
  js.tree.reserve(numSlots, closed);
#endif
  // Store each field only on change. Each store is a release so a reader that observes any
  // field from this generation also observes the previous generation closed. The descriptor
  // address may be reused and its pointer store may be skipped.
  if (js.numSlots.load(std::memory_order_relaxed) != numSlots) {
    js.numSlots.store(numSlots, std::memory_order_release);
  }
  if (js.numOwners.load(std::memory_order_relaxed) != numOwners) {
    js.numOwners.store(numOwners, std::memory_order_release);
  }
  if (js.ownership.load(std::memory_order_relaxed) != ownership) {
    js.ownership.store(ownership, std::memory_order_release);
  }
  if (js.job.load(std::memory_order_relaxed) != &jobDesc) {
    js.job.store(&jobDesc, std::memory_order_release);
  }
  const size_t rings = static_cast<size_t>(ws->numThreads());
  int32_t wakeCount = static_cast<int32_t>(std::min(numOwners, rings));
  bool cascade = enableEpochWaiter_.load(std::memory_order_acquire) && ws->totalSleeping() > 0;
  if (js.cascade.load(std::memory_order_relaxed) != cascade) {
    js.cascade.store(cascade, std::memory_order_release);
  }
  // The job whose slot this thread is running, if any: this job is part of that slot's work.
  const auto* parent = static_cast<const JobEntry*>(g_runningJob.slot);
  if (js.parent.load(std::memory_order_relaxed) != parent) {
    js.parent.store(parent, std::memory_order_release);
  }
  if (js.parentGen.load(std::memory_order_relaxed) != g_runningJob.gen) {
    js.parentGen.store(g_runningJob.gen, std::memory_order_release);
  }
  js.startTicks.store(start, std::memory_order_relaxed);
  // Release: a reader that sees the job sees its description and the tree storage.
  js.gen.store(closed + 1, std::memory_order_release);

  // Spinning owners see gen change. Parked ones are woken as a tree: the caller bumps every
  // owner group's epoch (so nobody parks on a stale one) and wakes group 0, and each cascade
  // host wakes its target group as it joins, so the futex wakes happen in parallel instead of
  // one after another here. A host that is busy elsewhere delays its target group, and the
  // slots of threads that stay parked are taken by the other participants.
  //
  // A job in another slot opens while slot 0's job runs (a loop started from a task, a graph
  // node or a region task), so its hosts are likely busy in other jobs and the cascade would
  // stall: five tasks each running a 10M-element parallel_for at once used 16-19 of 112 threads
  // when the pool was cold. Such a job wakes every group itself; it is large enough to be
  // worth a few futex wakes on the opening thread.
  int32_t lastGroup = (wakeCount - 1) / ws->groupSize();
  if (cascade && entryIndex > 0) {
    for (int32_t g = 0; g <= lastGroup; ++g) {
      ws->waiterFor(g * ws->groupSize()).bumpAndWakeAll();
    }
  } else if (cascade) {
    for (int32_t g = 1; g <= lastGroup; ++g) {
      ws->waiterFor(g * ws->groupSize()).bump();
    }
    ws->cascadeWake(0);
  } else if (enableEpochWaiter_.load(std::memory_order_relaxed)) {
    // Nobody was asleep when we looked, but a worker may have been about to park, having last
    // looked at this slot's gen before we stored it. Pairs with the fence after a worker's
    // enterSleep:
    // either it sees the job, or we see it asleep now and wake its group. That takes a narrow
    // window, so the groups are simply woken one after another.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (ws->totalSleeping() > 0) {
      for (int32_t g = 0; g <= lastGroup; ++g) {
        ws->waiterFor(g * ws->groupSize()).bumpAndWakeAll();
      }
    }
  }

  auto view = js.tree.view(closed + 1, numSlots, js.gen);
  ForkJoinPolicy policy(*this, js, &jobDesc, ownership, view, numOwners, ws, rings, waitHelp);
  js.tree.runOwned(
      view, callerOwner * numSlots / numOwners, (callerOwner + 1) * numSlots / numOwners, policy);
  js.tree.joinAll(view, policy);
  std::exception_ptr failure;
  if (js.failed.load(std::memory_order_acquire)) {
    failure = std::move(js.exception);
    js.exception = nullptr;
    js.failed.store(false, std::memory_order_relaxed);
  }
  js.endTicks = forkJoinNow();
  int64_t len = js.endTicks - start;
  js.lenAvgTicks = movingAverage(js.lenAvgTicks, len);
  // Every slot is claimed and finished, so no further claim can succeed; close the job.
  js.gen.store(closed + 2, std::memory_order_release);
  js.busy.store(false, std::memory_order_release);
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
  runStrandedRings(0, rings_.size());

  // Run what the stopped threads' deques still hold (a set handed to a
  // thread outside the pool for its wait, say), and retire the task sets' shared job rather than
  // free it, since a wait in flight may hold it; the next push makes one for the new size.
  if (detail::WsJob* job = sharedWs_.exchange(nullptr, std::memory_order_acq_rel)) {
    detail::wsMopUp(job);
    retiredWs_.push_back(job);
  }

  // Rebuild infrastructure for new size — no lock needed.
  // Pool threads are stopped. External schedule() calls use atomic loads
  // and ConcurrentObjectArena (stable pointers) — safe to race.
  if (n > 0) {
    if (n > rings_.size()) {
      rings_.grow_by(n - rings_.size());
    }
    numRings_.store(n, std::memory_order_release);

    auto newWake = detail::makeAligned<detail::PoolWakeState>(static_cast<int32_t>(n));
    setWakeNodes(*newWake, *processNodeSets(), n);
    auto* rawNewWake = newWake.get();
    // Retained for the lifetime of the pool — never freed here. Freeing a retired
    // PoolWakeState would race a concurrent lock-free schedule() that still holds
    // the old wakeState_ pointer (use-after-free). See wakeStateGraveyard_ docs.
    wakeStateGraveyard_.push_back(std::move(newWake));
    DISPENSO_TSAN_ANNOTATE_HAPPENS_BEFORE(&wakeState_);
    wakeState_.store(rawNewWake, std::memory_order_release);
  } else {
    wakeState_.store(nullptr, std::memory_order_release);
  }

  poolLoadFactor_.store(static_cast<ssize_t>(n * poolLoadMultiplier_), std::memory_order_relaxed);
  numThreads_.store(sn, std::memory_order_relaxed);
  strandCheckThreads_.store(sn, std::memory_order_relaxed);
  numNotWorking_.store(static_cast<int32_t>(n), std::memory_order_relaxed);

  // A producer that read the old size may still publish to a ring at or above n, or with no
  // threads left to the central queue, after the drains above. Pairs with runIfStranded: after
  // this fence, either the drains below see its push or its reload sees the new count, and it runs
  // the work itself.
  enqueueFence_.heavy();
  runStrandedRings(n, rings_.size());

  // Start new threads (after counter setup so a thread that immediately finds
  // work can safely decrement numNotWorking_ without being overwritten).
  const std::shared_ptr<const NodeSets> nodeSets = processNodeSets();
  for (size_t i = 0; i < n; ++i) {
    threads_.emplace_back();
    int32_t ringIdx = static_cast<int32_t>(i);
    if (enableEpochWaiter_.load(std::memory_order_acquire)) {
      threads_.back().setThread(
          std::thread([this, &back = threads_.back(), ringIdx, nodeSets, numThreads = n]() {
            bindToNode(*nodeSets, static_cast<size_t>(ringIdx), numThreads);
            threadLoopWake(back, ringIdx);
          }));
    } else {
      threads_.back().setThread(
          std::thread([this, &back = threads_.back(), ringIdx, nodeSets, numThreads = n]() {
            bindToNode(*nodeSets, static_cast<size_t>(ringIdx), numThreads);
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

void ThreadPool::runStrandedRings(size_t from, size_t to) noexcept {
  OnceFunction task;
  for (size_t i = from; i < to; ++i) {
    while (rings_[i].try_pop(task)) {
      executeNext(std::move(task));
    }
  }
}

void ThreadPool::runStranded(size_t live, size_t usedRings) noexcept {
  runStrandedRings(live, usedRings);
  if (live == 0) {
    while (tryExecuteNext()) {
    }
  }
}

detail::WsJob* ThreadPool::makeSharedWsJob() {
  detail::WsJob* job = sharedWs_.load(std::memory_order_acquire);
  if (job == nullptr) {
    detail::WsJob* made = detail::WsJob::create(static_cast<size_t>(numThreads()));
    if (sharedWs_.compare_exchange_strong(job, made, std::memory_order_acq_rel)) {
      job = made;
    } else {
      detail::WsJob::destroy(made);
    }
  }
  return job;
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

  // Task sets must not outlive their pool, and each waits for its tasks before it goes, so the
  // shared job's deques are empty here; tasks left in them belong to a set still alive, which is
  // undefined behavior (they would never run).
  if (detail::WsJob* job = sharedWs_.load(std::memory_order_acquire)) {
    assert(!job->anyWork() && "a TaskSet outlived its ThreadPool");
    detail::WsJob::destroy(job);
  }
  for (detail::WsJob* job : retiredWs_) {
    assert(!job->anyWork() && "a TaskSet outlived its ThreadPool");
    detail::WsJob::destroy(job);
  }

  // Drain all rings in the arena (including shadow entries)
  for (size_t i = 0; i < rings_.size(); ++i) {
    OnceFunction task;
    while (rings_[i].try_pop(task)) {
      task();
    }
  }
  // wakeState_ graveyard freed by RAII (vector destructor)
  fj_->~ForkJoinState();
}
ThreadPool& globalThreadPool() {
  // It should be illegal to access globalThreadPool after exiting main.
  // We default to the hardware threads this process may run on, minus one because the calling
  // thread usually is involved in computation. Counting the affinity mask (taskset, cpusets, job
  // objects) instead of hardware_concurrency() keeps a restricted process from oversubscribing, and
  // on Windows counts every processor group, not only the calling thread's.
  static ThreadPool pool(static_cast<size_t>(CpuSet::availableCount() - 1));
  return pool;
}

void resizeGlobalThreadPool(size_t numThreads) {
  globalThreadPool().resize(static_cast<ssize_t>(numThreads));
}

} // namespace dispenso
