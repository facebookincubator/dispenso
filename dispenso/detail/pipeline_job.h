/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A pipeline run as one job by a fixed set of participants, instead of a task per item per stage.
// Not a public header.
//
// Participants (tasks of the pipeline's ConcurrentTaskSet, as many as the stages can use, started
// together with one bulk wake) loop until the pipeline is done. A participant that holds an item
// carries it through the following stages on its own thread while each has a free permit (its
// stage limit), so an item's data stays in one core's cache (TBB's parallel_pipeline carries
// tokens the same way; so does PIPER, Lee et al., SPAA 2013). At a stage with no free permit the
// item waits in that stage's queue. A participant finishing an item in a limited stage with items
// waiting keeps the permit and takes the next one, handing its result to the next stage's queue
// for others to carry (or, while what follows is cheap, carrying it itself), so a serial stage
// never waits for a thread. Idle participants look at later stages first, then the generator
// (Sanchez et al., PACT 2011: draining downstream first bounds the items in flight). The pipeline
// is done when the generator is exhausted and no item is in flight.
//
// Locality: every item is tagged with the CPU that produced its data. A stage's queue is a set of
// bounded lanes (Vyukov MPMC rings), one per kAdaptive topology leaf (a core on a 2-socket Xeon);
// an item waits on its tag's lane, and participants take from their own lane first, then from
// lanes ever further away the longer they find nothing (same L3, same node, everywhere), each CPU
// in its own order so the threads of one core probe different neighbours. An item arriving at a
// busy serial stage waits up to kPermitSpinNs for the permit rather than queue, since the holder
// would run it away from its data. Full lanes push back: an unlimited stage runs the item where
// it is, a limited stage's pusher keeps it and helps later stages until a permit or a slot frees.
//
// dispenso's pipeline contract is unchanged: stage limits bound concurrent invocations of a stage,
// items are not ordered, an empty optional/OpResult filters an item (or, from the generator, ends
// the input), and the first exception stops the generator and is rethrown once running work
// finishes (queued items are dropped).

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <dispenso/cpu_set.h>
#include <dispenso/detail/adapt_topology.h>
#include <dispenso/detail/fault_injection.h>
#include <dispenso/detail/pipeline_impl.h>
#include <dispenso/detail/timestamp.h>
#include <dispenso/platform.h>
#include <dispenso/task_set.h>

namespace dispenso {
namespace detail {

// Shared state of one pipeline run.
struct PipelineRun {
  explicit PipelineRun(ConcurrentTaskSet& t) : tasks(t) {}
  ConcurrentTaskSet& tasks;
  alignas(kDestructiveInterferenceSize) std::atomic<bool> exhausted{false};

  // Set when the caller's own participation throws (tasks' exceptions are the task set's).
  alignas(kDestructiveInterferenceSize) std::atomic<bool> callerFailed{false};

  bool stopped() const {
    return tasks.hasException() || callerFailed.load(std::memory_order_relaxed);
  }

  // Work just became available for another participant (a hand-off, or the generator free
  // again). If none is idle and fewer than maxActive run, recruit one.
  void maybeRecruit() {
    // Recruits in flight count as idle, so a burst of hand-offs recruits one at a time.
    if (idle.load(std::memory_order_relaxed) >= 1) {
      return;
    }
    int a = active.load(std::memory_order_relaxed);
    while (a < maxActive) {
      if (active.compare_exchange_weak(a, a + 1, std::memory_order_relaxed)) {
        // Counts as idle until it starts and finds work or not (the Go scheduler's rule: a wake in
        // flight is a searcher), so a burst of hand-offs does not recruit one each.
        idle.fetch_add(1, std::memory_order_relaxed);
        recruit(recruitCtx);
        return;
      }
    }
  }

  int maxActive = 1;
  void (*recruit)(void*) = nullptr;
  void* recruitCtx = nullptr;
  alignas(kDestructiveInterferenceSize) std::atomic<int> idle{0};
  alignas(kDestructiveInterferenceSize) std::atomic<int> active{1};
};

// Where an item's data was last produced: the CPU that ran the generator or the last stage that
// made a new item from it. A serial stage (limit 1) passes its input's tag on: it typically reads
// a little of the item (a reduction, a write to a sink), and the bulk of the data stays where the
// stage before it wrote it. Items handed to another participant go to the lane of their tag's
// NUMA node; participants take from their own node's lane first.
struct ItemTag {
  static int32_t now() {
    return CpuSet::currentHardwareThread();
  }
  static int32_t nodeOf(int32_t cpu) {
    int32_t n = cpu >= 0 ? CpuSet::numaNodeOf(cpu) : 0;
    return n >= 0 ? n : 0;
  }
};

inline int32_t& tlItemTag() {
  static DISPENSO_THREAD_LOCAL int32_t t = -1;
  return t;
}

// How far a participant looks for queued items beyond its own lane: 0 own lane, 1 lanes sharing
// its L3, 2 its NUMA node, 3 everywhere. Set by participants from how long they have found nothing.
inline int& tlStealLevel() {
  static DISPENSO_THREAD_LOCAL int s = 0;
  return s;
}

// The lanes queued items are spread over, the same for every gate of the process: one per
// kAdaptive topology leaf (the finest cache level after identical levels collapse: a core on a
// 2-socket Xeon), and for each CPU an order of the other lanes, nearest first (same L3, same node,
// other nodes).
struct LaneMap {
  int32_t numLanes = 1;
  int32_t numNodes = 1;
  std::vector<int32_t> cpuLane;
  std::vector<int32_t> laneNode;
  std::vector<std::vector<int32_t>> order;
  // order[i][0, tierEnd[i][t]) are the lanes of tiers <= t (0 same L3, 1 same node, 2 all).
  std::vector<std::array<int32_t, 3>> tierEnd;

  LaneMap() {
    buildStrided();
  }

  // Lanes are kAdaptive's topology leaves. Each CPU gets its own search order: the other lanes in
  // tiers (same L3, same node, other nodes), each tier by index distance, and within a tier the m
  // CPUs sharing a leaf take every m-th candidate starting at their rank in the leaf (then the
  // rest), so the threads of one leaf probe different neighbours first and together cover the
  // nearest ones instead of all herding onto the same few.
  void buildStrided() {
    const AdaptTopology& t = adaptTopology();
    numNodes = std::max<int32_t>(1, CpuSet::totalNumaNodes());
    numLanes = std::max<int32_t>(1, t.numLeaves);
    const size_t ncpu = t.cpuLeaf.size();
    cpuLane.resize(ncpu);
    std::vector<int32_t> rep(static_cast<size_t>(numLanes), -1),
        size(static_cast<size_t>(numLanes), 0);
    std::vector<int32_t> rank(ncpu, 0);
    for (size_t c = 0; c < ncpu; ++c) {
      int32_t l = t.cpuLeaf[c] < 0 ? 0 : t.cpuLeaf[c];
      cpuLane[c] = l;
      rank[c] = size[static_cast<size_t>(l)]++;
      if (rep[static_cast<size_t>(l)] < 0) {
        rep[static_cast<size_t>(l)] = static_cast<int32_t>(c);
      }
    }
    laneNode.resize(static_cast<size_t>(numLanes));
    std::vector<int32_t> laneL3(static_cast<size_t>(numLanes), 0);
    for (int32_t i = 0; i < numLanes; ++i) {
      int32_t c = rep[static_cast<size_t>(i)];
      int32_t n = c < 0 ? 0 : CpuSet::numaNodeOf(c);
      laneNode[static_cast<size_t>(i)] = n < 0 ? 0 : std::min(n, numNodes - 1);
      laneL3[static_cast<size_t>(i)] = c < 0 ? 0 : CpuSet::l3GroupOf(c);
    }
    // Lane-level orders (for callers without a CPU) as in buildFromAdaptTopology's fallback.
    order.assign(static_cast<size_t>(numLanes), {});
    tierEnd.assign(static_cast<size_t>(numLanes), {0, 0, 0});
    cpuOrder.resize(ncpu);
    cpuTierEnd.resize(ncpu);
    for (size_t c = 0; c < ncpu; ++c) {
      const int32_t i = cpuLane[c];
      const int32_t m = std::max<int32_t>(1, size[static_cast<size_t>(i)]);
      const int32_t r = rank[c];
      std::vector<int32_t> tiers[3];
      for (int32_t d = 1; d <= numLanes / 2; ++d) {
        int32_t hs[2] = {(i + d) % numLanes, (i + numLanes - d) % numLanes};
        for (int k = 0; k < (2 * d == numLanes ? 1 : 2); ++k) {
          int32_t j = hs[k];
          int tier = laneL3[static_cast<size_t>(j)] == laneL3[static_cast<size_t>(i)] ? 0
              : laneNode[static_cast<size_t>(j)] == laneNode[static_cast<size_t>(i)]  ? 1
                                                                                      : 2;
          tiers[tier].push_back(j);
        }
      }
      auto& o = cpuOrder[c];
      std::array<int32_t, 3> te = {0, 0, 0};
      int32_t nearCount = 0;
      for (int tier = 0; tier < 3; ++tier) {
        const auto& L = tiers[tier];
        std::vector<char> used(L.size(), 0);
        int32_t picked = 0;
        for (size_t k = static_cast<size_t>(r % m); k < L.size(); k += static_cast<size_t>(m)) {
          o.push_back(L[k]);
          used[k] = 1;
          ++picked;
        }
        for (size_t k = 0; k < L.size(); ++k) {
          if (!used[k]) {
            o.push_back(L[k]);
          }
        }
        if (tier == 0) {
          nearCount = std::min<int32_t>(static_cast<int32_t>(kAdaptTriesPerLevel), picked);
        }
        te[static_cast<size_t>(tier)] = static_cast<int32_t>(o.size());
      }
      cpuTierEnd[c] = {nearCount, te[1], te[2]};
    }
  }

  // The search order for a participant on cpu whose own lane is lane.
  const std::vector<int32_t>& orderFor(int32_t cpu, int32_t lane) const {
    if (!cpuOrder.empty() && cpu >= 0 && static_cast<size_t>(cpu) < cpuOrder.size()) {
      return cpuOrder[static_cast<size_t>(cpu)];
    }
    return order[static_cast<size_t>(lane)];
  }
  int32_t endFor(int32_t cpu, int32_t lane, int level) const {
    if (!cpuOrder.empty() && cpu >= 0 && static_cast<size_t>(cpu) < cpuOrder.size()) {
      return cpuTierEnd[static_cast<size_t>(cpu)][static_cast<size_t>(level - 1)];
    }
    return tierEnd[static_cast<size_t>(lane)][static_cast<size_t>(level - 1)];
  }
  std::vector<std::vector<int32_t>> cpuOrder;
  std::vector<std::array<int32_t, 3>> cpuTierEnd;

  int32_t laneOf(int32_t cpu) const {
    if (numLanes == 1 || cpu < 0 || cpu >= static_cast<int32_t>(cpuLane.size())) {
      return 0;
    }
    return cpuLane[static_cast<size_t>(cpu)];
  }
  static const LaneMap& get() {
    static const LaneMap m;
    return m;
  }
};

// Spin and back-off budgets are times, not pause counts: a pause costs ~50 ns on a Skylake-SP
// Xeon, tens of cycles on Zen and newer Intel cores, and next to nothing on many Arm cores, so a
// count tuned on one machine would spin 50x shorter on another.
struct SpinClock {
  static uint64_t now() {
#if defined(DISPENSO_HAS_TIMESTAMP)
    if (rate() > 0) {
      return timestampRelaxed();
    }
#endif
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
  }
  static uint64_t ticks(uint64_t ns) {
#if defined(DISPENSO_HAS_TIMESTAMP)
    if (rate() > 0) {
      return static_cast<uint64_t>(static_cast<double>(ns) * rate());
    }
#endif
    return ns;
  }
#if defined(DISPENSO_HAS_TIMESTAMP)
  static double rate() {
    static const double r = timestampTicksPerNs();
    return r;
  }
#endif
};

inline uint64_t ticksToNs(uint64_t t) {
#if defined(DISPENSO_HAS_TIMESTAMP)
  if (SpinClock::rate() > 0) {
    return static_cast<uint64_t>(static_cast<double>(t) / SpinClock::rate());
  }
#endif
  return t;
}

// One back-off unit, and spinning for a number of them.
constexpr uint64_t kRelaxUnitNs = 50;
inline void relaxFor(uint64_t units) {
  const uint64_t end = SpinClock::now() + SpinClock::ticks(units * kRelaxUnitNs);
  do {
    cpuRelax();
  } while (SpinClock::now() < end);
}

// Rings are over-aligned (their slots are padded to cache lines), and plain new does not honour
// extended alignment before C++17; lanes and node counts use makeAlignedArray for the same reason.
template <typename T>
T* newAligned() {
  return new (::dispenso::detail::alignedMallocOrThrow(sizeof(T), alignof(T))) T();
}
template <typename T>
void deleteAligned(T* p) noexcept {
  if (p) {
    p->~T();
    ::dispenso::detail::alignedFree(p);
  }
}

// A queued item and its tag, as a lane slot holds it. has is false in an empty slot, and in one
// whose item threw while moving in or out.
template <typename In>
struct LaneItem {
  static constexpr bool kNothrowMove = std::is_nothrow_move_constructible<In>::value;

  // Zeroed: the slot is read only once it holds an item, which GCC cannot see through the ring,
  // and it warns about a possibly uninitialized read in the stage (for a std::unique_ptr item too).
  // The buffer is raw storage until emplace(), so zeroing it is valid for any item type.
  LaneItem() noexcept {
    std::memset(buf, 0, sizeof(buf));
  }
  LaneItem(const LaneItem&) = delete;
  LaneItem& operator=(const LaneItem&) = delete;
  ~LaneItem() {
    reset();
  }
  // Moves x in (this must be empty). If the move throws, this stays empty.
  void emplace(In&& x, int32_t t) noexcept(kNothrowMove) {
    new (buf) In(std::move(x));
    tag = t;
    has = true;
  }
  // Moves o's item here; o keeps a moved-from item for its owner to reset. If the move throws,
  // this is left empty.
  void moveFrom(LaneItem& o) noexcept(kNothrowMove) {
    reset();
    if (o.has) {
      new (buf) In(std::move(o.value()));
      tag = o.tag;
      has = true;
    }
  }
  In& value() {
    return *reinterpret_cast<In*>(buf);
  }
  void reset() noexcept {
    if (has) {
      value().~In();
      has = false;
    }
  }

  alignas(In) char buf[sizeof(In)];
  int32_t tag = -1;
  bool has = false;
};

// One lane: a bounded MPMC ring (Vyukov's, the algorithm of MpmcRingBuffer), whose items may have
// moves that throw. MpmcRingBuffer requires moves that do not: a throw after a slot is claimed
// would leave the slot unpublished and the ring stuck. Here every slot always holds a LaneItem, and
// a move that throws leaves its slot empty and published before the exception propagates, so the
// ring keeps working. The item is lost, but the throw stops the run, and a stopped run drops its
// queued items anyway. Items whose moves cannot throw pay nothing for this.
template <typename In, size_t kCapacity>
class LaneRing {
  static_assert((kCapacity & (kCapacity - 1)) == 0, "lane capacity must be a power of two");

 public:
  LaneRing() noexcept {
    for (size_t i = 0; i < kCapacity; ++i) {
      slots_[i].seq.store(i, std::memory_order_relaxed);
    }
  }

  // Moves x in; false, with x untouched, if the ring is full or another pusher took the slot.
  bool tryPush(In&& x, int32_t tag) {
    uint64_t tail = tail_.load(std::memory_order_relaxed);
    Slot& slot = slots_[tail & kMask];
    if (slot.seq.load(std::memory_order_acquire) != tail ||
        !tail_.compare_exchange_strong(tail, tail + 1, std::memory_order_relaxed)) {
      return false;
    }
#if defined(__cpp_exceptions)
    try {
      slot.item.emplace(std::move(x), tag);
    } catch (...) {
      slot.seq.store(tail + 1, std::memory_order_release);
      throw;
    }
#else
    slot.item.emplace(std::move(x), tag);
#endif // __cpp_exceptions
    slot.seq.store(tail + 1, std::memory_order_release);
    return true;
  }

  // Moves the front item into out. True if a slot was taken; out.has is false if that slot was
  // left empty by a push that threw.
  bool tryPop(LaneItem<In>& out) {
    uint64_t head = head_.load(std::memory_order_relaxed);
    if (head == tail_.load(std::memory_order_relaxed)) {
      return false;
    }
    Slot& slot = slots_[head & kMask];
    if (slot.seq.load(std::memory_order_acquire) != head + 1 ||
        !head_.compare_exchange_strong(head, head + 1, std::memory_order_relaxed)) {
      return false;
    }
#if defined(__cpp_exceptions)
    try {
      out.moveFrom(slot.item);
    } catch (...) {
      slot.item.reset();
      slot.seq.store(head + kCapacity, std::memory_order_release);
      throw;
    }
#else
    out.moveFrom(slot.item);
#endif // __cpp_exceptions
    slot.item.reset();
    slot.seq.store(head + kCapacity, std::memory_order_release);
    return true;
  }

 private:
  static constexpr uint64_t kMask = kCapacity - 1;
  struct DISPENSO_CACHELINE_ALIGNED Slot {
    LaneItem<In> item;
    std::atomic<uint64_t> seq;
  };
  alignas(kCacheLineSize) std::atomic<uint64_t> head_{0};
  alignas(kCacheLineSize) std::atomic<uint64_t> tail_{0};
  Slot slots_[kCapacity];
};

constexpr uint32_t kUnmeasured = ~uint32_t{0};

// An item arriving at a busy serial stage waits up to this long for the permit (see
// spinForPermit) instead of queueing for the holder, which would run it away from its data.
constexpr uint64_t kPermitSpinNs = 100 * 1000;
// The work after a stage counts as cheap below this (ns, a running average): a permit holder then
// carries results on itself instead of handing each off, and few arrivals spin for the permit.
constexpr uint32_t kCheapDownstreamNs = 2000;

// The permits and waiting items of one stage that takes In. Participants number up to cap + 1 (the
// caller too; maxActive counts them, whichever threads run them), so only a limit above cap is
// unlimited, and a stage's concurrent calls never exceed its limit.
//
// Ownership. At any moment an item belongs to one participant or to one lane, never both:
// - A participant owns an item from when the generator or a stage returns it, or when it pops it
//   from a lane (tryPop moves it out), until it calls the stage with it (the call consumes it) or
//   a lane takes it.
// - tryEnqueue either takes the item and returns true, or returns false and leaves it with the
//   caller unchanged (every lane it tried was full). An item is moved only into a slot already
//   claimed, so a full lane never touches it. If the move into or out of a lane throws, the item
//   is lost and the exception stops the run like a stage's (see LaneRing).
// - A permit is held by the participant that took it (tryAcquire; an unlimited stage has no
//   permits) and is never passed to another. Its holder runs the stage, takes waiting items under
//   the same permit, and looks once more after release(), so an item queued by a pusher that just
//   missed the permit does not wait for an idle participant.
// - A participant that can neither take a permit nor queue its item keeps it and helps later
//   stages until one or the other frees (back-pressure); it drops the item only once the run has
//   stopped.
// - A stage call that throws consumes its item and keeps its permit. The run is then stopped (the
//   task set holds the exception, or callerFailed is set): participants stop taking work, pushers
//   drop the items they hold, and items still in lanes are destroyed with the gate.
template <typename In>
struct StageGate {
  using Tagged = LaneItem<In>;
  // Bounded per lane (Vyukov MPMC ring). An item that finds every nearby lane full stays with its
  // participant: an unlimited stage runs it inline, a limited stage's pusher keeps it and helps
  // elsewhere until a permit or a slot frees (back-pressure on the generator; see push). So no
  // queue is unbounded, and a stage's backlog is capped by its lanes.
  static constexpr size_t kLaneCapacity = 128;
  using Ring = LaneRing<In, kLaneCapacity>;
  // A lane's ring is made on its first item: most lanes of a pipeline never see one (a gate has a
  // lane per leaf, and carried items skip the queues).
  struct DISPENSO_INTERFERENCE_ALIGNED Lane {
    std::atomic<ssize_t> queued{0};
    std::atomic<Ring*> ring{nullptr};
    ~Lane() {
      deleteAligned(ring.load(std::memory_order_relaxed));
    }
    Ring& get() {
      Ring* q = ring.load(std::memory_order_acquire);
      if (q) {
        return *q;
      }
      Ring* made = newAligned<Ring>();
      if (ring.compare_exchange_strong(q, made, std::memory_order_acq_rel)) {
        return *made;
      }
      deleteAligned(made);
      return *q;
    }
  };
  struct DISPENSO_INTERFERENCE_ALIGNED NodeCount {
    std::atomic<ssize_t> queued{0};
  };

  StageGate(ssize_t limit, ssize_t capIn)
      : cap(capIn),
        unlimited(limit > capIn),
        serial(limit <= 1),
        permits(std::min(limit, capIn)),
        map(LaneMap::get()),
        numLanes(map.numLanes),
        lanes(makeAlignedArray<Lane>(static_cast<size_t>(numLanes))),
        nodes(makeAlignedArray<NodeCount>(static_cast<size_t>(map.numNodes))) {}

  int32_t laneOf(int32_t cpu) const {
    return map.laneOf(cpu);
  }
  int32_t myLane() const {
    return numLanes == 1 ? 0 : laneOf(ItemTag::now());
  }
  ssize_t laneQueued(int32_t i) const {
    return lanes[static_cast<size_t>(i)].queued.load(std::memory_order_relaxed);
  }
  ssize_t nodeQueued(int32_t lane) const {
    return nodes[static_cast<size_t>(map.laneNode[static_cast<size_t>(lane)])].queued.load(
        std::memory_order_relaxed);
  }

  bool tryAcquire() {
    if (unlimited) {
      return true;
    }
    ssize_t p = permits.load(std::memory_order_relaxed);
    while (p > 0) {
      if (permits.compare_exchange_weak(p, p - 1, std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }
  void release() {
    if (!unlimited) {
      permits.fetch_add(1, std::memory_order_release);
    }
  }
  // Onto the lane of the item's tag; if that lane is full, onto the nearest lane with room
  // (choosing parallelism over locality: the next stage retags the item where it runs, so its
  // chain has new locality from there on). Leaves x alone and returns false if every lane tried is
  // full.
  bool tryEnqueue(OpResult<In>& x, int32_t tag) {
    static constexpr int32_t kMaxTries = 8;
    const int32_t home = laneOf(tag);
    const auto& o = map.order[static_cast<size_t>(home)];
    const int32_t tries = std::min<int32_t>(kMaxTries, static_cast<int32_t>(o.size()));
    for (int32_t k = -1; k < tries; ++k) {
      if (pushLane(k < 0 ? home : o[static_cast<size_t>(k)], x.value(), tag)) {
        return true;
      }
    }
    return false;
  }
  // One lane. A full lane is skipped on its count alone: a pusher waiting on full lanes (back-
  // pressure) must not write shared lines on every attempt. The node count rises after the push
  // and before the lane's count (a popper needs the lane's count first), so it is never zero over
  // an item a popper could take.
  bool pushLane(int32_t li, In& x, int32_t tag) {
    Lane& l = lanes[static_cast<size_t>(li)];
    if (l.queued.load(std::memory_order_relaxed) >= static_cast<ssize_t>(kLaneCapacity)) {
      return false;
    }
    Ring& ring = l.get();
#if defined(__cpp_exceptions)
    bool pushed;
    try {
      pushed = ring.tryPush(std::move(x), tag);
    } catch (...) {
      // The slot is published empty; count it, since its popper uncounts it.
      noteQueued(li);
      throw;
    }
#else
    const bool pushed = ring.tryPush(std::move(x), tag);
#endif // __cpp_exceptions
    if (!pushed) {
      return false;
    }
    noteQueued(li);
    return true;
  }
  void noteQueued(int32_t li) {
    if (map.numNodes > 1) {
      nodes[static_cast<size_t>(map.laneNode[static_cast<size_t>(li)])].queued.fetch_add(
          1, std::memory_order_relaxed);
    }
    lanes[static_cast<size_t>(li)].queued.fetch_add(1, std::memory_order_release);
  }
  void noteUnqueued(int32_t li) {
    lanes[static_cast<size_t>(li)].queued.fetch_sub(1, std::memory_order_relaxed);
    if (map.numNodes > 1) {
      nodes[static_cast<size_t>(map.laneNode[static_cast<size_t>(li)])].queued.fetch_sub(
          1, std::memory_order_relaxed);
    }
  }

  bool tryPopLane(int32_t i, Tagged& out) {
    Lane& l = lanes[static_cast<size_t>(i)];
    if (l.queued.load(std::memory_order_acquire) <= 0) {
      return false;
    }
    Ring* q = l.ring.load(std::memory_order_acquire);
    if (!q) {
      return false;
    }
#if defined(__cpp_exceptions)
    bool popped;
    try {
      popped = q->tryPop(out);
    } catch (...) {
      noteUnqueued(i);
      throw;
    }
#else
    const bool popped = q->tryPop(out);
#endif // __cpp_exceptions
    if (!popped) {
      return false;
    }
    noteUnqueued(i);
    // An empty slot (its push threw): nothing to run.
    return out.has;
  }
  // Own lane first, then others nearest first up to the steal level (everywhere for the permit
  // holder of a limited stage, which must drain every lane: nobody else can run them).
  bool tryPop(Tagged& out, bool all) {
    const int32_t cpu = ItemTag::now();
    const int32_t mine = numLanes == 1 ? 0 : laneOf(cpu);
    if (tryPopLane(mine, out)) {
      return true;
    }
    const int level = all ? 3 : tlStealLevel();
    if (level == 0 || numLanes == 1) {
      return false;
    }
    const auto& o = map.orderFor(cpu, mine);
    const int32_t end = map.endFor(cpu, mine, level);
    int32_t skipNode = -1;
    for (int32_t k = 0; k < end; ++k) {
      int32_t j = o[static_cast<size_t>(k)];
      int32_t n = map.laneNode[static_cast<size_t>(j)];
      if (n == skipNode) {
        continue;
      }
      if (map.numNodes > 1 && nodeQueued(j) <= 0) {
        skipNode = n;
        continue;
      }
      if (tryPopLane(j, out)) {
        return true;
      }
    }
    return false;
  }
  bool hasWaitingLocal() const {
    const int32_t cpu = ItemTag::now();
    const int32_t mine = numLanes == 1 ? 0 : laneOf(cpu);
    if (laneQueued(mine) > 0) {
      return true;
    }
    const int level = tlStealLevel();
    if (level == 0 || numLanes == 1) {
      return false;
    }
    if (level == 3) {
      return hasWaitingAny();
    }
    if (map.numNodes > 1 && nodeQueued(mine) <= 0) {
      return false;
    }
    const auto& o = map.orderFor(cpu, mine);
    const int32_t end = map.endFor(cpu, mine, level);
    for (int32_t k = 0; k < end; ++k) {
      if (laneQueued(o[static_cast<size_t>(k)]) > 0) {
        return true;
      }
    }
    return false;
  }
  bool hasWaitingAny() const {
    if (map.numNodes > 1) {
      for (int32_t n = 0; n < map.numNodes; ++n) {
        if (nodes[static_cast<size_t>(n)].queued.load(std::memory_order_relaxed) > 0) {
          return true;
        }
      }
      // A node's count rises before any of its lanes' (enqueue) and falls after (tryPopLane), so
      // it is never zero over a waiting item.
      return false;
    }
    for (int32_t i = 0; i < numLanes; ++i) {
      if (laneQueued(i) > 0) {
        return true;
      }
    }
    return false;
  }

  const ssize_t cap;
  const bool unlimited;
  const bool serial;
  alignas(kDestructiveInterferenceSize) std::atomic<ssize_t> permits;
  alignas(kDestructiveInterferenceSize) std::atomic<int> spinners{0};
  // Running average of what carrying a result through the following stages costs (ns), sampled by
  // participants that carry; starts high, so a holder hands off until carrying is seen to be cheap.
  alignas(kDestructiveInterferenceSize) std::atomic<uint32_t> downNs{kUnmeasured};
  const LaneMap& map;
  const int32_t numLanes;
  std::unique_ptr<Lane[], AlignedArrayFreeDeleter<Lane>> lanes;
  std::unique_ptr<NodeCount[], AlignedArrayFreeDeleter<NodeCount>> nodes;
};

// For a serial stage, wait a little for the permit instead of queueing the item: the holder would
// run it on another core and hand its result off, moving the item's data away from the core that
// produced it.
template <typename Gate>
bool spinForPermit(Gate& gate) {
  static const uint64_t kSpinTicks = SpinClock::ticks(kPermitSpinNs);
  if (!gate.serial) {
    return false;
  }
  // Items already waiting: the stage is saturated, and its holder will drain them; spinning would
  // only contend with it.
  if (gate.hasWaitingAny()) {
    return false;
  }
  // While what follows this stage is cheap, at most about one spinner per 16 participants: moving
  // the item to the holder costs little then, and more spinners only move the permit between
  // cores for every item. With expensive work downstream, every item should go on where its data
  // is, so anyone may spin.
  const int kMaxSpinners = gate.downNs.load(std::memory_order_relaxed) >= kCheapDownstreamNs
      ? 0
      : std::max(1, static_cast<int>((gate.cap + 1) / 16));
  if (kMaxSpinners > 0) {
    if (gate.spinners.load(std::memory_order_relaxed) >= kMaxSpinners) {
      return false;
    }
    if (gate.spinners.fetch_add(1, std::memory_order_acquire) >= kMaxSpinners) {
      gate.spinners.fetch_sub(1, std::memory_order_relaxed);
      return false;
    }
  }
  bool got = false;
  const uint64_t end = SpinClock::now() + kSpinTicks;
  for (uint32_t i = 1;; ++i) {
    cpuRelax();
    if (gate.permits.load(std::memory_order_relaxed) > 0 && gate.tryAcquire()) {
      got = true;
      break;
    }
    if ((i & 7) == 0 && SpinClock::now() >= end) {
      break;
    }
  }
  if (kMaxSpinners > 0) {
    gate.spinners.fetch_sub(1, std::memory_order_release);
  }
  return got;
}

// The stages after the generator: StageNode<In, S, Rest...> runs S on In and passes its result on.
// tlItemTag() is the tag of the item a participant is running.
template <typename In, typename... Stages>
struct StageNode;

template <typename In, typename S>
struct StageNode<In, S> {
  using Tagged = typename StageGate<In>::Tagged;
  // The sink.
  template <typename SIn>
  StageNode(ssize_t cap, SIn&& s)
      : stage(std::forward<SIn>(s)), gate(StageLimits<std::decay_t<S>>::limit(stage), cap) {}

  void runOne(PipelineRun& run, In&& x) {
    (void)stage(std::move(x));
    (void)run;
  }

  // Runs x and then, while items wait and the permit is ours, the waiting ones. After releasing,
  // looks again: an item queued just before the release by a pusher that found no permit would
  // otherwise wait for an idle participant.
  void runHeld(PipelineRun& run, In&& x) {
    runOne(run, std::move(x));
    if (gate.unlimited) {
      return;
    }
    for (;;) {
      Tagged y;
      while (!run.stopped() && gate.tryPop(y, true)) {
        runOne(run, std::move(y.value()));
      }
      gate.release();
      if (run.stopped() || !gate.hasWaitingAny() || !gate.tryAcquire()) {
        return;
      }
    }
  }

  // Leaves x (tagged tag) for another participant; false if its lanes are full (x untouched).
  bool tryHandOff(PipelineRun& run, OpResult<In>& x, int32_t tag) {
    if (!gate.tryEnqueue(x, tag)) {
      return false;
    }
    run.maybeRecruit();
    return true;
  }

  // Runs x now if a permit is free, else queues it (and looks once more, in case the permit was
  // released meanwhile). With the lanes full, keeps it until a permit or a slot frees.
  void push(PipelineRun& run, In&& x) {
    if (gate.tryAcquire() || spinForPermit(gate)) {
      runHeld(run, std::move(x));
      return;
    }
    OpResult<In> held(std::move(x));
    const int32_t tag = tlItemTag();
    uint32_t wait = 1;
    for (;;) {
      if (gate.tryEnqueue(held, tag)) {
        help(run);
        return;
      }
      if (run.stopped()) {
        return;
      }
      if (gate.tryAcquire()) {
        tlItemTag() = tag;
        runHeld(run, std::move(held.value()));
        return;
      }
      relaxFor(wait);
      wait = std::min<uint32_t>(wait * 2, 256);
    }
  }

  bool anyWaiting() const {
    return gate.hasWaitingAny();
  }

  // One step for an idle participant: run a waiting item if a permit is free.
  bool help(PipelineRun& run) {
    if (!gate.hasWaitingLocal() || !gate.tryAcquire()) {
      return false;
    }
    Tagged y;
    if (!gate.tryPop(y, !gate.unlimited)) {
      gate.release();
      return false;
    }
    tlItemTag() = y.tag;
    runHeld(run, std::move(y.value()));
    return true;
  }

  ssize_t usefulParticipants(ssize_t cap) const {
    return gate.unlimited ? cap : std::min(cap, StageLimits<std::decay_t<S>>::limit(stage));
  }

  S stage;
  StageGate<In> gate;
};

template <typename In, typename S, typename S2, typename... Rest>
struct StageNode<In, S, S2, Rest...> {
  using Result = ResultOf<S&, In>;
  static constexpr bool kFilters = TransformTraits<Result>::kStageClass == StageClass::kOpTransform;
  using Out = typename OptionalStrippedTraits<Result>::Type;
  using Next = StageNode<Out, S2, Rest...>;
  using Tagged = typename StageGate<In>::Tagged;

  template <typename SIn, typename... RestIn>
  StageNode(ssize_t cap, SIn&& s, RestIn&&... rest)
      : stage(std::forward<SIn>(s)),
        gate(StageLimits<std::decay_t<S>>::limit(stage), cap),
        next(cap, std::forward<RestIn>(rest)...) {}

  // Runs the stage on x (tagged tag). Returns whether it produced an item for the next stage (in
  // out), and its tag in outTag.
  bool runStage(PipelineRun& run, In&& x, int32_t tag, OpResult<Out>& out, int32_t& outTag) {
    bool have = runStageImpl(run, std::move(x), out, std::integral_constant<bool, kFilters>());
    outTag = gate.serial ? tag : ItemTag::now();
    return have;
  }
  bool runStageImpl(PipelineRun& /*run*/, In&& x, OpResult<Out>& out, std::true_type) {
    auto r = stage(std::move(x));
    if (!r) {
      return false;
    }
    out.emplace(std::move(r.value()));
    return true;
  }
  bool runStageImpl(PipelineRun& /*run*/, In&& x, OpResult<Out>& out, std::false_type) {
    out.emplace(stage(std::move(x)));
    return true;
  }

  // Runs x holding a permit. While items wait at a limited stage, keeps the permit and takes the
  // next one, handing results to the next stage's queue (on their tags' lanes); otherwise releases
  // it and carries the result on, unless its data lives on another node.
  //
  // If the next stage's lanes are full, the holder gives the permit up and carries its result
  // itself: a limited stage never stalls behind a downstream backlog, and whoever arrives next
  // (or an idle participant) takes over the waiting items.
  void runHeld(PipelineRun& run, In&& x) {
    OpResult<Out> out;
    int32_t outTag = -1;
    bool have = runStage(run, std::move(x), tlItemTag(), out, outTag);
    if (!gate.unlimited) {
      bool stuck = false;
      for (;;) {
        while (!run.stopped() && gate.hasWaitingAny()) {
          if (have) {
            // While carrying downstream is cheap, carry the result through the next stages
            // ourselves (keeping the permit) instead of a hand-off per item.
            if (gate.downNs.load(std::memory_order_relaxed) < kCheapDownstreamNs) {
              tlItemTag() = outTag;
              carryTimed(run, out);
            } else if (!next.tryHandOff(run, out, outTag)) {
              stuck = true;
              break;
            }
            have = false;
          }
          Tagged y;
          if (!gate.tryPop(y, true)) {
            break;
          }
          have = runStage(run, std::move(y.value()), y.tag, out, outTag);
        }
        gate.release();
        // Look again after releasing (see the sink's runHeld).
        if (stuck || run.stopped() || !gate.hasWaitingAny() || !gate.tryAcquire()) {
          break;
        }
      }
    }
    if (have) {
      if (gate.numLanes > 1 && gate.laneOf(outTag) != gate.myLane() &&
          next.tryHandOff(run, out, outTag)) {
        return;
      }
      tlItemTag() = outTag;
      carryTimed(run, out);
    }
  }

  // Carries out through the next stages on this thread; now and then times it, keeping a running
  // average of what carrying costs (gate.downNs), which tells a holder whether to carry or hand
  // off.
  void carryTimed(PipelineRun& run, OpResult<Out>& out) {
    static DISPENSO_THREAD_LOCAL uint32_t sample = 0;
    if ((++sample & 7) != 0) {
      next.push(run, std::move(out.value()));
      return;
    }
    const uint64_t t0 = SpinClock::now();
    next.push(run, std::move(out.value()));
    const auto ns =
        static_cast<uint32_t>(std::min<uint64_t>(ticksToNs(SpinClock::now() - t0), 1u << 30));
    const uint32_t old = gate.downNs.load(std::memory_order_relaxed);
    gate.downNs.store(old == kUnmeasured ? ns : old - old / 8 + ns / 8, std::memory_order_relaxed);
  }

  // Runs x now if a permit is free, else queues it. With the lanes full, keeps it and helps
  // later stages until a permit or a slot frees: back-pressure, which also stops this participant
  // from generating more items meanwhile.
  void push(PipelineRun& run, In&& x) {
    if (gate.tryAcquire() || spinForPermit(gate)) {
      runHeld(run, std::move(x));
      return;
    }
    OpResult<In> held(std::move(x));
    const int32_t tag = tlItemTag();
    uint32_t wait = 1;
    for (;;) {
      if (gate.tryEnqueue(held, tag)) {
        takeWaiting(run);
        return;
      }
      if (run.stopped()) {
        return;
      }
      if (gate.tryAcquire()) {
        tlItemTag() = tag;
        runHeld(run, std::move(held.value()));
        return;
      }
      if (next.help(run)) {
        wait = 1;
        continue;
      }
      relaxFor(wait);
      wait = std::min<uint32_t>(wait * 2, 256);
    }
  }

  bool anyWaiting() const {
    return gate.hasWaitingAny() || next.anyWaiting();
  }

  bool takeWaiting(PipelineRun& run) {
    if (!gate.hasWaitingLocal() || !gate.tryAcquire()) {
      return false;
    }
    Tagged y;
    if (!gate.tryPop(y, !gate.unlimited)) {
      gate.release();
      return false;
    }
    tlItemTag() = y.tag;
    runHeld(run, std::move(y.value()));
    return true;
  }

  // Leaves x for another participant (an idle one takes it; see help); false if its lanes are
  // full (x untouched).
  bool tryHandOff(PipelineRun& run, OpResult<In>& x, int32_t tag) {
    if (!gate.tryEnqueue(x, tag)) {
      return false;
    }
    run.maybeRecruit();
    return true;
  }

  // Later stages first.
  bool help(PipelineRun& run) {
    return next.help(run) || takeWaiting(run);
  }

  ssize_t usefulParticipants(ssize_t cap) const {
    const ssize_t mine =
        gate.unlimited ? cap : std::min(cap, StageLimits<std::decay_t<S>>::limit(stage));
    return std::min(cap, mine + next.usefulParticipants(cap));
  }

  S stage;
  StageGate<In> gate;
  Next next;
};

template <typename Gen, typename... Stages>
class PipelineJob {
 public:
  using GenResult = ResultOf<Gen&>;
  using Item = typename OptionalStrippedTraits<GenResult>::Type;
  using First = StageNode<Item, Stages...>;

  template <typename GenIn, typename... StagesIn>
  PipelineJob(ConcurrentTaskSet& tasks, GenIn&& gen, StagesIn&&... stages)
      : run_(tasks),
        cap_(std::max<ssize_t>(1, tasks.numPoolThreads())),
        gen_(std::forward<GenIn>(gen)),
        genPermits_(std::min(StageLimits<std::decay_t<Gen>>::limit(gen_), cap_)),
        genUnlimited_(StageLimits<std::decay_t<Gen>>::limit(gen_) > cap_),
        first_(cap_, std::forward<StagesIn>(stages)...) {}

  // Starts the participants; wait() runs the caller's share and waits for the rest.
  void execute() {
    const ssize_t genUse = genUnlimited_ ? cap_ : genPermits_.load(std::memory_order_relaxed);
    // As many as the stages' limits can keep busy, up to every pool thread plus the caller.
    const ssize_t participants =
        std::max<ssize_t>(1, std::min(cap_ + 1, genUse + first_.usefulParticipants(cap_)));
    run_.maxActive = static_cast<int>(participants);
    run_.recruit = [](void* ctx) {
      auto* self = static_cast<PipelineJob*>(ctx);
      self->run_.tasks.schedule([self]() { self->participate(false); }, ForceQueuingTag());
    };
    run_.recruitCtx = this;
    run_.active.store(static_cast<int>(participants), std::memory_order_relaxed);
    // Helpers arrive counted idle (see maybeRecruit); the caller is the other participant.
    run_.idle.store(static_cast<int>(participants - 1), std::memory_order_relaxed);
    if (participants > 1) {
#if defined(__cpp_exceptions)
      try {
#endif // __cpp_exceptions
       // All at once, with one bulk wake: scheduled one by one, they reached sleeping threads one
       // wake hop at a time (up to 1.5 ms after the call at 8 threads).
        ForkJoinAccess::scheduleBulkLoop(
            run_.tasks,
            static_cast<size_t>(participants - 1),
            [this](size_t i) {
              DISPENSO_FAULT_POINT("pipeline_start", i);
              return [this]() { participate(false); };
            },
            kDefaultPoolRecursiveLoadFactor);
#if defined(__cpp_exceptions)
      } catch (...) {
        // Some participants may already be queued, and they use this job. Recording the failure
        // stops the run, so they leave without work; wait(), which the caller reaches next, waits
        // for them and rethrows it.
        ForkJoinAccess::captureException(run_.tasks, std::current_exception());
      }
#endif // __cpp_exceptions
    }
  }

  void wait() {
#if defined(__cpp_exceptions)
    std::exception_ptr mine;
    try {
      participate(true);
    } catch (...) {
      mine = std::current_exception();
      run_.callerFailed.store(true, std::memory_order_relaxed);
    }
    run_.tasks.wait();
    if (mine) {
      std::rethrow_exception(mine);
    }
#else
    participate(true);
    run_.tasks.wait();
#endif // __cpp_exceptions
  }

 private:
  // A participant that has found nothing for this many back-off rounds looks everywhere.
  static constexpr uint32_t kStealAfter = 8;

  bool tryGen() {
    if (run_.exhausted.load(std::memory_order_acquire)) {
      return false;
    }
    if (!genUnlimited_) {
      ssize_t p = genPermits_.load(std::memory_order_relaxed);
      do {
        if (p <= 0) {
          return false;
        }
      } while (!genPermits_.compare_exchange_weak(p, p - 1, std::memory_order_acquire));
      // Exhaustion can be published while this participant is taking its permit.
      if (run_.exhausted.load(std::memory_order_acquire)) {
        genPermits_.fetch_add(1, std::memory_order_release);
        return false;
      }
    }
    auto op = gen_();
    if (!op) {
      run_.exhausted.store(true, std::memory_order_release);
    }
    if (!genUnlimited_) {
      genPermits_.fetch_add(1, std::memory_order_release);
    }
    if (!op) {
      return false;
    }
    if (genUnlimited_ || genPermits_.load(std::memory_order_relaxed) > 0) {
      run_.maybeRecruit();
    }
    tlItemTag() = ItemTag::now();
    first_.push(run_, std::move(op.value()));
    return true;
  }

  // Runs waiting items and generates new ones until the input is exhausted and nothing waits.
  void participate(bool anchor) {
    uint32_t idle = 0;
    uint32_t backoff = 1;
    // Helpers arrive counted idle (see maybeRecruit).
    bool countedIdle = !anchor;
    struct Leave {
      PipelineRun& run;
      bool& countedIdle;
      ~Leave() {
        if (countedIdle) {
          run.idle.fetch_sub(1, std::memory_order_relaxed);
        }
        run.active.fetch_sub(1, std::memory_order_relaxed);
      }
    } leave{run_, countedIdle};
    for (uint32_t iter = 0;; ++iter) {
      // The exception flag is read only now and then: it shares lines other threads write.
      if ((iter & 15) == 0 && run_.stopped()) {
        return;
      }
      // Look further afield the longer nothing turns up here: own L3, then own node, then all.
      tlStealLevel() = backoff >= kStealAfter ? 3 : backoff >= 4 ? 2 : backoff >= 2 ? 1 : 0;
      if (first_.help(run_) || tryGen()) {
        if (countedIdle) {
          run_.idle.fetch_sub(1, std::memory_order_relaxed);
          countedIdle = false;
        }
        idle = 0;
        backoff = 1;
        continue;
      }
      // Done for this participant once the input is exhausted and nothing waits: whatever is still
      // in flight is in another participant's hands, and it looks again before it leaves.
      if (run_.exhausted.load(std::memory_order_acquire) && !first_.anyWaiting()) {
        return;
      }
      if (!countedIdle) {
        run_.idle.fetch_add(1, std::memory_order_relaxed);
        countedIdle = true;
      }
      relaxFor(backoff);
      if (backoff < 64) {
        backoff *= 2;
      } else if (++idle % 16 == 0) {
        std::this_thread::yield();
      }
    }
  }

  PipelineRun run_;
  const ssize_t cap_;
  Gen gen_;
  alignas(kDestructiveInterferenceSize) std::atomic<ssize_t> genPermits_;
  const bool genUnlimited_;
  First first_;
};

} // namespace detail
} // namespace dispenso
