/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file par_for_adapt.h
 * Time-quantum, split-on-steal work distribution for blocking kAdaptive parallel_for, run as one
 * ThreadPool fork-join job.
 *
 * The loop is cut into units of max(granularity, minItemsPerChunk) iterations (a multiple of
 * granularity; the last unit may be short), and the units are split into one contiguous stripe
 * per fork-join slot. Claims and splits are whole units, so every call of the loop body respects
 * both the granularity and the minimum chunk size, except the one call that ends the loop. A stripe
 * is a single 64-bit word holding the unclaimed range (begin in the low 32 bits, end in the high
 * 32), so every change to it is one CAS on one cache line.
 *
 * Owners claim from the front of their stripe in grains sized to take about kAdaptQuantumNs at
 * the stripe's measured rate (a moving average of timestamp ticks per unit, published next to
 * the range). Cheap iterations therefore run in long claims and expensive ones in short claims, so
 * the stripe stays splittable while it is worth splitting.
 *
 * A slot whose stripe is empty steals: it splits the back half of a victim's unclaimed range into
 * its own stripe, inheriting the victim's rate, and drains that the same way (where it can be
 * stolen from again). A victim whose remaining work, at its rate, would finish within
 * kAdaptStealQuanta quanta is not worth a steal and is skipped.
 *
 * Victims are tried in order of locality: the slots running on the thief's own L2 group (SMT
 * siblings), slots on nearby L2 groups in the same L3, then kAdaptProbes van der Corput probes
 * spread over all slots. A thief that finds nothing gives up. That never strands work: every slot
 * drains its own stripe before stealing, and the fork-join job runs every slot, so all granules are
 * claimed by the time the job completes.
 *
 * The per-slot stripes come from Callisto-RTS (T. Harris, S. Kaestle, USENIX ATC 2015), via
 * par_for_stripe.h; the time-sized claims are in the spirit of lazy binary splitting (Tzannes et
 * al., PPoPP 2010). See docs/development/architecture/scheduling_references.md.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <new>
#include <type_traits>
#include <vector>

#include <dispenso/cpu_set.h>
#include <dispenso/detail/per_thread_info.h>
#include <dispenso/detail/timestamp.h>
#include <dispenso/platform.h>
#include <dispenso/thread_pool.h>

#if !defined(DISPENSO_PAR_FOR_ADAPT)
#define DISPENSO_PAR_FOR_ADAPT 1
#endif // DISPENSO_PAR_FOR_ADAPT

namespace dispenso {
namespace detail {

// The time an owner's claim aims to take.
constexpr double kAdaptQuantumNs = 5000.0;
// A victim with less than this many quanta of work left is not worth a steal.
constexpr float kAdaptStealQuanta = 2.0f;
// Van der Corput probes over all slots, after the local victims.
constexpr int kAdaptProbes = 4;
// Slots registered per L2 group (enough for the SMT siblings of a core, or a small L2 cluster).
constexpr int kAdaptGroupMembers = 4;
// Smallest block the per-thread scratch arena allocates.
constexpr size_t kAdaptScratchMinBlock = 16384;

// Per-thread scratch for adapt jobs' stripes and groups. It keeps the blocks it has allocated, so a
// thread that runs jobs of a steady size allocates nothing after its first one. Regions are taken
// and returned in LIFO order: a caller waiting on its job may run pool work that starts another
// kAdaptive loop, and that nested loop takes the next region instead of the caller's.
class AdaptScratch {
 public:
  // A region of the calling thread's arena, returned when this goes out of scope.
  class Region {
   public:
    explicit Region(size_t bytes)
        : arena_(instance()), savedBlock_(arena_.block_), savedOff_(arena_.off_) {
      data_ = arena_.take(bytes);
    }
    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;
    ~Region() {
      arena_.block_ = savedBlock_;
      arena_.off_ = savedOff_;
    }
    char* data() const {
      return data_;
    }

   private:
    AdaptScratch& arena_;
    size_t savedBlock_;
    size_t savedOff_;
    char* data_;
  };

  ~AdaptScratch() {
    for (Block& b : blocks_) {
      alignedFree(b.data);
    }
  }

 private:
  struct Block {
    char* data;
    size_t size;
  };

  static AdaptScratch& instance() {
    static thread_local AdaptScratch arena;
    return arena;
  }

  char* take(size_t bytes) {
    bytes = (bytes + kCacheLineSize - 1) & ~(kCacheLineSize - 1);
    while (block_ < blocks_.size() && off_ + bytes > blocks_[block_].size) {
      ++block_;
      off_ = 0;
    }
    if (block_ == blocks_.size()) {
      size_t size = std::max(bytes, kAdaptScratchMinBlock);
      if (!blocks_.empty()) {
        size = std::max(size, 2 * blocks_.back().size);
      }
      blocks_.push_back({static_cast<char*>(alignedMallocOrThrow(size, kCacheLineSize)), size});
      off_ = 0;
    }
    char* p = blocks_[block_].data + off_;
    off_ += bytes;
    return p;
  }

  std::vector<Block> blocks_;
  size_t block_ = 0;
  size_t off_ = 0;
};

struct alignas(kCacheLineSize) AdaptStripe {
  // Unclaimed units: begin in the low 32 bits, end in the high 32.
  std::atomic<uint64_t> range;
  // The runner's moving estimate of ticks per unit; 0 until its first claim. Thieves read it to
  // judge a victim and inherit it with the work they take.
  std::atomic<float> ticksPerItem;
};

// The slots that registered on one L2 group for the current job (-1 = empty).
struct AdaptGroup {
  std::atomic<int32_t> members[kAdaptGroupMembers];
};

// L2 group of each hardware thread, and the L3 group of each L2 group. With no topology there is
// one group.
struct AdaptTopology {
  std::vector<int32_t> cpuGroup;
  std::vector<int32_t> groupL3;
  int32_t numGroups = 1;

  int32_t currentGroup() const {
    int32_t cpu = CpuSet::currentHardwareThread();
    return cpu >= 0 && static_cast<size_t>(cpu) < cpuGroup.size()
        ? cpuGroup[static_cast<size_t>(cpu)]
        : 0;
  }
};

inline const AdaptTopology& adaptTopology() {
  static const AdaptTopology topo = []() {
    AdaptTopology t;
    const auto& l2 = CpuSet::l2CacheGroups();
    const auto& l3 = CpuSet::l3CacheGroups();
    if (l2.empty()) {
      t.groupL3.assign(1, 0);
      return t;
    }
    int32_t maxCpu = -1;
    for (const auto& g : l2) {
      for (int32_t c : g.cpus) {
        maxCpu = std::max(maxCpu, c);
      }
    }
    std::vector<int32_t> cpuL3(static_cast<size_t>(maxCpu + 1), 0);
    for (size_t k = 0; k < l3.size(); ++k) {
      for (int32_t c : l3[k].cpus) {
        if (c >= 0 && c <= maxCpu) {
          cpuL3[static_cast<size_t>(c)] = static_cast<int32_t>(k);
        }
      }
    }
    t.numGroups = static_cast<int32_t>(l2.size());
    t.cpuGroup.assign(static_cast<size_t>(maxCpu + 1), 0);
    t.groupL3.assign(l2.size(), 0);
    for (size_t g = 0; g < l2.size(); ++g) {
      for (int32_t c : l2[g].cpus) {
        if (c >= 0) {
          t.cpuGroup[static_cast<size_t>(c)] = static_cast<int32_t>(g);
        }
      }
      if (!l2[g].cpus.empty() && l2[g].cpus[0] >= 0) {
        t.groupL3[g] = cpuL3[static_cast<size_t>(l2[g].cpus[0])];
      }
    }
    return t;
  }();
  return topo;
}

inline uint64_t adaptPack(uint32_t b, uint32_t e) {
  return (static_cast<uint64_t>(e) << 32) | b;
}
inline uint32_t adaptBegin(uint64_t w) {
  return static_cast<uint32_t>(w);
}
inline uint32_t adaptEnd(uint64_t w) {
  return static_cast<uint32_t>(w >> 32);
}

template <typename TaskSetT, typename IntegerT, typename F, typename StateIt>
struct AdaptJob {
  using Wide = typename std::conditional<std::is_signed<IntegerT>::value, int64_t, uint64_t>::type;

  TaskSetT* taskSet;
  StateIt states;
  F* f;
  IntegerT start;
  IntegerT end;
  // Iterations per unit.
  Wide unit;
  uint32_t numSlots;
  // Units per claim before the stripe has a rate.
  uint32_t firstGrain;
  float quantumTicks;
  bool useTimestamp;
  AdaptStripe* stripes;
  AdaptGroup* groups;
  const AdaptTopology* topo;
  // The first measured rate of any stripe. A stripe with no rate of its own (not yet claimed
  // from, or just stolen from one that was not) uses it, so thieves arriving together do not halve
  // unmeasured stripes down to single units. Written once per job.
  alignas(kCacheLineSize) std::atomic<float> jobRate{0.0f};

  float rateOr(float rate) const {
    return rate > 0.0f ? rate : jobRate.load(std::memory_order_relaxed);
  }

  uint64_t now() const {
#if defined(DISPENSO_HAS_TIMESTAMP)
    if (useTimestamp) {
      return timestamp();
    }
#endif // DISPENSO_HAS_TIMESTAMP
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
  }

  IntegerT index(uint32_t u) const {
    Wide i = static_cast<Wide>(start) + static_cast<Wide>(u) * unit;
    return i < static_cast<Wide>(end) ? static_cast<IntegerT>(i) : end;
  }

  // Runs the body on one claim. Out of line, so the body (usually a loop) is compiled on its
  // own, as a static loop's is, rather than inlined into drain's claim, CAS and timing code: there
  // it compiled to ~40% more instructions per iteration (chunked_simd's SIMD kernel). A claim is
  // a time quantum of work, so the call costs nothing measurable.
  template <typename Fn, typename UserState>
  DISPENSO_NOINLINE static void callChunk(Fn& fn, UserState& userState, IntegerT b, IntegerT e) {
    fn(userState, b, e);
  }

  template <typename UserState>
  void drain(size_t s, UserState& userState) {
    AdaptStripe& st = stripes[s];
    float rate = rateOr(st.ticksPerItem.load(std::memory_order_relaxed));
    uint64_t w = st.range.load(std::memory_order_relaxed);
    for (;;) {
      uint32_t b = adaptBegin(w);
      uint32_t end = adaptEnd(w);
      if (b >= end) {
        return;
      }
      uint32_t want = firstGrain;
      if (rate > 0.0f) {
        want = std::max<uint32_t>(1, static_cast<uint32_t>(std::min(quantumTicks / rate, 4.0e9f)));
      }
      uint32_t e = end - b > want ? b + want : end;
      if (!st.range.compare_exchange_weak(w, adaptPack(e, end), std::memory_order_relaxed)) {
        continue;
      }
      uint64_t t0 = now();
      callChunk(*f, userState, index(b), index(e));
      uint64_t t1 = now();
      float sample = std::max(static_cast<float>(t1 - t0), 1.0f) / static_cast<float>(e - b);
      rate = rate > 0.0f ? 0.5f * (rate + sample) : sample;
      st.ticksPerItem.store(rate, std::memory_order_relaxed);
      if (jobRate.load(std::memory_order_relaxed) == 0.0f) {
        jobRate.store(rate, std::memory_order_relaxed);
      }
      w = st.range.load(std::memory_order_relaxed);
    }
  }

  // Moves the back half of victim v's unclaimed range into slot s's (empty) stripe. False if v
  // has nothing worth taking.
  bool stealFrom(size_t v, size_t s) {
    std::atomic<uint64_t>& r = stripes[v].range;
    float rate = rateOr(stripes[v].ticksPerItem.load(std::memory_order_relaxed));
    uint64_t w = r.load(std::memory_order_relaxed);
    for (;;) {
      uint32_t b = adaptBegin(w);
      uint32_t e = adaptEnd(w);
      if (b >= e) {
        return false;
      }
      uint32_t left = e - b;
      if (rate > 0.0f && static_cast<float>(left) * rate < kAdaptStealQuanta * quantumTicks) {
        return false;
      }
      if (left < 2) {
        return false;
      }
      uint32_t mid = b + left / 2;
      if (r.compare_exchange_weak(w, adaptPack(b, mid), std::memory_order_relaxed)) {
        stripes[s].ticksPerItem.store(rate, std::memory_order_relaxed);
        stripes[s].range.store(adaptPack(mid, e), std::memory_order_relaxed);
        return true;
      }
    }
  }

  bool stealFromGroup(int32_t h, size_t s) {
    for (auto& m : groups[h].members) {
      int32_t v = m.load(std::memory_order_relaxed);
      if (v >= 0 && static_cast<size_t>(v) != s && stealFrom(static_cast<size_t>(v), s)) {
        return true;
      }
    }
    return false;
  }

  bool steal(size_t s, int32_t g) {
    if (stealFromGroup(g, s)) {
      return true;
    }
    for (int32_t d = 1; d <= 2; ++d) {
      for (int32_t h : {g - d, g + d}) {
        if (h >= 0 && h < topo->numGroups &&
            topo->groupL3[static_cast<size_t>(h)] == topo->groupL3[static_cast<size_t>(g)] &&
            stealFromGroup(h, s)) {
          return true;
        }
      }
    }
    for (uint32_t j = 1; j <= static_cast<uint32_t>(kAdaptProbes); ++j) {
      // j-th van der Corput point (16-bit bit reversal) as a fraction of the slots, from s.
      uint32_t r = 0;
      for (int bit = 0; bit < 16; ++bit) {
        r |= ((j >> bit) & 1u) << (15 - bit);
      }
      size_t v = (s + static_cast<size_t>((static_cast<uint64_t>(r) * numSlots) >> 16)) % numSlots;
      if (v != s && stealFrom(v, s)) {
        return true;
      }
    }
    return false;
  }

  void runSlot(size_t s) {
    int32_t g = topo->currentGroup();
    for (auto& m : groups[g].members) {
      int32_t none = -1;
      if (m.compare_exchange_strong(none, static_cast<int32_t>(s), std::memory_order_relaxed)) {
        break;
      }
    }
    StateIt it = states;
    std::advance(it, static_cast<ptrdiff_t>(s));
    auto recurseInfo = PerPoolPerThreadInfo::parForRecurse();
    drain(s, *it);
    while (steal(s, g)) {
      drain(s, *it);
    }
  }
};

// Runs a blocking kAdaptive loop over [start, end) (a whole number of granularity-sized runs) as
// a fork-join job of numSlots slots, using states[0, numSlots). Returns false without running
// anything when the loop does not fit (2^32 - 1 units or more) or the pool's job slot is busy;
// the caller then dispatches another way.
template <typename TaskSetT, typename IntegerT, typename F, typename StateContainer>
bool parallel_for_adaptForkJoin(
    TaskSetT& taskSet,
    StateContainer& states,
    IntegerT start,
    IntegerT end,
    F& f,
    uint32_t numSlots,
    size_t chunkSize,
    uint32_t minItemsPerChunk,
    uint32_t granularity) {
  using Job = AdaptJob<TaskSetT, IntegerT, F, decltype(states.begin())>;
  using Wide = typename Job::Wide;
  granularity = std::max<uint32_t>(1, granularity);
  const uint64_t unit = static_cast<uint64_t>(granularity) *
      ((std::max<uint32_t>(1, minItemsPerChunk) + granularity - 1) / granularity);
  const uint64_t size = static_cast<uint64_t>(static_cast<Wide>(end) - static_cast<Wide>(start));
  const uint64_t items = (size + unit - 1) / unit;
  if (items == 0 || items >= 0xffffffffu || numSlots < 2) {
    return false;
  }

  const AdaptTopology& topo = adaptTopology();
  const size_t stripeBytes = sizeof(AdaptStripe) * numSlots;
  const size_t bytes = stripeBytes + sizeof(AdaptGroup) * static_cast<size_t>(topo.numGroups);
  AdaptScratch::Region scratch(bytes);
  char* buf = scratch.data();
  auto* stripes = reinterpret_cast<AdaptStripe*>(buf);
  auto* groups = reinterpret_cast<AdaptGroup*>(buf + stripeBytes);
  for (uint32_t s = 0; s < numSlots; ++s) {
    auto* st = new (stripes + s) AdaptStripe();
    uint32_t b = static_cast<uint32_t>(items * s / numSlots);
    uint32_t e = static_cast<uint32_t>(items * (s + 1) / numSlots);
    st->range.store(adaptPack(b, e), std::memory_order_relaxed);
    st->ticksPerItem.store(0.0f, std::memory_order_relaxed);
  }
  for (int32_t g = 0; g < topo.numGroups; ++g) {
    auto* grp = new (groups + g) AdaptGroup();
    for (auto& m : grp->members) {
      m.store(-1, std::memory_order_relaxed);
    }
  }

  const double ticksPerNs = timestampTicksPerNs();
  Job job{
      &taskSet,
      states.begin(),
      &f,
      start,
      end,
      static_cast<Wide>(unit),
      numSlots,
      std::max<uint32_t>(1, static_cast<uint32_t>(chunkSize / unit / 4)),
      static_cast<float>(kAdaptQuantumNs * (ticksPerNs > 0.0 ? ticksPerNs : 1.0)),
      ticksPerNs > 0.0,
      stripes,
      groups,
      &topo};

  // The caller takes the slot matching its ring when it is a pool thread, else the last one.
  int32_t callerRing = PerPoolPerThreadInfo::ringIndex(&taskSet.pool());
  size_t callerSlot = callerRing >= 0 && static_cast<uint32_t>(callerRing) < numSlots
      ? static_cast<size_t>(callerRing)
      : numSlots - 1;
  auto run = [](void* p, size_t slot) {
    auto& j = *static_cast<Job*>(p);
    ForkJoinAccess::runAsTask(*j.taskSet, [&j, slot]() { j.runSlot(slot); });
  };
  if (!ForkJoinAccess::tryForkJoin(taskSet.pool(), numSlots, numSlots, callerSlot, run, &job)) {
    return false;
  }
  taskSet.wait();
  return true;
}

} // namespace detail
} // namespace dispenso
