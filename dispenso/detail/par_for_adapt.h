/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file par_for_adapt.h
 * Time-quantum, split-on-steal work distribution for blocking kAdaptive parallel_for, run as one
 * ThreadPool fork-join job. Blocking explicit-chunk (dynamic) loops run on it too, with the chunk
 * as the unit (unitOverride) and a body that splits each claim back into chunks.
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
 * Victims are tried in order of locality (see AdaptTopology): the slots running on the thief's
 * own leaf (its finest topology domain, e.g. a core's SMT siblings), then, level by level up to
 * the NUMA node, slots on up to kAdaptTriesPerLevel nearby leaves sharing the next level's domain,
 * then kAdaptProbes van der Corput probes spread over all slots. A thief that finds nothing gives
 * up. That never strands work: every slot drains its own stripe before stealing, and the fork-join
 * job runs every slot, so all granules are claimed by the time the job completes.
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
#include <utility>

#include <dispenso/cpu_set.h>
#include <dispenso/detail/adapt_topology.h>
#include <dispenso/detail/isolated_memory.h>
#include <dispenso/detail/jd_cache.h>
#include <dispenso/detail/job_scratch.h>
#include <dispenso/detail/par_for_body.h>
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
struct DISPENSO_CACHELINE_ALIGNED AdaptStripe {
  // Unclaimed units: begin in the low 32 bits, end in the high 32.
  std::atomic<uint64_t> range;
  // The runner's moving estimate of ticks per unit; 0 until its first claim. Thieves read it to
  // judge a victim and inherit it with the work they take.
  std::atomic<float> ticksPerItem;
};

inline uint64_t adaptPack(uint32_t b, uint32_t e) {
  return (static_cast<uint64_t>(e) << 32) | b;
}
inline uint32_t adaptBegin(uint64_t w) {
  return static_cast<uint32_t>(w);
}
inline uint32_t adaptEnd(uint64_t w) {
  return static_cast<uint32_t>(w >> 32);
}

template <typename TaskSetT, typename IntegerT, typename F, typename StateIt, bool kCopyBody>
struct AdaptJob {
  using Wide = typename std::conditional<std::is_signed<IntegerT>::value, int64_t, uint64_t>::type;

  TaskSetT* taskSet;
  StateIt states;
  F* f;
  IntegerT start;
  IntegerT end;
  // Iterations per unit.
  Wide unit;
  // Units in the loop (the last may be short); fewer than 2^32 - 1.
  uint32_t numUnits;
  uint32_t numSlots;
  // Units per claim before the stripe has a rate.
  uint32_t firstGrain;
  float quantumTicks;
  bool useTimestamp;
  AdaptStripe* stripes;
  // topo->leafCapacity registration entries per leaf: the slots running on it (-1 = empty).
  std::atomic<int32_t>* members;
  const AdaptTopology* topo;
  // The first measured rate of any stripe. A stripe with no rate of its own (not yet claimed
  // from, or just stolen from one that was not) uses it, so thieves arriving together do not halve
  // unmeasured stripes down to single units. Written as the first chunks finish (by every slot
  // that finds it still zero), so it keeps a line pair of its own, away from the fields above
  // that every slot reads.
  alignas(kDestructiveInterferenceSize) std::atomic<float> jobRate{0.0f};
  // Taken by the slots' body copies (see JobBodyCopy).
  JobBodyLock<std::decay_t<F>> bodyLock{};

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

  // The first iteration of unit u, or end for u == numUnits. Unit numUnits starts past a short last
  // unit, so start + numUnits * unit can pass the type's maximum when the range ends near it (and
  // wrap, or overflow a signed type): end is returned without computing it. Below numUnits the
  // offset is less than the range's size, added in 64-bit unsigned arithmetic so that a signed
  // range wider than its type's positive half cannot overflow either.
  IntegerT index(uint32_t u) const {
    if (u >= numUnits) {
      return end;
    }
    const uint64_t offset = static_cast<uint64_t>(u) * static_cast<uint64_t>(unit);
    return static_cast<IntegerT>(
        static_cast<Wide>(static_cast<uint64_t>(static_cast<Wide>(start)) + offset));
  }

  template <typename UserState>
  void drain(size_t s, UserState& userState, const F& body) {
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
      // Out of line (see runBody), which also keeps the body from being inlined into the claim,
      // CAS and timing code here: there it compiled to ~40% more instructions per iteration.
      runBody(body, userState, index(b), index(e));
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

  bool stealFromLeaf(int32_t leaf, size_t s) {
    const size_t cap = static_cast<size_t>(topo->leafCapacity);
    std::atomic<int32_t>* m = members + static_cast<size_t>(leaf) * cap;
    for (size_t i = 0; i < cap; ++i) {
      int32_t v = m[i].load(std::memory_order_relaxed);
      if (v < 0) {
        break;
      }
      if (static_cast<size_t>(v) != s && stealFrom(static_cast<size_t>(v), s)) {
        return true;
      }
    }
    return false;
  }

  bool steal(size_t s, int32_t leaf) {
    if (stealFromLeaf(leaf, s)) {
      return true;
    }
    const size_t l = static_cast<size_t>(leaf);
    for (uint32_t i = topo->triesBegin[l]; i < topo->triesBegin[l + 1]; ++i) {
      if (stealFromLeaf(topo->tries[i], s)) {
        return true;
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
    int32_t g = topo->currentLeaf();
    const size_t cap = static_cast<size_t>(topo->leafCapacity);
    std::atomic<int32_t>* m = members + static_cast<size_t>(g) * cap;
    for (size_t i = 0; i < cap; ++i) {
      int32_t none = -1;
      if (m[i].compare_exchange_strong(none, static_cast<int32_t>(s), std::memory_order_relaxed)) {
        break;
      }
    }
    StateIt it = states;
    std::advance(it, static_cast<ptrdiff_t>(s));
    auto recurseInfo = PerPoolPerThreadInfo::parForRecurse();
    runStripes(s, g, *it, std::integral_constant<bool, kCopyBody>());
  }

 private:
  // A per-slot copy of the body, made through JobBodyCopy (slots copy concurrently).
  template <typename UserState>
  void runStripes(size_t s, int32_t g, UserState& userState, std::true_type /*copy*/) {
    const JobBodyCopy<std::decay_t<F>> body(*f, bodyLock);
    runStripesWith(s, g, userState, body.get());
  }
  template <typename UserState>
  void runStripes(size_t s, int32_t g, UserState& userState, std::false_type /*copy*/) {
    runStripesWith(s, g, userState, *f);
  }
  template <typename UserState>
  void runStripesWith(size_t s, int32_t g, UserState& userState, const F& body) {
    drain(s, userState, body);
    while (steal(s, g)) {
      drain(s, userState, body);
    }
  }
};

// A kAdaptive job's descriptor. AdaptJob stays an aggregate (C++14 aggregates have no bases), so
// the descriptor holds it as a member, built in place; a slot runs its stripe and then steals from
// the others (see AdaptJob::runSlot).
template <typename Job>
struct AdaptDesc : JobDescriptor {
  template <typename... Args>
  explicit AdaptDesc(Args&&... args) : JobDescriptor{&runSlot}, job{std::forward<Args>(args)...} {}
  Job job;
  static void runSlot(JobDescriptor& d, size_t slot, size_t /*numSlots*/) {
    Job& j = static_cast<AdaptDesc&>(d).job;
    ForkJoinAccess::runAsTask(*j.taskSet, [&j, slot]() { j.runSlot(slot); });
  }
};

// Runs a blocking kAdaptive loop over [start, end) (a whole number of granularity-sized runs) as
// a fork-join job of numSlots slots, using states[0, numSlots). Returns false without running
// anything when the loop does not fit (2^32 - 1 units or more) or the pool's job entry is busy;
// the caller then dispatches another way.
template <
    bool kCopyBody = false,
    typename TaskSetT,
    typename IntegerT,
    typename F,
    typename StateContainer>
bool parallel_for_adaptForkJoin(
    TaskSetT& taskSet,
    StateContainer& states,
    IntegerT start,
    IntegerT end,
    F& f,
    uint32_t numSlots,
    size_t chunkSize,
    uint32_t minItemsPerChunk,
    uint32_t granularity,
    size_t unitOverride = 0) {
  using Job = AdaptJob<TaskSetT, IntegerT, F, decltype(states.begin()), kCopyBody>;
  using Wide = typename Job::Wide;
  granularity = std::max<uint32_t>(1, granularity);
  // unitOverride: an explicit-chunk (dynamic) loop's chunk.
  const uint64_t unit = unitOverride != 0 ? static_cast<uint64_t>(unitOverride)
                                          : static_cast<uint64_t>(granularity) *
          ((std::max<uint64_t>(1, minItemsPerChunk) + granularity - 1) / granularity);
  // Unsigned: a signed range wider than the type's positive half would overflow Wide.
  const uint64_t size = static_cast<uint64_t>(static_cast<Wide>(end)) -
      static_cast<uint64_t>(static_cast<Wide>(start));
  const uint64_t items = size / unit + (size % unit != 0);
  if (!ForkJoinAccess::isTaskSet<TaskSetT>() || items == 0 || items >= 0xffffffffu ||
      numSlots < 2) {
    return false;
  }

  const AdaptTopology& topo = adaptTopology();
  const size_t stripeBytes = sizeof(AdaptStripe) * numSlots;
  const size_t numMembers =
      static_cast<size_t>(topo.numLeaves) * static_cast<size_t>(topo.leafCapacity);
  // One block from the job descriptor cache: the descriptor, which every participant reads, in
  // isolation blocks of its own, then from a block boundary the stripes, which every participant
  // writes and steal scans read: in the stripes' blocks the descriptor would be dragged between
  // cores with them (the L2 streamer prefetches within a 4K block).
  using Desc = AdaptDesc<Job>;
  const size_t descBytes = isolationRoundUp(sizeof(Desc));
  JdHold block(
      JdKind::kAdaptive, descBytes + stripeBytes + sizeof(std::atomic<int32_t>) * numMembers);
  char* buf = block.data() + descBytes;
  auto* stripes = reinterpret_cast<AdaptStripe*>(buf);
  auto* members = reinterpret_cast<std::atomic<int32_t>*>(buf + stripeBytes);
  for (uint32_t s = 0; s < numSlots; ++s) {
    auto* st = new (stripes + s) AdaptStripe();
    uint32_t b = static_cast<uint32_t>(items * s / numSlots);
    uint32_t e = static_cast<uint32_t>(items * (s + 1) / numSlots);
    st->range.store(adaptPack(b, e), std::memory_order_relaxed);
    st->ticksPerItem.store(0.0f, std::memory_order_relaxed);
  }
  for (size_t i = 0; i < numMembers; ++i) {
    new (members + i) std::atomic<int32_t>(-1);
  }

  // The caller takes the slot matching its ring when it is a pool thread, else the last one.
  int32_t callerRing = PerPoolPerThreadInfo::ringIndex(&taskSet.pool());
  size_t callerSlot = callerRing >= 0 && static_cast<uint32_t>(callerRing) < numSlots
      ? static_cast<size_t>(callerRing)
      : numSlots - 1;
  const double ticksPerNs = timestampTicksPerNs();
  struct DescIn {
    Desc* d;
    ~DescIn() {
      d->~Desc();
    }
    Desc& operator*() const {
      return *d;
    }
  } desc{new (block.data()) Desc(
      &taskSet,
      states.begin(),
      &f,
      start,
      end,
      static_cast<Wide>(unit),
      static_cast<uint32_t>(items),
      numSlots,
      std::max<uint32_t>(1, static_cast<uint32_t>(chunkSize / unit / 4)),
      static_cast<float>(kAdaptQuantumNs * (ticksPerNs > 0.0 ? ticksPerNs : 1.0)),
      ticksPerNs > 0.0,
      stripes,
      members,
      &topo)};
  if (!ForkJoinAccess::runJob(taskSet.pool(), *desc, numSlots, numSlots, callerSlot)) {
    return false;
  }
  taskSet.wait();
  return true;
}

} // namespace detail
} // namespace dispenso
