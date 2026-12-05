/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Claim and completion state for ThreadPool's fork-join jobs. Not a public header.
//
// Every slot of a job has two cache lines of its own: a claim line and a done line (its
// mailbox). Whoever runs the slot claims it with a compare-and-swap on the claim line and, when
// it finishes, stamps the mailbox done with a plain store. Nothing else writes either line, so in
// the common case (owners run their own slots) no two threads ever write the same line: there
// are no shared counters for claims or completions. A job is done when every mailbox says so,
// which the caller learns by reading them. Reads of lines that are already written overlap, so
// scanning even a hundred mailboxes costs a few microseconds, where a shared completion counter
// serializes every worker's update on one line. Per-worker mailboxes, and the measurements that
// showed how much they matter, come from citor by Vitalii Shutov
// (https://github.com/Lallapallooza/citor).
//
// Claims are kept off the mailboxes because a waiter reads the mailbox it waits on over and over.
// A compare-and-swap on that line would stall the owner until the line came back from the
// waiter's core; a claim line that only its owner touches stays in the owner's cache, and the
// owner's done store retires without waiting. Waiters read a claim line only when they may take
// the slot over (see waitSlot).
//
// To keep the caller's scan short for large jobs, slots are grouped kFanout at a time into a
// tree. A group has a mailbox of its own, which the thread owning the group's first slot fills
// once it has seen every child done; higher levels work the same way. The caller then reads the
// top level only, at most kFanout mailboxes, and descends into any group not yet stamped (its
// leader may be late or asleep). So stamps only save reading, and progress never depends on a
// leader. kFanout matches the default wake group size, so the bottom level's slots belong to
// threads woken together.
//
// A waiter that finds a slot unclaimed may take it over (the caller or a group leader does this
// while waiting), subject to a policy it supplies: taking a slot whose owner is awake and about
// to claim it only serializes work on the taker.
//
// Every mailbox word is tagged with the low 56 bits of the job's generation; the low 8 bits
// hold the state. A word tagged with an older generation is an unclaimed slot (or an unstamped
// group) of the current job, so opening a job never touches the tree, whatever its size. A word
// tagged with a newer generation means the reader holds a stale job; it backs off. Tags are
// compared modulo 2^56, so two tags more than 2^55 apart are ambiguous: a reader stale by that
// much would misread the live job's tags as older, and the live job would misread a mailbox
// untouched for that long as newer (2^54 jobs: centuries at a job per microsecond, but
// long-lived processes should not have to rely on that). The pool's full 64-bit generation,
// which cannot wrap in practice, settles both: a live reader treats any tag that looks newer as
// older, and a claim first checks that its job is still open. Group stamps compare-and-swap, so a
// leader of a finished job cannot overwrite a newer job's state (see stamp).

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

class ForkJoinTree {
 public:
  static constexpr size_t kFanout = 8; // A power of two (the tree masks with it).
  static_assert((kFanout & (kFanout - 1)) == 0, "the tree masks with kFanout");
  static constexpr size_t kMaxSlots = (size_t{1} << 24) - 1;
  static constexpr size_t kMaxLevels = 9; // 8^8 slots fit in levels 0..7 plus the top.

  enum class SlotState { kUnclaimed, kClaimed, kDone, kStale };

  struct alignas(kDestructiveInterferenceSize) Mailbox {
    std::atomic<uint64_t> word{0};
  };

  // The tree shape of one job. Level 0 holds the slots; levels 1.. hold groups of kFanout
  // nodes of the level below. The top level (levels - 1) has at most kFanout nodes, which the
  // caller scans. All levels' mailboxes share one array, level by level from the bottom.
  struct Shape {
    size_t numSlots;
    size_t levels;
    // How many nodes level l has: numSlots at level 0, then each level rounds up a kFanout-th of
    // the one below.
    size_t nodes[kMaxLevels];
    // Where level l's mailboxes start in the mailbox array: after every lower level's.
    size_t firstBox[kMaxLevels];

    explicit Shape(size_t slots) : numSlots(slots), levels(1) {
      nodes[0] = slots;
      firstBox[0] = 0;
      while (nodes[levels - 1] > kFanout) {
        nodes[levels] = (nodes[levels - 1] + kFanout - 1) / kFanout;
        firstBox[levels] = firstBox[levels - 1] + nodes[levels - 1];
        ++levels;
      }
    }

    size_t numMailboxes() const {
      return firstBox[levels - 1] + nodes[levels - 1];
    }

    // Mailboxes a job of numSlots slots needs, without building its whole shape.
    static size_t mailboxesFor(size_t numSlots) {
      size_t total = numSlots;
      for (size_t n = numSlots; n > kFanout; total += n) {
        n = (n + kFanout - 1) / kFanout;
      }
      return total;
    }

    // Children of a group (level >= 1).
    size_t children(size_t level, size_t idx) const {
      size_t first = idx * kFanout;
      size_t below = nodes[level - 1];
      return below - first < kFanout ? below - first : kFanout;
    }

    // The highest level whose group this slot leads (its first slot), or 0. The top level is
    // included: stamping it saves the caller from descending.
    size_t leads(size_t slot) const {
      size_t level = 0;
      size_t span = 1;
      // span is a power of kFanout, so a power of two: a mask replaces the modulo.
      while (level + 1 < levels && (slot & (span * kFanout - 1)) == 0) {
        span *= kFanout;
        ++level;
      }
      return level;
    }
  };

  struct View {
    Mailbox* boxes;
    // Claim lines, one per slot (level 0 only).
    Mailbox* claims;
    Shape shape;
    uint64_t gen;
    // The pool's current generation; gen is open while the two are equal.
    const std::atomic<uint64_t>* live;
  };

  ForkJoinTree() {
    reserve(kFanout, 0);
  }

  // Producer only, while it holds the pool's job entry: make room for a job of numSlots slots.
  // Replaced storage stays alive for the tree's lifetime, since stale readers may still hold
  // it; new storage is tagged with closedGen so that those readers see it as newer and back
  // off, while the next job sees it as older (empty).
  void reserve(size_t numSlots, uint64_t closedGen) {
    size_t needed = Shape::mailboxesFor(numSlots);
    if (needed <= capacity_) {
      return;
    }
    size_t n = needed > 2 * capacity_ ? needed : 2 * capacity_;
    auto storage = makeAlignedArray<Mailbox>(n);
    auto claimStorage = makeAlignedArray<Mailbox>(n);
    uint64_t empty = tag(closedGen, kNone);
    for (size_t i = 0; i < n; ++i) {
      storage[i].word.store(empty, std::memory_order_relaxed);
      claimStorage[i].word.store(empty, std::memory_order_relaxed);
    }
    // A reader may load one array from before this and one from after; both new arrays read as
    // newer than any job that could still be open with the old ones, so such a reader backs off.
    auto* claims = claimStorage.get();
    auto* boxes = storage.get();
    storage_.reserve(storage_.size() + 2);
    storage_.push_back(std::move(storage));
    storage_.push_back(std::move(claimStorage));
    claims_.store(claims, std::memory_order_release);
    boxes_.store(boxes, std::memory_order_release);
    capacity_ = n;
  }

  // A reader's view of job `gen` with numSlots slots; `live` is the pool's generation word. Load
  // gen and numSlots first: storage only grows and is reserved before a job is published, so it
  // then covers numSlots.
  View view(uint64_t gen, size_t numSlots, const std::atomic<uint64_t>& live) const {
    return View{
        boxes_.load(std::memory_order_acquire),
        claims_.load(std::memory_order_acquire),
        Shape(numSlots),
        gen,
        &live};
  }

  SlotState slot(const View& v, size_t s) const {
    uint64_t state;
    if (!payload(v, box(v, 0, s).load(std::memory_order_acquire), state)) {
      return SlotState::kStale;
    }
    if (state != kDone && !payload(v, v.claims[s].word.load(std::memory_order_acquire), state)) {
      return SlotState::kStale;
    }
    return state == kClaimed ? SlotState::kClaimed
                             : (state == kDone ? SlotState::kDone : SlotState::kUnclaimed);
  }

  // Claims a slot for v's job. False if it is already claimed or done, or the job has closed.
  bool claim(const View& v, size_t s) const {
    auto& word = v.claims[s].word;
    uint64_t w = word.load(std::memory_order_relaxed);
    uint64_t state;
    do {
      if (!payload(v, w, state) || state != kNone || !open(v)) {
        return false;
      }
    } while (!word.compare_exchange_weak(w, tag(v.gen, kClaimed), std::memory_order_acq_rel));
    return true;
  }

  // Stamps a slot the caller claimed as done. Release: whoever sees it done sees its effects.
  void finish(const View& v, size_t s) const {
    box(v, 0, s).store(tag(v.gen, kDone), std::memory_order_release);
  }

  // Stamps group (level >= 1, idx) of v's job done, unless its mailbox already belongs to a
  // newer job. Mailbox offsets depend on the job's shape, so after v's job closes this word may
  // be a slot or group of the next job, written by it: checking that v is open and then storing
  // could overwrite that newer state (a stale done tag reads as unclaimed, so the slot could run
  // twice). The compare-and-swap only replaces the word it read, so it either fails because a
  // newer job wrote the word, or replaces one older tag with another, which every newer job reads
  // the same way (unclaimed or unstamped).
  void stamp(const View& v, size_t level, size_t idx) const {
    auto& word = box(v, level, idx);
    uint64_t w = word.load(std::memory_order_relaxed);
    uint64_t state;
    if (!payload(v, w, state) || state == kDone) {
      return;
    }
    word.compare_exchange_strong(w, tag(v.gen, kDone), std::memory_order_release);
  }

  // Whether a node (a slot at level 0, a group above) is done.
  bool done(const View& v, size_t level, size_t idx) const {
    uint64_t state;
    return payload(v, box(v, level, idx).load(std::memory_order_acquire), state) && state == kDone;
  }

  // The operations below take a policy, which decides when a slot may be taken over and runs
  // slots and idle time:
  //   bool shouldHelp():       whether a help pass (taking over slots without waiting) pays yet.
  //   bool mayTake(slot):      whether this waiter may take over an unclaimed slot.
  //   void run(slot):          runs the slot (the tree claims and stamps it).
  //   void idle(spins):        called on each spin while waiting on a slot run elsewhere.
  // They return early if the job closes under them (a stale reader).

  // A participant's own slots [first, end): claims each, runs it and stamps it. Returns how
  // many it ran.
  template <typename Policy>
  size_t runOwned(const View& v, size_t first, size_t end, Policy& policy) const {
    size_t ran = 0;
    for (size_t s = first; s < end; ++s) {
      if (claim(v, s)) {
        policy.run(s);
        finish(v, s);
        ++ran;
      }
    }
    return ran;
  }

  // A pool thread's part of the job: its own slots [first, end), then helping and leading. It
  // takes over late owners' slots in its own group; then, for each level whose group it leads,
  // it helps across that group's siblings (the parent's other groups) and waits for the group
  // and stamps it. Help widens with leadership, so a mailbox has few readers. Returns how many
  // of its own slots it ran.
  template <typename Policy>
  size_t participate(const View& v, size_t first, size_t end, Policy& policy) const {
    size_t ran = runOwned(v, first, end, policy);
    help(v, first, kFanout, policy);
    for (size_t s = first; s < end; ++s) {
      size_t led = v.shape.leads(s);
      size_t span = 1;
      for (size_t level = 1; level <= led; ++level) {
        span *= kFanout;
        if (level + 1 < v.shape.levels) {
          help(v, s, span * kFanout, policy);
        }
        join(v, level, s / span, policy);
      }
    }
    return ran;
  }

  // One pass over the whole job that takes over unclaimed slots the policy allows, without
  // waiting on any; for a thread that is not taking part in the job (e.g. another job's caller
  // while it waits). Returns how many slots it ran.
  template <typename Policy>
  size_t helpAll(const View& v, Policy& policy) const {
    size_t ran = 0;
    for (size_t s = 0; s < v.shape.numSlots; ++s) {
      SlotState state = slot(v, s);
      if (state == SlotState::kStale) {
        return ran;
      }
      if (state == SlotState::kUnclaimed && policy.mayTake(s) && claim(v, s)) {
        policy.run(s);
        finish(v, s);
        ++ran;
      }
    }
    return ran;
  }

  // Like helpAll, but over count slots starting at first (wrapping), so that many helpers spread
  // over a large job instead of each reading every slot's line.
  template <typename Policy>
  size_t helpSome(const View& v, Policy& policy, size_t first, size_t count) const {
    size_t ran = 0;
    const size_t n = v.shape.numSlots;
    count = count < n ? count : n;
    for (size_t i = 0, s = first % n; i < count; ++i, s = s + 1 == n ? 0 : s + 1) {
      SlotState state = slot(v, s);
      if (state == SlotState::kStale) {
        return ran;
      }
      if (state == SlotState::kUnclaimed && policy.mayTake(s) && claim(v, s)) {
        policy.run(s);
        finish(v, s);
        ++ran;
      }
    }
    return ran;
  }

  // Waits for the whole job, as the caller does: the top level's nodes and everything under
  // them, taking over unclaimed slots the policy allows.
  template <typename Policy>
  void joinAll(const View& v, Policy& policy) const {
    size_t top = v.shape.levels - 1;
    for (size_t i = 0; i < v.shape.nodes[top]; ++i) {
      join(v, top, i, policy);
    }
  }

 private:
  static constexpr uint64_t kPayloadBits = 8;
  static constexpr uint64_t kTagMask = (uint64_t{1} << (64 - kPayloadBits)) - 1;
  static constexpr uint64_t kPayloadMask = (uint64_t{1} << kPayloadBits) - 1;
  // States. An older tag reads as kNone (unclaimed slot, unstamped group).
  static constexpr uint64_t kNone = 0;
  static constexpr uint64_t kClaimed = 1;
  static constexpr uint64_t kDone = 2;

  std::atomic<uint64_t>& box(const View& v, size_t level, size_t idx) const {
    return v.boxes[v.shape.firstBox[level] + idx].word;
  }

  static uint64_t tag(uint64_t gen, uint64_t state) {
    return ((gen & kTagMask) << kPayloadBits) | state;
  }

  static bool open(const View& v) {
    return v.live->load(std::memory_order_acquire) == v.gen;
  }

  // Reads w's state for v's job: kNone if w is tagged with an older job. Returns false if w is
  // tagged with a newer job, i.e. the reader's job is stale. Tags more than 2^55 apart are
  // ambiguous modulo 2^56, so a tag that looks newer is checked against the pool's full
  // generation: if v's job is still open, no newer job exists and the tag is an ancient one,
  // which reads as older.
  static bool payload(const View& v, uint64_t w, uint64_t& out) {
    uint64_t wtag = w >> kPayloadBits;
    uint64_t mine = v.gen & kTagMask;
    if (wtag == mine) {
      out = w & kPayloadMask;
      return true;
    }
    uint64_t ahead = (wtag - mine) & kTagMask;
    if (ahead <= (kTagMask >> 1) && !open(v)) {
      return false;
    }
    out = kNone;
    return true;
  }

  // Waits until a node and everything under it is done, stamping groups on the way up and
  // taking over unclaimed slots the policy allows.
  template <typename Policy>
  void join(const View& v, size_t level, size_t idx, Policy& policy) const {
    if (done(v, level, idx)) {
      return;
    }
    if (level == 0) {
      waitSlot(v, idx, policy);
      return;
    }
    size_t first = idx * kFanout;
    size_t n = v.shape.children(level, idx);
    for (size_t c = 0; c < n; ++c) {
      join(v, level - 1, first + c, policy);
    }
    if (open(v)) {
      stamp(v, level, idx);
    }
  }

  // One pass that takes over unclaimed slots the policy allows, without waiting on slots others
  // are running; skipped until policy.shouldHelp(), so short jobs do not pay for the reads. It
  // covers the subtree of `span` slots (a power of kFanout) containing near, starting at near's
  // group and skipping groups already stamped.
  template <typename Policy>
  void help(const View& v, size_t nearSlot, size_t span, Policy& policy) const {
    if (!policy.shouldHelp()) {
      return;
    }
    size_t n = v.shape.numSlots;
    // span is a power of kFanout (so of two): masks, not modulo.
    size_t base = nearSlot & ~(span - 1);
    size_t limit = base + span < n ? base + span : n;
    size_t start = nearSlot & ~(kFanout - 1);
    for (size_t i = 0; i < limit - base; i += kFanout) {
      size_t first = base + (start - base + i) % (limit - base);
      first &= ~(kFanout - 1);
      if (v.shape.levels > 1 && done(v, 1, first / kFanout)) {
        continue;
      }
      size_t end = first + kFanout < limit ? first + kFanout : limit;
      for (size_t s = first; s < end; ++s) {
        SlotState state = slot(v, s);
        if (state == SlotState::kStale) {
          return;
        }
        if (state == SlotState::kUnclaimed && policy.mayTake(s) && claim(v, s)) {
          policy.run(s);
          finish(v, s);
        }
      }
    }
  }

  // Spins on the slot's mailbox only. The claim line is read only every kTakeCheckInterval spins
  // and only when the policy would let this waiter take the slot: reading it while its owner is
  // about to claim would pull the line out of the owner's cache and stall the claim.
  template <typename Policy>
  void waitSlot(const View& v, size_t s, Policy& policy) const {
    for (size_t spins = 0;; ++spins) {
      uint64_t state;
      if (!payload(v, box(v, 0, s).load(std::memory_order_acquire), state) || state == kDone) {
        return;
      }
      if ((spins & (kTakeCheckInterval - 1)) == 0 && policy.mayTake(s) &&
          slot(v, s) == SlotState::kUnclaimed && claim(v, s)) {
        policy.run(s);
        finish(v, s);
        return;
      }
      if (!open(v)) {
        return;
      }
      policy.idle(spins);
    }
  }

  static constexpr size_t kTakeCheckInterval = 8;

  std::atomic<Mailbox*> boxes_{nullptr};
  std::atomic<Mailbox*> claims_{nullptr};
  size_t capacity_ = 0;
  std::vector<decltype(makeAlignedArray<Mailbox>(0))> storage_;
};

} // namespace detail
} // namespace dispenso
