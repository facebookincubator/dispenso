/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file chase_lev_deque.h
 * @ingroup group_util
 * A lock-free single-producer / multi-consumer (SPMC) work-stealing deque.
 *
 * This is the bounded variant of the Chase-Lev deque (Chase & Lev, 2005), the standard
 * data structure backing fork-join work-stealing schedulers (e.g., TBB, Cilk). The owning
 * thread pushes and pops at the "bottom" end with no atomic CAS on the fast path; other
 * threads steal from the "top" end via CAS. Owner pop is LIFO (newest-first) for cache
 * locality; steal is FIFO (oldest-first) to take broad chunks of work.
 *
 * @note Only the owning thread may push or pop. Any thread may steal.
 *
 * @see "Dynamic Circular Work-Stealing Deque", Chase & Lev, SPAA 2005.
 * @see "Correct and Efficient Work-Stealing for Weak Memory Models", Lê et al., PPoPP 2013.
 **/

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#include <dispenso/platform.h>

namespace dispenso {

/**
 * @class ChaseLevDeque
 * @brief A lock-free SPMC bounded work-stealing deque.
 *
 * The owning thread pushes/pops at the bottom end (LIFO), and any thread can steal from
 * the top end (FIFO). The fast paths (push, non-contended pop) use no compare-and-swap;
 * only the contended last-element pop and steal require CAS. This makes the deque the
 * standard primitive for low-overhead recursive fork-join work distribution.
 *
 * Storage is a fixed-size circular buffer indexed by monotonically-advancing top and
 * bottom counters. Capacity is fixed at compile time and must be a power of two.
 *
 * @tparam T The type of elements stored. Must be trivially copyable. The Chase-Lev
 *           steal protocol performs a tentative read of the slot before the CAS that
 *           claims it; a losing stealer simply discards the read. This is sound only
 *           when the read is a value copy that leaves the slot intact, which the
 *           trivially-copyable constraint guarantees. For move-only payloads, store
 *           a raw pointer (or other small POD wrapper) in the deque.
 * @tparam Capacity Maximum number of in-flight elements. Must be a power of two and
 *                  at least 1. Defaults to 32, sized for typical recursive fork-join
 *                  depths while keeping the buffer in a few cache lines.
 *
 * ## Thread Safety
 *
 * - Exactly one thread (the owner) may call `try_push`, `try_pop`, and `try_pop_into`.
 * - Any thread (including the owner) may call `try_steal` and `try_steal_into`.
 * - `empty()`, `size()`, and `capacity()` may be called from any thread, but provide
 *   only a snapshot that may be immediately stale.
 *
 * ## Steal Contention
 *
 * `try_steal` returns false on both an empty deque and a lost CAS race. The two cases
 * are not distinguished in the API; callers that want to retry on contention may
 * compare `size()` before and after, or simply retry a small number of times.
 *
 * ## Performance Characteristics
 *
 * - Push: one relaxed load + one release store (of `bottom_`) and the slot write; the stealers'
 *   `top_` is read only when the deque looks full. No fence, no CAS.
 * - Non-contended pop: a store of `bottom_` and a load of `top_` with a full barrier between
 *   (one locked swap on x86; a seq_cst fence elsewhere). No CAS.
 * - Last-element pop and steal: one CAS on `top_`.
 *
 * ## Example Usage
 *
 * @code
 * dispenso::ChaseLevDeque<int, 64> deque;
 *
 * // Owner thread
 * deque.try_push(42);
 * int v;
 * if (deque.try_pop(v)) { use(v); }
 *
 * // Any thread
 * int stolen;
 * if (deque.try_steal(stolen)) { use(stolen); }
 * @endcode
 */
template <typename T, size_t Capacity = 32>
#if DISPENSO_HAS_CONCEPTS
  requires std::is_trivially_copyable_v<T>
#endif
class ChaseLevDeque {
  static_assert(Capacity >= 1, "ChaseLevDeque capacity must be at least 1");
  static_assert((Capacity & (Capacity - 1)) == 0, "ChaseLevDeque capacity must be a power of two");
#if !DISPENSO_HAS_CONCEPTS
  static_assert(
      std::is_trivially_copyable<T>::value,
      "ChaseLevDeque requires a trivially copyable element type. "
      "Wrap move-only payloads in a raw pointer or POD container.");
#endif

 public:
  using value_type = T;
  using size_type = size_t;

  /**
   * @brief Constructs an empty deque.
   */
  ChaseLevDeque() = default;

  ChaseLevDeque(const ChaseLevDeque&) = delete;
  ChaseLevDeque& operator=(const ChaseLevDeque&) = delete;
  ChaseLevDeque(ChaseLevDeque&&) = delete;
  ChaseLevDeque& operator=(ChaseLevDeque&&) = delete;

  /**
   * @brief Destroys the deque. Trivially-copyable elements need no explicit teardown.
   *
   * @note Destruction is not thread-safe. Ensure no thread is pushing, popping, or
   *       stealing when the deque is destroyed.
   */
  ~ChaseLevDeque() = default;

  // ---------------------------------------------------------------------------
  // Owner-only operations: push and pop.
  // ---------------------------------------------------------------------------

  /**
   * @brief The position the next push writes (owner-only). Positions grow by one per push and
   *        shrink by one per successful pop; steals never change it. A scheduler can record it
   *        before pushing a group of elements and later pop only while it is above that mark, so
   *        it never pops elements pushed before the group.
   */
  int64_t bottomIndex() const {
    return bottom_.load(std::memory_order_relaxed);
  }

  /**
   * @brief Pushes an element onto the bottom of the deque (owner-only).
   *
   * @param item Element to push.
   * @return true on success, false if the deque is full.
   *
   * @note Only the owning thread may call this. The fast path is one relaxed load and
   *       one release store (of `bottom_`) and the slot write; the full check uses the
   *       owner's last-seen `top_`, reloading it only when the deque looks full. No fence,
   *       no CAS.
   */
  bool try_push(const T& item) {
    const int64_t b = bottom_.load(std::memory_order_relaxed);
    // Full check against a stale copy of top_ (top_ only grows, so a stale copy errs toward
    // "full"); the stealers' line is read only when the deque looks full.
    if (b - cachedTop_ >= static_cast<int64_t>(Capacity)) {
      cachedTop_ = top_.load(std::memory_order_acquire);
      if (b - cachedTop_ >= static_cast<int64_t>(Capacity)) {
        return false;
      }
    }
    writeSlot(b, item);
    // Release on bottom_ publishes the slot write to any acquire load of bottom_
    // (i.e., the load in try_steal).
    bottom_.store(b + 1, std::memory_order_release);
    return true;
  }

  /**
   * @brief Pops the most recently pushed element (LIFO, owner-only).
   *
   * @param[out] out Destination; written on success; value is unspecified on failure.
   * @return true on success, false if the deque is empty or the last element was
   *         simultaneously stolen.
   *
   * @note Only the owning thread may call this. On the non-contended path there is
   *       no CAS: a store of `bottom_`, a full barrier (a locked swap on x86, a seq_cst
   *       fence elsewhere), and a load of `top_`.
   */
  bool try_pop(T& out) {
    return try_pop_into(std::addressof(out));
  }

  /**
   * @brief Pops the most recently pushed element into uninitialized storage
   *        (LIFO, owner-only). Useful when T is not default-constructible.
   *
   * @param[out] storage Pointer to suitably-aligned uninitialized storage.
   * @return true on success, false otherwise.
   */
  bool try_pop_into(T* storage) {
    const int64_t b = bottom_.load(std::memory_order_relaxed) - 1;
    int64_t t = storeBottomThenLoadTop(b);

    if (t > b) {
      bottom_.store(b + 1, std::memory_order_release);
      return false;
    }
    if (t < b) {
      readSlot(b, storage);
      return true;
    }
    bottom_.store(b + 1, std::memory_order_release);
    alignas(T) char tmp[sizeof(T)];
    readSlot(b, tmp);
    // Acquire on failure too: cachedTop_ then lets try_push reuse this slot, so the thief's read
    // of it (before its release CAS) must happen before our later write.
    const bool won = top_.compare_exchange_strong(
        t, t + 1, std::memory_order_seq_cst, std::memory_order_acquire);
    cachedTop_ = b + 1; // top_ is b + 1 now, whoever won
    if (!won) {
      return false;
    }
    std::memcpy(storage, tmp, sizeof(T));
    return true;
  }

  // ---------------------------------------------------------------------------
  // Stealer operations: callable from any thread, including the owner.
  // ---------------------------------------------------------------------------

  /**
   * @brief Steals the oldest element from the top of the deque (FIFO).
   *
   * @param[out] out Destination; written on success; value is unspecified on failure.
   * @return true on success, false if the deque is empty or the CAS was lost to
   *         another concurrent stealer or a last-element pop.
   *
   * @note Callable from any thread. Distinguishing "empty" from "contended" is
   *       not exposed; callers may retry on false if work is expected.
   */
  bool try_steal(T& out) {
    return try_steal_into(std::addressof(out));
  }

  /**
   * @brief Steals the oldest element into uninitialized storage (FIFO).
   * @see try_steal(T&)
   */
  bool try_steal_into(T* storage) {
    int64_t t = top_.load(std::memory_order_acquire);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int64_t b = bottom_.load(std::memory_order_acquire);
    if (t >= b) {
      return false;
    }
    // The owner can wrap and reuse this slot while a losing thief still reads it.
    // Atomic slot words make that tentative read safe. A successful CAS means the
    // slot was never reused while we were reading it.
    alignas(T) char tmp[sizeof(T)];
    readSlot(t, tmp);
    if (!top_.compare_exchange_strong(
            t, t + 1, std::memory_order_seq_cst, std::memory_order_relaxed)) {
      return false;
    }
    std::memcpy(storage, tmp, sizeof(T));
    return true;
  }

  // ---------------------------------------------------------------------------
  // Observers. Snapshots only; results may be immediately stale.
  // ---------------------------------------------------------------------------

  /// @brief Returns true if the deque appears empty.
  bool empty() const {
    const int64_t b = bottom_.load(std::memory_order_acquire);
    const int64_t t = top_.load(std::memory_order_acquire);
    return b <= t;
  }

  /// @brief Returns the apparent number of elements in the deque.
  size_type size() const {
    const int64_t b = bottom_.load(std::memory_order_acquire);
    const int64_t t = top_.load(std::memory_order_acquire);
    return b > t ? static_cast<size_type>(b - t) : 0;
  }

  /// @brief Returns the maximum number of elements the deque can hold.
  static constexpr size_type capacity() noexcept {
    return Capacity;
  }

 private:
  // The owner's pop: publish the decremented bottom, then read top, with a full barrier between
  // (pairing with the stealers' fence). On x86 a locked swap is that barrier and is cheaper than
  // store + mfence (as in crossbeam-deque); elsewhere the store + seq_cst fence of Le et al.
  int64_t storeBottomThenLoadTop(int64_t b) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    bottom_.exchange(b, std::memory_order_seq_cst);
    return top_.load(std::memory_order_seq_cst);
#else
    bottom_.store(b, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return top_.load(std::memory_order_relaxed);
#endif
  }

  static constexpr size_t kMask = Capacity - 1;
  static constexpr size_t kStorageAlign =
      (alignof(T) > kDestructiveInterferenceSize) ? alignof(T) : kDestructiveInterferenceSize;

  using Word = std::conditional_t<
      sizeof(T) % sizeof(uintptr_t) == 0,
      uintptr_t,
      std::conditional_t<sizeof(T) % sizeof(uint32_t) == 0, uint32_t, uint8_t>>;
  static constexpr size_t kWords = sizeof(T) / sizeof(Word);
  struct SlotWord {
    std::atomic<Word> bits{0};
  };

  void writeSlot(int64_t index, const T& item) {
    SlotWord* slot = storage_[static_cast<size_t>(index) & kMask];
    Word words[kWords];
    std::memcpy(words, std::addressof(item), sizeof(T));
    for (size_t i = 0; i < kWords; ++i) {
      slot[i].bits.store(words[i], std::memory_order_relaxed);
    }
  }

  void readSlot(int64_t index, void* out) const {
    const SlotWord* slot = storage_[static_cast<size_t>(index) & kMask];
    Word words[kWords];
    for (size_t i = 0; i < kWords; ++i) {
      words[i] = slot[i].bits.load(std::memory_order_relaxed);
    }
    std::memcpy(out, words, sizeof(T));
  }

  /// Top of deque: incremented by stealers and by the owner's last-element pop. Kept a
  /// destructive-interference region away from bottom_ (lines fetched in pairs would otherwise
  /// share), so stealer CASes do not invalidate the owner's hot bottom_ line.
  alignas(kDestructiveInterferenceSize) std::atomic<int64_t> top_{0};

  /// Bottom of deque: incremented on push, decremented on pop. Owner-only writer.
  alignas(kDestructiveInterferenceSize) std::atomic<int64_t> bottom_{0};
  /// The owner's last-seen top_ (owner-only), for try_push's full check.
  int64_t cachedTop_ = 0;

  /// Element storage, isolated from top_/bottom_.
  alignas(kStorageAlign) SlotWord storage_[Capacity][kWords];
};

} // namespace dispenso
