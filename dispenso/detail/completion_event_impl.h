/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>

// Implementation notes:
// 1. You should know what you're doing if you are directly using CompletionEventImpl.  Most people
//    should be using CompletionEvent, which is designed for safe use by folks without strong
//    knowledge of atomics, etc...
// 2. intrusiveStatus may be used to gain access to the internal atomic status
// 3. intrusiveStatus may set the status to anything... *but* once wait functions have been called,
//    if intrusiveStatus sets the status to completedStatus, it should not change the status again.
//    After notify, the status should not be modified.
// 4. It is not an error to set the status to completedStatus, and then call notify with
//    completedStatus, but it is very likely to be unnecessary.  Usually, while there may be threads
//    racing to get some statuses, and they should use compare_exchange functions to resolve those,
//    setting completed status should not typically be racy.

#include "notifier_common.h"

namespace dispenso {
namespace detail {

#if !defined(DISPENSO_PORTABLE_NOTIFIERS) && (defined(__linux__) || defined(__FreeBSD__))

// The status and a count of waiters share one 64-bit word; the status half is the futex word.
// notify() sets the status and reads the waiter count in one atomic operation, and makes the wake
// system call only when someone may be blocked: most events complete before anyone waits on them,
// and the call costs microseconds on hosts with mitigations on. That operation is notify's last
// access to the event: a waiter that sees the status may return and destroy the event at once (a
// stack CompletionEvent or Latch), and the wake call only names the address. (With the count in a
// word of its own, notify read it after publishing the status, which touched freed memory.)
//
// Why a notifier cannot miss a waiter: a waiter adds itself to the count with a compare-exchange
// that also checks the status, and the notifier's update reads the count; both are operations on
// the one word, so they are ordered. A waiter added first is seen and woken (the futex compare
// covers a waiter between its count and its sleep); otherwise the waiter sees the new status.
class CompletionEventImpl {
 public:
  // wakeAll names only the address: a status change followed by wakeAll may be the changer's
  // last access to the event.
  static constexpr bool kAddressOnlyWake = true;

  CompletionEventImpl(int initStatus) : combined_(statusBits(initStatus)) {}

  void notify(int completedStatus) {
    uint64_t old = combined_.load(std::memory_order_relaxed);
    while (!combined_.compare_exchange_weak(
        old,
        (old & kWaiterMask) | statusBits(completedStatus),
        std::memory_order_acq_rel,
        std::memory_order_relaxed)) {
    }
    if (old & kWaiterMask) {
      wake();
    }
  }

  // For a status changed through intrusiveStatus(): wakes waiters. Unlike fetchSubAndWake it reads
  // the event after the change, so the change must not let a waiter destroy it.
  void tryNotify() {
    if (combined_.load(std::memory_order_acquire) & kWaiterMask) {
      wake();
    }
  }

  // Subtracts n from the status and wakes waiters if it is now wakeAt; returns the old status. The
  // status is treated as unsigned, and must be at least n (a latch counted below zero is undefined
  // behaviour, as for std::latch): the subtraction is one fetch_sub on the whole word, which must
  // not borrow from the waiter count. It is the last access to the event, as in notify.
  uint32_t fetchSubAndWake(uint32_t n, uint32_t wakeAt) {
    const uint64_t old = combined_.fetch_sub(n, std::memory_order_acq_rel);
    const uint32_t before = static_cast<uint32_t>(old);
    if (before - n == wakeAt && (old & kWaiterMask)) {
      wake();
    }
    return before;
  }

  // For a status that the caller changes itself with 4-byte atomics (RWLock's lock word): waits,
  // without counting itself as a waiter, until the status is completedStatus, and wakes every
  // such waiter. The changer must call wakeAll after every change a waiter could be waiting for:
  // it does not know whether one is. wakeAll only names the address, so the change stays the
  // changer's last access to the event; waitUncounted's loads have the changer's size (a 4-byte
  // RMW racing an 8-byte one on the same bytes is slow). An event uses either this pair or the
  // counted calls (wait, notify, fetchSubAndWake), never both: an uncounted waiter is invisible to
  // notify and fetchSubAndWake, which skip the wake when nobody is counted.
  void wakeAll() const {
    wake();
  }
  void waitUncounted(int completedStatus) const {
    int current;
    while ((current = parts_[kStatusIndex].load(std::memory_order_acquire)) != completedStatus) {
      futex(statusWord(), FUTEX_WAIT_PRIVATE, current, nullptr, nullptr, 0);
    }
  }

  void waitUntilChanged(int currentValue) const {
    uint64_t val = combined_.load(std::memory_order_acquire);
    if (statusOf(val) != currentValue || !addWaiter(val)) {
      return;
    }
    futex(statusWord(), FUTEX_WAIT_PRIVATE, currentValue, nullptr, nullptr, 0);
    removeWaiter();
  }

  // As waitUntilChanged, waiting at most relTime. Returns whether the status differs from
  // currentValue; may return false early (a spurious wake), so callers wanting the full time loop.
  bool waitForChange(int currentValue, const std::chrono::duration<double>& relTime) const {
    uint64_t val = combined_.load(std::memory_order_acquire);
    if (statusOf(val) != currentValue) {
      return true;
    }
    double relSeconds = relTime.count();
    if (relSeconds <= 0.0) {
      return false;
    }
    struct timespec ts;
    ts.tv_sec = static_cast<time_t>(relSeconds);
    relSeconds -= static_cast<double>(ts.tv_sec);
    ts.tv_nsec = static_cast<long>(1e9 * relSeconds);
    if (addWaiter(val)) {
      futex(statusWord(), FUTEX_WAIT_PRIVATE, currentValue, &ts, nullptr, 0);
      removeWaiter();
    }
    return statusOf(combined_.load(std::memory_order_acquire)) != currentValue;
  }

  void wait(int completedStatus) const {
    uint64_t val = combined_.load(std::memory_order_acquire);
    while (statusOf(val) != completedStatus) {
      if (addWaiter(val)) {
        futex(statusWord(), FUTEX_WAIT_PRIVATE, statusOf(val), nullptr, nullptr, 0);
        removeWaiter();
        val = combined_.load(std::memory_order_acquire);
      }
    }
  }

  bool waitFor(int completedStatus, const std::chrono::duration<double>& relTime) const {
    uint64_t val = combined_.load(std::memory_order_acquire);
    if (statusOf(val) == completedStatus) {
      return true;
    }

    double relSeconds = relTime.count();
    if (relSeconds <= 0.0) {
      return false;
    }

    struct timespec ts;
    ts.tv_sec = static_cast<time_t>(relSeconds);
    relSeconds -= static_cast<double>(ts.tv_sec);
    ts.tv_nsec = static_cast<long>(1e9 * relSeconds);

    // TODO: determine if we should worry about reducing timeout time subsequent times through the
    // loop in the case of spurious wake.
    while (statusOf(val) != completedStatus) {
      if (!addWaiter(val)) {
        continue;
      }
      const int r = futex(statusWord(), FUTEX_WAIT_PRIVATE, statusOf(val), &ts, nullptr, 0);
      const int err = errno;
      removeWaiter();
      if (r && err == ETIMEDOUT) {
        // Intentionally not re-checking status: returning false on timeout is consistent with
        // std::condition_variable::wait_for semantics. The benign race where notify arrives
        // concurrently with timeout is handled by the caller retrying if needed.
        return false;
      }
      val = combined_.load(std::memory_order_acquire);
    }
    return true;
  }

  template <class Clock, class Duration>
  bool waitUntil(int completedStatus, const std::chrono::time_point<Clock, Duration>& absTime)
      const {
    if (statusOf(combined_.load(std::memory_order_acquire)) == completedStatus) {
      return true;
    }

    return waitFor(completedStatus, absTime - Clock::now());
  }

  std::atomic<int>& intrusiveStatus() {
    return parts_[kStatusIndex];
  }

  const std::atomic<int>& intrusiveStatus() const {
    return parts_[kStatusIndex];
  }

 private:
  static constexpr uint64_t kOneWaiter = 1ULL << 32;
  static constexpr uint64_t kWaiterMask = ~0xFFFFFFFFULL;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  static constexpr int kStatusIndex = 1;
#else
  static constexpr int kStatusIndex = 0;
#endif

  static uint64_t statusBits(int status) {
    return static_cast<uint64_t>(static_cast<uint32_t>(status));
  }
  static int statusOf(uint64_t v) {
    return static_cast<int>(static_cast<uint32_t>(v));
  }
  int* statusWord() const {
    return &raw_[kStatusIndex];
  }

  // Counts a waiter if the word is still val (else reloads val and returns false).
  bool addWaiter(uint64_t& val) const {
    return combined_.compare_exchange_weak(
        val, val + kOneWaiter, std::memory_order_acq_rel, std::memory_order_acquire);
  }
  void removeWaiter() const {
    combined_.fetch_sub(kOneWaiter, std::memory_order_acq_rel);
  }

  void wake() const {
    futex(statusWord(), FUTEX_WAKE_PRIVATE, std::numeric_limits<int>::max(), nullptr, nullptr, 0);
  }

  union {
    mutable std::atomic<uint64_t> combined_;
    mutable std::atomic<int> parts_[2];
    mutable int raw_[2];
  };
};

#elif !defined(DISPENSO_PORTABLE_NOTIFIERS) && defined(__APPLE__) && defined(DISPENSO_HAS_OS_SYNC)

// Uses a 64-bit combined {status, waiterCount} to eliminate the Dekker race between notify() and
// wait(). notify() atomically sets status while observing waiterCount via CAS; wait() atomically
// increments waiterCount while observing status via CAS. The 8-byte futex compare detects changes
// to either field. intrusiveStatus() returns a reference to the status portion (lower 32 bits on
// little-endian) for direct CAS/fetch_sub by FutureImplBase and Latch.
class CompletionEventImpl {
 public:
  // wakeAll names only the address: a status change followed by wakeAll may be the changer's
  // last access to the event.
  static constexpr bool kAddressOnlyWake = true;

  CompletionEventImpl(int initStatus)
      : combined_(static_cast<uint64_t>(static_cast<uint32_t>(initStatus))) {}

  void notify(int completedStatus) {
    uint64_t old = combined_.load(std::memory_order_relaxed);
    uint64_t newVal;
    do {
      newVal = (old & kWaiterMask) | static_cast<uint32_t>(completedStatus);
    } while (!combined_.compare_exchange_weak(
        old, newVal, std::memory_order_release, std::memory_order_relaxed));
    if (old & kWaiterMask) {
      mac_futex_wake_all(&combined_, sizeof(uint64_t));
    }
  }

  void tryNotify() {
    if (combined_.load(std::memory_order_acquire) & kWaiterMask) {
      mac_futex_wake_all(&combined_, sizeof(uint64_t));
    }
  }

  // Subtracts n from the status and wakes waiters if it is now wakeAt; returns the old status (see
  // the Linux version: the status is unsigned and at least n).
  uint32_t fetchSubAndWake(uint32_t n, uint32_t wakeAt) {
    const uint64_t old = combined_.fetch_sub(n, std::memory_order_acq_rel);
    const uint32_t before = static_cast<uint32_t>(old);
    if (before - n == wakeAt && (old & kWaiterMask)) {
      mac_futex_wake_all(&combined_, sizeof(uint64_t));
    }
    return before;
  }

  // See the Linux version. As there, the pair waits and wakes on the 4-byte status half alone, the
  // size the changer uses (the counted calls use the whole 8-byte word; an event never mixes them).
  void wakeAll() const {
    mac_futex_wake_all(&parts_[0], sizeof(int));
  }
  void waitUncounted(int completedStatus) const {
    int current;
    while ((current = parts_[0].load(std::memory_order_acquire)) != completedStatus) {
      mac_futex_wait(&parts_[0], static_cast<uint32_t>(current), sizeof(int));
    }
  }

  void waitUntilChanged(int currentValue) const {
    uint64_t val = combined_.load(std::memory_order_acquire);
    if (static_cast<int>(val) != currentValue)
      return;
    uint64_t newVal = val + kOneWaiter;
    if (!combined_.compare_exchange_weak(
            val, newVal, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return;
    }
    mac_futex_wait(&combined_, newVal, sizeof(uint64_t));
    combined_.fetch_sub(kOneWaiter, std::memory_order_acq_rel);
  }

  // See the Linux version.
  bool waitForChange(int currentValue, const std::chrono::duration<double>& relTime) const {
    uint64_t val = combined_.load(std::memory_order_acquire);
    if (static_cast<int>(val) != currentValue) {
      return true;
    }
    const double relSeconds = relTime.count();
    if (relSeconds <= 0.0) {
      return false;
    }
    const uint64_t newVal = val + kOneWaiter;
    if (combined_.compare_exchange_weak(
            val, newVal, std::memory_order_acq_rel, std::memory_order_acquire)) {
      mac_futex_wait_for(
          &combined_, newVal, sizeof(uint64_t), static_cast<uint64_t>(relSeconds * 1e6));
      combined_.fetch_sub(kOneWaiter, std::memory_order_acq_rel);
    }
    return static_cast<int>(combined_.load(std::memory_order_acquire)) != currentValue;
  }

  void wait(int completedStatus) const {
    uint64_t val = combined_.load(std::memory_order_acquire);
    while (static_cast<int>(val) != completedStatus) {
      uint64_t newVal = val + kOneWaiter;
      if (!combined_.compare_exchange_weak(
              val, newVal, std::memory_order_acq_rel, std::memory_order_acquire)) {
        continue;
      }
      mac_futex_wait(&combined_, newVal, sizeof(uint64_t));
      combined_.fetch_sub(kOneWaiter, std::memory_order_acq_rel);
      val = combined_.load(std::memory_order_acquire);
    }
  }

  bool waitFor(int completedStatus, const std::chrono::duration<double>& relTime) const {
    if (static_cast<int>(combined_.load(std::memory_order_acquire)) == completedStatus) {
      return true;
    }

    double relSeconds = relTime.count();
    if (relSeconds <= 0.0) {
      return false;
    }

    uint64_t relTimeUs = static_cast<uint64_t>(relSeconds * 1e6);

    // TODO: same open question as above about shortening the timeout after a spurious wake.
    uint64_t val = combined_.load(std::memory_order_acquire);
    while (static_cast<int>(val) != completedStatus) {
      uint64_t newVal = val + kOneWaiter;
      if (!combined_.compare_exchange_weak(
              val, newVal, std::memory_order_acq_rel, std::memory_order_acquire)) {
        continue;
      }
      int ret = mac_futex_wait_for(&combined_, newVal, sizeof(uint64_t), relTimeUs);
      combined_.fetch_sub(kOneWaiter, std::memory_order_acq_rel);
      if (ret && errno == ETIMEDOUT) {
        // Intentionally not re-checking status: returning false on timeout is consistent with
        // std::condition_variable::wait_for semantics. The benign race where notify arrives
        // concurrently with timeout is handled by the caller retrying if needed.
        return false;
      }
      val = combined_.load(std::memory_order_acquire);
    }
    return true;
  }

  template <class Clock, class Duration>
  bool waitUntil(int completedStatus, const std::chrono::time_point<Clock, Duration>& absTime)
      const {
    if (static_cast<int>(combined_.load(std::memory_order_acquire)) == completedStatus) {
      return true;
    }

    return waitFor(completedStatus, absTime - Clock::now());
  }

  std::atomic<int>& intrusiveStatus() {
    return parts_[0];
  }

  const std::atomic<int>& intrusiveStatus() const {
    return parts_[0];
  }

 private:
  static constexpr uint64_t kOneWaiter = 1ULL << 32;
  static constexpr uint64_t kWaiterMask = ~0xFFFFFFFFULL;

  union {
    mutable std::atomic<uint64_t> combined_;
    mutable std::atomic<int> parts_[2]; // [0] = status (little-endian)
  };
};

#elif !defined(DISPENSO_PORTABLE_NOTIFIERS) && defined(_WIN32)

class CompletionEventImpl {
 public:
  // wakeAll names only the address: a status change followed by wakeAll may be the changer's
  // last access to the event.
  static constexpr bool kAddressOnlyWake = true;

  CompletionEventImpl(int initStatus) : status_(initStatus) {}

  void notify(int completedStatus) {
    status_.store(completedStatus, std::memory_order_release);
    wakeByAddressAllWin(&status_);
  }

  void tryNotify() {
    wakeByAddressAllWin(&status_);
  }

  // Subtracts n from the (unsigned) status and wakes waiters if it is now wakeAt; returns the old
  // status. The wake only names the address, so the subtraction is the last access to the event.
  uint32_t fetchSubAndWake(uint32_t n, uint32_t wakeAt) {
    const uint32_t before =
        static_cast<uint32_t>(status_.fetch_sub(static_cast<int>(n), std::memory_order_acq_rel));
    if (before - n == wakeAt) {
      wakeByAddressAllWin(&status_);
    }
    return before;
  }

  // See the Linux version.
  void wakeAll() const {
    wakeByAddressAllWin(&status_);
  }
  void waitUncounted(int completedStatus) const {
    wait(completedStatus);
  }

  void waitUntilChanged(int currentValue) const {
    waitOnAddressWin(&status_, &currentValue, sizeof(int), kInfiniteWin);
  }

  // See the Linux version.
  bool waitForChange(int currentValue, const std::chrono::duration<double>& relTime) const {
    if (status_.load(std::memory_order_acquire) != currentValue) {
      return true;
    }
    const double relSeconds = relTime.count();
    if (relSeconds <= 0.0) {
      return false;
    }
    const int msWait = std::max(1, static_cast<int>(relSeconds * 1000.0));
    waitOnAddressWin(&status_, &currentValue, sizeof(int), static_cast<unsigned long>(msWait));
    return status_.load(std::memory_order_acquire) != currentValue;
  }

  void wait(int completedStatus) const {
    int current;
    while ((current = status_.load(std::memory_order_acquire)) != completedStatus) {
      waitOnAddressWin(&status_, &current, sizeof(int), kInfiniteWin);
    }
  }

  bool waitFor(int completedStatus, const std::chrono::duration<double>& relTime) const {
    if (status_.load(std::memory_order_acquire) == completedStatus) {
      return true;
    }

    double relSeconds = relTime.count();
    if (relSeconds <= 0.0) {
      return false;
    }

    int msWait = std::max(1, static_cast<int>(relSeconds * 1000.0));

    // TODO: same open question as above about shortening the timeout after a spurious wake.
    int current;
    while ((current = status_.load(std::memory_order_acquire)) != completedStatus) {
      if (!waitOnAddressWin(&status_, &current, sizeof(int), static_cast<unsigned long>(msWait))) {
        // Intentionally not re-checking status: returning false on timeout is consistent with
        // std::condition_variable::wait_for semantics. The benign race where notify arrives
        // concurrently with timeout is handled by the caller retrying if needed.
        return false;
      }
    }
    return true;
  }

  template <class Clock, class Duration>
  bool waitUntil(int completedStatus, const std::chrono::time_point<Clock, Duration>& absTime)
      const {
    if (status_.load(std::memory_order_acquire) == completedStatus) {
      return true;
    }

    return waitFor(completedStatus, absTime - Clock::now());
  }

  std::atomic<int>& intrusiveStatus() {
    return status_;
  }

  const std::atomic<int>& intrusiveStatus() const {
    return status_;
  }

 private:
  mutable std::atomic<int> status_;
};

#else

// Fallback C++11 implementation.
class CompletionEventImpl {
 public:
  // wakeAll takes the mutex: a changer that may be the event's last user changes the status
  // under it, as fetchSubAndWake does.
  static constexpr bool kAddressOnlyWake = false;

  CompletionEventImpl(int initStatus) : status_(initStatus) {}

  // The status changes, and waiters are notified, under the mutex (see
  // https://en.cppreference.com/w/cpp/thread/condition_variable: "Even if the shared variable is
  // atomic, it must be modified under the mutex in order to correctly publish the modification to
  // the waiting thread."). The unlock is then a notifier's last access to the event; a waiter that
  // sees the status without the lock takes the lock once before it returns (synced), so it cannot
  // destroy the event while a notifier is still inside.
  void notify(int completedStatus) {
    std::lock_guard<std::mutex> lk(mtx_);
    status_.store(completedStatus, std::memory_order_release);
    cv_.notify_all();
  }

  void tryNotify() {
    // The critical section also synchronizes memory with waiters: our mutex release
    // happens-before the waiter's mutex acquire in cv_.wait(), ensuring the waiter's
    // predicate re-check sees any prior atomic modifications to intrusiveStatus().
    std::lock_guard<std::mutex> lk(mtx_);
    cv_.notify_all();
  }

  // Subtracts n from the (unsigned) status and wakes waiters if it is now wakeAt; returns the old
  // status.
  uint32_t fetchSubAndWake(uint32_t n, uint32_t wakeAt) {
    std::lock_guard<std::mutex> lk(mtx_);
    const uint32_t before =
        static_cast<uint32_t>(status_.fetch_sub(static_cast<int>(n), std::memory_order_acq_rel));
    if (before - n == wakeAt) {
      cv_.notify_all();
    }
    return before;
  }

  // See the Linux version.
  void wakeAll() const {
    std::lock_guard<std::mutex> lk(mtx_);
    cv_.notify_all();
  }
  void waitUncounted(int completedStatus) const {
    wait(completedStatus);
  }

  void waitUntilChanged(int currentValue) const {
    if (status_.load(std::memory_order_acquire) != currentValue) {
      synced();
      return;
    }
    std::unique_lock<std::mutex> lk(mtx_);
    cv_.wait(lk, [this, currentValue] {
      return status_.load(std::memory_order_relaxed) != currentValue;
    });
  }

  // See the Linux version.
  bool waitForChange(int currentValue, const std::chrono::duration<double>& relTime) const {
    if (status_.load(std::memory_order_acquire) != currentValue) {
      synced();
      return true;
    }
    std::unique_lock<std::mutex> lk(mtx_);
    return cv_.wait_for(lk, relTime, [this, currentValue] {
      return status_.load(std::memory_order_relaxed) != currentValue;
    });
  }

  void wait(int completedStatus) const {
    std::unique_lock<std::mutex> lk(mtx_);
    cv_.wait(lk, [this, completedStatus]() {
      return status_.load(std::memory_order_relaxed) == completedStatus;
    });
  }

  template <class Rep, class Period>
  bool waitFor(int completedStatus, const std::chrono::duration<Rep, Period>& relTime) const {
    std::unique_lock<std::mutex> lk(mtx_);
    return cv_.wait_for(lk, relTime, [this, completedStatus] {
      return status_.load(std::memory_order_relaxed) == completedStatus;
    });
  }

  template <class Clock, class Duration>
  bool waitUntil(int completedStatus, const std::chrono::time_point<Clock, Duration>& absTime)
      const {
    std::unique_lock<std::mutex> lk(mtx_);
    return cv_.wait_until(lk, absTime, [this, completedStatus] {
      return status_.load(std::memory_order_relaxed) == completedStatus;
    });
  }

  // Waits out a notifier still inside notify (it holds the mutex until it is done with the event).
  void synced() const {
    std::lock_guard<std::mutex> lk(mtx_);
  }

  std::atomic<int>& intrusiveStatus() {
    return status_;
  }

  const std::atomic<int>& intrusiveStatus() const {
    return status_;
  }

 private:
  mutable std::mutex mtx_;
  mutable std::condition_variable cv_;
  std::atomic<int> status_;
};
#endif // platform

} // namespace detail
} // namespace dispenso
