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
#include <limits>

#include "notifier_common.h"

namespace dispenso {
namespace detail {

// Threshold at and above which `bumpAndWakeN` falls back to a single
// wake-all instead of looping wake-one. Linux's futex_wake supports exact
// K natively (one syscall), so no threshold is needed there. On macOS the
// Mach IPC port wake-up is so cheap per call that K wake-ones are
// competitive with one wake-all, and wake-one avoids the spurious-wake
// CPU cost of waking all parked threads — syscall measurements showed
// K * wake_1 ≈ wake_all across all N tested, so we set the threshold
// effectively to "never" and only fall through to wake-all when n really
// equals totalWaiters. Only the macOS EpochWaiter below reads this: Windows'
// bumpAndWakeN never loops wake-one (it uses WakeByAddressAll whenever more
// than one thread waits), and the generic fallback ignores it too. Override
// via -DDISPENSO_TUNE_WAKE_ALL_THRESHOLD=N.
#if defined(DISPENSO_TUNE_WAKE_ALL_THRESHOLD)
constexpr int kWakeAllThreshold = DISPENSO_TUNE_WAKE_ALL_THRESHOLD;
#elif defined(__linux__) || defined(__FreeBSD__)
// Single-syscall exact-K — no threshold needed.
constexpr int kWakeAllThreshold = std::numeric_limits<int>::max();
#elif defined(__APPLE__)
// Mach IPC wake-one is heavily optimized; K wake-ones cost about the same
// as one wake-all, so prefer wake-one to avoid
// spurious wakes on the (groupSize - K) threads we don't need to wake.
constexpr int kWakeAllThreshold = std::numeric_limits<int>::max();
#elif defined(_WIN32)
// Not read on Windows; see above.
constexpr int kWakeAllThreshold = 3;
#else
constexpr int kWakeAllThreshold = std::numeric_limits<int>::max();
#endif

// Portable C++11 implementation, used where none of the above applies (and compiled everywhere,
// so tests can run it). The epoch changes under the mutex, and a waiter checks it under
// the mutex before it waits, so a bump cannot land between that check and the wait (the wake
// would find nobody waiting and the waiter would sleep until the next one).
class PortableEpochWaiter {
 public:
  PortableEpochWaiter() : epoch_(0) {}

  void bumpAndWake() {
    bump();
    cv_.notify_one();
  }

  void bump() {
    std::lock_guard<std::mutex> lk(mtx_);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
  }

  void bumpAndWakeAll() {
    bump();
    cv_.notify_all();
  }

  void bumpAndWakeN(int n, int totalWaiters) {
    bump();
    if (n >= totalWaiters) {
      cv_.notify_all();
    } else {
      for (int i = 0; i < n; ++i) {
        cv_.notify_one();
      }
    }
  }

  // Allows spurious wakes, as the futex versions do.
  uint32_t wait(uint32_t expectedEpoch) const {
    uint32_t current = epoch_.load(std::memory_order_acquire);
    if (current != expectedEpoch) {
      return current;
    }
    std::unique_lock<std::mutex> lk(mtx_);
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      cv_.wait(lk);
      current = epoch_.load(std::memory_order_acquire);
    }
    return current;
  }

  uint32_t current() const {
    return epoch_.load(std::memory_order_acquire);
  }

  uint32_t waitFor(uint32_t expectedEpoch, uint64_t relTimeUs) const {
    uint32_t current = epoch_.load(std::memory_order_acquire);
    if (current != expectedEpoch) {
      return current;
    }
    std::unique_lock<std::mutex> lk(mtx_);
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      cv_.wait_for(lk, std::chrono::microseconds(static_cast<int64_t>(relTimeUs)));
      current = epoch_.load(std::memory_order_acquire);
    }
    return current;
  }

 private:
  mutable std::mutex mtx_;
  mutable std::condition_variable cv_;
  std::atomic<uint32_t> epoch_;
};

#if !defined(DISPENSO_PORTABLE_NOTIFIERS) && (defined(__linux__) || defined(__FreeBSD__))

class EpochWaiter {
 public:
  EpochWaiter() : ftx_(0) {}

  void bumpAndWake() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    futex(&ftx_, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  }

  // Bump the epoch without issuing a futex syscall. Safe when the caller
  // knows no thread is currently parked on this waiter — used by wake
  // paths that have observed sleepMask == 0 for the group. Spinning
  // threads see the new epoch on their next waitOnThread call and return
  // immediately without sleeping; threads that are already in
  // tryFindAndExecuteWork pick up the just-queued task naturally.
  void bump() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
  }

  void bumpAndWakeAll() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    futex(&ftx_, FUTEX_WAKE_PRIVATE, std::numeric_limits<int>::max(), nullptr, nullptr, 0);
  }

  void bumpAndWakeN(int n, int totalWaiters) {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    (void)totalWaiters;
    futex(&ftx_, FUTEX_WAKE_PRIVATE, n, nullptr, nullptr, 0);
  }

  uint32_t wait(uint32_t expectedEpoch) const {
    uint32_t current;
    // allow spurious wakeups
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      futex(&ftx_, FUTEX_WAIT_PRIVATE, expectedEpoch, nullptr, nullptr, 0);
    } else {
      return current;
    }
    return epoch_.load(std::memory_order_acquire);
  }

  uint32_t current() const {
    return epoch_.load(std::memory_order_acquire);
  }

  uint32_t waitFor(uint32_t expectedEpoch, uint64_t relTimeUs) const {
    uint32_t current;
    if ((current = epoch_.load(std::memory_order_acquire)) != expectedEpoch) {
      return current;
    }

    struct timespec ts;
    ts.tv_sec = static_cast<decltype(ts.tv_sec)>(relTimeUs / 1000000);
    ts.tv_nsec = static_cast<decltype(ts.tv_nsec)>((relTimeUs - (ts.tv_sec * 1000000)) * 1000);

    // allow spurious wakeups
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      futex(&ftx_, FUTEX_WAIT_PRIVATE, current, &ts, nullptr, 0);
    } else {
      return current;
    }
    return epoch_.load(std::memory_order_acquire);
  }

 private:
  union {
    mutable int ftx_;
    std::atomic<uint32_t> epoch_;
  };
};

#elif !defined(DISPENSO_PORTABLE_NOTIFIERS) && defined(__APPLE__) && defined(DISPENSO_HAS_MAC_FUTEX)

class EpochWaiter {
 public:
  EpochWaiter() : epoch_(0) {}

  void bumpAndWake() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    mac_futex_wake_one(&epoch_, sizeof(uint32_t));
  }

  // See Linux variant for semantics — bump epoch only, no syscall.
  void bump() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
  }

  void bumpAndWakeAll() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    mac_futex_wake_all(&epoch_, sizeof(uint32_t));
  }

  void bumpAndWakeN(int n, int totalWaiters) {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    if (n >= totalWaiters || n >= kWakeAllThreshold) {
      mac_futex_wake_all(&epoch_, sizeof(uint32_t));
    } else {
      for (int i = 0; i < n; ++i) {
        mac_futex_wake_one(&epoch_, sizeof(uint32_t));
      }
    }
  }

  uint32_t wait(uint32_t expectedEpoch) const {
    uint32_t current;
    // Allow spurious wake
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      mac_futex_wait(&epoch_, expectedEpoch, sizeof(uint32_t));
    } else {
      return current;
    }
    return epoch_.load(std::memory_order_acquire);
  }

  uint32_t current() const {
    return epoch_.load(std::memory_order_acquire);
  }

  uint32_t waitFor(uint32_t expectedEpoch, uint64_t relTimeUs) const {
    uint32_t current;
    if ((current = epoch_.load(std::memory_order_acquire)) != expectedEpoch) {
      return current;
    }

    // Allow spurious wake
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      mac_futex_wait_for(&epoch_, current, sizeof(uint32_t), relTimeUs);
    } else {
      return current;
    }
    return epoch_.load(std::memory_order_acquire);
  }

 private:
  mutable std::atomic<uint32_t> epoch_;
};

#elif !defined(DISPENSO_PORTABLE_NOTIFIERS) && defined(_WIN32)

// Up to this many sleepers, a multi-thread wake issues one WakeByAddressSingle per sleeper;
// beyond it, one WakeByAddressAll. Waking a whole group for one claimed wake (as before) costs no
// more in the kernel, but every thread it wakes without work spins, contending with the threads
// that have work, before it parks again.
constexpr int kWinSingleWakeLimit = 4;

class EpochWaiter {
 public:
  EpochWaiter() : epoch_(0) {}

  void bumpAndWake() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    wakeByAddressSingleWin(&epoch_);
  }

  // See Linux variant for semantics — bump epoch only, no kernel call.
  void bump() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
  }

  void bumpAndWakeAll() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    wakeByAddressAllWin(&epoch_);
  }

  void bumpAndWakeN(int n, int /*totalWaiters*/) {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    if (n <= kWinSingleWakeLimit) {
      for (int i = 0; i < n; ++i) {
        wakeByAddressSingleWin(&epoch_);
      }
    } else {
      wakeByAddressAllWin(&epoch_);
    }
  }

  uint32_t wait(uint32_t expectedEpoch) const {
    uint32_t current;
    // Allow spurious wake
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      waitOnAddressWin(&epoch_, &current, sizeof(uint32_t), kInfiniteWin);
    } else {
      return current;
    }
    return epoch_.load(std::memory_order_acquire);
  }

  uint32_t current() const {
    return epoch_.load(std::memory_order_acquire);
  }

  uint32_t waitFor(uint32_t expectedEpoch, uint64_t relTimeUs) const {
    uint32_t current;
    if ((current = epoch_.load(std::memory_order_acquire)) != expectedEpoch) {
      return current;
    }

    // WaitOnAddress takes DWORD (unsigned long) milliseconds.
    // Clamp to the largest finite timeout to avoid overflow or
    // accidentally passing INFINITE (0xFFFFFFFF = wait forever).
    uint64_t msVal = std::max(uint64_t{1}, relTimeUs / 1000);
    unsigned long msWait = msVal >= kInfiniteWin ? static_cast<unsigned long>(kInfiniteWin - 1)
                                                 : static_cast<unsigned long>(msVal);
    // Allow spurious wake
    if ((current = epoch_.load(std::memory_order_acquire)) == expectedEpoch) {
      waitOnAddressWin(&epoch_, &current, sizeof(uint32_t), msWait);
    } else {
      return current;
    }
    return epoch_.load(std::memory_order_acquire);
  }

 private:
  mutable std::atomic<uint32_t> epoch_;
};

#else

using EpochWaiter = PortableEpochWaiter;

#endif // platform

} // namespace detail
} // namespace dispenso
