/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Asymmetric fences: a pair of fences for a store-buffering handshake where one side runs often and
// the other rarely. The frequent side (light) costs only a compiler barrier; the rare side (heavy)
// makes every other running thread of the process execute a full barrier, so the pair orders like
// two sequentially consistent fences. Linux and FreeBSD (14.1+) use
// membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED), Windows FlushProcessWriteBuffers. Elsewhere, or
// where the kernel refuses, both sides are full fences. Precedents: folly's
// asymmetric_thread_fence_light/heavy, liburcu's membarrier flavour, and the C++ proposal P1202
// (see scheduling_references.md). Define DISPENSO_NO_ASYMMETRIC_FENCE when building the library to
// force the symmetric fallback everywhere.

#pragma once

#include <atomic>

#include <dispenso/platform.h>
#include <dispenso/tsan_annotations.h>

namespace dispenso {
namespace detail {

// True if the process can issue heavy fences. The first call registers the process with the kernel
// where that is needed; later calls return the same answer.
DISPENSO_DLL_ACCESS bool asymmetricFenceAvailable();
DISPENSO_DLL_ACCESS void asymmetricFenceHeavyImpl();

// One handshake's pair of fences. Both sides of a handshake must use the same object: it decides at
// construction whether the pair is asymmetric, and never changes, so a light fence never leans on a
// heavy one that is not there.
class AsymmetricFence {
 public:
  AsymmetricFence() : asymmetric_(asymmetricFenceAvailable()) {}

  // The frequent side: a compiler barrier when the pair is asymmetric, else a full fence.
  DISPENSO_INLINE void light() const {
    if (asymmetric_) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    } else {
      std::atomic_thread_fence(std::memory_order_seq_cst);
    }
  }

  // The rare side: makes every running thread of the process execute a full fence (and fences the
  // caller), or is a full fence when the pair is symmetric.
  void heavy() const {
    if (asymmetric_) {
      asymmetricFenceHeavyImpl();
    } else {
      std::atomic_thread_fence(std::memory_order_seq_cst);
    }
  }

 private:
  const bool asymmetric_;
};

} // namespace detail
} // namespace dispenso
