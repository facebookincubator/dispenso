/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A central cache of job descriptor blocks. Not a public header.
//
// Fork-join jobs that keep state every participant touches (a job region's deques, kAdaptive's
// stripes) keep it in runs of isolation blocks of their own (allocIsolated), so nothing a caller
// keeps nearby shares a 4K block with lines every participant polls. Blocks are claimed and
// returned here, so a job of a steady size reuses a block that is already laid out instead of
// mapping and initializing one.
//
// For each kind of descriptor the cache is one cache line of kSlotsPerKind words. A word is empty
// (0) or holds a cached block: its address, which is aligned to an isolation block, with its
// capacity class in the low bits. Capacities round up to a quarter octave of isolation blocks (at
// most 25% over), so a class fits in 8 bits for any size. Acquire scans the kind's words for its
// class and claims one with a compare-and-swap to 0; release stores the block into an empty word
// with a compare-and-swap, or frees it when every word is taken. Nothing is read through a cached
// address before it is claimed, so a block another thread claims, uses and frees meanwhile is never
// touched (no ABA, no locks). Kept in the library (one cache per process, across DLLs).

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

enum class JdKind : uint32_t {
  kRegion, // a job region: its header, leaf membership and every participant's deque
  kAdaptive, // a kAdaptive parallel_for: its descriptor, then its stripes and leaf membership
  kTaskSet, // a ConcurrentTaskSet's work-stealing job: its header, then every pool thread's deque
  kCount
};

struct JdBlock {
  char* data = nullptr;
  size_t bytes = 0; // the block's capacity, at least what was asked for
  bool fresh = false; // newly mapped (else reused: laid out as its kind last left it)
};

// A block of at least bytes for kind, page aligned.
DISPENSO_DLL_ACCESS JdBlock jdAcquire(JdKind kind, size_t bytes);
// Returns a block from jdAcquire to the cache (or frees it).
DISPENSO_DLL_ACCESS void jdRelease(JdKind kind, const JdBlock& block);

// Counts of what the cache did, for tests and tuning.
struct JdCacheStats {
  uint64_t hits;
  uint64_t misses;
  uint64_t frees;
};
DISPENSO_DLL_ACCESS JdCacheStats jdCacheStats(JdKind kind);

// Holds a block for the scope (returned to the cache on exit, exceptions included).
class JdHold {
 public:
  JdHold(JdKind kind, size_t bytes) : kind_(kind), block_(jdAcquire(kind, bytes)) {}
  JdHold(const JdHold&) = delete;
  JdHold& operator=(const JdHold&) = delete;
  ~JdHold() {
    jdRelease(kind_, block_);
  }
  char* data() const {
    return block_.data;
  }

 private:
  JdKind kind_;
  JdBlock block_;
};

} // namespace detail
} // namespace dispenso
