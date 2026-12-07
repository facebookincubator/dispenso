/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Fork-join job descriptors. Not a public header.
//
// A fork-join job is described by a struct deriving from JobDescriptor: the base holds the
// function that runs one of the job's slots, and the derived type carries whatever its slots need
// (a range and how it is cut, the functor, the task set the slots run as part of). The caller
// fills one in, often one cache line in all, in memory it owns until the job closes (dispenso's
// own jobs use job scratch or the descriptor cache, so no hot neighbour on the caller's stack
// shares its 4 KB block), and hands it to the pool (detail::ForkJoinAccess::runJob); every
// participant reads it, and nothing else of the caller's. The pool publishes a pointer to it in
// one of its job entries, so several jobs can be open at once.
//
// Not a public extension point: descriptors, ownership modes and detail::ForkJoinAccess are
// internal to dispenso's algorithms and may change in any release.

#pragma once

#include <cstddef>

namespace dispenso {
namespace detail {

struct JobDescriptor {
  // Runs slot `slot` of a job of numSlots slots. Exceptions it throws are captured by the pool and
  // rethrown to the caller once every slot has finished.
  void (*run)(JobDescriptor& job, size_t slot, size_t numSlots);
};

// How a job's slots are handed out to the threads taking part.
enum class JobOwnership : unsigned char {
  // The slots are split into contiguous owner ranges: pool thread i runs range i and the caller
  // runs its own. A participant takes another owner's slot only once that owner is parked or the
  // job is late, since taking a slot whose owner is about to claim it only serializes the work.
  kOwned,
  // Any participant takes any unclaimed slot at once (work stealing). For jobs opened while the
  // pool's threads may be busy elsewhere, e.g. from inside another job or task, when waiting for a
  // particular owner could take as long as that owner's current work.
  kShared,
  // As kShared, but a thread waiting to join its own fork-join job never helps with this one. For
  // jobs whose slots run until the whole job is done (a job region): a helper would stay in that
  // job on top of its own waiting frame, and if the job's completion needs that frame to go on (a
  // region task that opened the waiting job), neither finishes.
  kSharedNoHelpers,
};

// A descriptor for a plain function and context, for callers that keep their own state.
struct FunctionJob : JobDescriptor {
  FunctionJob(void (*f)(void*, size_t), void* c) : JobDescriptor{&runFunction}, fn(f), ctx(c) {}

  void (*fn)(void*, size_t);
  void* ctx;

 private:
  static void runFunction(JobDescriptor& job, size_t slot, size_t /*numSlots*/) {
    auto& self = static_cast<FunctionJob&>(job);
    self.fn(self.ctx, slot);
  }
};

} // namespace detail
} // namespace dispenso
