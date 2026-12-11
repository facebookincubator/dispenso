/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Static-scheduling implementation for parallel_for.
//
// Not a standalone header — included from parallel_for.h after all
// required types (ChunkedRange, ParForOptions, etc.) are defined.

#pragma once

namespace dispenso {
namespace detail {

// Computes the [start, end) range for a given task index under static chunking.
// Encapsulates the two-size distribution (ceil chunks for indices < transIdx,
// smaller chunks for indices >= transIdx) so the calling function doesn't
// carry the branching complexity.
template <typename IntegerT>
struct StaticChunkMapper {
  using size_type = typename ChunkedRange<IntegerT>::size_type;

  // 32 bits each (thread counts), so a fork-join job holding the mapping fits one cache line.
  uint32_t numThreads;
  uint32_t transIdx;
  IntegerT chunkSize;
  IntegerT smallChunk;
  IntegerT rangeStart;
  IntegerT rangeEnd;

  std::pair<IntegerT, IntegerT> operator()(size_type idx) const {
    IntegerT start;
    if (idx < transIdx) {
      IntegerT i = static_cast<IntegerT>(idx);
      start = static_cast<IntegerT>(rangeStart + static_cast<IntegerT>(i * chunkSize));
    } else {
      IntegerT ti = static_cast<IntegerT>(transIdx);
      IntegerT ri = static_cast<IntegerT>(idx - transIdx);
      start = static_cast<IntegerT>(
          rangeStart + static_cast<IntegerT>(ti * chunkSize) +
          static_cast<IntegerT>(ri * smallChunk));
    }
    IntegerT end;
    if (idx + 1 == numThreads) {
      end = rangeEnd;
    } else if (idx < transIdx) {
      end = static_cast<IntegerT>(start + chunkSize);
    } else {
      end = static_cast<IntegerT>(start + smallChunk);
    }
    return {start, end};
  }
};

// The states a fork-join job's chunks use: a pointer to the caller's container, or nothing for
// the stateless NoOpContainer (whose begin() refers to no storage), keeping the job one line.
template <typename StateContainer>
struct JobStates {
  StateContainer* states;
  explicit JobStates(StateContainer& s) : states(&s) {}
  StateContainer& get() const {
    return *states;
  }
};

template <>
struct JobStates<NoOpContainer> {
  explicit JobStates(NoOpContainer&) {}
  NoOpContainer get() const {
    return {};
  }
};

template <
    typename TaskSetT,
    typename IntegerT,
    typename F,
    typename StateContainer,
    typename StateGen>
void parallel_for_staticImpl(
    TaskSetT& taskSet,
    StateContainer& states,
    const StateGen& defaultState,
    const ChunkedRange<IntegerT>& range,
    F&& fIn,
    ssize_t maxThreads,
    bool wait,
    bool reuseExistingState,
    uint32_t granularity = 1) {
  using size_type = typename ChunkedRange<IntegerT>::size_type;
  using Fn = typename std::decay<F>::type;
  // The job, the tasks and the out-of-line runBody below take this copy's address (or keep a
  // reference to it), never the caller's. Once the caller's body object escapes, the compiler can
  // no longer see through its captures where parallel_for runs it inline (the single-chunk and
  // no-pool paths), so a loop over a captured container with a bounds-checked operator[] stays
  // scalar there: 4x slower with Clang and hardened libc++ (FreeBSD's default).
  const Fn f(fIn);

  size_type numThreads = std::min<size_type>(taskSet.numPoolThreads() + 1, maxThreads);
  numThreads = std::min(numThreads, range.size());
  if (granularity > 1) {
    size_type maxByGranularity = range.size() / static_cast<size_type>(granularity);
    if (maxByGranularity < numThreads) {
      numThreads = std::max<size_type>(1, maxByGranularity);
    }
  }

  detail::initStates(states, defaultState, static_cast<size_t>(numThreads), reuseExistingState);

  auto chunking = (granularity > 1)
      ? detail::staticChunkSizeGranular(
            static_cast<ssize_t>(range.size()), static_cast<ssize_t>(numThreads), granularity)
      : detail::staticChunkSize(
            static_cast<ssize_t>(range.size()), static_cast<ssize_t>(numThreads));
  IntegerT chunkSize = static_cast<IntegerT>(chunking.ceilChunkSize);

  bool perfectlyChunked = static_cast<size_type>(chunking.transitionTaskIndex) == numThreads;
  IntegerT chunkStep = granularity > 1 ? static_cast<IntegerT>(granularity) : IntegerT{1};
  IntegerT smallChunk =
      static_cast<IntegerT>(chunkSize - (perfectlyChunked ? IntegerT{0} : chunkStep));

  StaticChunkMapper<IntegerT> chunkRange{
      static_cast<uint32_t>(numThreads),
      static_cast<uint32_t>(
          perfectlyChunked ? numThreads : static_cast<size_type>(chunking.transitionTaskIndex)),
      chunkSize,
      smallChunk,
      range.start,
      range.end};

  // Determine which chunk the calling thread should take for L2 locality.
  // If the caller is a pool thread with a ring, it takes the chunk matching
  // its ring index so that repeated parallel_for calls keep the same data
  // in the caller's L2 cache. Otherwise takes the last chunk.
  int32_t callerRing = wait ? detail::PerPoolPerThreadInfo::ringIndex(&taskSet.pool()) : -1;
  size_type callerChunk = numThreads - 1;
  if (callerRing >= 0 && static_cast<size_type>(callerRing) < numThreads) {
    callerChunk = static_cast<size_type>(callerRing);
  }

  // Fork-join job path: publish the loop once and let each pool thread claim its own chunk,
  // instead of packaging and pushing one task per thread. Falls back to per-thread tasks when
  // every fork-join job entry of the pool is busy (e.g. loops already running on the pool from
  // other tasks).
  if (wait && numThreads >= 2 && detail::ForkJoinAccess::isTaskSet<TaskSetT>()) {
    // Each chunk runs as one of taskSet's tasks would (cancellation, exceptions, parent set),
    // with its own copy of f, as each per-task functor below has (a body may keep mutable
    // per-copy state). The
    // caller writes the job just before publishing it and every worker then reads it, so it is
    // one cache line: the chunk mapping by value, and no states pointer for stateless loops. It
    // lives in the calling thread's job scratch, not on its stack (see JobScratch).
    struct DISPENSO_EMPTY_BASES alignas(kCacheLineSize) Job : JobDescriptor,
                                                              JobStates<StateContainer>,
                                                              detail::JobBodyLock<Fn> {
      Job(const StaticChunkMapper<IntegerT>& c, TaskSetT* t, const Fn* fn, StateContainer& st)
          : JobDescriptor{&runChunk}, JobStates<StateContainer>(st), chunks(c), taskSet(t), f(fn) {}
      StaticChunkMapper<IntegerT> chunks;
      TaskSetT* taskSet;
      const Fn* f;

      static void runChunk(JobDescriptor& d, size_t chunk, size_t /*numSlots*/) {
        auto& j = static_cast<Job&>(d);
        detail::ForkJoinAccess::runAsTask(*j.taskSet, [&j, chunk]() {
          auto bounds = j.chunks(static_cast<size_type>(chunk));
          auto it = j.get().begin();
          std::advance(it, static_cast<ptrdiff_t>(chunk));
          auto recurseInfo = detail::PerPoolPerThreadInfo::parForRecurse();
          const detail::JobBodyCopy<Fn> f(*j.f, j);
          detail::runBody(f.get(), *it, bounds.first, bounds.second);
        });
      }
    };
    ScratchObject<Job> job(chunkRange, &taskSet, &f, states);
    static_assert(
        !std::is_same<StateContainer, NoOpContainer>::value ||
            !std::is_trivially_copyable<Fn>::value ||
            sizeof(StaticChunkMapper<IntegerT>) > kCacheLineSize - 3 * sizeof(void*) ||
            sizeof(Job) == kCacheLineSize,
        "a stateless static fork-join job should fit one cache line");
    if (detail::ForkJoinAccess::runJob(
            taskSet.pool(),
            *job,
            static_cast<size_t>(numThreads),
            static_cast<size_t>(numThreads),
            static_cast<size_t>(callerChunk))) {
      taskSet.wait();
      return;
    }
  }

  // Schedule N-1 chunks to workers (skipping callerChunk when wait=true).
  // The generator remaps scheduler index to chunk index: indices below
  // callerChunk map 1:1, indices >= callerChunk shift up by 1.
  size_type numToSchedule = wait ? numThreads - 1 : numThreads;

  if (numToSchedule > 0) {
    detail::scheduleLoopTasks(
        taskSet, static_cast<size_t>(numToSchedule), [&, callerChunk](size_t idx) {
          size_type chunkIdx = static_cast<size_type>(idx);
          if (wait && chunkIdx >= callerChunk) {
            ++chunkIdx;
          }

          auto chunkBounds = chunkRange(chunkIdx);
          IntegerT start = chunkBounds.first;
          IntegerT end = chunkBounds.second;

          auto stateIt = states.begin();
          std::advance(stateIt, static_cast<ptrdiff_t>(chunkIdx));

          return [it = stateIt, start, end, f]() {
            auto recurseInfo = detail::PerPoolPerThreadInfo::parForRecurse();
            detail::runBody(f, *it, start, end);
          };
        });
  }

  if (wait) {
    auto stateIt = states.begin();
    std::advance(stateIt, static_cast<ptrdiff_t>(callerChunk));
    auto callerBounds = chunkRange(callerChunk);
    {
      // Mark caller as inside parallel_for so nested parallel_for calls
      // skip the ring fast path.
      auto recurseInfo = detail::PerPoolPerThreadInfo::parForRecurse();
      detail::runBody(f, *stateIt, callerBounds.first, callerBounds.second);
    }
    taskSet.wait();
  }
}

} // namespace detail
} // namespace dispenso
