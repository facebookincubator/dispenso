/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Dynamic-scheduling (work-stealing) implementation for parallel_for.
//
// Not a standalone header — included from parallel_for.h after all
// required types (ChunkedRange, ParForOptions, etc.) are defined.

#pragma once

namespace dispenso {
namespace detail {

// Per-group range for decoupled-atomic dynamic parallel_for. Each group of
// threads shares an L3-local atomic index over a contiguous sub-range of
// chunks, eliminating cross-CCD cache-line bouncing on many-core machines.
struct alignas(kDestructiveInterferenceSize) GroupRange {
  std::atomic<size_t> index{0};
  size_t startChunk{0};
  size_t numGroupChunks{0};
};

// Header stored at the front of a single aligned allocation that holds the
// exit counter followed by the GroupRange array.
struct alignas(kDestructiveInterferenceSize) GroupBlock {
  std::atomic<size_t> exitCounter{0};
  size_t numGroups;
  size_t totalWorkers;
  bool heapOwned;

  GroupRange* ranges() {
    auto* base = reinterpret_cast<char*>(this);
    uintptr_t off = detail::alignToCacheLine(sizeof(GroupBlock));
    return reinterpret_cast<GroupRange*>(base + off);
  }
};

// Multi-group path for parallel_for_dynamicImpl. Partitions chunks among
// effectiveGroups groups, each with its own cache-line-aligned atomic index.
template <
    typename TaskSetT,
    typename IntegerT,
    typename F,
    typename StateContainer,
    typename ExitAction>
void parallel_for_dynamicMultiGroupImpl(
    TaskSetT& taskSet,
    StateContainer& states,
    IntegerT start,
    IntegerT end,
    F&& f,
    size_t numToLaunch,
    typename ChunkedRange<IntegerT>::size_type chunkSize,
    typename ChunkedRange<IntegerT>::size_type numChunks,
    ExitAction exitAction,
    bool wait,
    size_t effectiveGroups,
    size_t totalWorkers) {
  size_t blockBytes =
      detail::alignToCacheLine(sizeof(GroupBlock)) + sizeof(GroupRange) * effectiveGroups;

  // Both the wait and no-wait paths heap-own the block; the last worker to
  // finish frees it. A thread-local buffer-reuse optimization for the wait
  // path was intentionally not used here: it is unsafe under nested multi-group
  // parallel_for on the same thread.
  static_assert(
      sizeof(GroupBlock) % alignof(GroupRange) == 0,
      "the GroupRange array after the header must keep its alignment");
  void* blockMem = detail::alignedMallocOrThrow(blockBytes, alignof(GroupBlock));

  auto* block = new (blockMem) GroupBlock{};
  block->numGroups = effectiveGroups;
  block->totalWorkers = totalWorkers;
  block->heapOwned = true;

  GroupRange* groupRanges = block->ranges();
  for (size_t g = 0; g < effectiveGroups; ++g) {
    new (&groupRanges[g]) GroupRange{};
  }

  size_t baseChunks = static_cast<size_t>(numChunks) / effectiveGroups;
  size_t extraChunks = static_cast<size_t>(numChunks) % effectiveGroups;
  size_t chunkOffset = 0;
  for (size_t g = 0; g < effectiveGroups; ++g) {
    size_t gc = baseChunks + (g < extraChunks ? 1 : 0);
    groupRanges[g].startChunk = chunkOffset;
    groupRanges[g].numGroupChunks = gc;
    chunkOffset += gc;
  }

  auto worker = [start, end, block, f, chunkSize, numChunks, exitAction](auto& s, size_t groupIdx) {
    auto recurseInfo = detail::PerPoolPerThreadInfo::parForRecurse();
    auto& gr = block->ranges()[groupIdx];
    // Snapshot block-owned metadata BEFORE the release increment below.
    // Once a worker performs exitCounter.fetch_add, the worker that
    // observes the final count frees `block`, so `block` must not be
    // dereferenced afterwards.
    const size_t totalWorkersLocal = block->totalWorkers;
    const bool owned = block->heapOwned;
    // Every worker counts itself out exactly once, also when a chunk throws: the last one frees
    // the block and runs the exit action (the no-wait tail).
    auto exitWorker = [block, totalWorkersLocal, owned, numChunks, &exitAction]() {
      // The acq_rel increment orders every worker's prior block accesses
      // before the last worker's free.
      auto prev = block->exitCounter.fetch_add(1, std::memory_order_acq_rel);
      if (prev + 1 == totalWorkersLocal) {
        exitAction(numChunks + static_cast<decltype(numChunks)>(totalWorkersLocal) - 1);
        if (owned) {
          detail::alignedFree(block);
        }
      }
    };
#if defined(__cpp_exceptions)
    try {
#endif // __cpp_exceptions
      while (true) {
        auto cur = gr.index.fetch_add(1, std::memory_order_relaxed);
        if (cur >= gr.numGroupChunks) {
          break;
        }
        auto globalChunk =
            static_cast<typename ChunkedRange<IntegerT>::size_type>(gr.startChunk + cur);
        auto sidx = static_cast<IntegerT>(start + globalChunk * chunkSize);
        if (globalChunk + 1 == numChunks) {
          runBody(f, s, sidx, end);
        } else {
          runBody(f, s, sidx, static_cast<IntegerT>(sidx + chunkSize));
        }
      }
#if defined(__cpp_exceptions)
    } catch (...) {
      exitWorker();
      throw;
    }
#endif // __cpp_exceptions
    exitWorker();
  };

  {
    auto stateBegin = states.begin();
    detail::scheduleLoopTasks(
        taskSet, numToLaunch, [stateBegin, worker, effectiveGroups, totalWorkers](size_t i) {
          auto stateIt = stateBegin;
          std::advance(stateIt, static_cast<ptrdiff_t>(i));
          size_t gIdx = (i * effectiveGroups) / totalWorkers;
          return [&s = *stateIt, worker, gIdx]() { worker(s, gIdx); };
        });
  }

  if (wait) {
    auto it = states.begin();
    std::advance(it, static_cast<ptrdiff_t>(numToLaunch));
    size_t gIdx = (numToLaunch * effectiveGroups) / totalWorkers;
    if (gIdx >= effectiveGroups) {
      gIdx = effectiveGroups - 1;
    }
    // As one of the set's tasks, as the fork-join paths run the caller's share: an exception is
    // kept for wait() instead of unwinding past the workers.
    detail::ForkJoinAccess::runAsTask(taskSet, [&worker, &it, gIdx]() { worker(*it, gIdx); });
    taskSet.wait();
  }
}

// Dynamic (explicit-chunk) parallel_for implementation.
//
// A blocking loop runs as kAdaptive's fork-join job with the chunk as its unit (see
// par_for_adapt.h): claims of a time quantum's worth of chunks, range-halving steals in
// topology order, and one call of the body per chunk. The task-based path below runs the
// loop when it cannot (a non-blocking loop, a busy job entry, 2^32 chunks or more).
//
// In the task-based path workers are partitioned into groups of ~16 threads, each with its own
// atomic index over a contiguous sub-range of chunks. When the total
// worker count is below 16, there is exactly one group and the behavior
// is equivalent to the original single-atomic approach.
//
// The ExitAction callback is invoked when a worker finds no more chunks;
// this allows the no-wait path to deallocate heap state when the last
// worker exits, while the wait path passes a no-op.
template <
    typename TaskSetT,
    typename IntegerT,
    typename F,
    typename StateContainer,
    typename IndexRef,
    typename ExitAction>
void parallel_for_dynamicImpl(
    TaskSetT& taskSet,
    StateContainer& states,
    IntegerT start,
    IntegerT end,
    F&& f,
    size_t numToLaunch,
    typename ChunkedRange<IntegerT>::size_type chunkSize,
    typename ChunkedRange<IntegerT>::size_type numChunks,
    IndexRef& index,
    ExitAction exitAction,
    bool wait) {
  if (wait && numToLaunch >= 1) {
    // The job claims whole chunks (its unit), several at a time; split each claim back into
    // chunks, so every call of the body still gets exactly one. A body of its own, so the
    // kAdaptive instantiation for f (if any) is untouched.
    auto chunked = [f, chunkSize](auto& s, IntegerT b, IntegerT e) {
      for (IntegerT c = b; c < e;) {
        IntegerT ce =
            e - c > static_cast<IntegerT>(chunkSize) ? static_cast<IntegerT>(c + chunkSize) : e;
        runBody(f, s, c, ce);
        c = ce;
      }
    };
    if (parallel_for_adaptForkJoin<true>(
            taskSet,
            states,
            start,
            end,
            chunked,
            static_cast<uint32_t>(numToLaunch + 1),
            static_cast<size_t>(chunkSize),
            1,
            1,
            static_cast<size_t>(chunkSize))) {
      return;
    }
  }

  size_t totalWorkers = numToLaunch + (wait ? 1 : 0);

  // Use the L3 cache group count (one per CCD on AMD, one per tile/SNC
  // cluster on Intel) when available, so the per-group atomic lands in each
  // CCD's L3. Falls back to a heuristic (~16 threads per group).
  size_t l3Groups = CpuSet::l3CacheGroups().size();
  size_t effectiveGroups;
  if (l3Groups > 1 && totalWorkers > 16) {
    effectiveGroups = std::min(l3Groups, totalWorkers);
  } else {
    effectiveGroups = std::max<size_t>(1, (totalWorkers + 15) / 16);
  }

  if (effectiveGroups > 1) {
    parallel_for_dynamicMultiGroupImpl(
        taskSet,
        states,
        start,
        end,
        std::forward<F>(f),
        numToLaunch,
        chunkSize,
        numChunks,
        exitAction,
        wait,
        effectiveGroups,
        totalWorkers);
    return;
  }

  // Single group: use the original shared-index path with no extra overhead.
  auto worker = [start, end, &index, f, chunkSize, numChunks, exitAction](auto& s) {
    auto recurseInfo = detail::PerPoolPerThreadInfo::parForRecurse();
    while (true) {
      // acq_rel: index doubles as the exit count, and the worker that takes lastExit may free it
      // (see parallel_for_dynamicNoWaitDispatch), so every other worker's last add must happen
      // before that.
      auto cur = index.fetch_add(1, std::memory_order_acq_rel);
      if (cur >= numChunks) {
        exitAction(cur);
        break;
      }
      auto sidx = static_cast<IntegerT>(start + cur * chunkSize);
#if defined(__cpp_exceptions)
      try {
#endif // __cpp_exceptions
        if (cur + 1 == numChunks) {
          runBody(f, s, sidx, end);
        } else {
          runBody(f, s, sidx, static_cast<IntegerT>(sidx + chunkSize));
        }
#if defined(__cpp_exceptions)
      } catch (...) {
        // Leave as a worker that found no chunk does, so the exit count stays exact for whoever
        // frees index (the no-wait path) and the exit action runs once. The rest of the loop is
        // skipped: jump the index past the end in one step, as if this worker had claimed every
        // remaining chunk and then numChunks, its exit (one add per chunk took 0.7 s for 10^8).
        cur = index.load(std::memory_order_relaxed);
        while (true) {
          if (cur >= numChunks) {
            cur = index.fetch_add(1, std::memory_order_acq_rel);
            break;
          }
          if (index.compare_exchange_weak(
                  cur, numChunks + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            cur = numChunks;
            break;
          }
        }
        exitAction(cur);
        throw;
      }
#endif // __cpp_exceptions
    }
  };

  {
    auto stateBegin = states.begin();
    detail::scheduleLoopTasks(
        taskSet, static_cast<size_t>(numToLaunch), [stateBegin, worker](size_t i) {
          auto stateIt = stateBegin;
          std::advance(stateIt, static_cast<ptrdiff_t>(i));
          return [&s = *stateIt, worker]() { worker(s); };
        });
  }

  if (wait) {
    auto it = states.begin();
    std::advance(it, static_cast<ptrdiff_t>(numToLaunch));
    // As one of the set's tasks, as the fork-join paths run the caller's share: an exception is
    // kept for wait() instead of unwinding past the workers, which still use index (the caller's).
    detail::ForkJoinAccess::runAsTask(taskSet, [&worker, &it]() { worker(*it); });
    taskSet.wait();
  }
}

// No-wait dynamic dispatch for the top-level parallel_for. Handles the
// heap-allocated atomic index and the exit action that runs the
// granularity tail (if any) on the last worker to finish.
template <typename TaskSetT, typename IntegerT, typename F, typename StateContainer>
void parallel_for_dynamicNoWaitDispatch(
    TaskSetT& taskSet,
    StateContainer& states,
    const ChunkedRange<IntegerT>& parRange,
    F&& f,
    size_t numToLaunch,
    typename ChunkedRange<IntegerT>::size_type chunkSize,
    typename ChunkedRange<IntegerT>::size_type numChunks,
    IntegerT fullEnd,
    bool hasTail) {
  using SizeType = decltype(numChunks);
  struct ChunkIndex {
    std::atomic<SizeType> index;
  };
  static_assert(sizeof(ChunkIndex) <= kCacheLineSize, "ChunkIndex must fit in one cache line");
  char* mem = allocSmallBuffer<kCacheLineSize>();
  auto* ci = new (mem) ChunkIndex{{0}};
  SizeType lastExit = numChunks + static_cast<SizeType>(numToLaunch) - 1;
  IntegerT tailStart = parRange.end;
  IntegerT tailEnd = fullEnd;
  bool tailNeeded = hasTail;
  auto& tailState = *states.begin();
  // Copy f before std::forward may move it — the exitAction outlives this scope
  // when wait=false.
  auto tailFunc = f;
  detail::parallel_for_dynamicImpl(
      taskSet,
      states,
      parRange.start,
      parRange.end,
      std::forward<F>(f),
      numToLaunch,
      chunkSize,
      numChunks,
      ci->index,
      [ci, lastExit, tailFunc = std::move(tailFunc), &tailState, tailStart, tailEnd, tailNeeded](
          auto cur) {
        if (cur == lastExit) {
          if (tailNeeded) {
            tailFunc(tailState, tailStart, tailEnd);
          }
          deallocSmallBuffer<kCacheLineSize>(ci);
        }
      },
      false);
}

} // namespace detail
} // namespace dispenso
