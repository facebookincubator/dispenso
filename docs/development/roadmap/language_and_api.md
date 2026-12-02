<!-- Part of the dispenso roadmap; index at ../roadmap.md -->

# Roadmap: language and API surface

C++ standard level, concepts, coroutines, and API-breaking changes.

## Planned

| Feature | Description | Priority | Doc |
|---------|-------------|----------|-----|
| C++20 concepts | Better error messages with concept constraints | High | [cpp20_concepts](../proposals/cpp20_concepts.md) |
| Barrier/Semaphore | C++20-style synchronization for C++14/17 | Medium | - |
| Coroutine integration | Coroutine-based task scheduling | Lower | [coroutines](../proposals/coroutines.md) |
| Thread priority redesign | Per-thread levels on every platform (no process-wide class changes on Windows), a result that says what was applied, a level per pool, thread start/stop hooks and native thread ids as the escape hatch, scoped levels for the user's own threads, no inversion through dispenso's waits, and real-time as a separate opt-in with period and budget (MMCSS on Windows, time constraints and workgroups on macOS, `SCHED_DEADLINE`/`SCHED_FIFO` on Linux). Replaces `setCurrentThreadPriority()`, deprecated in 1.7; the hooks can ship first | Medium | [thread_priority](../proposals/thread_priority.md) |
| Single-header amalgamation | Full library in one header | Lower | - |

## 2.0 (API-breaking changes)

The following changes require a major version bump due to API breakage:

| Feature | Description |
|---------|-------------|
| Remove deprecated thread priority functions | `setCurrentThreadPriority()` and `getCurrentThreadPriority()`, deprecated in 1.7, once their replacement has shipped in a 1.x release. See [thread_priority](../proposals/thread_priority.md). |
| Remove poll mode | Remove `threadLoopPoll`, the `setSignalingWake(false)` path, and the `DISPENSO_WAKEUP_ENABLE` / `DISPENSO_POLL_PERIOD_US` defines. Signaling wake (futex/WaitOnAddress/ulock) is always-on and well-tested. Poll mode is a legacy fallback that adds code complexity without benefit on any supported platform. |
| C++17 minimum | Bump minimum standard from C++14 to C++17; 1.8 is the last release that supports C++14. Enables `std::optional` (replacing `OpResult`), `if constexpr`, structured bindings, `[[nodiscard]]`, and `std::string_view`. Simplifies template metaprogramming throughout, and retires dispenso's hand-written over-aligned allocation (see Code TODOs below). |
| Remove `ConcurrentObjectArena` copying | Copy construction and assignment have no internal users, compile only for trivially copyable `T` (they memcpy whole buffers), and are not safe against a concurrent `grow_by()`. Moving and `swap` stay. They could be deprecated in a 1.x release first, which alters the released stable surface (72h notice, release note). If the comparison in [containers](containers.md) finds no advantage over `ConcurrentVector`, the whole arena is removed instead. |
| Default `parallel_for` chunking | Evaluate making `kAdaptive` the default for `ParForOptions::defaultChunking` (today `kStatic`). Changing the default changes behavior for callers who rely on it, so it waits for 2.0. Measured for 1.7 on summing_for: kAdaptive was 12-33% faster than kStatic at 32-112 threads over 100M elements on a two-socket Xeon, where threads read from both sockets and kStatic waits for the slowest chunk; level at 1-4 threads and at 1K elements; 20-30% slower for an 8-thread pool over 1M elements. Measure across every parallel_for benchmark and platform (including NUMA boxes and big.LITTLE phones), and close kAdaptive's small-pool gap first. |
| C++20 consideration | Evaluate C++20 as minimum for a later 2.x release. Enables `std::atomic<T>::wait/notify` (potential EpochWaiter simplification), concepts (better error messages), coroutine integration, and `std::jthread`. |

## Backlog

### Code TODOs

Open `TODO` comments in the source, each named by file and function. See
[the README](../README.md#conventions) for how these are kept in step.

- **Launch policies for `dispenso::async`** (`dispenso/future.h`). Decide whether to extend the launch policies, building on `std::launch`, and whether `std::launch::async` should mean a new thread. Today it means `ForceQueuingTag`.
- **Over-aligned allocation after C++17.** Before C++17, `new T` and `std::allocator<T>` ignore over-alignment, so dispenso allocates over-aligned types by hand. With C++17 as the minimum (the 2.0 row above), each of these becomes plain `new`, `std::make_unique`, `std::make_shared` or `std::allocator`:
  - `detail::AlignedAllocator` (`dispenso/platform.h`; code TODO), used for `ThreadPool::threads_` and in two tests.
  - `SmallVector::allocate` and `deallocate` (`dispenso/small_vector.h`; code TODO).
  - `ThreadPool`'s class `operator new` and `operator delete` (`dispenso/thread_pool.h`), already compiled only below C++17.
  - `detail::makeAligned`, `detail::makeAlignedArray` and `detail::make_shared` (`dispenso/platform.h`), and the `alignof(T)` placement-new allocations in `detail/pipeline_impl.h`, `graph.cpp` and `detail/concurrent_vector_impl.h`.
  - The C++14 note on `CacheAligned` (`dispenso/platform.h`).

  Allocations aligned beyond their type's own alignment stay: the small buffer allocator's chunks and blocks, arena buffers, `parallel_for`'s scratch buffers and `ResourcePool`'s padded slots. So does the public `dispenso::alignedMalloc`.
