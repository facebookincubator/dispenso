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

The following changes require a major version bump due to API breakage. The plan (2026-12): 1.8,
from the dispenso-cpp repo, is the last 1.x release, with a few tidy-ups; 2.0 makes these changes and
little else, so moving from 1.8 to 2.0 means compile fixes only; performance work and new algorithms
follow in 2.1 and later. So this table lists only changes to existing API (additive features are not
2.0 items), and whatever 2.0 removes is deprecated in 1.8 first where it has a replacement. Keep
2.0-tagged items here, not only in the other roadmap files.

| Feature | Description |
|---------|-------------|
| Remove deprecated thread priority functions | `setCurrentThreadPriority()` and `getCurrentThreadPriority()`, deprecated in 1.7, and the `ThreadPriority` enum (frozen until then; `TimedTaskScheduler`'s constructor taking it goes too), once their replacement has shipped in a 1.x release. See [thread_priority](../proposals/thread_priority.md). |
| Remove `ParForChunking::kAuto` | The deprecated alias of `kAdaptive` (`parallel_for.h`; its deprecation message already says it is removed in 2.0). |
| Narrow `parentTaskSet()` | It returns `TaskSetBase*`, an implementation type defined in `detail/task_set_impl.h`, and its one user-facing use is cooperative cancellation from inside a task (`parentTaskSet()->canceled()`, `->cancel()`). **Decided 2026-12-12:** 1.8 adds free functions for that use (for example `dispenso::currentTaskCanceled()` and `dispenso::cancelCurrentTaskSet()`), defined against the same "current set" as the inline-run fix (see [core scheduling](core_scheduling.md), "Inline-run tasks and their parent set"), and deprecates `parentTaskSet()` for public use; 2.0 moves it into `detail`. |
| Remove poll mode | Remove `threadLoopPoll`, the `setSignalingWake(false)` path, and the `DISPENSO_WAKEUP_ENABLE` / `DISPENSO_POLL_PERIOD_US` defines. Signaling wake (futex/WaitOnAddress/ulock) is always-on and well-tested. Poll mode is a legacy fallback that adds code complexity without benefit on any supported platform. |
| C++17 minimum | Bump minimum standard from C++14 to C++17; 1.8 is the last release that supports C++14. Enables `std::optional` (replacing `OpResult`), `if constexpr`, structured bindings, `[[nodiscard]]`, and `std::string_view`. Simplifies template metaprogramming throughout, and retires dispenso's hand-written over-aligned allocation (see Code TODOs below). **Decided 2026-12-05: C++17, not C++20, for 2.0.** The floor applies to users' code, not only dispenso's: the headers are included in their translation units, so a C++20 floor would shut out projects held to C++17 (MISRA C++:2023 and AUTOSAR Adaptive target C++17, as do many embedded toolchains). Most of the simplification comes from leaving C++14; C++20's own gains for dispenso (concepts, `std::stop_token`, designated initializers) are modest and can stay opt-in where available, as concepts already are. The 2.0 cancellation handle can convert to and from `std::stop_token` under C++20. Moving to C++20 would be a new major version (3.0), perhaps a year or so after 2.0, once MISRA and AUTOSAR follow; a stable 2.x surface for that long is acceptable. |
| Remove `ConcurrentObjectArena` copying | Copy construction and assignment have no internal users, compile only for trivially copyable `T` (they memcpy whole buffers), and are not safe against a concurrent `grow_by()`. Moving and `swap` stay. They could be deprecated in a 1.x release first, which alters the released stable surface (72h notice, release note). If the comparison in [containers](containers.md) finds no advantage over `ConcurrentVector`, the whole arena is removed instead. |
| Default `parallel_for` chunking | Evaluate making `kAdaptive` the default for `ParForOptions::defaultChunking` (today `kStatic`). Changing the default changes behavior for callers who rely on it, so it waits for 2.0. Measured for 1.7 on summing_for: kAdaptive was 12-33% faster than kStatic at 32-112 threads over 100M elements on a two-socket Xeon, where threads read from both sockets and kStatic waits for the slowest chunk; level at 1-4 threads and at 1K elements; 20-30% slower for an 8-thread pool over 1M elements. Measure across every parallel_for benchmark and platform (including NUMA boxes and big.LITTLE phones), and close kAdaptive's small-pool gap first. |
| Audit the public defines | Before 2.0, list every `DISPENSO_*` macro a user can set or read and decide, for each, keep, rename or remove; deprecate in 1.8 what 2.0 removes (a `#pragma message`/`#warning` when the old name is defined). Today (2026-12-04): 15 CMake options, about 26 macros tested in the public headers and 13 more in the library's sources, and 57 macros the headers define. Proposed tiers, documented in `docs/building.md`: (1) supported configuration, stable across 2.x (`DISPENSO_SHARED_LIB`, `DISPENSO_NO_REGION_ISOLATION`, `DISPENSO_ISOLATION_BYTES`, `DISPENSO_PORTABLE_NOTIFIERS`, `DISPENSO_NO_SMALL_BUFFER_ALLOCATOR`, `DISPENSO_NO_DEPRECATION_WARNINGS`, `DISPENSO_POOL_NUMA_SPREAD`, the buffer and isolation cache budgets, the CMake options); (2) tuning knobs, documented as unstable or moved behind one `DISPENSO_TUNE_*` prefix (`DISPENSO_TUNE_WAKE_*`, `DISPENSO_TUNE_*_INTERVAL`, `DISPENSO_TUNE_FIXED_SPIN_ITERS`, `DISPENSO_MAX_GROUP_SIZE`, `DISPENSO_WAKE_BACKSTOP_US`, `DISPENSO_GRAPH_DEPENDENTS_INLINE_SIZE`; drop experiment leftovers such as `DISPENSO_DISABLE_CASCADE_WAKERANGE` and `DISPENSO_PAR_FOR_ADAPT` if nothing needs them); (3) internal, renamed `DISPENSO_DETAIL_*` or made library-private so users do not set them (platform detection: `DISPENSO_HAS_*`, `DISPENSO_CPUSET_LINUXY`/`_WINDOWS`, `DISPENSO_LIB_EXPORT`; test-only: `DISPENSO_FORCE_TEST_SCALAR_PORTABLE_FALLBACK`). `DISPENSO_WAKEUP_ENABLE` and `DISPENSO_POLL_PERIOD_US` go with poll mode (row above). Check each removal against the fast_math and benchmark builds and the package recipes (vcpkg, Conan). |
| Resize to zero and concurrent schedules | Document that work scheduled directly on a pool while it is resized to zero threads may run only at the pool's next resize, schedule or destruction (work in a task set always runs by the set's `wait()`), and drop the check after every publish (`runIfStranded`). Concurrent resize otherwise stays safe. See [core scheduling](core_scheduling.md), "Simpler safe resize". |
| C++20 consideration | Evaluate C++20 as the minimum for the next major release after 2.0 (see the C++17 row: the floor is not raised within 2.x). Enables `std::atomic<T>::wait/notify` (potential EpochWaiter simplification), concepts (better error messages), coroutine integration, and `std::jthread`. |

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
