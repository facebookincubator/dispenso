<!-- Part of the dispenso roadmap; index at ../roadmap.md -->

# Roadmap: containers

Concurrent and small-buffer containers.

Current design: [concurrent_vector](../architecture/concurrent_vector.md).

## Planned

| Feature | Description | Status |
|---------|-------------|--------|
| ConcurrentHashMap | High-value concurrent container | In progress |
| ConcurrentQueue | Public API for blocking MPMC queue | Medium |

## ConcurrentVector follow-on

- **Server ARM (Graviton) benchmarking**: The `DISPENSO_HAS_CACHED_PTRS`
  guard currently disables the cache on all ARM (`__aarch64__`). If server ARM
  shows different cache pressure characteristics than mobile ARM, a more
  targeted guard could re-enable it selectively.
- **Large buckets come from a cache.** Freed buckets of 64 KB or more go to a
  per-NUMA-node cache (`detail::bufferAlloc`, budget scaled from available
  memory) instead of back to `malloc`, so repeated builds no longer fault in
  fresh pages. On the 112-thread Xeon this made dispenso faster than
  `tbb::concurrent_vector` on serial and concurrent `push_back` with glibc
  malloc. Re-measure on EPYC, Windows and macOS. The cache is shaped for
  ConcurrentVector's geometric growth: a few distinct sizes per container,
  matched exactly, up to 64 entries per node evicted oldest first, so many
  vectors fit at once. Containers that grow by fixed-size chunks
  (`ConcurrentObjectArena`; a future concurrent hash map, depending on how
  its bucket arrays grow) are the opposite shape: many buffers of one size, which would
  evict the vectors' buckets, and chunks under 64 KB never reach the cache.
  Before routing them here, decide between reshaping this cache (per-size
  limits, or best-fit, which needs the header to keep the buffer's own size)
  and a second kind of cache for fixed-size chunks.
- **Iterate a bucket at a time (1.8, time-boxed).** `ConcurrentVectorIterator::operator++` checks for the end of a bucket on every element; MSVC lays that branch out as the fall-through, so each element takes two taken branches, and the loop never vectorizes. On the 112-thread Xeon under Windows, `[[unlikely]]` on that check took iteration from 808 to 625 us (C++20 with `/QIntel-jcc-erratum`), but the gain depends on code placement. A per-bucket span or iteration API gives the inner loop no bucket-boundary branch at all and is the robust fix; a `DISPENSO_UNLIKELY` macro (`[[unlikely]]` from C++20, nothing before; MSVC has no `__builtin_expect`) is the cheap partial one. Iteration times there also swing 30-50% with code placement (the Skylake JCC erratum: identical instructions, 816 us in one build and 1184 us in another), so compare builds with `/QIntel-jcc-erratum`.
- **Serial `push_back`** still costs an atomic add per element (about 13 ns on
  the Xeon, the same for TBB). `grow_by` and `reserve` remain the fast paths for
  bulk serial fills.

## Backlog

- Lock-free stack
- **`ConcurrentObjectArena` versus `ConcurrentVector`.** `ConcurrentVector` also grows concurrently
  without moving its elements, so it can serve as an arena. Benchmark the two on the arena's
  workloads, concurrent `grow_by()` and indexed access; there is no arena benchmark yet. If the
  arena has no performance advantage, deprecate it in favour of `ConcurrentVector` and remove it in
  2.0. ThreadPool's `rings_` would then move to `ConcurrentVector` or an internal
  type, keeping their cache-line alignment. Either way, the arena's copy operations go in 2.0 (see
  [language_and_api](language_and_api.md)).
- **`ConcurrentVector` when memory runs out.** From an external code review (Alexander Bigerl, 2026-12): `emplace_back` claims an index, then allocates the next bucket ahead of time outside its `try`, so a `bad_alloc` there leaves the claimed slot unrecorded (a later `clear()` destroys an element that was never built); threads whose index falls in a bucket whose allocation failed wait for it for ever, since nothing marks it failed; and `finishFailedGrowth` allocates a `Gap` record while an exception propagates. Fixing these needs a protocol for a failed bucket allocation that waiting threads can see (then every waiter throws, or one of them retries), and gap bookkeeping that does not allocate. Out-of-memory only.

### Code TODOs

Open `TODO` comments in the source, each named by file and function. See
[the README](../README.md#conventions) for how these are kept in step.

- **Runtime capacity for `SPSCRingBuffer`** (`dispenso/spsc_ring_buffer.h`): a `kDynamicCapacity` specialization that heap-allocates storage of a capacity chosen at run time.
