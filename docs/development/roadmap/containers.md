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
  malloc. Re-measure on EPYC, Windows and macOS. Other containers with large
  growing blocks (`ConcurrentHashMap` bucket arrays, `ConcurrentObjectArena`)
  should allocate through the same path.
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

### Code TODOs

Open `TODO` comments in the source, each named by file and function. See
[the README](../README.md#conventions) for how these are kept in step.

- **Runtime capacity for `SPSCRingBuffer`** (`dispenso/spsc_ring_buffer.h`): a `kDynamicCapacity` specialization that heap-allocates storage of a capacity chosen at run time.
