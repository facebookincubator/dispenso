# Dispenso Roadmap

Planned work, organised by area. Each area keeps its own roadmap; this page is
the index plus the cross-cutting state.

## Areas

| Area | Covers |
|------|--------|
| [Core scheduling](roadmap/core_scheduling.md) | Thread pool, wake, locality, graphs, futures |
| [Parallel algorithms](roadmap/parallel_algorithms.md) | `parallel_for`, sorting, std-style algorithms |
| [Containers](roadmap/containers.md) | ConcurrentVector, ConcurrentHashMap, queues |
| [Allocators](roadmap/allocators.md) | SmallBufferAllocator, PoolAllocator, scalable allocator |
| [Language and API](roadmap/language_and_api.md) | C++20 concepts, coroutines, 2.0 breaking changes |
| [Release, packaging, outreach](roadmap/packaging_and_outreach.md) | vcpkg, Conan, Godbolt, listings, benchmark publishing |
| [fast_math](roadmap/fast_math.md) | SIMD transcendental functions |

## Focus queue

What to work on next, in order. Everything else in the area roadmaps is
backlog: worth doing, not yet scheduled. Each row names an item and links to
the area that holds its details, so the details live in one place; this table
holds only the order. Take work from the top, move an item to In Progress when
it starts, and reorder as priorities change. Keep the queue short enough to
mean something; a long one is a backlog again.

| # | Item | Area | Why now |
|---|------|------|---------|
| 1 | `parallel_invoke` on the job region | [Core scheduling](roadmap/core_scheduling.md) | On a large light-work tree, `parallel_invoke` and `TaskSet` recursion run about 5x behind TBB, while the job region already beats TBB by about 1.8x |
| 2 | Follow-ups to the wake fix | [Core scheduling](roadmap/core_scheduling.md) | Claimed wakes no longer strand sleepers, but the pool now over-wakes on pipeline-style bursts (`mixed_workload` mode 2: 1.2x slower, 55% more CPU than before the fix) |
| 3 | Graphs on the job region, including compositing-style graphs | [Core scheduling](roadmap/core_scheduling.md) | Compositing graphs have never been optimized for and trail Taskflow by 2.5x on Windows |
| 4 | Pipelines on the job region | [Core scheduling](roadmap/core_scheduling.md) | Pipelines are still on the task path the other utilities are leaving |
| 5 | A shared cache of job descriptors | [Core scheduling](roadmap/core_scheduling.md) | Per-thread record pages cost one page per participant, about 448 KB at 112 threads |
| 6 | `parallel_for` nested in tasks (cascaded) | [Parallel algorithms](roadmap/parallel_algorithms.md) | 8-18% behind TBB's `task_group` at 10M elements |
| 7 | Speculative `Future` latency | [Core scheduling](roadmap/core_scheduling.md) | `when_any` trailed folly on time to first result; the wake fix sped it up, so re-measure first |
| 8 | Idle CPU after the wake fix | [Core scheduling](roadmap/core_scheduling.md) | Woken helpers now stay to take work, so task chains use more CPU; measure against TBB before deciding whether anything is needed |
| 9 | Re-measure `for_each_n` and `parallel_for` locality on small inputs | [Parallel algorithms](roadmap/parallel_algorithms.md), [Core scheduling](roadmap/core_scheduling.md) | Both have changed since they were queued (fork-join jobs, the inline cutoff, page-split descriptors); drop whichever is fixed |
| 10 | `ConcurrentVector` serial `push_back` | [Containers](roadmap/containers.md) | Several times slower than `std::vector` and `std::deque`, and 1.2x behind TBB on Linux |

Numbers in this queue come from a two-socket 112-thread Xeon unless they say otherwise; re-measure on the
published platforms before treating an item as done.

## In Progress

| Feature | Area | Notes |
|---------|------|-------|
| ConcurrentHashMap | [Containers](roadmap/containers.md) | High-value concurrent container |
| vcpkg / Conan packages | [Packaging](roadmap/packaging_and_outreach.md) | PRs open upstream |

## Completed

[CHANGELOG.md](../../CHANGELOG.md) is the full record of shipped work. This
table lists only items that were carried on this roadmap, so their entries do
not dangle once done.

| Feature | Version | Notes |
|---------|---------|-------|
| `dispenso.h` convenience header | 1.5.0 | Includes all public headers |
| `util.h` public utilities | 1.5.0 | Exposes internal utilities |
| OpenMP migration guide | 1.4.x | docs/migrating_from_openmp.md |
| TBB migration guide | 1.4.x | docs/migrating_from_tbb.md |
| Task chains on a mostly idle pool | next | At 112 threads 4.6x faster than TBB (10K-link chain: 8.3 ms vs 38 ms); at 32 threads still 2x behind (8.9 ms vs 4.4 ms), the cost of not running a pool thread's own task next. See [the investigation](investigations/idle_pool_wake_latency.md) |
| Fork-join scheduling and thread groups | 1.6.0 | Locality rings, steal rings, wake cascade, CpuSet topology. See [three_tier_scheduling.md](architecture/three_tier_scheduling.md), and `dispenso/detail/thread_pool_wake.h` for the wake cascade |

## Investigation Items

Open questions and measurements that are not yet commitments. Each is a
standalone note; results here inform roadmap items rather than being them.

| Investigation |
|---------------|
| [SmallBufferAllocator vs System Malloc Performance](investigations/smallbufferallocator_vs_system_malloc.md) |
| [PoolAllocator Thread-Local Optimization](investigations/poolallocator_thread_local.md) |
| [Decouple sleep mask from group concept](investigations/decouple_sleep_mask_from_groups.md) |
| [Idle-Pool Wake Latency vs CPU Cost (mostly-idle then burst)](investigations/idle_pool_wake_latency.md) |
| [Recursive fork-join vs TBB task_group (deep / heavy trees)](investigations/recursive_forkjoin_vs_tbb_task_group.md) |
| [Topology-hierarchy-aware scheduling (beyond L3-as-NUMA-proxy)](investigations/topology_hierarchy_aware_scheduling.md) |
| [Experiment: externalize per-group locality; simplify thread-pool tiers](investigations/externalize_per_group_locality.md) |
| [Release candidate tags](investigations/release_candidate_tags.md) |
