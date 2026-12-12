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

## 1.8 plan (December 2026)

1.8 is a short tidy-up release: the first from the dispenso-cpp organisation and the last that supports
C++14. 2.0 follows (December or early-to-mid January) with the API breaks and the C++17 minimum, so 1.8
deprecates what 2.0 removes; performance work and new algorithms wait for 2.1 (see each area's
"(2.1)" items and [core scheduling's ideas for 2.1](roadmap/core_scheduling.md#ideas-for-21)). Rough
order:

| # | Item | Area | Notes |
|---|------|------|-------|
| 1 | Fixes queued since 1.7.0 | — | `when_any` keeps the winner in the completion event's status; `when_all`'s acquire fence; `ChaseLevDeque`'s owner CAS acquires on failure; pipeline benchmark with light items; release checklist without METADATA.bzl |
| 2 | Failure after partial publication | [Core scheduling](roadmap/core_scheduling.md) | A pipeline start or `Future::then` that fails to allocate partway (explicit-chunk throws were fixed in 1.7); `when_any` with a deferred input (time-boxed) |
| 3 | Smaller task sets | [Core scheduling](roadmap/core_scheduling.md) | The layout diet (time-boxed): `ConcurrentTaskSet` 512 to 128 bytes, `TaskSet` 640 to 384, no new indirection; document the stack cost of nested waits |
| 4 | Split `thread_pool.cpp` and `task_set.cpp` | [Core scheduling](roadmap/core_scheduling.md) | Move code, change nothing (phase 1); after item 3 |
| 5 | Deprecations for 2.0 | [Language and API](roadmap/language_and_api.md) | New thread priority API beside the old one; `parentTaskSet()` replaced by free functions; poll mode; `ConcurrentObjectArena` copying; the public defines audit; resize-to-zero docs |
| 6 | Time-boxed tries | several | Inline-run tasks and their parent set; rings that never shrink; `ConcurrentVector` iterating a bucket at a time; smaller `parallel_for` instantiations; the `OnceFunction` and `DistributedRWLock` regressions (a few hours each) |
| 7 | Coroutines, experimental | [Language and API](roadmap/language_and_api.md) | #202, if it is ready |
| 8 | Docs and project | — | Code of Conduct contact; don't call dispenso from audio callbacks; Conan 1.7.0 |

Tooling items tagged 1.8 in [packaging](roadmap/packaging_and_outreach.md) (one-command release
benchmarks, folly everywhere, the Android runner, faster test builds) land when there is time; they
do not hold the release. The focus queue below resumes after 1.8.

## Focus queue

What to work on next, in order. Everything else in the area roadmaps is
backlog: worth doing, not yet scheduled. Each row names an item and links to
the area that holds its details, so the details live in one place; this table
holds only the order. Take work from the top, move an item to In Progress when
it starts, and reorder as priorities change. Keep the queue short enough to
mean something; a long one is a backlog again.

| # | Item | Area | Why now |
|---|------|------|---------|
| 1 | Job regions on short frames; `ConcurrentTaskSet` follow-ups | [Core scheduling](roadmap/core_scheduling.md), [proposal](proposals/work_stealing_jobs.md) | Regions now leave and rejoin (unbalanced scene graph 2.3x faster) but `mixed_workload`'s parts on the region still trail the task path (trees about 15%, 2x the CPU); the leave policy cannot yet tell a busy frame from a long heavy build (heavy-work tree 5% slower). The task-set job is about 2x behind TBB on the large light tree |
| 3 | Compositing-style graphs | [Core scheduling](roadmap/core_scheduling.md) | 2.5x behind Taskflow on Windows; on the 112-thread Xeon `JobRegionExecutor` is ahead of Taskflow in steady state (300 vs 368 us) but its end waits for every participant, which costs 3-6 ms in about one region in five early in a process |
| 4 | `parallel_for` nested in tasks (cascaded) | [Parallel algorithms](roadmap/parallel_algorithms.md) | Ahead of TBB's `task_group` at 112 threads now; at 32 threads 4-5% behind, and 32% behind in the `task_group` shape (tasks each running a blocking loop) |
| 5 | Speculative `Future` latency | [Core scheduling](roadmap/core_scheduling.md) | `when_any` used to wait for its first input; fixed (about 50 us against 130-147 us; one serial candidate takes 121 us). Re-measure against folly, which needs folly built here |
| 6 | Idle CPU after the wake fix | [Core scheduling](roadmap/core_scheduling.md) | Woken helpers now stay to take work, so task chains use more CPU (the wake chain cut burst CPU back by 30-50%); measure against TBB before deciding whether anything is needed |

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
| Waiting `parallel_invoke` on the job region | next | `parallel_invoke(f...)`: light tree 2.5 ms against TBB's 3.7 ms and the task-set form's 24 ms on the 112-thread Xeon; 4-ary and 8-ary trees at TBB; short bursts wait on "Job regions for short bursts" |
| Graphs on the job region | next | `JobRegionExecutor`: `execute_big_tree` 0.64 ms against 44 ms with the task-set executor; graphs whose nodes run loops wait on "Job regions for short bursts" |
| Region participants help other fork-join jobs; 8 job entries | next | Loops started from tasks, graph nodes and region tasks get fork-join job entries and participants: `nested_for_benchmark`'s fan-out cases 1.5-2x faster at 112 threads (`narrow_nested/8` 1.03 to 0.49 ms; TBB 0.43 ms), the unbalanced scene graph on `JobRegionExecutor` 82 to 62 ms |
| Job region participants leave and rejoin | next | Idle participants return to the pool after a learned wait and come back through rejoin tokens: unbalanced scene graph on `JobRegionExecutor` 62 to 27 ms, scene graph 15% and compositing 30% faster, tree builds level |
| `ConcurrentTaskSet` work-stealing job | next | Recursive spawns from pool threads go to per-thread Chase-Lev deques with steal tokens and per-thread counts: light task-set trees 2-3x faster (large 18 to 6-9 ms; TBB 3.2 ms), idle-pool task chains 2.5-5x faster. See [the proposal](proposals/work_stealing_jobs.md) |
| A central cache of job descriptor blocks | next | Job regions and kAdaptive take one block from a lock-free cache (a line of eight tagged words per kind) instead of a page per participant thread: a 113-slot region is about 90 KB instead of 450 KB; times level. `ConcurrentTaskSet` counts moved to a page of their own (task-set trees 11-20% faster) |
| Task chains on a mostly idle pool | next | At 112 threads 4.6x faster than TBB (10K-link chain: 8.3 ms vs 38 ms); at 32 threads still 2x behind (8.9 ms vs 4.4 ms), the cost of not running a pool thread's own task next. See [the investigation](investigations/idle_pool_wake_latency.md) |
| Fork-join scheduling and thread groups | 1.6.0 | Locality rings, steal rings, wake cascade, CpuSet topology. See [three_tier_scheduling.md](architecture/three_tier_scheduling.md), and `dispenso/detail/thread_pool_wake.h` for the wake cascade |
| `for_each_n` and `parallel_for` locality on small inputs | Unreleased | Re-measured on a 112-thread Xeon: `for_each_n` now costs the same as `parallel_for` on small inputs, and `parallel_for` at 100K elements is fastest at 16 threads (0.055 ms, against OpenMP's 0.091 ms) and ahead of OpenMP and TBB from 16 threads up. The remaining question, fewer threads for tiny loops, is in [parallel algorithms](roadmap/parallel_algorithms.md) |
| Pipelines on the job region | Unreleased | Pipelines now run as one job with locality-aware hand-offs instead (`detail/pipeline_job.h`): `mixed_workload`'s pipeline frame 550 us against 814 us before and TBB's 2116 us on a 112-thread Xeon. Open items in [core scheduling](roadmap/core_scheduling.md) |
| `ConcurrentVector` `push_back` behind TBB | Unreleased | Large buckets come from a per-NUMA-node cache; ahead of TBB on serial and concurrent `push_back` and indexing on a 112-thread Xeon. See [containers](roadmap/containers.md) |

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
