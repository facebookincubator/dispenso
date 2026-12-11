# Fork-join jobs and job descriptors

Internal design notes: how dispenso's algorithms run as fork-join jobs on a `ThreadPool`, what a
job descriptor (JD) is, and how to write a new one. Everything here is in `detail::` and may change
in any release; none of it is a public extension point.

**Status:** current as of the 1.7 stack (2026-12). Planned changes are in the roadmap's descriptor
toolkit ([parallel algorithms](../roadmap/parallel_algorithms.md)) and fork-join items
([core scheduling](../roadmap/core_scheduling.md)).

## Why jobs

Before 1.7, a blocking `parallel_for` packaged one task per thread and pushed each through the
pool's queues: N allocations, N pushes, N pops, and a wake per sleeper. A fork-join job publishes
the loop once. Each participating thread reads one shared description, claims units of work from
it, runs them, and reports completion; the caller waits for the last one. The work is never queued,
so there is nothing to allocate or pop per thread, and an idle worker finds a job by polling a few
lines it already has in cache.

## Vocabulary

| Term | Meaning |
|------|---------|
| **Job** | One fork-join run: a descriptor plus a slot count, published in a job entry. |
| **Job entry** (`JobEntry`, `kJobEntries` = 8) | A place in the pool where one job is published. Up to 8 jobs can be open on a pool at once. |
| **Slot** | A job's unit of work, numbered `[0, numSlots)`. Each slot runs exactly once. For static `parallel_for` a slot is one thread's chunk; for kAdaptive it is one stripe owner's turn; for a region it is a participant. |
| **Owner** | Under `kOwned`, the thread a range of slots belongs to: pool thread *i* owns range *i*, the caller owns `callerOwner`. |
| **Job descriptor (JD)** | The struct deriving from `JobDescriptor` that tells participants what a slot does. |
| **Participant** | Any thread running a job's slots: the caller, pool workers, waiters that help. |

## The primitive

```cpp
struct JobDescriptor {
  void (*run)(JobDescriptor& job, size_t slot, size_t numSlots);
};

// detail::ForkJoinAccess (thread_pool.h), forwarding to ThreadPool::tryForkJoin:
static bool runJob(ThreadPool& pool, JobDescriptor& job, size_t numSlots, size_t numOwners,
                   size_t callerOwner, JobOwnership ownership = JobOwnership::kOwned,
                   void (*waitHelp)(JobDescriptor&) = nullptr);
```

`runJob` runs `job.run(job, slot, numSlots)` exactly once for every slot and returns once all have
finished, rethrowing the first exception a slot threw. It returns **false without running
anything** when every job entry is busy or the arguments are out of range (`numSlots < 2`, more
than `ForkJoinTree::kMaxSlots`, `numOwners` of 0 or above `numSlots`, `callerOwner >= numOwners`).
The caller must then dispatch another way. Every algorithm has such a fallback (usually its
pre-1.7 task path).

`FunctionJob` and `ForkJoinAccess::tryForkJoin(pool, ..., run, ctx)` wrap a plain function and
context for callers that keep their own state.

### Why a function pointer, not virtual

The descriptor is one function pointer at offset 0, read by every participant from a line it has
just loaded anyway; a virtual call would add a dependent load of a vtable that may be cold in a
thief's cache. Descriptors are also placement-constructed in reused blocks (job scratch, the JD
cache) and destroyed by their owner, never deleted through the base, and they live in templates
instantiated in user modules (no per-module vtables or RTTI). `RegionTask` uses the same style
(`body`/`destroy` pointers). The speed difference against `virtual` is small; layout control and
reuse are the main reasons.

## How a job runs

### Publishing

`tryForkJoin` picks a free entry with a CAS on its `busy` flag. **Entry 0** takes jobs from callers
outside the pool and the first job of a burst, and sets the warm-window pace (below). **Entries
1-7** open only while entry 0 is busy (loops started from pool tasks, graph nodes, region tasks,
or concurrent callers); since their owners may well be busy, `kOwned` is forced to `kShared` there.
Eight entries made `nested_for_benchmark`'s fan-out 1.5-2x faster at 112 threads than four did;
sixteen added nothing.

Each entry carries a generation `gen` whose parity says whether a job is open (odd = open). The
description fields (descriptor pointer, slot and owner counts, ownership) are stored only when they
change, and readers take a seqlock-style snapshot: read `gen`, read the fields, re-read `gen`. A
worker that polls a job it already knows therefore reads lines that stay shared in its cache.

The fork-join state every idle worker polls lives in isolation blocks of its own (`fjBlock_`), so a
hot line of someone else's (a counter next to a pool on the stack) cannot be dragged into every
polling core by the L2 streaming prefetcher.

### Claiming slots: the mailbox tree

`detail/fork_join_tree.h`. Each slot has a **claim** line and a **done** mailbox. Slots are grouped
by `kFanout` = 8; a group's done mailboxes roll up into a parent node, and so on, so completion is
detected by a few CAS operations up a tree instead of one counter every participant hammers
(credit: citor's mailbox completion; see the CHANGELOG). Mailboxes carry 56-bit generation tags,
so a reused tree needs no reset between jobs. A group's leader stamps its parent mailbox by CAS
once the group is complete. Opening a job never touches the tree: words tagged with an older
generation read as unclaimed. Tree storage only grows, and is reserved before a job is published.

### Ownership modes (`JobOwnership`, `job_descriptor.h`)

- **`kOwned`**: slots are split into `numOwners` contiguous ranges. Owners run their own range
  first. A participant takes another owner's slot only once that owner is **parked** (at once) or
  the job is **late**: the steal grace, `kStealGraceNs` = 4 us from the job's start. Taking a slot
  whose owner is about to claim it only serializes the work on the taker. This is what keeps a
  static `parallel_for`'s chunk-to-thread mapping stable (cache reuse across calls).
- **`kShared`**: any participant takes any unclaimed slot at once (work-stealing). For jobs opened
  while pool threads may be busy elsewhere.
- **`kSharedNoHelpers`**: as `kShared`, but a thread waiting on its *own* fork-join job never helps
  with this one. For jobs whose slots run until the whole job is done (a region): a helper would
  stay inside that job on top of its waiting frame, and if completing the job needs that frame to
  continue, neither finishes.

Pool threads at or beyond `numOwners` do not take part.

### Waking participants

Opening a job wakes sleeping workers by a cascade: the opener wakes a few, each of those wakes a
few more, tracked by epochs so a thread is not woken twice for one job. Workers stay **warm**
(spin instead of parking) for jobs on entry 0 that arrive at most `kMaxWarmGapNs` apart and run at
most `kMaxWarmLenNs` (both 300 us), and only when jobs come at least as close together as they are
long. The warm window is `2*gapAvg + lenAvg`, from quarter-weight moving averages of the gap
between jobs and their length, with 1/8 hysteresis (`movingAverage`, `warmWindowChanged` in
`thread_pool.cpp`). Then spinning costs at most about three times the job's own CPU, and a wake
(tens of us) is a real part of each job; for long jobs spinning would only slow SMT siblings.

Task-side wakes (`claimAndWakeOne`, the wake chain, searching threads) are separate; see
[wake tuning](wake_tuning.md) and [task queue tiers](three_tier_scheduling.md).

### Waiting, nesting and helping

A participant running a slot records the running job (`g_runningJob`); a job opened from inside a
slot records that job as its parent (`opensUnder`), so jobs form a chain. While every remaining
slot of its job runs elsewhere, the caller does not run arbitrary pool work (a task run on top of
the waiting frame could need that frame to continue, and deadlock). It runs only work its job
depends on:

- **`helpDependentJobs`** (the waiter rule): unclaimed slots of jobs opened under its own job,
  directly or further down the chain.
- **`waitHelp(job)`**: for `kSharedNoHelpers` jobs, called once if given, for the job's own work
  beyond its slots (a region's tasks, `RegionJob::waitAsCaller`).

Region participants also help other open jobs through `helpOpenJobs`.

### Exceptions and cancellation

The first exception a slot throws is kept on the entry (`failed`, `exception`, present even
without exceptions so the layout does not depend on the mode); later ones are dropped, and the
first is rethrown by `runJob` once every slot has finished. Loops run each slot "as one of the task
set's tasks" (`ForkJoinAccess::runAsTask`), so cancellation, parent-set cascade and exception
capture behave as they did on the task path.

## Where descriptors live

A descriptor must outlive the job and must not share a 4 KB block with hot data: every participant
reads it, and the L2 streamer drags whole neighbourhoods between cores. Two places:

- **Job scratch** (`job_scratch.h`, `ScratchObject<T>`): per-thread isolation blocks handed out in
  LIFO order. A caller waiting on its job may start a nested job on the same thread, which takes the
  next region. Steady-size jobs allocate nothing after the first. Used for static `parallel_for` and
  `for_each` descriptors. Keep a job's read-mostly descriptor and its written state in **separate**
  regions: a descriptor placed right behind kAdaptive's stripes ran 1.7x slower at 128 threads.
- **The JD cache** (`jd_cache.h`, `jdAcquire`/`jdRelease`, `JdKind`): a process-wide cache, per kind
  one line of tagged words (block address | capacity class), claimed and returned by CAS, freed
  when full. For jobs with large written state: regions (`kRegion`), kAdaptive (`kAdaptive`), and
  `ConcurrentTaskSet`'s work-stealing job (`kTaskSet`). A reused block is already laid out
  (`JdBlock::fresh` says when it is not).

Under `DISPENSO_NO_REGION_ISOLATION` both use interference-size units instead of isolation blocks.

## The descriptors today

| Descriptor | File | Slots | Ownership | Memory | Notes |
|------------|------|-------|-----------|--------|-------|
| Static `parallel_for` `Job` | `detail/par_for_static.h` | one chunk per thread | `kOwned` | job scratch | One cache line when stateless (static_assert). Body copied per chunk (`JobBodyCopy`). |
| `for_each` / `for_each_n` `Job` | `for_each.h` | one per thread | `kOwned` | job scratch | |
| kAdaptive `AdaptDesc` / `AdaptJob` | `detail/par_for_adapt.h` | one per stripe owner | `kOwned` | JD cache | Stripes claimed by `fetch_add`, time-sized claims (5 us quantum), steals by van der Corput probes over `AdaptTopology`. Explicit-chunk blocking loops use it with the chunk as unit. |
| `RegionJob` | `detail/job_region.h` | one per thread + caller | `kSharedNoHelpers` | JD cache | Chase-Lev deques per participant, `jobSpawn`, leave/rejoin tokens; `waitHelp` = `waitAsCaller`. Behind waiting `parallel_invoke` and `JobRegionExecutor`. |

Two more use descriptor-cache blocks and the same layout rules but are **not** fork-join jobs
(they recruit through tokens or bulk tasks instead of a job entry): `ConcurrentTaskSet`'s
work-stealing job (`detail/ws_job.h`; `TaskSet` uses one pool-wide shared job) and the pipeline job
(`detail/pipeline_job.h`).

## Writing a new descriptor

A checklist, in the order the questions come up. The reduce job sketched in the roadmap
("`reduce` as a fork-join job" in [parallel algorithms](../roadmap/parallel_algorithms.md)) is a good worked
example to follow.

1. **Is it index-space work?** Fork-join jobs suit work whose units are known when the job opens
   (loops, reductions, scans). Dynamic trees and graphs belong on regions or the task path.
2. **Choose the slot.** A slot should be big enough that claiming it is noise (a chunk, a stripe
   owner's turn), and `numSlots` usually the participant count. Finer balancing belongs inside the
   slot (kAdaptive's stripes), not in more slots.
3. **Choose ownership.** `kOwned` when a stable unit-to-thread mapping matters (data reuse across
   calls); `kShared` when units are interchangeable or owners are likely busy;
   `kSharedNoHelpers` only if slots run until the whole job ends.
4. **Lay out the descriptor.**
   - Derive from `JobDescriptor`; `run` is a static function that `static_cast`s back.
   - Read-mostly description in one or two lines, written once before `runJob`, never after.
   - Written state (cursors, partial results) on lines of its own, interference-aligned
     (bare `alignas(kDestructiveInterferenceSize)` on members, the macros on types), and in a
     separate region from the descriptor. Keep what is *claimed* and what is *retired* on separate
     lines, as the mailbox tree does.
   - Nothing that points into the caller's stack except what the caller keeps alive until
     `runJob` returns.
   - Small: job scratch (`ScratchObject`). Large or per-participant state: a new `JdKind`.
5. **Call the body through one site.** Use `detail::runBody` (`par_for_body.h`) or the equivalent
   single out-of-line call. A second call site for a user body, or an inlined second copy of the
   scheduler, de-inlines bodies (+18-80% measured). Never take the body's address in a way that
   lets it escape: hardened libc++ loops went scalar (FreeBSD 4x).
6. **Copy bodies like the task path did.** Use `JobBodyCopy`/`JobBodyLock` so a non-trivially
   copyable body is copied under the job's lock, one copy at a time.
7. **Run slots as the task set's tasks** (`ForkJoinAccess::runAsTask`) so cancellation and
   exceptions keep their task-set semantics.
8. **Write the fallback** for `runJob` returning false (all entries busy, one-thread pool,
   arguments out of range). Today each algorithm has its own; the roadmap's descriptor toolkit
   ("one path per algorithm") would replace them with one generic adapter.
9. **Handle exceptions without cost when nothing throws.** Let slots throw; the pool keeps the
   first. Rollback or cleanup on the hot path must be free when no exception is thrown.
10. **Test to the API.** Assert only what the algorithm guarantees; use what you know of the
    implementation to choose stressful inputs (more slots than threads, nested jobs, every entry
    busy, throwing bodies, pools resized between calls, back-to-back jobs past the warm window).
11. **Benchmark.** A/B against the previous path and TBB on socket 1 of the Xeon, ABBA order,
    per-case noise about 10%, suite geomean over 2% matters; include `nested_for` and
    `mixed_workload`, and long bodies (a lost wake hides behind short ones).

## Pitfalls we have hit

- **Lost participants behind short bodies.** A fork-join lost wake showed only with bodies longer
  than the warm window; count participants per call.
- **Page neighbours.** Hot data on a page with polled scheduler state cost up to 3x at 112 threads.
- **Deadlock by helping.** Running unrelated work while waiting (futures, regions, task sets) hung
  trees of futures; help only dependent jobs.
- **Body escape and de-inlining** (items 5-6 above).
- **Stale tree state.** Mailboxes rely on generation tags; never reset by zeroing while another
  job could read them.

## Related reading

- `dispenso/detail/job_descriptor.h`, `fork_join_tree.h`, `job_scratch.h`, `jd_cache.h`,
  `isolated_memory.h`
- `ThreadPool::tryForkJoin` and `forkJoinParticipate` in `dispenso/thread_pool.cpp`
- [Work-stealing jobs](../proposals/work_stealing_jobs.md) (task sets and regions)
- [Scheduling references](scheduling_references.md) (the publications behind this design)
- Roadmap: descriptor toolkit and reduce job ([parallel algorithms](../roadmap/parallel_algorithms.md)),
  fork-join items ([core scheduling](../roadmap/core_scheduling.md))
