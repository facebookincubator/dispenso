# Work-stealing jobs for task sets and regions

Status: the `ConcurrentTaskSet` part is built (2026-11-14, "Give ConcurrentTaskSet a work-stealing job for recursive spawns"): one deque per pool thread in a job descriptor block, a spawn limit of 16 waiting tasks, steal tokens armed by pushes (more while a deque holds a backlog) and by thieves that leave work behind, and per-thread pushed and finished counts. A single pass (every finished count, then every pushed count) is exact here, so the four-counter method was not needed. Measured: light task-set trees 2-3x faster (large tree 18 to 6-9 ms against TBB's 3.2 ms), idle-pool task chains 2.5-5x faster, `mixed_workload`'s trees part a few percent slower at 112 threads (open). Regions leave and rejoin too (2026-11-14, "Let idle job region participants leave and rejoin"): every slot opens as before, idle participants other than the caller leave after a learned wait (doubled when a thread is brought back into the region it left), rejoin tokens are armed on a push onto a backlog (an owner-only count) and by thieves that leave work behind, and tokens hold a small ticket so the block returns to the cache when the region closes. Unbalanced scene graph 2.3x faster, compositing 30% faster, tree builds level. Short frames still favour the task path (`mixed_workload`'s parts on the region: trees about 15% behind, 2x the CPU). Not built: finding work through a bitmap, and a leave policy that tells long heavy builds from busy frames.

## Problem

Fine-grained recursive work (a task that schedules a few tasks, each of which schedules a few
more) is where both of dispenso's task mechanisms fall short at high thread counts, in different
ways.

**`ConcurrentTaskSet` (the task path).** On the 112-thread Xeon, `tree_benchmark`'s large tree
with light work takes 17 ms through a `ConcurrentTaskSet` against TBB's 3.3-4.1 ms. Per spawn:

- every schedule and every completion does an atomic add on the set's pushed and completed counts,
  which all threads share (and which `wait()` needs);
- the inline decision ("more than N tasks outstanding in the set?") reads those counts: 55% of the
  time before the counts got a page of their own;
- the pool's work counter takes an atomic add per push and pop;
- every task is a closure through one central queue, with no last-in-first-out locality for the
  thread that spawned it.

A local inline rule, lazy binary splitting (Tzannes et al., PPoPP 2010: spawn only while the
thread's previous spawns have been taken), took the large tree to 4.0 ms together with the page
split. But on the central queue it doubled `mixed_workload`'s whole-frame time at 112 threads: with
one shared queue, "my spawns are unstarted" means the queue is busy with other work, not that mine
is unwanted. The rule needs per-thread deques.

What works on the task path: threads join on demand through the pool's wake chain, and idle
threads park in the pool loop, where they can run any work.

**Job regions (waiting `parallel_invoke`, `JobRegionExecutor`).** Per-thread Chase-Lev deques,
last-in-first-out locality, cheap task records and completion counted per parent make long builds
fast (light tree 2.2 ms, below TBB). Short frames suffer:

- every pool thread joins every region (wakes, registration, a page per region);
- idle participants keep probing the workers' deques (43% of the time in `steal` on
  `mixed_workload`'s trees part) and slow the threads that have work;
- any shared counter written on an idle/busy transition is ruinous (40% to 3x slower);
- the participant count is fixed for the region's lifetime, and demand-driven variants ramp too
  slowly for trees that start narrow (see the sweeps under "Job regions for short bursts" in
  [core_scheduling.md](../roadmap/core_scheduling.md));
- a region holds a fork-join job entry, and its idle participants can run only fork-join jobs, not other
  pool work.

## Design criteria

1. Spawns from a pool thread go to that thread's deque, last in first out, with a local inline rule
   (lazy binary splitting).
2. No per-task write to a line shared by all threads: completion counted per participant (or per
   parent), never set-wide.
3. No standing thieves: idle threads wait in the pool loop, where they can run any work, and come
   back through the wake chain.
4. Finding work reads little: no probing every deque.
5. Threads leave and rejoin as demand changes, without per-task reference counting.
6. Setup is cheap: blocks come from a cache.
7. The pool stays simple: it provides fork-join job entries, the wake chain and the pool loop; policy
   lives in the job descriptors (JDs).

## Design

### One work-stealing JD per `ConcurrentTaskSet`

A `ConcurrentTaskSet` owns a work-stealing JD for its lifetime: a block (from the JD cache) holding
one record per participant, each with a Chase-Lev deque and the participant's counts. `TaskSet`
keeps today's path (it is single-producer, often nested, and 128-byte aligned rather than paged).

- **Spawning.** A pool thread running one of the set's tasks pushes onto its record's deque, or runs
  the task inline when its previous spawns are still untaken (lazy binary splitting, on the
  thread's own line). Spawns from threads that are not participants (the set's owner outside the
  pool, say) go through the central queue as today.
- **Publishing.** The JD is published in a fork-join job entry only while it has stealable work:
  publishing is the slot's generation turning odd, so the JD unpublishes when its deques empty and
  republishes on the next push. Idle threads already poll the slots, so they find it with no new
  pool machinery.
- **No slot free.** With all 8 slots busy, spawns fall back to the central queue: correct, slower,
  rare.

### Completion without set-wide counters

Each participant counts the tasks it pushed and the tasks it finished on its own record's line.
`wait()` sums them. Tasks move between threads while it sums, so it uses Mattern's four-counter
termination detection (1987): read every participant's finished count, then every pushed count;
repeat; the set is done when both reads agree and finished equals pushed. With many participants
the sums can go up a combining tree, the same stamp-per-group structure as `ForkJoinTree`'s
mailboxes (citor's design). Tasks in a region keep counting per parent, as now.

### Leaving and rejoining

- **Leaving.** A participant with no work in the JD returns to the pool loop, where it can run
  anything. It sits at the top of its slot with no frames waiting, so leaving is safe. It leaves
  after spinning about as long as a rejoin costs (a queue hop plus a wake, tens of microseconds:
  the ski-rental rule, at most 2x the best choice; Karlin et al.), and at once if the pool has other
  work queued or other fork-join jobs open. With the pool otherwise idle it spins longer, from the
  pool's existing warm window.
- **Rejoining.** Demand becomes ordinary pool work: when the JD gets a push and nobody in it is
  searching, it puts one rejoin task on the central queue (or a locality queue near the pusher).
  A `rejoinArmed` flag allows at most one outstanding; the taker clears it and may re-arm it. The
  pool's wake chain decides who comes. Joining is dynamic: a joiner claims a free record with a
  compare-and-swap rather than a fork-join job entry.
- **Liveness without reference counts.** Blocks come from a cache and are not freed while a rejoin
  may still point at them (type-stable memory). A rejoin task carries `(block, generation)` and
  returns at once if the generation moved on or the JD is closing. One state word per block holds
  `generation | closing | participants`: joiners increment it with a compare-and-swap only if the
  generation matches and closing is clear, leavers decrement it, and closing waits for zero.
  "Generation" as in the fork-join job entries' `gen`, not `EpochWaiter`'s wake epochs.

### Finding work cheaply

A per-socket bitmap of records with work, written only when a deque goes from empty to non-empty or
back. A thief reads one line, then steals from a set bit's deque, nearest first.

### Regions on the same machinery

The job region becomes a work-stealing JD whose owner waits on it (waiting `parallel_invoke`,
`JobRegionExecutor`), with the same leave and rejoin. It then neither joins every thread nor needs
idle participants that can run only fork-join jobs.

### Block cache

The JD cache (roadmap: "A shared cache of job descriptors") serves all of these as descriptor kinds:
fork-join descriptors, work-stealing JD blocks, the pages listed under Layout. Claiming a
block is one compare-and-swap in the common case. Work-stealing blocks are not freed while a rejoin
is armed or their generation is fresh.

## Layout

Shared state written by one party and read or written by others gets a page apart from everything
else, so no writer's traffic, through the adjacent-line or streaming prefetchers, drags in lines
that others poll:

- the JD header (read-mostly: owner set, pool, cancel flag, generation): one page;
- the state word (`generation | closing | participants`) and the `rejoinArmed` flag, written on
  join, leave and rejoin: a page of their own, apart from the header;
- the per-socket work bitmaps: a page;
- the counts of threads that are not participants (outside producers, futures finishing
  elsewhere): a page.

Per-participant state (each record's deque ends and its pushed and finished counts) does not get a
page per thread: records are packed `kDestructiveInterferenceSize` apart in one block of their own,
so each owner's writes stay on its own lines (and their adjacent-line pairs) while the block stays
small (about 14 KB at 112 threads, against 448 KB for a page each). The block starts mid-page
rather than at offset 0, which every other page-aligned structure uses.

## Semantics

`ConcurrentTaskSet`'s observable behaviour stays the same, or gets stronger:

- `schedule()` may run the task inline (as now) or queue it; no ordering between tasks.
- `wait()` returns once every task scheduled before it (and every task those scheduled) has
  finished, with their effects visible; it runs tasks while it waits, as now.
- `cancel()`: tasks not yet started are skipped (now: when a thread dequeues them; with deques,
  also when stolen or popped), running tasks may poll `canceled()`; parent-to-child cancel
  cascades as now.
- Exceptions: the first is captured and rethrown by `wait()`; later ones are dropped, as now.
- Futures scheduled through the set (`async(taskSet, ...)`, `when_all`/`when_any` with a set)
  count in the set's completion exactly as other tasks do (see below).
- Destruction waits, as now.

Any change that would weaken one of these is out of scope. Candidate strengthening: cancellation
skips stealable tasks without running their closures at all.

## Futures

Today a future scheduled through a `ConcurrentTaskSet` adds to the set's completion counter when it
finishes (`completionCounter()`), on whatever thread that is. With per-participant counts: the
scheduling side counts a push on the scheduling thread's record (or the outside producers' page),
and the finishing side counts a finish on the finishing thread's record if that thread is a
participant of the set's JD, else on the outside page. Finding "my record in this JD" is one
thread-local lookup (the thread's current JD and record). `wait()`'s four-counter sum covers both,
so futures need no special case beyond counting on the right page. A future whose functor runs
inline in `get()` counts like any other inline-run task.

## To measure (each against today's path and TBB)

- Leave threshold: a constant (from the fork-join clock), the pool's warm window, and the
  ski-rental bound.
- Rejoin target: the central queue and the pusher's locality ring.
- Cases: `tree_benchmark` (task-set and region forms, small to large), `mixed_workload` (all modes,
  8 to 112 threads, with process CPU), the graph suites, `pipeline_benchmark`, `future_benchmark`,
  `simple_pool_benchmark` (single producer), `idle_pool_benchmark`.

## References

- A. Tzannes, G. Caragea, R. Barua, U. Vishkin, "Lazy binary-splitting: a run-time adaptive
  work-stealing scheduler", PPoPP 2010.
- F. Mattern, "Algorithms for distributed termination detection", Distributed Computing 2(3), 1987.
- A. Karlin, K. Li, M. Manasse, S. Owicki, "Empirical studies of competitive spinning for a
  shared-memory multiprocessor", SOSP 1991.
- M. Greenwald, D. Cheriton, "The synergy between non-blocking synchronization and operating
  system structure" (type-stable memory), OSDI 1996.
- D. Chase, Y. Lev, "Dynamic circular work-stealing deque", SPAA 2005.
- V. Shutov, citor (per-worker completion mailboxes): https://github.com/Lallapallooza/citor
