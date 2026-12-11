# Task Queue Tiers

Design document for how dispenso's ThreadPool stores queued tasks: per-thread
locality rings and the central MPMC queue. (Fork-join jobs and job regions
publish their work separately; this page covers queued tasks only.)

**Status:** Implemented. Earlier versions had a third tier, per-group steal
rings; see [Removed: steal rings](#removed-steal-rings).

## Overview

ThreadPool keeps two tiers of task storage, each suited to a different
scheduling pattern:

```
            ┌──────────────────┐  ┌──────────────────┐
            │  Locality Rings  │  │  Central Queue   │
            │  (Tier 1)        │  │  (Tier 2)        │
            ├──────────────────┤  ├──────────────────┤
            │ 16 slots/thread  │  │ unbounded        │
            │ per-thread       │  │ global shared    │
            │ fork-join affine │  │ general/overflow │
            └──────────────────┘  └──────────────────┘
                    ▲                      ▲
                    │                      │
            scheduleBulkToRings     schedule(), schedulePlaced(),
            (parallel_for)          scheduleBulkEnqueue, overflow
```

Both tiers feed into one consumer loop (`tryFindAndExecuteWork`) that each
pool thread runs.

## Tier 1: Locality Rings

Per-thread MPMC ring buffers (`MpmcRingBuffer<OnceFunction, 16>`) that
provide deterministic thread-to-chunk affinity for fork-join parallel_for.

### When used

Populated by `scheduleBulkToRings()` via the fork-join fast path in
`TaskSetBase::scheduleBulkImpl()`. Activates when:

- `count * 4 >= numPool` — enough tasks to meaningfully distribute
- `count <= numPool` — at most one task per ring (kStatic pattern)
- Not pool-recursive — no nested TaskSet
- Not overloaded — the set's outstanding tasks (`outstanding()`) `<= taskSetLoadFactor_`

### Layout

Tasks are distributed linearly: task i goes to ring i. The fast path
requires `count <= numPool`, so at most one task per ring (kStatic
pattern). kAuto (count > numPool) bypasses locality rings entirely and
uses the central queue via `scheduleBulkEnqueue`.

### Wake integration

After distribution, `wakeRange(count)` wakes exactly the threads whose
rings received work, avoiding spurious wakes on empty rings.

## Tier 2: Central Queue

Unbounded MPMC queue (`moodycamel::ConcurrentQueue<OnceFunction>`) that
handles general-purpose scheduling and overflow from the locality rings.

### When used

- `schedule()` (`scheduleImpl`): enqueue, then wake a sleeper only when
  queued work outnumbers awake threads
- `schedulePlaced()` (`scheduleImplPlaced`, used by `TaskCost::kHeavy`
  task sets and futures): enqueue, then claim a wake whenever fewer than
  `kSpinnerWakeThreshold` threads are searching for work (awake and not
  working, plus wakes still on their way), so the task starts promptly.
  Deeper backlogs ramp up through the wake chain: a thread that stops
  searching because it took a queued task wakes another if no one else is
  searching and queued work still outnumbers awake threads (after the Go
  runtime scheduler). When the backlog exceeds awake threads by two or more
  it wakes two, so a burst reaches its threads in logarithmically many hops
  instead of one futex wake latency per task.
- Ring overflow from `scheduleBulkToRings`
- `scheduleBulkEnqueue` (standard bulk path, bypasses rings entirely)

Pool threads use per-thread `ProducerToken` for better throughput.

## Consumer: tryFindAndExecuteWork

Each pool thread checks sources in an order determined by the `preferRing`
sticky hint:

```
if preferRing:
    [1] locality ring → [2] central queue
else:
    [1] central queue → [2] locality ring
```

### The preferRing sticky hint

- **Starts true** (after creation or waking from sleep)
- **Switches to false** when ring is empty but queue has work
- **Switches to true** when queue is empty but ring has work
- Persists until the opposite source produces a hit

This prevents oscillation and keeps threads checking the most productive
source first. During sustained parallel_for, threads stay ring-preferred
and never touch the contended central queue. During pipeline/futures work,
threads become queue-preferred and skip the locality ring check.

## Load Factor and Inline Decisions

Two checks gate the transition from queuing to inline execution:

| Context | Threshold | Effect |
|---------|-----------|--------|
| Pool-recursive | `numThreads * 1.5` | Aggressive inline for nested work |
| Non-recursive | `numThreads * 32` | Deep queuing for maximum parallelism |
| TaskSet-level | `numThreads * 4` | Per-TaskSet overload prevention |
| Graph executor | `numThreads * 3.0` via `poolRecursiveLoadFactor` | Less inline for graph distribution |

The `poolRecursiveLoadFactor` is a per-call parameter on
`ConcurrentTaskSet::schedule` and `ConcurrentTaskSetExecutor::operator()`,
allowing workload-specific tuning.

## Invariants

1. **Every queued task is counted.** `workRemaining_` is incremented
   before enqueueing. Decrement happens after execution (batched in the
   thread loop).
2. **No task is lost.** If try_push to a ring fails, the task falls
   through to the central queue (unbounded).
3. **Shutdown drains both tiers.** Destructor and `resizeLocked()` drain
   the central queue and all locality rings after joining.
4. **A claimed wake is for a group, not a thread.** `claimAndWakeOne()`
   takes one of a group's spare wakes (sleepers minus wakes in flight) and
   wakes one waiter of the group's futex; whichever sleeper wakes takes it
   up. No work is reserved for the woken thread. See the invariants in
   `dispenso/detail/thread_pool_wake.h`.
5. **Missed wakes are safe.** The EpochWaiter timeout provides a safety
   net — threads self-wake within `sleepLengthUs_`.

## Removed: steal rings

Until late 2026, a third tier sat between the two: per-group MPMC rings
(`MpmcRingBuffer<OnceFunction, 32>`, one per 8 threads, matching the wake
group). `scheduleImplPlaced` claimed a sleeping thread and pushed the task
onto that thread's group ring, so the task was reserved for a thread still
a futex wake and ramp-up (about 10 us) away, even when the producer or a
spinning thread was free sooner. Every link of a task chain waited for a
wake: on a 112-thread Xeon, a chain of tasks on a mostly idle pool ran
about 21x behind TBB. Queuing placed tasks centrally and treating the wake
as an extra helper made such chains 10x faster and left nothing pushing to
the steal rings, so they were removed along with their consumer checks.
