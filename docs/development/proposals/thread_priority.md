# Thread priority

Status: not built. In 1.7 `setCurrentThreadPriority()` and `getCurrentThreadPriority()` are
deprecated and keep working through 1.x, with the bugs listed under Current state fixed and
`ThreadPriority` unchanged. This proposal is the replacement: new functions in a 1.x release, the
old ones removed in 2.0. Revised 2026-12-03 after a design review (Codex): pool priority is a
worker setting with no general no-inversion promise, scopes restore the native state they changed,
real-time fallbacks are explicit, pools get a lifecycle contract, the timer's real-time dispatch
waits for a later release, and CPU share and wake latency are tested separately.

## Problem

`setCurrentThreadPriority(ThreadPriority)` puts the calling thread on one scale, `kLow`,
`kNormal`, `kHigh`, `kRealtime`, and returns whether it worked. The platforms do not offer one
scale. They offer three different things, with different permissions and different risks:

1. **CPU share** (background against foreground): under contention, get less of the CPU. Always
   allowed, never dangerous. Linux nice and `SCHED_IDLE`; macOS QoS utility and background (which
   also steer work to efficiency cores and throttle I/O); Windows thread priorities below normal
   and background mode.
2. **Wake-up latency** (interactive): when the thread becomes runnable, run it soon. Linux negative
   nice values (need `CAP_SYS_NICE` or `RLIMIT_NICE`, so most processes cannot have them); macOS QoS
   user-interactive (no privilege); Windows thread priorities above normal (no privilege).
3. **Real-time deadlines**: run every period with a guaranteed budget. Linux `SCHED_FIFO`, `SCHED_RR`
   and `SCHED_DEADLINE` (need `CAP_SYS_NICE` or `RLIMIT_RTPRIO`); macOS Mach time-constraint threads
   (take the period, computation and constraint); Windows MMCSS (a task profile such as "Pro Audio",
   no privilege) or the realtime priority class (an elevated process, and the whole process).

`kLow` is the first, `kHigh` is meant as the second, and `kRealtime` tries to be the third without
the parameters real-time scheduling needs, so each platform hard-codes a guess.

### Current state (1.7)

| | Linux | macOS | Windows | FreeBSD |
|---|---|---|---|---|
| `kLow` | nice 10 | precedence importance 20 | thread `LOWEST` | `RTP_PRIO_NORMAL` |
| `kNormal` | nice 0 | importance 37 | thread `NORMAL` | same as `kLow` |
| `kHigh` | nice -20 with `CAP_SYS_NICE`, else to `RLIMIT_NICE`'s floor, else fails | importance 63 | thread `HIGHEST`, **process class high** | same as `kLow` |
| `kRealtime` | `SCHED_FIFO` 99 | time constraint 1 ms per 10 ms, not preemptible, plus importance 63 | thread `HIGHEST`, **process class realtime** (elevated only, else fails) | `RTP_PRIO_REALTIME` 10 |

What is still wrong after the 1.7 fixes:

- **Process-wide effects.** On Windows, `kHigh` and `kRealtime` set the process priority class, so
  every thread in the process moves (dispenso's pool threads included), and nothing restores it. A
  test with two busy threads per CPU at normal priority and one thread at `kHigh` moved all of them
  from priority 8 to 13 and stalled the desktop of the 112-thread Xeon for seconds (2026-12-01).
  `kHigh` and `kRealtime` also give the thread the same priority, `HIGHEST`.
- **One-way demotion on Linux.** Lowering a thread's nice value needs the permission that `kHigh`
  needs, so without it a thread set to `kLow` can never return to `kNormal`. (1.7 reports this
  instead of pretending; before, `kNormal` was `nice(0)`, which changes nothing.) Leaving
  `SCHED_IDLE` has the same restriction.
- **`kHigh` is unavailable on most Linux machines** (the default `RLIMIT_NICE` is 0), and where it
  works it is a CPU-share change: nice -20 weighs the thread heavily under EEVDF but does not let it
  preempt as a Windows priority does. Under autogroup (`CONFIG_SCHED_AUTOGROUP`, the desktop
  default), nice values only compete within the session's group.
- **Real-time without parameters.** `SCHED_FIFO` 99 is the highest real-time priority, level with
  the kernel's watchdog and migration threads; a thread that spins there is held back only by
  real-time throttling (95% of a CPU by default). Audio stacks use 50-90 (PipeWire asks rtkit for
  88). On macOS the hard-coded 1 ms per 10 ms is right only for a thread that does about that much
  work per wake-up; one that computes longer is demoted.
- **macOS uses the old precedence policy**, not QoS classes, which is what the scheduler and Apple
  silicon's choice of performance or efficiency cores go by. `detail::raiseTimerThreadPriority()`
  already uses QoS, so the library mixes the two.
- **`bool` cannot say what happened.** Asking for `kRealtime` and getting `kHigh`, or getting nothing
  because of permissions, look the same.
- **`getCurrentThreadPriority()` is a thread-local copy** of the last successful request, not what
  the OS has.
- **No scope.** A task on a pool thread that calls `setCurrentThreadPriority()` changes that pool
  thread for good.
- **FreeBSD** distinguishes only `kRealtime` (see the comment in `priority.cpp`).

1.7 fixed, as bugs: Linux `nice()` adding instead of setting, Linux and macOS not leaving the
real-time policy for a lower level, Windows `kRealtime` reporting success while Windows granted the
high class, and `TimedTaskScheduler` retrying a refused priority on every pass of its run loop.

## Use cases

What people use thread priority for, what each needs, and what this design gives it.

| Use case | Needs | Uses |
|---|---|---|
| Real-time audio: the application's own audio thread (WASAPI event mode, ALSA, JACK) | A deadline every period, no unbounded waits | `RealtimeScope` with the buffer period |
| Audio DSP spread over worker threads (effects, mixing buses) | Workers at real-time priority with the callback's period, joined to the device's `os_workgroup` on macOS; waits inside the callback that spin within the budget instead of sleeping; scheduling that never allocates | **Not covered**: a real-time-safe pool is a separate roadmap item (see Out of scope). Until then dispenso should not be called from inside an audio callback |
| Precise timers: frame pacing, sensor polling, 1 kHz control loops | Wake on time on a loaded machine | `TimedTaskScheduler` at `kHigh`, or real-time with its tick as the period |
| Games and interactive applications: frame work urgent; asset streaming, decompression, shader compilation in the background | Two pools at different levels; the frame never waits on background work; background work on efficiency cores on Apple silicon and phones | A pool level per pool, and the rule for waits (see Waits) |
| Servers: request handling normal or high; compaction, garbage collection, logging, metrics in the background | Background levels without privilege; inside containers the cgroup's CPU weight is the real control | `kBackground` and `kLow` (no privilege anywhere); `kHigh` is refused on most Linux machines and says so |
| Desktop and battery-limited devices (indexing, thumbnails, sync; phones, VR headsets) | Less CPU share, efficiency cores, lower clocks, throttled I/O | `kBackground` with `kLowerIo`: that is what it maps to on macOS and Windows, by design |
| Batch work on a shared machine | The whole pool at low | A pool at `kLow` or `kBackground` |
| Watchdogs and heartbeats | Run even when the machine is saturated | `kHigh` on a dedicated thread |
| Low-latency networking and trading | Busy-polling threads on isolated cores, FIFO at a chosen priority | Mostly affinity (`CpuSet`); `RealtimeParams::fifoPriority` for the rest, or the thread hooks |
| "Run this task first" | Ordering within a pool's queue | **Not this API**: OS priority does not reorder dispenso's queues. Use a separate pool for urgent work; queue priorities would be their own feature |

## Design criteria

- **Per thread, always.** No call changes any thread but the caller, on any platform.
- **Say what was applied.** The result names the level the thread is at and, if it is not the one
  asked for, why (permission, unsupported), with the OS's error.
- **Absolute and repeatable.** Asking twice is asking once, and costs nothing the second time,
  as long as dispenso's record of the thread's setting is still authoritative (see Levels).
  Every level can be asked for from any other, and where the OS will not allow the move (Linux
  demotion without privilege) the call says so and leaves the thread as it was.
- **Pools first.** Most uses want a level for a pool's threads, not for one thread; the pool level
  ships with the first step, and scopes are mainly for the user's own threads.
- **A pool's level is its workers' level.** It says which threads run the pool's queued work at
  what level, not that every piece of the pool's work runs at that level: callers run work too (a
  zero-thread pool runs everything on the caller, an overloaded `schedule` runs inline, waiters
  run other queued work). dispenso does not promise that a high-level thread never waits on
  lower-level execution (see Waits).
- **Real-time is a separate, explicit opt-in**, with the period and budget it needs, scoped, and
  restored when the scope ends.
- **No privilege for the common cases.** Background, low, normal and the best available interactive
  level work for an ordinary process on every platform.
- **Escape hatches.** What the library does not cover, users can do themselves on dispenso's
  threads.
- **Testable.** Each level has an observable property that a unit test can check on a loaded machine
  without flaking (see Testing).

## Design

### Levels

```cpp
enum class ThreadLevel { kBackground, kLow, kNormal, kHigh };  // name open; not ThreadPriority

enum PriorityFlags : uint32_t { kNone = 0, kLowerIo = 1 };  // kLowerIo: I/O at the lowest class too

struct PriorityResult {
  ThreadLevel applied;   // the level the thread is at now
  enum Reason { kOk, kNoPermission, kUnsupported } reason;  // why applied != requested
  int osError;           // errno or GetLastError() when reason != kOk, else 0
  explicit operator bool() const { return reason == kOk; }
};

PriorityResult setThreadLevel(ThreadLevel level, PriorityFlags flags = kNone);  // caller only

struct ThreadLevelState {
  ThreadLevel level;
  bool other;  // set outside dispenso to something no level matches (nice -5, SCHED_BATCH, a QoS
               // class from GCD); level is then the nearest
};
ThreadLevelState threadLevel();  // read from the OS where it can be read, else the last result
```

| | Linux | macOS | Windows | FreeBSD |
|---|---|---|---|---|
| `kBackground` | `SCHED_IDLE` | QoS background | `THREAD_PRIORITY_IDLE` | `RTP_PRIO_IDLE` if permitted, else nice 19 |
| `kLow` | nice 10 | QoS utility | `BELOW_NORMAL` | nice 10 |
| `kNormal` | `SCHED_OTHER`, nice 0 | QoS default | `NORMAL` | nice 0 |
| `kHigh` | nice -10 if permitted, else `kNoPermission` | QoS user-interactive | `HIGHEST` (thread only) | nice -10 if permitted |
| with `kLowerIo` | `ioprio_set` idle class for the thread | inherent in QoS background and utility | `THREAD_MODE_BACKGROUND_BEGIN` | not supported |

A new enum and new function names, rather than `ThreadPriority` with `kRealtime` removed and
`kBackground` added: reusing the old name would change what existing calls do without a compile
error (`kHigh` on Windows from a process-wide class change to a thread-only one, and shifted
values). `ThreadPriority` stays, frozen, with the deprecated functions until 2.0;
`TimedTaskScheduler` gains a constructor taking `ThreadLevel`.

Windows background mode (`kLowerIo`) also lowers the thread's memory priority, so its pages are
trimmed first, and its I/O runs at very low priority. A background-mode thread holding a lock or a
queue slot that a normal thread needs stalls that thread badly, so it is an explicit flag, never
the default, and never applied to a pool by dispenso on its own. `THREAD_MODE_BACKGROUND_BEGIN`
fails when called twice; dispenso tracks it per thread.

On macOS `kNormal` (QoS default) is below the main thread of a GUI application, which runs at
user-interactive; that is intended, and the level names say what they are relative to.

nice -10 rather than -20 for Linux `kHigh`: enough to put the thread ahead of nice-0 threads in
EEVDF, without displacing system daemons that run at negative nice values. To measure. Under
autogroup (the desktop default), nice values compete only within the session's group.

Each call is a system call (about 1-5 us; on macOS a QoS change can also move the thread between
core types). The level dispenso last set is cached per thread, so asking for the level already set
costs nothing. The cache only knows dispenso's own changes: a native change made through an escape
hatch (a hook calling `setpriority`, `SCHED_DEADLINE`, an MMCSS registration) makes it stale.
`threadLevel()` reads the OS and refreshes the cache, and a call (name open) drops it for code that
changes the thread natively; a repeated request is skipped only while the cache is authoritative.

### Pools

```cpp
struct ThreadPoolOptions {  // ThreadPool's constructor options, extended
  std::optional<ThreadLevel> level;  // unset: threads are left as created, no system calls
  PriorityFlags flags = kNone;
  // On each pool thread, after its level is applied and before it takes work; `result` is that
  // level's PriorityResult (kOk when no level is set).
  std::function<void(size_t index, NativeThreadId self, const PriorityResult& result)> onThreadStart;
  std::function<void(size_t index)> onThreadStop;  // on each pool thread, before it exits
};
```

Each pool thread applies the level when it starts, then runs `onThreadStart`. The worker lifecycle
contract:

- **Startup.** The constructor (and a resize that adds threads) returns once every new thread has
  applied its level and returned from `onThreadStart`, so the caller's next task runs on threads
  that are set up.
- **Failure.** A level that is refused does not stop the thread: it runs at the level it got, and
  the result goes to `onThreadStart` and stays readable (`ThreadPool::levelResults()`, name open).
  A hook that throws terminates the process, as an exception escaping any thread function does; a
  hook that must fail softly catches its own.
- **No level requested.** No system calls and no change from today.
- **Resize.** New threads get the pool's current options; replaced threads run `onThreadStop`. A
  resize to the same size returns at once today, so changing a running pool's options needs its own
  call (`setOptions`, applied by each worker before its next task), not a same-size resize.
- **Native identity.** Each thread's native id (tid, `pthread_t`, or a `HANDLE` the pool owns and
  the hook must not close) is given to its own hooks, where it is valid. There is no indexed lookup
  from outside: resizes replace the threads, so such an id would need a validity window and
  Windows handle ownership rules. The global pool takes
a level through `resizeGlobalThreadPool()`'s options; the `TimedTaskScheduler` thread takes it
through its constructor. The hooks and native thread ids are the escape hatch for everything the
library does not do itself: joining an `os_workgroup`, registering thread ids with an Android
performance hint session (ADPF needs them), moving threads into a cgroup, `SCHED_DEADLINE` with the
user's own parameters, another MMCSS task, thread names. They are small and additive, and can ship
before the rest of this design.

### Waits

dispenso's waits (`TaskSet::wait`, `Future::get`, `CompletionEvent`, `Latch`) block on addresses
(futex, `WaitOnAddress`, `os_sync` and `ulock` on macOS) that name no owner, so no OS lends the
waiter's priority to the threads it waits for. macOS QoS overrides, for example, flow only through
primitives that know the owner (pthread mutexes, `os_unfair_lock`, dispatch).

The first release keeps today's wait semantics and documents where a high-level thread can depend
on lower-level execution: `TaskSet::wait` and `ConcurrentTaskSet::wait` run queued work themselves
(their own, and possibly unrelated tasks, at the waiter's level); `Future::get` runs its own future
inline if it has not started, but once another thread has claimed it, waits for that thread, at
whatever level it runs. A `kHigh` frame thread waiting on a `kBackground` pool's running future is
starved for as long as the machine stays busy; the docs say so. Any later helping or priority
donation follows a specific dependency (this future, this task set), not a general guarantee.

### Scopes

```cpp
class ScopedThreadLevel {  // restores the native state it changed, where the OS allows
 public:
  explicit ScopedThreadLevel(ThreadLevel level, PriorityFlags flags = kNone);
  ~ScopedThreadLevel();  // restore(), ignoring failure
  ScopedThreadLevel(const ScopedThreadLevel&) = delete;
  ScopedThreadLevel& operator=(const ScopedThreadLevel&) = delete;  // and not movable
  const PriorityResult& result() const;
  bool willRestore() const;  // false where the OS will not allow the way back (Linux demotion)
  PriorityResult restore();  // early, reporting failure; the destructor then does nothing
};
```

Mainly for the user's own threads. A scope saves the native state it is about to change (nice value,
scheduling policy and its parameters, I/O class, QoS class, Windows priority and background mode)
and restores exactly that, not a `ThreadLevel`: a thread at nice -5, under `SCHED_BATCH` or a GCD
QoS class matches no level, and restoring the nearest level would change it. Scopes are created and
destroyed on the same thread (Windows requires that for MMCSS teardown, and a scope's state is the
thread's) and nest last-in, first-out; destroying one out of order is a precondition violation.
Where restoring is known to be impossible (an unprivileged Linux thread lowered to `kLow`), the scope
refuses up front rather than leaving the thread demoted: `result()` reports `kNoPermission` and the
thread is not changed. Code that must handle a failed restore calls `restore()` and checks it. On a pool thread a scope leaks: a nested wait
inside it runs other callers' queued tasks at the scope's level (high or low), and every scope costs
two system calls, so short tasks should not use one. A pool at the right level is the tool there.

### Real-time

```cpp
enum RealtimeBackend : uint32_t {
  kDeadline = 1,        // Linux SCHED_DEADLINE: an admitted runtime/deadline/period reservation
  kTimeConstraint = 2,  // macOS time-constraint policy: period, computation and constraint
  kFifo = 4,            // Linux/FreeBSD fixed-priority real-time: no reservation, no budget
  kMmcss = 8,           // Windows MMCSS task profile: real-time priority, no per-thread budget
  kReservation = kDeadline | kTimeConstraint,
  kAnyRealtime = kReservation | kFifo | kMmcss,
};

struct RealtimeParams {
  std::chrono::nanoseconds period;       // e.g. 2.7 ms: a 128-sample buffer at 48 kHz
  std::chrono::nanoseconds computation;  // the work per period
  std::chrono::nanoseconds constraint;   // the deadline within the period (<= period)
  int fifoPriority = 50;                 // Linux SCHED_FIFO (when deadline is refused), FreeBSD
  const char* mmcssTask = "Pro Audio";   // Windows
  void* workgroup = nullptr;             // macOS os_workgroup_t to join, from Core Audio
  uint32_t accept = kAnyRealtime;        // backends the caller accepts; kReservation to require one
  bool fallBackToLevel = true;           // else fail rather than drop to kHigh
};

class RealtimeScope {
 public:
  explicit RealtimeScope(const RealtimeParams& params);
  ~RealtimeScope();  // the thread returns to the level it had
  RealtimeBackend granted() const;  // 0 if none
  uint32_t honored() const;  // which of period, computation, constraint the backend applies
  // Each backend tried before the granted one, with why it failed (reason and OS error).
  const std::vector<std::pair<RealtimeBackend, PriorityResult>>& attempts() const;
  PriorityResult fallback() const;  // what the thread got instead when none (kHigh or less)
};
```

The backends are not equivalent, so falling from one to another is the caller's choice, not the
library's: only `SCHED_DEADLINE` admits a reservation (runtime per period, refused if it does not
fit); the macOS time-constraint policy takes the same three numbers as scheduling hints;
`SCHED_FIFO` is fixed-priority scheduling with no reservation or budget; MMCSS applies a task
profile and a relative priority. A caller that needs a reservation sets `accept = kReservation`; one
that takes any real-time priority leaves the default. The scope reports which backend it got, which
parameters that backend honours, and why each earlier one failed.

| | Tried in order | Needs | Fallback |
|---|---|---|---|
| Linux | `SCHED_DEADLINE` with the params, then `SCHED_FIFO` at `fifoPriority` | `CAP_SYS_NICE` for deadline (no rlimit allows it); `CAP_SYS_NICE` or `RLIMIT_RTPRIO` for FIFO | `kHigh`, then `kNormal` |
| macOS | time-constraint policy with the params, preemptible; joins `workgroup` if given | nothing | QoS user-interactive |
| Windows | MMCSS `AvSetMmThreadCharacteristics(mmcssTask)`, priority from the params | nothing (the MMCSS service, on by default on client Windows; check Server) | `HIGHEST` (thread only) |
| FreeBSD | `RTP_PRIO_REALTIME` | privilege | `kHigh` |

`SCHED_DEADLINE` requires the thread to be allowed on every CPU of its scheduling domain: setting it
on a thread with restricted affinity fails, and so does restricting a deadline thread's affinity. It
suits the timed-task thread, not NUMA-pinned pool threads; the FIFO fallback covers those.

On macOS QoS cannot be set while a thread is under the time-constraint policy or in a workgroup, so
the scope's destructor leaves the workgroup and restores the standard policy before the QoS class.
A library cannot make the right workgroup itself (Core Audio supplies the device's), hence the
parameter.

Never the Windows realtime priority class: it is process-wide and can starve input and the OS's own
threads. MMCSS raises a thread to a real-time priority under a task profile; `SystemResponsiveness`
reserves a share of CPU time (by default 20%) for lower-priority work, during which MMCSS threads are
demoted, so a runaway thread cannot take the machine. That is a system-wide reservation for other
work, not a per-thread budget: MMCSS does not grant the requested computation time per period. A
thread that never sleeps is the wrong use of it, as of every option in this table. `avrt.dll` is loaded at run
time so that linking dispenso does not require `avrt.lib`.

### Library users of priority

- `TimedTaskScheduler`: its thread wants `kHigh` (what `detail::raiseTimerThreadPriority()`
  approximates today for `kNormal`), and its constructor takes a `ThreadLevel`, best effort. Not
  real-time in the first release: the scheduler serves timers with different periods and arbitrary
  deadlines, so there is no single period to reserve; it takes its queue's mutex and can run a
  callback inline, so the thread's priority says little about when each callback finishes. A
  real-time timer needs a dispatcher with an explicit budget and a bounded dispatch path, designed
  on its own.
- `ThreadPool`: the pool level and hooks above, in the first step.

### Out of scope

- **A real-time-safe pool** for audio DSP across workers: real-time workers with the callback's
  period and workgroup, waits that spin within the budget, and a schedule path that never
  allocates. More than a priority API; a roadmap item of its own. Until it exists, the docs say not
  to call dispenso from inside an audio callback.
- **Queue priorities** ("run this task first"): OS priority does not reorder dispenso's queues.
- **Real-time timer dispatch** (see Library users of priority): a later design.
- **System services**: rtkit (D-Bus real-time grants on Linux desktops), cgroup management, Android
  ADPF sessions. The thread hooks let users do these.

## Testing

What a level buys, under contention, is how soon a thread runs once it becomes runnable. The test
mimics an audio callback: a driver thread at `kHigh` ticks every 3 ms on a high-resolution timer and
signals one worker per level; each worker must start, and do 200 us of work, before the next tick;
two busy threads are pinned to every CPU at normal priority. Delay is measured from the signal, so
timer granularity (0.5 ms on Windows, even for high-resolution timers) drops out. Assertions are on
missed deadlines, which separate by orders of magnitude, not on mean sleep error, which differs by a
few percent. On the 112-thread Xeon (Windows 11, 2026-12-01), over nine runs: `kHigh` met 400 of 400
deadlines every time with a 99th-percentile delay of 14-31 us; `kNormal` missed 40-96% with 3-48 ms;
`kLow` was starved, except that it ran in bursts (exactly 149 ticks) in some runs, probably Windows'
anti-starvation boost (not confirmed). On the same machine under Linux as an ordinary user
(2026-12-02, two runs) `kHigh` and `kRealtime` were refused and the test skips; `kLow` missed
262-266 of 400 deadlines (p99 6.9 ms) and `kNormal` 104-150 (p99 1.9-2.9 ms), level with the busy
threads. On a GitHub-hosted Windows VM it passed; on a hosted macOS VM (2026-12-02) every level,
real-time included, missed 54-69% of deadlines: the VM gives the guest no real CPUs to prioritize.
The test (`Priority.HigherPriorityMeetsDeadlinesUnderLoad`) was written for 1.7 and removed before
release, since it tested the deprecated functions and showed nothing on hosted CI; the
replacement's tests start from its design, run on real hardware, and on CI only report.

The old `PriorityGetsCycles` compared mean sleep error across levels and could not pass on Windows:
the error was 0.5-0.8 ms at every level, set by the timer tick, and the comparison was compiled
out until 1.7 (`#if !defined(DISPENSO_HAS_TSAN)`, a macro that is always defined).

Wake latency is one of two things a level buys; the other is CPU share under sustained contention,
which the deadline test does not measure (and which is all a Linux nice value changes). The
replacement tests them separately:

- **CI, deterministic contracts:** a unit test per level and platform for the native state that can
  be read back (Linux nice value, policy and I/O class; Windows `GetThreadPriority` and the
  unchanged process class; macOS QoS class); partial failures reported as such; scopes restoring the
  exact native state, nested, and refusing when they could not; pool threads at the pool's level
  with hooks run once per thread, across resizes; real-time scopes reporting what they got.
- **Real hardware, benchmarks:** wake latency (the deadline test above: misses and tail delay) and
  CPU share (threads at each level and at normal spinning on every CPU for seconds; each level's
  share of CPU time), plus the process CPU each level costs. On CI they only report.

## Migration

1. 1.7: old functions deprecated (`DISPENSO_DEPRECATED`, so from C++17), bugs fixed, behaviour
   otherwise unchanged.
2. A 1.x release: the thread hooks and worker lifecycle first, then the opt-in per-worker pool
   level; `setThreadLevel`, `ScopedThreadLevel` and `RealtimeScope` once the scope and real-time
   questions (native restore, accepted backends) are settled. `TimedTaskScheduler` moves to them. The old
   functions stay, deprecated, as they are.
3. 2.0: old functions and `ThreadPriority` removed.

## Open questions

- Linux `kHigh` without privilege: is there anything? Since Linux 6.12, EEVDF takes a per-thread
  slice through `sched_setattr()` (`sched_runtime` for `SCHED_OTHER`); whether a shorter slice is
  allowed without privilege and whether it shortens wake-up latency enough to count as `kHigh` is
  to check.
- Priority donation or targeted helping for `Future::get` on a running future in a lower-level
  pool (see Waits); the first release documents it.
- macOS: whether to keep any precedence-policy use once QoS sets the level.
- Windows: whether to set the MMCSS priority from the params; MMCSS on Windows Server.
- The `kLow` bursts on Windows under load: confirm the anti-starvation boost and whether
  `SetThreadPriorityBoost` is supposed to cover it.
- Android: apps commonly raise audio threads to negative nice values, and the default `RLIMIT_NICE`
  for apps may allow it (to check on the Pixel); `SCHED_FIFO` is not available to apps, and ADPF
  performance hints are the route to latency. Unexamined beyond that.
- The enum's name.

## References

- Linux: `sched(7)`, `pthreads(7)` (nice values are per-thread), `setpriority(2)`, `getrlimit(2)`
  (`RLIMIT_NICE`, `RLIMIT_RTPRIO`), `Documentation/scheduler/sched-deadline.rst`.
- macOS: Apple, *Energy Efficiency Guide for Mac Apps*, "Prioritize Work with Quality of Service
  Classes"; `mach/thread_policy.h`; *Workgroups* (`os_workgroup`) for audio threads.
- Windows: `SetThreadPriority`, `SetPriorityClass` (the realtime class needs
  `SeIncreaseBasePriorityPrivilege`), *Multimedia Class Scheduler Service*,
  `AvSetMmThreadCharacteristicsW`, `SetThreadPriorityBoost`.
