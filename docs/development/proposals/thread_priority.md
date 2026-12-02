# Thread priority

Status: not built. In 1.7 `setCurrentThreadPriority()` and `getCurrentThreadPriority()` are
deprecated and keep working through 1.x, with the bugs listed under Current state fixed and
`ThreadPriority` unchanged. This proposal is the replacement, meant for the release after 1.7.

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

## Design criteria

- **Per thread, always.** No call changes any thread but the caller, on any platform.
- **Say what was applied.** The result names the level the thread is at and, if it is not the one
  asked for, why (permission, unsupported).
- **Absolute and repeatable.** Asking twice is asking once. Every level can be asked for from any
  other, and where the OS will not allow the move (Linux demotion without privilege) the call says
  so and leaves the thread as it was.
- **Real-time is a separate, explicit opt-in**, with the period and budget it needs, scoped, and
  restored when the scope ends.
- **No privilege for the common cases.** Background, low, normal and the best available interactive
  level work for an ordinary process on every platform.
- **Testable.** Each level has an observable property that a unit test can check on a loaded machine
  without flaking (see Testing).

## Design

### Levels

```cpp
enum class ThreadPriority { kBackground, kLow, kNormal, kHigh };

struct PriorityResult {
  ThreadPriority applied;  // the level the thread is at now
  enum Reason { kOk, kNoPermission, kUnsupported } reason;  // why applied != requested
  explicit operator bool() const { return reason == kOk; }
};

PriorityResult setThreadPriority(ThreadPriority prio);  // the calling thread only
ThreadPriority threadPriority();  // from the OS where it can be read, else the last result
```

| | Linux | macOS | Windows | FreeBSD |
|---|---|---|---|---|
| `kBackground` | `SCHED_IDLE` | QoS background | `THREAD_MODE_BACKGROUND_BEGIN` (also lowers I/O and memory priority) | `RTP_PRIO_IDLE` if permitted, else nice 19 |
| `kLow` | nice 10 | QoS utility | `BELOW_NORMAL` | nice 10 |
| `kNormal` | `SCHED_OTHER`, nice 0 | QoS default | `NORMAL`, leave background mode | nice 0 |
| `kHigh` | nice -10 if permitted, else `kNoPermission` | QoS user-interactive | `HIGHEST` (thread only) | nice -10 if permitted |

Names change (`setThreadPriority` rather than `setCurrentThreadPriority`) so the old functions
can stay, deprecated, beside the new ones until 2.0. Whether `kRealtime` stays in the enum as an
alias that the new function refuses, or the enum gets a new name, is open; `TimedTaskScheduler`
takes `ThreadPriority` today.

nice -10 rather than -20 for Linux `kHigh`: enough to put the thread ahead of nice-0 threads in
EEVDF, without displacing system daemons that run at negative nice values. To measure.

### Scopes

```cpp
class ScopedThreadPriority {  // restores the previous level when it ends, where the OS allows
 public:
  explicit ScopedThreadPriority(ThreadPriority prio);
  ~ScopedThreadPriority();
  const PriorityResult& result() const;
  bool willRestore() const;  // false where the OS will not allow the way back (Linux demotion)
};
```

For work run on pool threads: a task that needs a level for its duration uses a scope, so the pool
thread comes back unchanged. Where restoring is impossible (an unprivileged Linux thread lowered to
`kLow`), the scope refuses up front rather than leaving the pool thread demoted: `result()` reports
`kNoPermission` and the thread is not changed.

### Real-time

```cpp
struct RealtimeParams {
  std::chrono::nanoseconds period;       // e.g. 2.7 ms: a 128-sample buffer at 48 kHz
  std::chrono::nanoseconds computation;  // the work per period
  std::chrono::nanoseconds constraint;   // the deadline within the period (<= period)
};

class RealtimeScope {
 public:
  explicit RealtimeScope(const RealtimeParams& params);
  ~RealtimeScope();  // the thread returns to the level it had
  bool granted() const;
  PriorityResult fallback() const;  // what the thread got instead when not granted (kHigh or less)
};
```

| | Granted with | Needs | Fallback |
|---|---|---|---|
| Linux | `SCHED_DEADLINE` with the params, else `SCHED_FIFO` at a moderate priority (configurable, default about 50) | `CAP_SYS_NICE`, or `RLIMIT_RTPRIO` for FIFO | `kHigh` |
| macOS | time-constraint policy with the params, preemptible; audio code can also join an `os_workgroup` | nothing | QoS user-interactive |
| Windows | MMCSS `AvSetMmThreadCharacteristics("Pro Audio")`, priority from the params | nothing (the MMCSS service, on by default) | `TIME_CRITICAL` (thread only) |
| FreeBSD | `RTP_PRIO_REALTIME` | privilege | `kHigh` |

Never the Windows realtime priority class: it is process-wide and can starve input and the OS's own
threads. MMCSS gives a thread a real-time priority with a budget (by default 80% of each 10 ms; the
rest is reserved for other work by `SystemResponsiveness`), after which it is demoted for the rest of
the period, so a runaway thread cannot take the machine. That throttling also means a thread that
never sleeps is the wrong use of it, as of every option in this table. `avrt.dll` is loaded at run
time so that linking dispenso does not require `avrt.lib`.

### Library users of priority

- `TimedTaskScheduler`: its thread wants `kHigh` (what `detail::raiseTimerThreadPriority()`
  approximates today for `kNormal`), and a `RealtimeScope` when asked for real-time, with its tick
  as the period. Its constructor keeps taking a level; real-time becomes a separate option.
- `ThreadPool`: an option for the level of its threads (a background pool for prefetching or
  compression is the common request), set by each thread when it starts. Not part of the first
  step.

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
anti-starvation boost (not confirmed). That test is in `tests/priority_test.cpp` as
`Priority.HigherPriorityMeetsDeadlinesUnderLoad`; it has not yet been run on Linux or macOS.

The old `PriorityGetsCycles` compared mean sleep error across levels and could not pass on Windows:
the error was 0.5-0.8 ms at every level, set by the timer tick, and the comparison was compiled
out until 1.7 (`#if !defined(DISPENSO_HAS_TSAN)`, a macro that is always defined).

The new API adds a unit test per level and platform for the property that can be read back (Linux
nice value and policy; Windows `GetThreadPriority` and the unchanged process class; macOS QoS class),
and a `RealtimeScope` test that the thread returns to its level.

## Migration

1. 1.7: old functions deprecated (`DISPENSO_DEPRECATED`, so from C++17), bugs fixed, behaviour
   otherwise unchanged.
2. Next release: `setThreadPriority`, `ScopedThreadPriority`, `RealtimeScope`.
   `TimedTaskScheduler` moves to them. The old functions stay, deprecated, on top of the new ones
   where the meaning is the same (`kLow`, `kNormal`) and as today elsewhere.
3. 2.0: old functions removed.

## Open questions

- Linux `kHigh` without privilege: is there anything? Since Linux 6.12, EEVDF takes a per-thread
  slice through `sched_setattr()` (`sched_runtime` for `SCHED_OTHER`); whether a shorter slice is
  allowed without privilege and whether it shortens wake-up latency enough to count as `kHigh` is
  to check. rtkit (D-Bus) grants real-time to desktop processes, but is out of scope for a library.
- macOS: whether to keep any precedence-policy use once QoS sets the level, and how QoS overrides
  (a high-QoS thread waiting on a low-QoS one) interact with dispenso's own waits.
- Windows: which MMCSS task, "Pro Audio" or "Audio", and whether to set the MMCSS priority from the
  params; behaviour where the MMCSS service is disabled.
- Windows `kHigh`: `HIGHEST` (10 in the normal class) or `TIME_CRITICAL` (15). `HIGHEST` is enough
  above normal threads at 8 for the test above; `TIME_CRITICAL` is the top of the non-real-time
  range and competes with the system's own threads at 15.
- The `kLow` bursts on Windows under load: confirm the anti-starvation boost and whether
  `SetThreadPriorityBoost` is supposed to cover it.
- Android: thread priorities through `setpriority` as on Linux, but the framework's own thread
  priorities and cgroups (`SCHED_FIFO` is not available to apps). Unexamined.

## References

- Linux: `sched(7)`, `pthreads(7)` (nice values are per-thread), `setpriority(2)`, `getrlimit(2)`
  (`RLIMIT_NICE`, `RLIMIT_RTPRIO`), `Documentation/scheduler/sched-deadline.rst`.
- macOS: Apple, *Energy Efficiency Guide for Mac Apps*, "Prioritize Work with Quality of Service
  Classes"; `mach/thread_policy.h`; *Workgroups* (`os_workgroup`) for audio threads.
- Windows: `SetThreadPriority`, `SetPriorityClass` (the realtime class needs
  `SeIncreaseBasePriorityPrivilege`), *Multimedia Class Scheduler Service*,
  `AvSetMmThreadCharacteristicsW`, `SetThreadPriorityBoost`.
