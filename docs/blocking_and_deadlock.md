# Blocking, Waiting, and Deadlock {#blocking_and_deadlock}

dispenso's waits are built so that nested parallelism cannot run out of threads: a thread that
waits for a `parallel_for`, a `parallel_invoke`, a graph, a `TaskSet` or a `Future` works on the
thing it waits for, so a parallel loop inside a task inside a parallel loop completes even when
every pool thread is busy. What no scheduler can prevent is application code that blocks on
something the scheduler cannot see, any more than a mutex library can stop two threads from
locking two mutexes in opposite orders. This page lists the ways that happens, a few obvious and a
few less so, and how to avoid them.

## The rule of thumb

1. **Don't block a task on work that needs another pool thread**, except through a dispenso wait
   (`TaskSet::wait`, `Future::get`, a nested `parallel_for`, ...). Spinning on a flag, waiting on a
   condition variable, a `CompletionEvent`, a `std::future`, or a latch that another pool task
   releases all count as blocking: the scheduler cannot tell what the blocked thread waits for, so
   it cannot help.
2. **Don't count on a waiting thread running unrelated work.** A thread waiting on a
   `parallel_for`, a `parallel_invoke`, a graph or a `Future` runs only work that its wait
   already depends on: the primitive's own work, including the work of loops nested inside it.
   It would have to wait for that work anyway, so running it never causes a deadlock that simply
   blocking would not. Work the wait does not depend on (another loop's chunks, a queued task)
   could, so it is left to other threads. `TaskSet::wait` and `ConcurrentTaskSet::wait` (and
   `tryWait`) are the exception today: a set's tasks can sit in the pool's shared queues, where
   the waiter cannot tell them from other work, so while the set has tasks left these waits may
   also run unrelated queued pool work. They stop as soon as their own set's work is done. Don't
   rely on either behaviour; it may change. If an unrelated task they run blocks on something
   that waits for the waiting thread's caller, the two deadlock: see the service-task case
   below.

## Obvious ways to deadlock

- **Cyclic waits.** Future A's function waits on future B while B's waits on A, or two tasks wait
  on each other's task sets. As with a cyclic lock order, no scheduler can resolve this.
- **Holding a lock while waiting.** A task holds a mutex and then waits on a task set (or a
  `parallel_for`) whose tasks need the same mutex. Release locks before waiting, or don't take
  them in the parallel work.
- **Waiting on your own primitive from inside it.** A `parallel_for` scheduled into a task set
  whose body waits on that same task set waits for itself to finish, like recursively locking a
  non-recursive mutex.

## Less obvious ways

- **A latch, flag or condition variable released by another pool task.** A loop body that
  schedules a task and then spins until the task has run works while some pool thread is free to
  run the task, and deadlocks when none is: when every thread is blocked the same way, or when the
  pool has a single thread. Express the dependency through dispenso instead (wait on the task set
  or future the work belongs to, or use `Future::then`, `when_all`, or a `Graph`), or do the work
  inline.
- **Long-running service tasks.** A task that loops until the program tells it to stop (a
  background poller, a producer feeding a queue) occupies a pool thread for as long as it runs,
  and a thread waiting in a wait that runs other queued work may pick it up and not return until
  the loop stops. If the stop comes only after that wait returns, it never does. Run service loops
  on their own `std::thread` or a separate `ThreadPool`, or make them short tasks that reschedule
  themselves.
- **The machine decides the pool's size.** `globalThreadPool()` has one thread fewer than the CPUs
  the process may run on, which is a single thread on a 2-CPU container or CI VM. Code that blocks
  a task on another task "works" on a 32-core workstation and hangs there. Test with small pools,
  e.g. `ThreadPool pool(1)`, or run tests pinned to two CPUs (`taskset -c 0,1` on Linux).
- **Timed tasks run on a pool.** A `TimedTask`'s function is scheduled on the pool you give it, so
  it cannot run while every thread of that pool is blocked, and a task that waits for a timed task
  to fire is blocking on pool work.
- **Plain blocking waits take a thread out of the pool.** A pool thread blocked on a mutex, a
  condition variable, a `CompletionEvent`, a `std::future`, I/O or a sleep runs nothing else until
  it wakes. A few are fine; if many tasks block at once, use a pool sized for them, or a separate
  pool for the blocking work.
