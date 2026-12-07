# Scheduling references

Publications and projects whose ideas dispenso's scheduling uses or has tried. Code that
implements an idea cites the entry here (by its short name) in a comment, and the CHANGELOG
credits the work when a change that uses it ships. Keep entries short: what we took, where it
lives, and its status (**adopted**, **in progress**, **tried / rejected**, **considered**).

## Work-stealing deques

- **Chase–Lev deque.** D. Chase, Y. Lev. *Dynamic Circular Work-Stealing Deque.* SPAA 2005.
  N. M. Lê, A. Pop, A. Cohen, F. Zappa Nardelli. *Correct and Efficient Work-Stealing for Weak
  Memory Models.* PPoPP 2013.
  Took: the bounded deque in `dispenso/chase_lev_deque.h` (cites both), with Lê et al.'s memory
  orders. Status: **adopted** (public utility; job regions; `ConcurrentTaskSet`'s work-stealing
  job, `dispenso/detail/ws_job.h`).

- **Work-first scheduling (Cilk-5).** M. Frigo, C. E. Leiserson, K. H. Randall. *The Implementation
  of the Cilk-5 Multithreaded Language.* PLDI 1998. Took: a worker pushes its spawns onto its own
  deque and runs them itself, newest first, while thieves take the oldest (biggest) from the other
  end; in `ConcurrentTaskSet`'s work-stealing job a task runs its thread's pushes when its body
  returns. Status: **adopted**.

- **crossbeam-deque.** The Rust work-stealing deque (crossbeam-rs/crossbeam,
  `crossbeam-deque`). Took: on x86, the owner's pop uses a locked swap on `bottom` as its full
  barrier instead of a store and `mfence` (`ChaseLevDeque::try_pop`). Status: **adopted**.

- **Non-blocking work stealing under multiprogramming.** N. S. Arora, R. D. Blumofe, C. G. Plaxton.
  *Thread Scheduling for Multiprogrammed Multiprocessors.* SPAA 1998.
  Took: the reason the job region steals passively from Chase-Lev deques. Work stealing stays
  efficient when the OS deschedules workers only if a thief can take work without its victim's
  help; designs where the owner hands work over strand it while the owner is off the CPU (we
  measured 3-8 ms stalls at 112 threads). Status: **adopted** (job region).

- **Private deques.** U. A. Acar, A. Charguéraud, M. Rainey. *Scheduling Parallel Programs by Work
  Stealing with Private Deques.* PPoPP 2013.
  <https://www.chargueraud.org/research/2013/ppopp/full.pdf> (implemented in PASL).
  Took: owner-only deques and receiver-initiated stealing (a thief posts a request, the owner
  answers at polling points). Status: **tried / rejected** for the job region: fast while every
  owner runs, but a descheduled owner strands its queued work (see Arora et al.).

- **Split deques (Lace).** T. van Dijk, J. van de Pol. *Lace: Non-blocking Split Deque for
  Work-Stealing.* MuCoCoS 2014, <https://trolando.github.io/lace/design.html>.
  Took: a shared part of the deque thieves take from without the owner. Status: **tried /
  rejected**: one to eight "offer cells" on top of private deques did not close the stalls, since
  the owner must still run to refill them.

- **Steal-half.** D. Hendler, N. Shavit. *Non-blocking Steal-Half Work Queues.* PODC 2002 (also
  Go's and Tokio's run queues). Took: answering a steal with a share of the victim's tasks.
  Status: **tried / rejected** for trees: the oldest task already holds about half its owner's
  work, so more tasks by count added only small ones (no measurable gain).

- **Fence-free work stealing on bounded TSO.** A. Morrison, Y. Afek. ASPLOS 2014,
  <https://doi.org/10.1145/2541940.2541987>. Status: **considered / rejected**: the provably safe
  form leaves the newest (store-buffer size, ~56+) tasks unstealable, which strands most of a
  tree's deque; the useful hybrid needs a store-buffer drain-time bound x86 does not promise; the
  bound is not portable; and the owner's locked swap measured no cost.

## Loop scheduling

- **Callisto-RTS.** T. Harris, S. Kaestle. *Callisto-RTS: Fine-Grain Parallel Loops.* USENIX ATC 2015.
  Took: kAdaptive's contiguous stripes, one per worker, consumed front to back by the owner, with
  idle workers claiming from peers' stripes (same-L3 victims first) and has-work bitmasks to skip
  exhausted ones (`dispenso/detail/par_for_stripe.h`, introduced in fc8c56b, 2026-06-05). The
  fork-join kAdaptive job (`dispenso/detail/par_for_adapt.h`) keeps the stripes and adds time-sized
  claims and back-half steals. Status: **adopted**.

## Granularity control

- **Lazy binary splitting.** A. Tzannes, G. C. Caragea, R. Barua, U. Vishkin. *Lazy Binary-Splitting:
  A Run-Time Adaptive Work-Stealing Scheduler.* PPoPP 2010. <https://umiacs.umd.edu/node/17986>
  Took: expose new work only when it is wanted (otherwise keep it local); kAdaptive's time-sized
  claims are in its spirit (driven by measured time rather than iteration counts).
  `ConcurrentTaskSet`'s work-stealing job runs a new spawn inline once 16 of its thread's pushes
  are still waiting: a bound rather than the strict rule (inline as soon as the last spawn is
  untaken), which made `mixed_workload`'s whole frame 2x slower at 112 threads, since work run
  inline cannot be taken by threads that free up later. `ConcurrentTaskSetExecutor` applies the
  rule as published to a graph's start nodes: a range of them splits off its upper half before
  each node only while its thread's deque is empty, so runs of expensive start nodes keep dividing
  while cheap ones stay together. Status: **adopted** in spirit (kAdaptive, `ConcurrentTaskSet`),
  and as published for `ConcurrentTaskSetExecutor`'s start nodes.

- **Guided self-scheduling.** C. D. Polychronopoulos, D. J. Kuck. *Guided Self-Scheduling: A Practical
  Scheduling Scheme for Parallel Supercomputers.* IEEE Transactions on Computers, 1987.
  Took: claims that shrink as a loop drains; kAdaptive sizes claims by time instead.
  Status: **adopted** in spirit (kAdaptive).

## Placement

- **Locality-aware stealing.** Q. Chen, M. Guo et al. *LAWS: Locality-Aware Work-Stealing for
  Multi-socket Multi-core Architectures* (2014; venue to confirm),
  <https://www.cs.sjtu.edu.cn/~chen-quan/PDF/Conferences/C5.pdf>; V. Kumar, *PufferFish*, HiPC 2020
  (<https://vivkumar.github.io/papers/hipc2020.pdf>).
  Took: socket-first victim order, which kAdaptive's topology-ordered steals follow.
  Status: **adopted** in spirit.

- **Van der Corput probes.** A low-discrepancy sequence for spreading probes evenly over all slots
  while guaranteeing every slot is eventually probed; kAdaptive's last-resort steals use it.
  Status: **adopted**.

- **Weyl sequence probes with multiply-shift range reduction.** Victims chosen by adding the 32-bit
  golden ratio to a per-thread state (a Weyl sequence: one add, evenly spread high bits) and mapping
  it onto the slot count with D. Lemire, *Fast Random Integer Generation in an Interval*, ACM
  TOMACS 2019 (high half of a 32x32-bit product, no division). Took: `detail/weyl_probe.h`, used by
  job regions' and the shared TaskSet job's thieves. Status: **adopted**.

- **Heartbeat scheduling.** U. A. Acar, A. Charguéraud, A. Guatto, M. Rainey, F. Sieczkowski.
  *Heartbeat Scheduling: Provable Efficiency for Nested Parallelism.* PLDI 2018; follow-ups TPAL
  (PLDI 2021), POPL 2024, ASPLOS 2024. Took: nothing yet (full heartbeat needs compiler or
  cactus-stack support). Status: **considered**.

## Joins

- **Leapfrogging.** D. B. Wagner, B. G. Calder. *Leapfrogging: A Portable Technique for Implementing
  Efficient Futures.* PPoPP 1993; as used in Wool and Lace. Took: nothing yet (the job region has
  no blocking joins). Status: **considered** for blocking joins, and for `Future` waits (2026-12-04): only
  a one-hop form (a waiter joins the job its future's functor opened) looks worth trying; see the core
  scheduling roadmap.
- **A-Steal.** K. Agrawal, Y. He, C. E. Leiserson. *Adaptive Work Stealing with Parallelism
  Feedback.* PPoPP 2007. Took: nothing yet. Status: **considered** for sizing a job region's
  participants by demand.

- **Continuation stealing in C++.** C. J. Williams et al. (author list to confirm). *Libfork:
  Portable Continuation-Stealing With Stackless Coroutines.* IEEE TPDS 2025.
  <https://arxiv.org/pdf/2402.18480> Status: **considered** for C++20 builds.

## Wakes

- **Taskflow's work-stealing scheduler.** T.-W. Huang, D.-L. Lin, C.-X. Lin, Y. Lin. *Taskflow: A
  Lightweight Parallel and Heterogeneous Task Graph Computing System.* IEEE TPDS 2022.
  <https://taskflow.github.io/papers/tpds21-taskflow.pdf> Took: the job region parks idle
  participants on an epoch waiter after a while (a last look for work after counting itself, a
  wake on push while anyone is parked, a wake-all at the end of the region), in the spirit of its
  notifier; without its count of searching thieves, whose line bounced on every steal at 112
  threads. Status: **adopted** in spirit.

- **Go runtime scheduler (spinning threads).** D. Vyukov. *Scalable Go Scheduler Design Doc.*
  2012, <https://golang.org/s/go11sched>; the Go runtime's `runtime/proc.go`, "Worker thread
  parking/unparking". Took: wake a parked thread only when no thread is already searching for
  work, and let a searching thread that finds work wake the next one, so wakes ramp up with the
  backlog and stop when a woken thread finds nothing (`ThreadPool::chainWake`, and the placed
  path's gate counting wakes in flight as searchers), and its rule that the last thread to stop
  searching looks at the queues once more after it stops counting as a searcher, so a producer
  that saw threads searching and woke nobody cannot strand a task (`ThreadPool::threadLoopImpl`,
  before a thread parks). Changed: on a backlog of two or more beyond the awake threads, a hop wakes
  two threads instead of one, since a futex wake here takes about 6 us and a strictly serial chain
  started 16 futures over about 110 us. Also in `ConcurrentTaskSet`'s work-stealing job: a thief
  that leaves work behind arms another steal token, so thieves multiply while the work lasts.
  Status: **adopted**.

- **Asymmetric fences.** D. Goldblatt. *Asymmetric Fences.* WG21 P1202
  (<https://wg21.link/p1202>); folly's `asymmetric_thread_fence_light`/`_heavy`
  (`folly/synchronization/AsymmetricThreadFence.h`); liburcu's membarrier flavour (M. Desnoyers et
  al., *User-Level Implementations of Read-Copy Update*, IEEE TPDS 2012); Linux `membarrier(2)` and
  Windows `FlushProcessWriteBuffers`. Took: for the store-buffering handshake between a producer
  and the last thread to stop searching (above), the producer's side, run on every enqueue, is a
  compiler barrier, and the parking thread's side makes every running thread of the process
  execute a full fence (`detail::AsymmetricFence`). Symmetric fences where the OS has no such
  call. Status: **adopted**.

- **Competitive spinning (ski rental).** A. R. Karlin, K. Li, M. S. Manasse, S. Owicki. *Empirical Studies of Competitive Spinning for a Shared-Memory Multiprocessor.* SOSP 1991. Took: spin about as long as giving up and coming back would cost; a job region participant waits a learned number of idle rounds before leaving the region, doubled each time it is brought back into the region it left. Status: **adopted** (job regions).

## Pipelines

- **Token-carrying pipelines (TBB `parallel_pipeline`).** A thread that takes an item carries it
  through the following stages while each can take it, so the item's data stays in one cache.
  Took: the pipeline job's participants carry items the same way, and a serial stage's holder
  keeps its permit while items wait. Status: **adopted** (`detail/pipeline_job.h`).
- **PIPER.** I-T. A. Lee, C. E. Leiserson, T. B. Schardl, J. Sukha, Z. Zhang. *On-the-Fly
  Pipeline Parallelism.* SPAA 2013. Took: the same carrying, in a work-stealing runtime.
  Status: **adopted** in spirit (pipeline job).
- **Downstream first.** D. Sanchez, D. Lo, R. M. Yoo, J. Sugerman, C. Kozyrakis. *Dynamic
  Fine-Grain Scheduling of Pipeline Parallelism.* PACT 2011. Took: idle participants look at later
  stages before the generator, which bounds the items in flight. Status: **adopted** (pipeline job).
- **Bounded MPMC ring.** D. Vyukov, the bounded MPMC queue (1024cores.net). Took: a stage's lanes
  are `MpmcRingBuffer`s, which implement it; full lanes push back on the stage before.
  Status: **adopted** (pipeline job lanes).
- **Competitive spinning (ski rental) for a serial stage's permit.** See Karlin et al. under Wakes.
  Tried 2026-11-16: spin for as long as giving the permit up was measured to cost (the next
  stage's pickup wait plus a locality penalty), learned per call and then per call site and
  thread-count bucket. It learned spins of about 2.5 us and lost 17-41% on `mixed_workload`'s
  frames to a fixed 100 us spin, which also stops the permit from changing hands. Status: **tried
  / rejected** (fixed spin kept). Swept again 2026-12-05 (112-thread Xeon, 5 rounds, time and CPU
  per iteration), with two bounds from the stage's own running mean call time: the mean times 2 or
  4, and that times the spinners ahead plus one (a queue-aware wait). Both lost like short fixed
  spins: `mixed_workload` frames +9-13% time and +18-20% CPU, its pipeline-only frame +38-49% time
  and nearly 2x CPU. The serial stage's calls take a few us, but a spinner waits for the permit to
  come round among many arrivals, so any bound built from one call is far too short. Fixed spins
  from 0 to 200 us: the curve still improves at 100 us (200 us: pipeline-only -5..-7% time,
  -9..-12% CPU, frames -2..-3%). A spinner that gives up does not save CPU: its item moves cores,
  the permit changes hands, and participants poll more. At 16 threads (16 cores) and on one 28-core
  socket every variant is level: every spin wins within about 0.4 us, so the length never matters.
- **Morsel-driven execution.** V. Leis, P. Boncz, A. Kemper, T. Neumann. *Morsel-Driven
  Parallelism: A NUMA-Aware Query Evaluation Framework for the Many-Core Age.* SIGMOD 2014.
  Took: nothing yet. Status: **considered** for carrying small batches through parallel stages
  (roadmap, core scheduling: ideas for 1.8).

## Graphs

- **HEFT upward rank.** H. Topcuoglu, S. Hariri, M.-Y. Wu. *Performance-Effective and
  Low-Complexity Task Scheduling for Heterogeneous Computing.* IEEE TPDS 2002. Took: nothing yet.
  Status: **considered** for continuing with the ready dependent on the longest remaining path.
- **OpenMP taskgraph.** *Taskgraph: A Low Contention OpenMP Tasking Framework*, arXiv:2212.04771.
  Took: nothing yet. Status: **considered** for compiling a repeated graph into a replayable plan.

## Fork-join completion

- **citor.** Vitalii Shutov, <https://github.com/Lallapallooza/citor>.
  Took: per-thread mailbox completion for fork-join jobs, and its fork-join numbers as the
  performance bar. Status: **adopted** (credited in CHANGELOG).
