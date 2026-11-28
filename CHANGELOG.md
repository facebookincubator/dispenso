Unreleased

### Compatibility
* Code compiled against an earlier dispenso must be rebuilt: public types change layout, among them `ThreadPool` (1408 to 1664 bytes on Linux x86-64), `TaskSet` (256 to 640), `ConcurrentTaskSet` (256 to 512), `CompletionEvent` and `Latch` (4 to 8), and inline code in the headers changes with them. The shared library's name stays `libdispenso.so.1`, so the loader will not catch a mismatch.
* `parallel_for` accepts only dispenso's `TaskSet` and `ConcurrentTaskSet`: it now calls internal scheduling hooks on them, so a type of your own that offered only their public methods no longer compiles.
* A waiting `parallel_invoke` or a `JobRegionExecutor` run nested inside another one on a different pool now runs on the pool it names. Before, it joined the outer call's job and ran on the outer pool's threads.
* `globalThreadPool()` now starts with `CpuSet::availableCount() - 1` threads instead of `std::thread::hardware_concurrency() - 1`: one per hardware thread the process may run on, so a process confined by `taskset`, a cpuset or a Windows job object no longer oversubscribes the CPUs it has, and on Windows machines with several processor groups the pool counts every group. Unrestricted, the count is the same as before.

* A thread waiting in a blocking `parallel_for`, `for_each` or another fork-join algorithm now runs only work that its loop depends on while it waits: the loop's own chunks, and loops opened from inside them. It no longer runs unrelated queued tasks or other loops' work. Work taken on that way kept the caller from returning for as long as it ran, and work that waited for something the caller does after the loop never returned at all (a hang a test hit on Windows). Code that counted on a waiting thread to run other work should not; see the new page on blocking and deadlock below.

### Performance improvements
* Queuing a task to a `ThreadPool` no longer issues a full memory fence. The fence paired the producer with a thread on its way to sleep, so that neither could miss the other, and it cost about 100 ns per task when the queue's lines were shared with a worker. The producer's side is now a compiler barrier, and the thread that parks last before the pool goes idle issues a process-wide barrier instead (`membarrier` on Linux, `FlushProcessWriteBuffers` on Windows; macOS and FreeBSD keep the full fence). On a 112-thread Xeon, one-at-a-time `schedule` of a million tasks on a two-thread pool runs 2-3x faster (49 to 24 ms), bulk scheduling on two to eight threads 15-70% faster, and `nested_pool` at 112 threads 17-22% faster; other pool benchmarks are unchanged.
* In shared-library builds, scheduling no longer calls into the library for the calling thread's scheduler records. `ThreadPool::schedule` and every task run inline read the thread's pool record and its parent task set through exported functions, each an indirect call plus a `__tls_get_addr` lookup (and with indirect-branch mitigations such as IBRS, each call mispredicts). Each module now keeps a pointer to the records in a thread-local of its own (initial-exec where safe), as the small-buffer allocator does. On a 112-thread Xeon, shared builds of `simple_pool` with 2 threads run 3.7x faster and `nested_pool` 14-75% faster (8 threads, 300,000 tasks: 1.2 s to 0.31 s); static builds were already that fast.
* Blocking static `parallel_for` (`ParForChunking::kStatic` with `wait = true`) now publishes the loop once as a thread pool fork-join job instead of scheduling a task per thread, and pool threads claim their own chunks. On a 112-thread Xeon a back-to-back loop over 1M elements takes 26-27 us at 64-112 threads instead of 70-97 us. The pool tracks the job's completion with per-thread mailboxes (a cache line per chunk, no shared counter), a technique from [citor](https://github.com/Lallapallooza/citor) by Vitalii Shutov, whose fork-join numbers were also the bar this work set out to reach. Each chunk still calls its own copy of the functor. `ThreadPool`'s layout (ABI) changes; its API does not.
* Tasks that a `ConcurrentTaskSet` schedules with its default `TaskCost::kHeavy`, and futures run on a `ThreadPool`, now go to the pool's central queue, where whichever thread is free first takes them; the wake that goes with them only adds a helper. They used to be reserved for the thread being woken, so each waited for that thread's wake-up (about 10 us) even when the scheduling thread or a spinning thread was free sooner. On a 112-thread Xeon, a chain of tasks that each schedule the next on an otherwise idle pool runs about 10x faster, and heavy task-set trees about 30% faster. Busy chains use more CPU, since helpers now stay awake to take work.
* `TaskCost::kHeavy` task sets and futures now wake sleeping pool threads through a wake chain, after the Go runtime scheduler's spinning threads (D. Vyukov, *Scalable Go Scheduler Design Doc*): a producer wakes a thread only while fewer than two threads are looking for work, counting threads still on their way, and a thread that finds queued work wakes the next (two, when the backlog is two or more beyond the awake threads, so a burst ramps up in logarithmically many hops) only if no one else is looking and work is still waiting. Waking whenever queued work outnumbered awake threads woke threads that arrived about 10 us later to find the work taken, then spun and parked again. On a 112-thread Xeon, `mixed_workload`'s parts use 10-50% less CPU per frame at the same wall time.
* A pool thread taking part in a job region (waiting `parallel_invoke`, `JobRegionExecutor`) that finds no region work now takes unclaimed slots of other open fork-join jobs, such as a `parallel_for` a region task started, instead of only waiting for region work. Before, such a loop found every pool thread inside the region and ran mostly on its caller: `graph_scene_benchmark`'s unbalanced scene, whose nodes run loops, took 75 ms with `JobRegionExecutor` and now takes about 65 ms on a 112-thread Xeon.
* A thread pool now keeps 8 fork-join job slots instead of 4, so more loops started from tasks, graph nodes or region tasks at the same time run as fork-join jobs instead of falling back to per-thread tasks. On a 112-thread Xeon `nested_for_benchmark`'s fan-out cases run 1.5-2x faster (`narrow_nested` with 8 outer items 1.04 to 0.51 ms, `uneven_nested` 0.33 to 0.22 ms), and the unbalanced scene graph with `JobRegionExecutor` goes from about 65 ms to 57 ms.
* A `ConcurrentTaskSet` keeps its scheduled and finished counts on a page of their own (reused per thread), mid-page. Every thread scheduling through the set writes them, and on the set's own page the L2 streamer dragged the lines every `schedule()` reads (the pool, the cancel flag, the cost hint) into each writer's cache. On a 112-thread Xeon `tree_benchmark`'s task-set trees with light work run 11-20% faster (large tree 21 to 17 ms); `TaskSet` keeps its counts inline.
* A job region (waiting `parallel_invoke`, `JobRegionExecutor`) keeps all its state in one block from a new central cache of job descriptor blocks: its header, then every participant's deque 128 bytes apart from a page boundary. Each participant used to take a 4 KB page of its own thread's, so a region now takes about 90 KB at 112 threads instead of about 450 KB, and a region of a steady size reuses a block already laid out; times are level. A `kAdaptive` `parallel_for` takes its descriptor and stripes from the same cache instead of the calling thread's job scratch. When the cache is full, a released block replaces a cached block of another size, so blocks sized for pools no longer in use (other pool sizes, or a pool before `resize`) do not leave every job of the size in use mapping and freeing its pages on every call.
* A `ConcurrentTaskSet` task that schedules more tasks into its set from a pool thread now pushes them onto that thread's own work-stealing deque instead of the pool's central queue, and runs them itself, newest first, when its body returns (as TBB's and Cilk's workers do); a thread with 16 tasks already waiting runs new ones inline. Other threads come in through steal tokens, ordinary tasks of the set that take the oldest tasks from the deques, armed by pushes (more while a deque holds a backlog) and by thieves that leave work behind. Each thread counts the tasks it pushed and finished on its own line, and `wait()` sums them, so a spawn writes no line other threads write. On a 112-thread Xeon `tree_benchmark`'s task-set trees with light work run 2-3x faster (large tree 18 to 6-9 ms against TBB's 3.2 ms; small tree 0.40 to 0.24 ms), `idle_pool_benchmark`'s task chains 2.5-5x faster, and scene graphs on `ConcurrentTaskSetExecutor` about 10% faster; `mixed_workload`'s trees part is 8% slower at 112 threads, and its frames are level. The pipeline's internal scheduler keeps the pool's queue: running a stalled stage inline would serialize the flow on the producer's thread.
* A chain of `ConcurrentTaskSet` tasks, each scheduling the next, stays on its pool thread. A task that came through the pool's queue now also runs what it pushed when its body returns; a pool of one thread arms no steal tokens (there is no other pool thread to invite); and a waiter outside the pool leaves a deque's only task to its owner while that thread keeps pushing, taking it once nothing new has been pushed since its last look (so a task blocked behind a long body is still taken), and backs off while it finds nothing. Taking those tasks one at a time had moved each link of a chain off its thread and back through the pool's queue. On a 112-thread Xeon `idle_pool_benchmark`'s chains on a one-thread pool run in 0.8-0.9 ms per 10,000 links instead of 1.5 ms (TBB 2.1 ms), and 15-55% faster at every other pool size; scene graphs on `ConcurrentTaskSetExecutor` are about 10% faster and the compositing graph 6% faster; trees and nested pools are level.
* Job regions (waiting `parallel_invoke`, `JobRegionExecutor`) let idle participants leave: a pool thread that finds no work in the region for a while goes back to the pool, free to run other work, and threads come back through rejoin tokens, tasks on the pool's queue armed when a push finds a backlog or a thief leaves work behind. How long a thread waits before leaving is learned per thread: one brought back into the region it left waits twice as long next time (ski-rental, after Karlin et al.). Each thread now keeps one record per region and returns to it when it rejoins; late tokens hold a small ticket rather than the region's block, so the block returns to the cache as soon as the region closes. On a 112-thread Xeon the unbalanced scene graph on `JobRegionExecutor` runs 2.3x faster (62 to 27 ms), the scene graph 15% faster and compositing 30% faster; tree builds are level, the heavy-work tree 5% slower.
* On Linux, the machine's cache topology is now read from sysfs in one pass over the CPUs, listing each CPU's cache directory once and skipping SMT siblings (they share the whole hierarchy), instead of one pass per cache level: about 850 file opens instead of 2600 on a two-socket 112-thread Xeon, 8 ms instead of 25 ms. It is read when the first `ThreadPool` is built, once per process, instead of in the first job region, adaptive `parallel_for` or pipeline, which used to take the 25 ms itself.
* On Linux machines with several NUMA nodes, a `ThreadPool` now binds each thread to the CPUs of one of the nodes the process may run on (its affinity mask, so `taskset` and cgroup limits hold); threads still move freely within their node. A pool of up to 8 threads stays on its creator's node when that node has CPUs to spare; a larger pool spreads over the nodes in contiguous blocks sized by each node's CPUs, starting with the creator's node. Left alone, Linux starts new threads on their creator's node and spreads them only over most of a second, so a new pool's threads shared CPUs and the caller of a job waited up to a scheduler tick (4 ms) for a participant that was runnable but not running: on a two-socket 112-thread Xeon, the first regions in a process took about 4 ms each instead of about 100 us. Idle-pool, locality, scene-graph and cascaded loop benchmarks are 10-37% faster; one central-queue-bound case (`nested_pool` at 112 threads with 300000 tasks) is about 25% slower, as its threads no longer stay on one socket. Small pools kept beside their creator run queue-fed work 1.4-2x faster at 2-8 threads than spread over both sockets, and `spmm` over caller-touched data 17-28% faster (level with TBB); a 4-thread loop over 4M elements, whose data fits in two sockets' L3 caches but not one, is 20-45% slower, about level with TBB. Build with `DISPENSO_POOL_NUMA_SPREAD=0` to leave placement to the OS.
* `ThreadPool::schedule` no longer reads the pool's shared count of queued work on every call to decide whether to run a task inline. Each thread reuses the count it last read, or got back from its own enqueue, for up to 8 decisions to queue a task, and reads it again before running one inline. Every enqueue and finished task writes that count, so with 111 threads scheduling tiny tasks the reads pulled its cache line around the machine: about half of all cycles in `nested_pool`, which is now 21-25% faster at 112 threads (recovering what spreading threads over NUMA nodes cost it); other task set, future, graph, pipeline and mixed workloads are level.
* A `TaskSet` used on a pool thread now runs its tasks on a work-stealing job the pool shares among all its task sets: a push onto the thread's own deque instead of the pool's queue, run inline while the thread's earlier pushes still wait or every pool thread is already busy, and taken by idle pool threads, which find it through a hint the pushes set. A task set still costs nothing to make (no job of its own), counts its tasks itself, and counts those finished on its own thread with plain stores. Its wait runs its own tasks newest first and never runs, on its thread, tasks scheduled there before it (the sets enclosing it), and a set handed to another thread for its wait still finishes across a pool resize. On a two-socket 112-thread Xeon, `nested_pool` (task sets inside tasks) is 2.6-6.6x faster and ahead of TBB in every case (112 threads, 10000 tasks: 69 ms -> 10.5 ms against TBB's 16.5 ms; 32 threads, 300000: 0.60 s -> 0.31 s against 2.1 s), and the task-set tree builds are about 20% faster. `ConcurrentTaskSet` keeps its own job per set. Task sets used off the pool, `ForceQueuingTag` and `scheduleBulk` still go through the pool's queue.

* On Linux and FreeBSD, completing a `Future`, `CompletionEvent` or `Latch`, or releasing an `RWLock` reader a writer might wait for, no longer makes a futex wake system call when no thread is waiting. The event now counts its waiters; most events complete before anyone waits on them, and the call costs microseconds on hosts with speculative-execution mitigations. A tree of futures built with `async` and `get()` (`tree_benchmark`'s naive reference, large tree) ran 39 ms and now runs about 23 ms on a 112-thread Xeon, together with the change below.
* `Future::wait()` and `get()` on a future another thread is running now spin briefly before sleeping, so a short computation finishing within a futex wake's latency does not cost a sleep and a wake.
* `dispenso::pipeline` with stages after its generator now runs as one job of participants instead of a task per item per stage. A participant that takes an item carries it through the following stages while each has a free slot (as TBB's `parallel_pipeline` carries tokens, and PIPER, Lee et al., SPAA 2013), and a serial stage's holder keeps its permit while items wait. Items are tagged with the CPU that produced them and wait on per-core lanes (bounded Vyukov MPMC rings) of the stage they are queued for; participants take from their own lane first and from ever further lanes the longer they find nothing, and an item arriving at a busy serial stage waits up to 100 us for its permit instead of queueing for a holder on another core. Full lanes push back on the stage before. Idle participants drain later stages before generating more (Sanchez et al., PACT 2011). On a 112-thread Xeon, `mixed_workload`'s pipeline frame takes 550 us instead of 814 us at 112 threads (TBB: 2116 us) and 1.96 ms instead of 2.27 ms at 8 threads (TBB: 5.8 ms); its whole frame is 11-13% faster; pipelines of tiny items run 2x faster and of items whose move can throw 2.2x faster. The all-parallel pipeline in `pipeline_benchmark` is 2% slower (11.5 against 11.3 ms; TBB 12.0 ms, Taskflow 155 ms). The pipeline API and its guarantees are unchanged; a generator with no further stages keeps the task-per-item implementation.
* A fork-join job (a blocking `parallel_for`) opened while another one runs, for example from inside a task, a graph node or a region task, now wakes every sleeping group of pool threads itself. Such jobs used the wake cascade, where each thread that joins wakes the next group, but their would-be hosts were busy in the other jobs, so whole groups stayed asleep: five tasks each running a 10M-element `parallel_for` (the shape of `tbb::task_group` code) used 16-19 of 112 threads when the pool was cold. On a 112-thread Xeon that pattern runs in 8.9 ms instead of 34 ms (TBB's `task_group`: 8.3 ms), and `mixed_workload`'s whole frame is 10-22% faster at 32-112 threads. The first fork-join job keeps the cascade.
* `ConcurrentTaskSetExecutor` schedules a graph's start nodes as ranges split in halves when there are many of them, instead of one task per node through the pool's queue. Pool threads pass the halves through their work-stealing deques, so a graph evaluated from its leaves spreads out in logarithmically many steals, and a range splits again before each node while its thread's deque is empty (lazy binary splitting, Tzannes et al., PPoPP 2010), so runs of expensive start nodes still spread out. On a 112-thread Xeon, `graph_benchmark`'s big tree (65,536 start nodes, about 70,000 nodes in all) runs in 1.1 ms instead of 40-58 ms, against 54-68 ms for Taskflow and 149 ms for TBB's flow graph; 65,536 start nodes of which 1% take 100 us run in 3.5-4.5 ms instead of 68-77 ms. A graph whose many expensive start nodes sit next to each other can be slower than before (4,096 start nodes, 5% of them 1 ms and adjacent: 6.1 ms against 5.0 ms); `JobRegionExecutor` runs every such shape faster (2.2 ms) and is the executor to use for irregular graphs. Graphs with few start nodes, and calls with `wait = false` (where the caller may reuse the executor before the graph runs), schedule start nodes one at a time as before.
* `ConcurrentVector` keeps its freed buckets of 64 KB or more for reuse instead of returning them to `malloc`. Buckets that large usually come from `mmap` and go back to the OS when freed, so a vector built and dropped repeatedly faulted in fresh zeroed pages every time; `tbb::concurrent_vector` avoids this through tbbmalloc's cache of large blocks. The cache is per NUMA node, each node's with its own lock: a bucket goes back to the node whose thread allocated it and is reused only there. Each node keeps at most its share of the memory available to the process divided by 1024 (16 MB to 1 GB; a Linux cgroup limit counts), drops its oldest buckets to make room, and returns buckets idle for more than a second. Building the library with `DISPENSO_BUFFER_CACHE_BYTES` sets the per-node budget instead (0 turns the cache off). Under AddressSanitizer cached buckets are poisoned, so a use after free is still reported. On a 112-thread Xeon, appending 1M `int`s one at a time takes 13.4 ms instead of 15.8 ms (TBB: 14.9 ms), and from all threads at once 50 ms instead of 87-97 ms (TBB: 57-62 ms).
* `ConcurrentVector`'s `operator[]` now finds an element with no branches or selects: it keeps each bucket's base address offset by the bucket's first index, as TBB's segment table does, and finds the bucket with one bit scan. On a 112-thread Xeon indexing 1M elements takes 1.04 ms instead of 1.56 ms (TBB: 1.22 ms), and random access 3.1 ms instead of 4.1 ms (TBB: 3.2 ms); iteration is unchanged. Each vector keeps one more table of bucket addresses (about 0.5 KB).

* A blocking `kAdaptive` `parallel_for` now runs as one fork-join job instead of a task per worker, like blocking static loops. Each slot owns a contiguous stripe and claims from its front in pieces sized to take about 5 us at the stripe's measured rate; a slot that runs dry steals the back half of a victim's remaining range, trying its SMT siblings first, then its L3, then probes over all slots. The steal order is built from whatever nesting of cache levels and NUMA nodes the machine has (AMD CCDs, POWER10's split L2s, an L4). On a 112-thread Xeon, `locality_benchmark`'s adaptive loop over 100K elements takes 0.43 ms instead of 8.4 ms at 128 threads and 0.23 ms instead of 1.46 ms at 64; large bandwidth-bound loops are level with `kStatic` and OpenMP.
* A blocking `parallel_for` over explicit chunks now runs on the same adaptive job, with the chunk as its unit: a participant claims a time quantum's worth of chunks at a time and thieves split ranges in topology order; the body still gets exactly one chunk per call. On a 112-thread Xeon, `chunked_simd_benchmark`'s 8-vector chunks run 2-7x faster on one socket (2.4-2.7x faster than TBB's `simple_partitioner`) and 8-16x faster at 64-112 threads. Non-blocking loops keep the task path.
* A blocking `for_each_n` now publishes its chunks as one fork-join job instead of a task per chunk: 48-67% faster at 4-32 threads over 1000 elements, 24% over 1M (16 threads).
* Pool threads that took part in a fork-join job stay warm for the next one while jobs come close together: the producer tracks moving averages of the gap between jobs and of their length, and publishes a spin window only while both are short (at most 300 us) and the gap is no longer than the job, so isolated and long jobs cost no extra CPU. On a 112-thread Xeon a loop after a 20-50 us serial gap takes about 28 us instead of 45-67 us.
* A `parallel_for` with no more items than one thread needs runs inline on the caller: a 1-item loop on a 4-thread pool takes 30 ns instead of 56 ns.
* Small-buffer allocations (each `OnceFunction`, graph node functor and future state) no longer call into the library in shared builds: each module keeps a pointer to the thread's buffer caches and allocates and frees inline. With indirect-branch mitigations every call into the shared library mispredicted, and building a graph's nodes cost about 2.7x what it did in a static build.
* A pool thread runs a task it schedules inline only once the pool has 3x its thread count of work outstanding, instead of 1.5x (the default for `TaskSet` too), so loops, graph nodes and tasks scheduling from pool threads at once keep spreading out. `mixed_workload_benchmark`'s concurrent frame on a 112-thread Xeon takes 1.33 ms instead of 2.85 ms at 112 threads and 2.33 ms instead of 3.76 ms at 32.
* A pool wakes threads on the waker's NUMA node first, filling each node from its first wake group, instead of round-robin over the whole pool, so light work keeps landing on a few threads near the waker and the rest stay asleep. On a two-socket 112-thread Xeon at 32-112 threads, `idle_pool_benchmark` uses 25-30% less CPU, its mixed chains run in 0.62-0.68x the time and speculative futures in 0.71-0.75x.
* On Windows, waking a group of pool threads now wakes one thread per wake it was asked for (up to 4, then all), instead of every thread in the group, which then spun against the threads that had work. On an 8-vCPU VM, speculative futures run in 0.62-0.76x the time and the concurrent dependency-chain graph in 0.31x.
* On FreeBSD 14.1 and later, the process-wide barrier that lets queuing a task skip its full fence uses `membarrier`, as on Linux; older FreeBSD keeps the full fence. Many small pools going idle at once now share each barrier instead of issuing one each (64 pools of 4 threads: 0.67 s of system time instead of 19.4 s); see `DISPENSO_ASYMMETRIC_FENCE` below.
* Timed tasks keep their deadlines under load. The timer thread spins instead of yielding through the last stretch before a deadline (a yield could hand its core away for a whole scheduler quantum); on Windows it sleeps on a high-resolution waitable timer instead of whole-millisecond waits, which ended its sleeps up to 1 ms early (on an 8-vCPU VM mean lateness went from 180-390 us to 50-140 us); and at `kNormal` priority the timer thread runs at `THREAD_PRIORITY_HIGHEST` on Windows and user-interactive QoS on macOS. On a loaded 112-thread Xeon, late-deadline failures of the periodic timed-task test fell by 4-10x.

### New features
* `ChaseLevDeque::bottomIndex()` returns the position the owner's next push writes. It grows by one per push and shrinks by one per pop, and steals leave it alone, so a scheduler can take it before pushing a group of elements and later pop only while it is above that mark.
* `JobRegionExecutor` runs a `Graph` or `BiPropGraph` on a `ThreadPool` and returns when it is done, with no task set. A thread that runs a node continues with one newly ready dependent and leaves the others in its work-stealing deque; wide fan-outs are split in halves. On a 112-thread Xeon, `graph_benchmark`'s big tree (about 70,000 small nodes) runs in 0.64 ms, against 44 ms with `ConcurrentTaskSetExecutor`, 59 ms for Taskflow and 206 ms for TBB's flow graph; the balanced scene graph runs in 10.8 ms (12.4 ms) and the compositing graph in 0.46 ms (0.43 ms). Graphs whose nodes run their own parallel loops are slower with it for now (the unbalanced scene graph takes 81 ms against 32 ms), so `ConcurrentTaskSetExecutor` remains the choice there.
* `parallel_invoke(f...)` and `parallel_invoke(pool, f...)` return once every functor has finished, like `tbb::parallel_invoke`, so recursive divide-and-conquer code needs no task set. They run on a work-stealing job region: the last functor usually runs on the caller (any functor may run on a pool thread, unlike the `ConcurrentTaskSet` overload's last one), the others wait in the caller's deque for idle threads to steal, and nested calls wait only for their own functors while running other queued work. On a 112-thread Xeon, `tree_benchmark`'s light binary tree builds in 0.13 ms (small) and 2.5 ms (large), against 0.18 and 3.7 ms for TBB and 0.47 and 24 ms for the `ConcurrentTaskSet` form; 4-ary and 8-ary trees run at TBB's speed, and kd-tree builds are about 12% slower than the task-set form (still ahead of TBB). For short bursts of work at high thread counts the task-set form is still cheaper (every pool thread joins the region). The `ConcurrentTaskSet` overload is unchanged.
* `ParForOptions::nestedFanOut` lets a `parallel_for` nested inside another `parallel_for` on the same pool fan out across the pool instead of running inline on the calling thread (still the default). Set it on inner loops when the outer loop is narrow or uneven, so that running inline would leave most of the pool idle; `nestedFanOutMinItems` (default 1024) keeps small nested loops inline. It applies only to the loop it is passed to. With it, nested loops over a few large inner loops run 3.5-13x faster on a 112-thread Xeon, level with TBB, whose nested loops always fan out.
* `CpuSet` gained placement queries for schedulers: `currentNumaNode()`, the NUMA node of the calling thread's CPU; `numaNodeOf(cpu)`, `l2GroupOf(cpu)` and `l3GroupOf(cpu)`, constant-time lookups from a CPU to its node or cache group; `cpuQueryIsCheap()`, whether `currentHardwareThread()` is cheap enough for hot paths; and `proactiveTryCacheCpuId()`, which refreshes the CPU cached by `currentHardwareThreadApprox()` where querying it is expensive (a no-op where it is cheap). On Linux with glibc's rseq registration, `currentHardwareThread()` and `currentNumaNode()` now read the kernel-maintained values directly (about 6 ns per call instead of about 15 ns through `sched_getcpu()`).

* `kDestructiveInterferenceSize` (`platform.h`) is the spacing that keeps one thread's writes from slowing another's reads: 128 bytes on x86, where the adjacent-line prefetcher fetches 64-byte lines in pairs, and `kCacheLineSize` elsewhere. dispenso now spaces its shared counters by it.
* On macOS, `CpuSet::currentHardwareThread()` now returns the calling thread's CPU (through `pthread_cpu_number_np`, macOS 11 and later; about 1 ns), and on Apple Silicon `CpuSet::cacheGroups(1)` and `cacheGroups(2)` report the performance and efficiency core clusters. Before, the CPU was always unknown on macOS, so `kAdaptive` loops stole with no locality there.

### Bug fixes
* `ChaseLevDeque` no longer has a data race between a thief's tentative read of a slot and the owner overwriting that slot after the deque wraps around. The thief discarded what it read once its claim failed, but the overlapping plain reads and writes were undefined behavior that ThreadSanitizer suppressions hid. Slots are now read and written as relaxed atomic words, as in Lê et al., *Correct and Efficient Work-Stealing for Weak Memory Models* (PPoPP 2013), and the owner's stores of `bottom` in a pop are release stores.
* Non-waiting `parallel_for` over explicit chunks (`wait = false`) no longer races with freeing its shared chunk index. The worker that finished last freed the index while other workers' final increments of it were not ordered before the free; ThreadSanitizer reported it when the small-buffer allocator is compiled out. The increments now synchronize with the free.
* Future continuations no longer leak small buffers. Each `then()` allocates its chain record from the 32-byte pool (16 bytes on 32-bit targets) but returned it to the pool for pointer-sized blocks, so every continuation permanently took a block of its class.
* `TaskSet::wait()` and `ConcurrentTaskSet::wait()` now reset the set's canceled state once every task has finished, as `cancel()` was documented to, including when `wait()` rethrows a task's exception (a task's exception cancels its set). Before, nothing reset it: after a cancel or an exception, every task scheduled on the set later was skipped without running. `wait()` still returns whether the set was canceled; a set created with `ParentCascadeCancel::kOn` under a still-canceled parent stays canceled. `tryWait()` resets the same way when it finds every task finished.
* `allocSmallBuffer`, `deallocSmallBuffer` and `approxBytesAllocatedSmallBuffer` now reject, at compile time, a block size above 4 that is not a power of two. The documentation always required powers of two, but nothing checked it, and such a size got a block from the class below it (24 bytes got a 16-byte block), so the object overran into a neighbouring block. Round sizes up, as dispenso's own callers do (`detail::nextPow2(sizeof(T))`); sizes up to 4 still share the 4-byte class.
* `when_any(...).get()` now returns as soon as any input is ready. Called before an input had finished, it waited for the first input instead (running it inline if nobody had started it), so speculative execution gained nothing: `future_benchmark`'s speculative search over 4, 8 or 16 candidates took as long as running one candidate serially (127 us against 120 us on a 112-thread Xeon) and now takes 43-55 us. While no input has started (every pool thread busy), `get()` still runs one itself after a short grace, and a waiter that is itself running a future runs an unstarted input when the started ones have not finished within 1 ms (a started input may be the waiter itself, as in `when_any(a, b)` waited on inside `a`), so it cannot strand.
* Pool threads no longer sleep through wakes meant for them. A targeted wake (used by `TaskCost::kHeavy` task sets, futures and the pool's own wake-ups) marked one sleeping thread as woken but signalled its wake group's shared futex, which the OS may deliver to another thread of the group. The marked thread then slept on, invisible to later wakes, until its wait timed out. Under heavy task-set trees on a 112-thread Xeon, about 40 threads at a time sat out this way and queued tasks waited up to 18 ms. A wake is now claimed for a group, which counts its wakes in flight, so every claimed wake reaches a sleeper.
* A task scheduled onto a mostly idle `ThreadPool` no longer waits for a sleeping thread's wait to time out (up to 100 ms) before it runs. A producer wakes no one while it counts threads still looking for work, but a thread on its way to sleep counted as looking until it slept, and slept without looking at the queue again; separately, a thread finding the central queue empty could clear the pool's "queue has work" flag over a task another thread had just enqueued. The last thread to stop looking for work now looks at the queue once more after it stops counting as looking, as in the Go runtime scheduler (D. Vyukov, *Scalable Go Scheduler Design Doc*), and sets the flag again if it finds work. On a 112-thread Xeon, bursts scheduled from outside the pool had a task start 1.8 ms late (run after the rest of the burst on one thread) in about 2% of bursts and 100 ms late in up to 0.5%; neither happens now, and the median start of a 111-task burst dropped from 0.61 to 0.29 ms.
* `dispenso/utils/graph_dot.h` can now be included more than once and on its own: it gained an include guard and includes the standard headers it uses. Its undocumented helper `getName` moved from a global `namespace detail` to `dispenso::detail`, so it can no longer collide with a user's own `detail` namespace.
* `ThreadPool` bulk scheduling no longer dereferences a null producer when a `moodycamel` producer token could not allocate its producer; it falls back to the tokenless enqueue. Checking the token also removes the 369 `-Wstringop-overflow` warnings GCC 14 reported for this path.
* Fixed `OnceFunction` corrupting callables whose captures point into themselves. Moves byte-copied the inline buffer, so a callable capturing a short `std::string` (libstdc++'s small-string buffer is self-referential), or any functor holding a pointer to its own storage, was left pointing at the moved-from object: `pipeline_example` aborted with `free(): invalid pointer`, and ASAN reports stack-use-after-scope. Every `OnceFunction`-based API was exposed (`ThreadPool::schedule`, `TaskSet`, futures, pipelines). Inline callables that are not trivially copyable are now move-constructed into place; trivially copyable and spilled callables keep the byte-copy move. A callable whose move constructor can throw is now stored out of line, so `OnceFunction`'s moves stay `noexcept`; its size (64 bytes) and layout are unchanged.
* `OnceFunction` no longer leaks its out-of-line buffer when copying or moving the callable into it throws.
* Moving from an engaged `OpResult` no longer skips the destructor of the moved-from value. The source of a move now stays engaged holding its moved-from value, exactly as `std::optional` behaves, and that value is destroyed normally; previously the source was left empty and its value was never destroyed, which leaked anything a moved-from object still owned. This affected `OpResult` returned by value from pipeline stages and from `SPSCRingBuffer`/`MpmcRingBuffer::try_pop()`, and `AsyncRequest` in C++14 builds.
* `OpResult` no longer destroys a value twice when constructing a replacement throws. `emplace()` and copy/move assignment destroyed the old value before constructing the new one but stayed engaged if that construction threw, so the destructor later ran on the dead object again. The `OpResult` is now left empty in that case, as `std::optional` is. This also covers `AsyncRequest::tryEmplaceUpdate()` in C++14 builds.
* `SmallVector::push_back()` and `emplace_back()` now work when the argument is an element of the same vector and the call has to grow it (for example `v.push_back(v[0])` on a full vector). Growth used to move and free the old elements before constructing the new one, so the appended value was read after being moved from or freed.
* `SmallVector` now honours `alignof(T)` for elements stored on the heap. Once a vector outgrew its inline storage, over-aligned element types (for example `alignas(64)` cache-line-padded structs) were placed at only the default `operator new` alignment, which is undefined behaviour and crashes aligned SIMD access.
* Copying a `ConcurrentObjectArena` (copy construction or copy assignment) no longer reads uninitialized buffer pointers. Unless the number of allocated buffers happened to be a power of two, the copy dereferenced unset pointer-table slots, typically crashing, and leaked a buffer per spare slot.
* `ConcurrentObjectArena` now destroys its elements when it is destroyed or assigned over; previously it released their storage without running `~T()`, leaking anything a non-trivially-destructible element owned. If an element's default constructor throws, `grow_by()` destroys the elements it had built and rethrows instead of leaving them unreachable.
* `dispenso::alignedMalloc` now returns `nullptr` when the allocation fails, as documented, instead of writing through the failed result; a size so large that adding the alignment overflows also returns `nullptr` rather than a tiny buffer. Allocations made internally through it (thread pool, `make_shared`, pipelines, graphs, `ResourcePool`, `parallel_for`, `ConcurrentVector`, `SmallVector`, the small buffer allocator, `ConcurrentObjectArena`) now throw `std::bad_alloc` on failure (abort when built without exceptions) instead of crashing.
* `SmallVector` growth (`reserve()`, `resize()`, and `push_back`/`emplace_back` on a full vector) is now exception-safe: if relocating an element throws, the vector is left unchanged and the new storage is freed. Previously a throwing move left destroyed elements in the vector and leaked the new buffer. As with `std::vector`, elements whose move constructor is not `noexcept` are now copied rather than moved during growth when they are copyable.
* `SmallVector` no longer leaks when an element constructor throws partway through `resize()` or through the count, count-and-value, initializer-list or copy constructors. The elements already constructed are destroyed and any heap storage is freed; `resize()` leaves the vector at its previous size.
* `SmallVector::resize(count, value)` now works when `value` is an element of the same vector and the call has to grow it (for example `v.resize(n, v[0])`). The new elements were copied from an element that growth had already moved from or freed.
* `ConcurrentVector::insert(pos, value)` no longer leaks an element. The single-element overloads constructed the new value on top of an element that was already alive (the moved-from element at `pos`, or a default-constructed one when inserting at `end()`), so that element's destructor never ran; for types that own resources in those states, every such insert leaked.
* `ConcurrentVector::erase` now destroys the elements it removes. Both overloads shifted the remaining elements down and shrank the vector without destroying the moved-from objects left past the new end (the range overload destroyed some of them, only when the tail was shorter than the erased range), so their destructors never ran.
* `ConcurrentVector` constructors no longer destroy elements that were never constructed when an element constructor throws. The count, count/value, iterator-range, initializer_list and copy constructors set the final size before constructing elements, so a throw part-way through ran destructors on raw memory. `assign` and copy assignment had the same flaw; they now leave the vector holding the elements constructed before the exception.
* `ConcurrentVector<int> v(5, 3)` (and other count/value constructions with an integral element type) now compiles and creates five 3s, as with `std::vector`. The iterator-range constructors previously captured such calls and failed to compile.
* `ConcurrentVector` range construction, `assign`, `insert` and `grow_by` now work with single-pass input iterators such as `std::istream_iterator`. They measured the range with `std::distance` before reading it, which consumes a single-pass range, so the vector got the wrong contents; the sized range constructor did the same in debug builds through its assert.
* `ConcurrentVector` growth no longer sleeps while waiting for another thread to publish a newly allocated bucket. A workaround for a ThreadSanitizer stall was meant to apply only under TSAN, but tested `defined(DISPENSO_HAS_TSAN)`, which is always true, so ranged growth (`grow_by` and friends) slept on every spin in every build since 1.2.0. The single-element path (`push_back`, `emplace_back`) lacked the workaround and could stall indefinitely under TSAN; both waits now back off under TSAN only.
* `ConcurrentVector` stays destructible when an element constructor throws during growth (`push_back`, `emplace_back`, the `grow_` functions, `resize`, `insert`). The exception propagates and `size()` is not reduced, since other threads may already have grown past the failed range. Elements built before the throw are kept; the rest of that range is default-constructed when that cannot throw, and otherwise left as a gap that `clear()` and the destructor skip. Previously destruction ran `~T()` on the unconstructed slots. Other access to a gap is undefined; `clear()` makes the vector fully usable again. Builds without exceptions are unchanged apart from an 8-byte member.
* `ResourcePool` no longer leaks its backing buffer and the resources already created when the init functor (or a resource constructor) throws during pool construction.
* `Graph::addNode` / `Subgraph::addNode` no longer leak the node's functor storage when copying or moving the functor into the node throws.
* `SPSCRingBuffer::try_push_batch` and `try_pop_batch` are now exception safe. If moving an element threw part-way through a batch, `try_push_batch` leaked the elements it had already constructed, and `try_pop_batch` left already-destroyed elements in the buffer to be popped or destroyed again. The part of the batch that completed is now published before the exception propagates.
* Fixed misaligned per-thread data in `ThreadPool` in C++14 builds. Workers were stored in a `std::deque` of a cache-line-aligned type, and before C++17 `std::allocator` ignores over-alignment, so most entries sat at misaligned addresses (undefined behaviour, and no false-sharing protection). The `CacheAligned` documentation now notes that standard containers of it need an alignment-aware allocator before C++17.
* `platform.h` no longer defines the unprefixed `DO_PRAGMA` macro, which could collide with a consumer's own macro of that name; the helper is now `DISPENSO_DO_PRAGMA`.
* On Windows, dispenso headers no longer leave `_AMD64_`/`_X86_`/`_ARM64_`/`_ARM_` defined in user code, and no longer define `_X86_` alongside an existing `_AMD64_` when `<windows.h>` was included first.
* `graph.h` no longer declares `callFunctor`, `destroyFunctor` and `ExecutorBase` in a global `detail` namespace, which broke compilation of user code that has its own `::detail` names.
* Language-version checks now use `_MSVC_LANG` on MSVC (via the new `DISPENSO_CPLUSPLUS` macro), so MSVC builds with `/std:c++17` or later get the C++17/C++20 features (std::optional in `AsyncRequest` and pipelines, C++20 concept constraints, `[[deprecated]]` warnings) without needing `/Zc:__cplusplus`.
* `parallel_for` with adaptive chunking no longer hangs intermittently under ThreadSanitizer on many-core machines. This was an interaction with the TSAN runtime, where spinning workers starved the final completion update; normal builds were unaffected.
* fast_math no longer triggers GCC's `-Wignored-attributes` in every translation unit that includes it with an x86 SIMD backend enabled. The `SimdTypeFor` specializations named `__m128`/`__m256`/`__m512` as template arguments, which drops their `__may_alias__` attribute; they now use the new `SseRawFloat`/`AvxRawFloat`/`Avx512RawFloat` aliases, which name the same types without the attribute. Use these aliases when writing e.g. `IntType_t<...>` for raw intrinsic types.
* `dispenso/fast_math` now compiles with MSVC without `_USE_MATH_DEFINES`. `float_traits.h` defined `kPi`, `kPi_2`, `kPi_4`, `kLn2` and `k1_Ln2` from `M_PI` and friends, which are POSIX rather than standard C++ and which MSVC's `<cmath>` defines only under `_USE_MATH_DEFINES`, so any MSVC translation unit including fast_math failed (C2065). The constants are now spelled out, with the float values unchanged, and double versions (`kPiDouble`, `kPi_2Double`, `kPi_4Double`, `kLn2Double`, `k1_Ln2Double`) are available too.
* A thread on which task sets nest more than 64 deep (waits run other tasks, so nesting can grow) no longer writes past its record of parent task sets into other thread-local data, which corrupted memory and crashed in release builds. Past 64 the record keeps counting without storing, and `ParentCascadeCancel` sees no parent there. This affected earlier releases too.
* `dispenso::stage(f, limit)` now compiles when `f` is a named functor (an lvalue), as passing `f` without `stage()` already did. A named functor is how one stage is reused in several pipelines, or a stateful stage's results read afterwards.
* On Windows, including `thread_pool.h`, `completion_event.h` or `latch.h` no longer pulls in `<minwindef.h>` and its `near`, `far`, `min`, `max` and other macros, which broke user code using those names. The wait calls go through functions in the library, and only its source files include `<windows.h>`.
* `TaskSet::wait()` and `ConcurrentTaskSet::wait()` stop running other queued pool work once their own set's tasks are done. They drained the pool's queues before rechecking their set, so a waiter whose set had finished could still run an unrelated task, and deadlock if that task waited for the waiter's caller (a future waiting on its own nested set, say). While the set has tasks left they may still run unrelated work; `docs/blocking_and_deadlock.md` now says so for both kinds of set.
* A `scheduleBulk` whose generator throws (or whose tasks fail to copy or allocate) no longer leaves `wait()` waiting forever. The set and the pool counted each chunk before making its tasks and never uncounted the ones not queued; that also left the pool's count of queued work too high, biasing its later inline and wake decisions. The exception still reaches the caller.
* A bulk schedule to the pool's central queue now wakes sleeping threads wherever they are. Above four tasks it woke threads by index, so with the low-index threads busy the sleepers stayed asleep until the wait backstop (100 ms by default) and the tasks waited.

### Documentation
* The API reference now includes `dispenso/utils/graph_dot.h` and `graphsToDot`, listed under the Graph topic.
* The Latch example and the API reference's Latch snippet ran tasks that block in `arrive_and_wait()` on the global thread pool or inside `parallel_for`, so they deadlocked whenever fewer threads were available than participants; the example hung on 4-core machines. They now give the participants a pool with a thread for each, and the API reference explains why. `Latch` itself is unchanged; any blocking barrier deadlocks the same way when its participants can't all run at once.
* Fixed the API Reference links in the Getting Started and TBB migration guides, which pointed at a page Doxygen no longer generates.
* The online documentation now has a light/dark mode toggle next to the search box; it follows the system preference by default and remembers your choice.
* Getting Started now says its code blocks are fragments and links each section's complete program in `examples/`; those links previously broke on the documentation site.
* The README now leads with installation and a guide to choosing an API, and links its performance claims to the benchmark sources, dashboard and methodology.
* The benchmark dashboard's simple_for and nested_for charts now include dispenso. The chart generator hid every benchmark named with "auto" or "static", and since those suites' only dispenso cases are `BM_dispenso_static_chunk` and `BM_dispenso_auto`, the published charts compared OpenMP, TBB and TaskFlow without a dispenso line on any platform. The simple_for, summing_for and nested_for charts now each show one line labelled dispenso, using the dispenso method recommended for that workload.
* The benchmark dashboard no longer shows a meaningless serial-only "Cascading Parallel For" chart that plotted element counts as thread counts; the serial time now appears as the dashed reference line in the 100K and 10M cascading charts.
* The benchmark dashboard's future section was an empty chart because it still looked for tree-build benchmarks that moved to tree_benchmark. It now charts the benchmark's actual workloads: speculative search with when_any, and KV-cache memoization with shared futures.
* The benchmark dashboard's speculative-search chart no longer draws a failed or missing case as a zero-time bar: a missing case is left blank, and a failed one is marked "cannot complete".
* The benchmark dashboard's bar charts no longer show a case with no result as a zero-time bar; the bar is left out instead. 94 such bars were published, mostly in the rw_lock charts, for `std::deque`'s nonexistent `reserve` in the concurrent_vector charts, and for Android pool allocator cases that did not run.
* The benchmark dashboard no longer charts `_reference` benchmarks, which exist to compare dispenso configurations during development. locality's charts had shown `dispenso_auto_reference` next to TBB and OpenMP, and spmm's its `static_reference` cases.
* Thread-scaling charts on the benchmark dashboard (nested_for, for_each, locality, for_latency) now show the serial reference line; previously it was missing because of a size-mapping bug or because those suites' serial cases were ignored.
* The benchmark dashboard's pool allocator charts now show the malloc/free baseline; since the baselines were renamed with a _baseline suffix, every malloc/free bar had been published as 0.
* Zooming into a time range on the benchmark dashboard's charts now shows that range. Any range was shifted to start at zero, so selecting, say, 20-25 ms showed 0-5 ms instead.
* The benchmark dashboard's line charts and horizontal bar charts now put the legend under the chart. Above it, a legend that wrapped to a second row covered the chart title, which made the idle_pool charts unreadable.
* Line charts on the benchmark dashboard whose times span more than 30x now use a log time axis instead of zooming in on the faster lines. The zoom clipped slower libraries off the chart entirely, such as TBB in summing_for at 1K elements, and simple_for's charts squashed every library but Taskflow against zero.
* The benchmark dashboard's idle_pool, nested_pool and simple_pool charts showed every time 1000x too small on all four platforms. These benchmarks report microseconds, and the chart generator read every result as nanoseconds. The comparisons between libraries were unaffected.
* The benchmark dashboard's idle_pool charts now show each scenario on its own chart, a chain of tasks, a burst after an idle period, and an idle period, comparing dispenso and TBB. Their CPU line is the whole process's CPU per iteration (Linux and macOS). Previously it was the benchmark thread's own CPU time, which leaves out the pool's workers; that hid, for example, that on Linux TBB used 25-65x more CPU than dispenso across a 100 ms idle period at 2 to 166 threads.
* The benchmark dashboard's mandelbrot section is now four thread-scaling charts, one per viewport and image size, with dispenso, TBB and OpenMP lines and the serial reference. It was a single bar chart with one bar per library, viewport, thread count and image size.

* A new page, "Blocking and deadlock" (`docs/blocking_and_deadlock.md`, linked from the main page and the FAQ), states what tasks may block on: don't block a task on work that needs another pool thread except through a dispenso wait, and don't count on a waiting thread running unrelated work. It lists the obvious ways to deadlock and some less obvious ones (a latch released by another pool task, long-running service tasks, a pool sized by the machine, timed tasks on a pool). `Future`'s documentation no longer says `get()` and `wait()` "aggressively work steal": they run the future's own functor if no thread has started it, and nothing else.

### Build system
* Shared builds now export the `DISPENSO_SHARED_LIB` compile definition on `Dispenso::dispenso`, so consumers compile dispenso's headers as intended: with `__declspec(dllimport)` on Windows, and with default visibility for dispenso's symbols elsewhere. Without it, consumers built with `-fvisibility=hidden` (and every Windows consumer) kept private copies of the static state inside dispenso's inline functions instead of sharing the library's. Builds that do not use the CMake target should define `DISPENSO_SHARED_LIB` when linking against a shared dispenso.
* Projects that vendor dispenso through `add_subdirectory()` or `FetchContent` can now link `Dispenso::dispenso`, the same target name an installed dispenso exports, so switching between a vendored and an installed copy no longer means editing the consuming CMake. The plain `dispenso` target still works.
* dispenso no longer forces C++14 on a project that includes it with `add_subdirectory()` or `FetchContent`. It used to write `CMAKE_CXX_STANDARD=14` to the cache unconditionally, so parent targets created afterwards were built as C++14 (a downgrade from the C++17 default of current GCC and Clang), and a parent's own `CMAKE_CXX_STANDARD` was ignored inside dispenso. As a subproject dispenso now follows the parent's standard, and still requires at least C++14 through `target_compile_features`. Standalone builds still default to C++14.
* `DISPENSO_WERROR` now defaults to OFF when dispenso is built as part of another project through `add_subdirectory()` or `FetchContent`, so a warning that only the consumer's (possibly newer) compiler emits no longer fails the consumer's build. Standalone builds still default to ON; vendored builds can opt in with `-DDISPENSO_WERROR=ON`. `docs/building.md` now lists how subproject builds differ from standalone ones.
* A project that adds dispenso with `add_subdirectory()` or `FetchContent` can set dispenso's options as normal variables (e.g. `set(DISPENSO_WERROR ON)`) and have them take effect on the first configure. dispenso now sets policies CMP0077 and CMP0126 to NEW; before, `option()` and `set(... CACHE ...)` dropped such variables when first creating the cache entry, so they were ignored on the first configure and honoured on later ones. Only dispenso's own directories are affected. Note that `ADDRESS_SANITIZER` and `THREAD_SANITIZER` are generic names: a parent's normal variable of that name now also enables sanitizers for dispenso's targets.
* Building with `DISPENSO_BUILD_EXAMPLES=ON` now registers each example as a ctest smoke test (label `example`), and CI runs them. An example fails if it exits non-zero, prints a result that disagrees with the value it says it expected, or never reaches its closing success line; previously the examples were only compiled, which is how a crash in `pipeline_example` went unnoticed.
* CI now builds the benchmarks (with TBB and OpenMP available) and checks that each binary starts, so breakage in benchmark sources or their dependency discovery is caught on the pull request that causes it. No timings are taken.
* CI now builds a small external project against installed dispenso packages (shared, static, and with `DISPENSO_USE_SYSTEM_CONCURRENTQUEUE=ON`) using `find_package(Dispenso)` and `Dispenso::dispenso`, so breakage in the exported CMake package is caught before release.
* Benchmarks and examples are now compiled with the same warning flags as the library (`-Wall -Wextra -pedantic -Wconversion -Wno-sign-conversion`, `/W3` on MSVC), and warnings are fatal when `DISPENSO_WERROR` is on. Previously they were built with no warning flags at all. Taskflow's headers are included as system headers so they do not trip these warnings.
* `DISPENSO_WERROR=OFF` now also applies to the tests, which previously forced `-Werror` (`/WX` on MSVC) regardless, so turning the option off did not stop a new warning from failing a build with `DISPENSO_BUILD_TESTS=ON`.

* The CMake option `DISPENSO_ASYMMETRIC_FENCE` (default ON) can be turned off to build with plain fences on both sides of the task-queuing handshake, for processes that run many small pools going idle at the same time; with it off, `simple_pool_benchmark`'s 2-thread rows take 3-4x as long. `docs/building.md` describes the trade-off.
* The benchmarks build with the Android NDK: they link threads through `Threads::Threads` (Android has no separate `libpthread`) and measure process CPU time wherever `getrusage` exists, Android included.

### Benchmarks
* The serial baselines in simple_for, for_each and for_latency benchmarks no longer get optimised away under Clang (they reported ~0 ns on macOS and Android); summing_for and mandelbrot serial loops are hardened the same way.
* tree_benchmark measures dispenso with the same programming models on every tree workload -- `parallel_invoke`, `TaskSet` scheduling with inline recursion, and (for the binary trees) `parallel_for` over a frontier -- adding the variants that were missing. Its other dispenso variants (naive async, hybrid cutoff, `scheduleBulk`) are now `_reference` benchmarks, and the dashboard charts each tree workload separately.
* The benchmark dashboard charts spmm as thread-scaling lines for each matrix size, instead of one bar per library, size and thread count.
* for_each_benchmark's serial baseline now runs the same per-element function as `for_each_n`, through `std::for_each`. It was an indexed loop that ran ~2.6x faster than that function does serially, so `for_each_n` looked slow next to it even on one thread.
* The published results cover the 1.7 code on four machines: a two-socket Xeon Platinum 8173M under Linux (all 112 CPUs) and under Windows 11, an Apple M5 and a Pixel 10 Pro (Tensor G5). Each result file says in `machine_info.run_notes`, shown on the dashboard as a "Run Setup" card, how it was run where that differs from a plain `run_benchmarks.py` run: the Linux run booted with `intel_idle.ibrs_off=1` (this Skylake part's legacy IBRS slows indirect branches next to an idle SMT sibling, which favors libraries that spin), the Windows numbers are each row's interquartile mean over five rounds because processor-group placement makes single runs bimodal, and the Android note covers thermal state and the phone's three core sizes.
* New benchmarks: `overlap_benchmark` (jobs launched from several threads at once on one pool), `mixed_workload_benchmark` (a frame of pipeline, kd-tree builds, a graph and nested loops, in parts and all at once), `chunked_simd_benchmark` (explicitly chunked SIMD loops with uniform, ramped and spiky costs), mixed-cost task chains in `idle_pool_benchmark`, and 8-ary trees in `tree_benchmark`.
* Every benchmark sizes its pools, and every thread sweep its counts, from the CPUs the process may run on (`benchmarkMaxThreads()`, `benchmarkThreadCounts()`) instead of `std::thread::hardware_concurrency()` or fixed lists, so a pinned run is not oversubscribed and small machines do not run a 112-thread case. mandelbrot, overlap, locality and rw_lock had fixed lists.
* The dashboard publishes the dispenso method recommended for each workload: `summing_for` now uses `kAdaptive` (12-33% faster than `kStatic` at 32-112 threads over 100M elements on a two-socket machine, where the input sits on one socket; `kStatic` is kept as `BM_dispenso_static`), and the tree charts and `overlap_benchmark`'s region jobs use the waiting `parallel_invoke`, comparing public APIs with TBB's `parallel_invoke`. Builders on dispenso's internal job region are kept as `_reference` cases.
* `rw_lock_benchmark` leaves its diagnostic cases (write-heavy contention beyond 8 threads, 2x oversubscription) out unless built with `DISPENSO_BENCH_ALL_RWLOCK`: they took about 90% of its 40 minutes per run on the 112-thread Xeon.
* `run_benchmarks.py --adb` runs NDK cross-built benchmarks on an Android device and records its model, SoC, cores and thermal state per suite; result files no longer carry the machine's host name.


1.6.2 (August 19, 2026)

### Bug fixes
* `DISPENSO_USE_SYSTEM_CONCURRENTQUEUE=ON` builds again. 1.6.1 required `find_package(concurrentqueue 1.0.5 CONFIG REQUIRED)`, which no installed concurrentqueue can satisfy: upstream's `CMakeLists.txt` reads `project(concurrentqueue VERSION 1.0.0)` at every release including v1.0.5, so the config version file it installs always reports `1.0.0` -- a value matching no released tag. A correct 1.0.5 installation was rejected, so the vcpkg port and any source build against the upstream CMake package failed to configure. The version argument has been removed; the ABI concern that motivated it is real but cannot be expressed through this package, and the code now says so.

### Build system
* Added a CI job covering `DISPENSO_USE_SYSTEM_CONCURRENTQUEUE=ON`. It is the configuration the vcpkg and conan ports ship and nothing exercised it, so a break reached a release before anyone noticed.

1.6.1 (August 18, 2026)

### Bug fixes
* Fixed an access violation at process exit in Windows shared-library builds. `NewThreadInvoker` registered its thread drain with `atexit()`, which in a shared build belongs to the dispenso DLL and therefore runs at `DLL_PROCESS_DETACH` -- after `ExitProcess` has already terminated every other thread, so the drain never saw the threads it exists to join. The drain is now registered from a static in the calling module, whose destructors run during ordinary exit processing while those threads are still alive and joinable.

### Build system
* Added `DISPENSO_WERROR` (default ON) to control whether warnings are fatal. Warnings themselves are unconditional; this only governs `-Werror`, so distributors building against compilers we never see can stop a new warning from failing their build. It could not be worked around before: the flags come from `target_compile_options` and land after `CMAKE_CXX_FLAGS`.
* The bundled moodycamel headers now install to `<prefix>/include/moodycamel` rather than `<prefix>/include/dispenso/third-party/moodycamel`. `dispenso/thread_pool.h` and `dispenso/resource_pool.h` include `<moodycamel/concurrentqueue.h>`, which previously resolved only through a second include directory carried on the CMake target -- so an installed dispenso could not be consumed with a plain `-I<prefix>/include`. The bundled and system layouts are now identical.
* The bundled moodycamel directory is added as a SYSTEM include, so our warning flags no longer diagnose third-party code.
* `DISPENSO_USE_SYSTEM_CONCURRENTQUEUE=ON` now requires concurrentqueue 1.0.5 or newer instead of accepting any installed version. `moodycamel::ConcurrentQueue` is a by-value member of `ThreadPool`, so its layout is part of dispenso's ABI.

### Dependencies
* Updated the bundled moodycamel concurrentqueue to v1.0.5, from a 2022 snapshot. The copy is now byte-identical to upstream, with no local patches.

### Documentation
* The published documentation site is now built with the same pinned Doxygen version that CI validates, and fails on Doxygen warnings. Previously it was built by an action whose Doxygen version was independent of the pin, so a version in the broken 1.9.2-1.9.8 range could publish unresolved cross-page links silently.
* Corrected the README's statement of the bundled moodycamel licenses, which omitted the Boost option and overstated the scope of the Zlib terms.

1.6.0 (August 13, 2026)

### New features
* **`ChaseLevDeque`** — lock-free single-producer multi-consumer work-stealing deque with dynamic resizing. Classic data structure for work-stealing schedulers.
* **`MpmcRingBuffer`** — bounded multi-producer multi-consumer ring buffer with power-of-two capacity and CAS-based push/pop.
* **`CpuSet`** — portable CPU affinity and NUMA topology facility. Supports thread-to-core binding, L2/L3 cache group detection, and cache-aware thread group building. Full support on Linux, Windows, and FreeBSD; topology-only on macOS.
* **`parallel_invoke`** — fork-join invocation of heterogeneous tasks. Schedules N-1 tasks to the pool and runs the last inline. Composes naturally with recursive divide-and-conquer.
* **`kAdaptive` parallel_for** — new chunking strategy inspired by Callisto-RTS (Harris/Kaestle, USENIX ATC 2015). The iteration space is partitioned into P contiguous stripes (one per worker), each consumed front-to-back via per-stripe atomic cursors. When a worker's stripe is exhausted, it steals from peers, preferring same-L3 victims for cache locality. Bitmasks prevent probing exhausted stripes. Competitive with TBB on SpMM benchmarks (3–12% faster at 8–32 threads, within noise at 64–192 threads on 1M-row workloads).
* **`when_any` combinator** — returns a future that completes when any input future is ready, with the index of the first completed future.
* **`DistributedRWLock`** — sharded reader-writer lock that spreads reader traffic across per-shard state to avoid a single contended cache line, with an OS-level writer drain rather than a spin. Defaults to 16 shards.
* **`granularity` option for `parallel_for`** — bounds the smallest unit of work a chunking strategy will hand to a worker, so loops with expensive per-iteration bodies can stop the scheduler from subdividing past the point where the split costs more than the work.
* **FreeBSD support** — native thread-pool wait/wake via the `_umtx_op` syscall, plus `CpuSet` CPU-affinity, NUMA-domain, and L2/L3 cache-topology queries built on `cpuset_getaffinity` and the `kern.sched.topology_spec` sysctl. (thanks bimokh!)

### Thread pool rework
* **Per-thread rings** — each worker thread gets a dedicated SPMC ring buffer (16 slots). `schedule()` distributes work round-robin across rings, eliminating central queue contention at high thread counts. Foundation for fork-join scheduling — threads check their own ring before the central queue.
* **Steal-ring scheduling** — shared steal rings (one per `kStealRingSharing` threads) provide a secondary work-distribution tier between the per-thread ring and the central queue, enabling same-group work stealing without central queue CAS contention.
* **Wake cascade** — replaced `wakeN()` bitmask scanning with a promote-seed cascade pattern (O(log N) wake latency). One thread is woken and propagates wakes through the group via pre-staged lambdas in per-thread rings. Pattern C cascade is within ±5% of the old scheme on all benchmarks while being 6x faster on the mandelbrot workload (reverting to old wakeN was +615% on mandelbrot).
* **Lean-spin warmup** — idle threads first check only their own ring (no central queue, no CAS contention) for `kSpinCheckInterval` iterations before engaging full work-finding machinery. Minimizes cache-line traffic from idle threads during sustained parallel_for bursts.
* **Fixed-spin termination** — replaced adaptive time-based spin backoff with a simple fixed iteration count (`kDefaultSpinLimit`). Eliminates `getTime()` calls from the idle path. Windows defaults to 200 iterations; Linux/macOS to 400. Platform constants are tunable via `-DDISPENSO_TUNE_FIXED_SPIN_ITERS` and `-DDISPENSO_TUNE_SPIN_CHECK_INTERVAL`.
* **Separate poll-mode / wake-mode timeouts** — poll-mode timeout (200µs Linux, 1ms Windows) controls how often threads check for work when wake signaling is disabled. Wake-mode backstop (100ms) bounds worst-case latency from rare races. Previously these shared a single confusing constant.
* **Unified thread loop** — `threadLoopWake` and `threadLoopPoll` merged into a single `threadLoopImpl<kUseWakeSleep>` template, eliminating code duplication.
* **`PoolWakeState` moved to `detail/`** — wake infrastructure is now properly namespaced under `dispenso::detail`.

### Performance improvements
* `OnceFunction` inline SBO storage: small functors (≤56 bytes) stored inline in a 64-byte cache-line-sized object, eliminating pool allocation for the common case. Bulk scheduling 19–49% faster (allocation elimination); futures tree 4–12% faster; graph scene 2–11% faster. Medium/large functor moves are 29–58% slower as expected (64B vs 16B copy), but these are rare in practice. (166-thread EPYC)
* `TaskCost` routing: dual-path dispatch for lightweight vs heavyweight tasks, reducing scheduling overhead for small tasks.
* Windows spin tuning: `spin_fixed_200` was ~6% faster (geomean across full tuning set) than the adaptive baseline on a 48-thread Xeon Platinum 8259CL.

### Bug fixes
* Fixed `try_pop_into` race in `MpmcRingBuffer`: read slot value before CAS in the last-element case to prevent use-after-overwrite.
* Fixed `NewThreadInvoker` rare Windows hang on process exit: pinned the module and bounded the shutdown drain.
* Fixed a lost wakeup that could strand a scheduled task indefinitely: `centralQueueNonEmpty_` is a cheap hint that lets spinning workers skip the central queue, but a worker clearing it after a failed dequeue could overwrite a concurrent producer's store, leaving that task queued while every worker believed the queue was empty. The sleep-timeout backstop could not recover it, because the wakeup path consults the same hint. A worker that wakes on the timeout rather than a signal now re-checks the queue and repairs the hint, bounding a strand to one sleep period.
* Fixed `scheduleBulkImpl` inline boundary oscillation: prevented enqueue/inline mode switching on every iteration.
* Fixed `-Wconversion` warning on narrow `parallel_for` index types.
* Fixed Doxygen warnings in OSS CI, and stopped extracting `NewThreadInvoker`'s private thread-tracking internals, which were reported as undocumented compounds.
* Fixed `util_test` warning suppression for Clang and GCC. The GCC arm is now restricted to GCC 13 and newer, which is where `-Wself-move` was introduced; on GCC 11 and 12 the unknown option made `#pragma GCC diagnostic` itself a warning and `-Werror=pragmas` turned that into a build failure.
* Fixed narrowing conversions in `EpochWaiter::waitFor`.
* Fixed OSS cross-platform build breaks on 32-bit targets and MSVC x86/x64, and an MSVC C3493 capture error.
* Fixed a `TaskSetTest` `TEST`/`TEST_P` suite-name collision.
* Replaced `rdtscp` with `lfence; rdtsc` in timing code — some simulators don't support `rdtscp`.
* Restored `ThreadWaiter` to make `NewThreadInvoker` safe at process exit.
* Added `static_assert` for trivially-copyable types in `ConcurrentObjectArena` copy constructor.
* Fixed `RWLock` livelock under oversubscription: pure spin loops in `lock_shared()`, `setWriteBit()`, and `lock_upgrade()` now yield after 256 iterations, preventing permanent writer starvation when thread count exceeds physical cores.

### fast_math (experimental)

**Still experimental.** The API is unstable and will change in future releases; it
remains gated behind the `DISPENSO_BUILD_FAST_MATH` CMake option. Do not depend on
signatures, header layout, or accuracy traits staying put.

* **SIMD backends now require FMA.** SIMD detection is centralized in one place, and a
  backend is only selected when the target provides fused multiply-add. Targets without
  FMA fall back to the scalar path rather than silently selecting a backend whose
  polynomials were tuned assuming fused arithmetic. This can change which backend is
  chosen for an existing build.
* Added functions: `pow`, `hypot`, `expm1`, `log1p`, `tanh`, `erf`, `sincos`, `sinpi`,
  `cospi`, `sincospi`.
* Added `rsqrt_approx`, `rsqrt`, `rcp_approx`, `rcp` with configurable accuracy.
* Improved accuracy using Sollya-generated minimax polynomials for `exp`, `exp10`,
  `asin`, `atan`, `acos`, `expm1`, `log1p`, and `tanh`. `cbrt` gained an FMA correction
  step, denormal safety, and a native SIMD `int_div_by_3`.
* Unified scalar and SIMD dispatch for `sin`/`cos`.
* Added SIMD building blocks: `shuffle`, `maskBits`, `maskLoad`/`maskStore`, `extract`,
  `testBit`, `kLanes`, `load`/`store`, `any_true`.
* Added `polyEval`, `hornerEval`, and `estrinEval` polynomial-evaluation abstractions.
* Added CUDA compilation support and exhaustive GPU correctness tests. **CUDA support is
  correctness-tested only — it has had no performance testing whatsoever.** Treat the GPU
  path as unmeasured for speed.
* Added unified SIMD test infrastructure covering accuracy and special values for both
  single- and two-argument functions, plus a bivariate ULP evaluation harness using
  Halton sampling.
* Fixed `log(-0.0f)` and `exp` overflow bounds handling.
* Truncated `exp10`'s Cody-Waite constant so the low-order term carries meaning.
* Ordered `expm1`'s bounds checks ahead of its `n == 0` shortcut, so out-of-range inputs
  are clamped before the shortcut can return an unclamped result.
* Documented that `convert_to_int`'s result for non-finite input is unspecified and must
  not be branched on.
* Relaxed test bounds where the hardware justifies it: one extra ULP for MSVC, and looser
  `rcp_approx`/`rsqrt_approx` bounds on ARM64.

### Benchmarks
* Added `mandelbrot_benchmark` — escape-time workload for testing dynamic load balancing with non-uniform per-pixel work.
* Added `spmm_benchmark` — sparse matrix-dense matrix multiply with power-law row distribution, realistic density (<1%), and 64 RHS columns.
* Added `mandelbrot_instrument` — standalone scheduler quality analysis tool (chunk distribution, affinity hit rate). Moved to `tools/`.
* Added `wake_cost_bench` — platform syscall cost measurement for wake tuning. Moved to `tools/`.
* Added benchmark runner infrastructure for Windows/Buck (`facebook/run_benchmarks_buck.py`), including resume support for interrupted runs.
* Added an Android (adb) benchmark runner that cross-compiles, pushes to a device, and emits the same result schema as the other runners.
* Added Windows tuning sweep results and data.
* Replaced the matplotlib chart pipeline (`generate_charts.py`, `update_benchmarks.py`) with an interactive Plotly dashboard (`scripts/generate_plotly_benchmarks.py`, output at `docs/benchmarks/index.html`).
* Results now record what produced them: compiler and C++ standard, CPU SKU or generation, and the versions of the comparison libraries (TBB, Taskflow, OpenMP, google-benchmark). The dashboard shows these per platform, so a number can be traced to the toolchain and libraries it was measured against.
* Per-benchmark timeouts scale with core count instead of using a flat value, so thread-scaling suites are not truncated on many-core machines.
* Trimmed the `mandelbrot` thread sweep and capped `rw_lock`'s write-heavy cases, cutting total runtime substantially without losing the shape of either curve.
* Refreshed the published results for all four platforms: Linux x64 (166-core EPYC Genoa), Windows x64 (60-core Xeon Gold), macOS ARM64 (M4 Pro), and Android ARM64 (Pixel 9 Pro XL).

### Documentation
* Added examples for `CpuSet`, `ChaseLevDeque`, `parallel_invoke`, `SmallVector`, `MpmcRingBuffer`, `SPSCRingBuffer`, `when_any`, and `kAdaptive` chunking.
* Documented the new public APIs in the Getting Started guide (containers, `when_any`, and adaptive chunking) and the README feature list.
* Added all missing public headers to `dispenso.h` umbrella include.
* Added C++20 concept constraints for `parallel_for` and graph SFINAE.
* Added a FAQ page and trimmed the README to improve the onboarding path.
* Standardized `#pragma once` placement across all headers.
* Documented the C++ standard choice in [docs/building.md](docs/building.md#c-standard): C++14 remains fully supported and is the CMake default, while C++17 replaces the bundled compatibility shims with standard facilities and C++20 turns the `DISPENSO_REQUIRES` constraints into real concepts.

### Build system and infrastructure
* Added CMake build for `tools/` directory (development utilities).
* Added three missing benchmark targets to Buck benchmark runner.
* Bumped GitHub Actions checkout to v5 (Node 20 deprecation).
* Removed dead `run_bench.bat` and duplicate `benchmarks/run_benchmarks.py`.
* Publish the benchmark dashboard to GitHub Pages, with the workflow permissions the deploy requires.
* Bumped CodeQL to v4.
* Gated the `for_each` list/set benchmarks behind `DISPENSO_BENCH_ALL_CONTAINERS`.
* The documentation build now requires Doxygen 1.11.0 or newer, verified in CI. Releases 1.9.2 through 1.9.8 fail to resolve markdown links to pages carrying an explicit `{#label}` anchor. The CI job installs a pinned Doxygen, checked against a pinned SHA-256, rather than whatever the runner image happens to ship.

1.5.1 (March 28, 2026)

### Bug fixes
* Fixed `__ulock_wait`/`__ulock_wake` usage on macOS versions prior to 10.12 and on PowerPC where these APIs are unavailable. The ulock path is now guarded behind a runtime version check with `pthread_cond` fallback.
* Fixed ARM64 Windows build failure: `notifier_common.h` incorrectly defined `_ARM_` (32-bit ARM) instead of `_ARM64_` on ARM64 Windows, causing `winnt.h` to reference missing 32-bit ARM intrinsics.
* Fixed `platform.h` version macros not being updated for 1.5.0 release (were stuck at 1.4.1)
* Removed vestigial `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` from CMakeLists.txt. All public APIs now use proper `DISPENSO_DLL_ACCESS` annotations; the blanket export is no longer needed and is prohibited by vcpkg's maintainer guide.

### Build system
* Added `DISPENSO_USE_SYSTEM_CONCURRENTQUEUE` CMake option to use system-installed `moodycamel::concurrentqueue` instead of bundled copy (default OFF), for vcpkg compatibility
* Export C++ standard requirement via `target_compile_features` so downstream consumers compile with at least the same standard dispenso was built with
* Respect `BUILD_SHARED_LIBS` for `DISPENSO_SHARED_LIB` default, allowing vcpkg to control static/shared linkage

### Infrastructure
* Added package manager release automation script (`scripts/update_package_managers.py`) with post-write checksum verification, platform-aware testing, and PR body templates following each repo's CONTRIBUTING.md
* Added CodeQL security analysis workflow scoped to main branch
* Added package manager badges (vcpkg, Conan, Homebrew, MacPorts) to README
* Added release checklist documentation

1.5.0 (March 22, 2026)

### New features
* Added `SmallVector` container with configurable inline storage, reducing heap allocations for small collections
* Added `SPSCRingBuffer` lock-free single-producer single-consumer ring buffer with power-of-two optimization
* Added `scheduleBulk(count, generator)` API to ThreadPool, TaskSet, and ConcurrentTaskSet for efficient bulk task submission with reduced atomic contention
* Added random-access iterator specialization for `for_each_n`, with iterator category dispatch for optimal chunk boundary computation
* Added Mac futex-based wakeup using `os_sync_wait_on_address` (macOS 14.4+) with `__ulock_wait` fallback
* Added C++20 concept constraints for better error messages when template requirements aren't met
* Added experimental `fast_math` sublibrary with SIMD-accelerated math functions including `log2`, `exp2`, `exp`, `exp10`, `cbrt`, `sin`, `cos`, `asin`, and `atan2` with configurable accuracy/performance trade-offs and multiple SIMD backends (SSE4.1, AVX2, AVX512, NEON, Highway). **API unstable** — gated by `DISPENSO_BUILD_FAST_MATH` CMake option
* Added benchmark runner and chart generation scripts with multi-platform support
* Added interactive Plotly.js benchmark dashboard generator

### Performance improvements
* ThreadPool atomics simplification: replaced 3 per-task tracking atomics with `numSleeping_` + batched `workRemaining_` decrements, reducing per-task atomic operations from 5-6 to ~1 (+24% geometric mean across 568 benchmark tests)
* ThreadPool wakeup heuristic: reduced futex calls from ~1M to ~11K by only waking when capacity cannot cover queued work; `mostly_idle` benchmark 2.6x faster
* Cache-line alignment for `poolLoadFactor_` and `numThreads_` to reduce false sharing (L1 cache miss rate 16.33% → 6.92% on `schedule()` hot path)
* Graph executor optimizations: `SmallVector` for node dependents, pre-reserve capacity, inline continuation (build_big_tree 1.95x faster, build_dep_chain 2.14x faster)
* Serial pipeline SPSC optimization: dedicated executor with ring buffers for fully-serial pipelines (~33% faster)
* Inline continuation for serial pipeline stages (scheduling overhead reduced ~3x)
* Bulk wakeup with threshold-based `wakeN()`/`wakeAll()` selection for efficient bulk scheduling
* `for_each_n` converted to `scheduleBulk`: 2.1x faster at 32 threads, 1.6x at 64 threads for 100M elements
* `parallel_for` kAuto bulk scheduling: trivial_compute 52ms → 19ms at 192 threads (matching TBB)
* ConcurrentVector: non-atomic buffer pointer cache for read-hot paths (disabled on ARM), inline asm `bsr` for `detail::log2` on x86, and platform-adaptive `bucketAndSubIndexForIndex` fast path
* `OnceFunction` devirtualized: replaced vtable-based dispatch with direct function pointer, eliminating indirect call overhead
* `TaskSet`/`ConcurrentTaskSet` noWait path: replaced `shared_ptr<Atomic>` with pool-allocated single-atomic chunk index, reducing allocation overhead

### Infrastructure
* Benchmark runner (`run_benchmarks.py`) with JSON output and machine info collection
* Chart generator (`generate_charts.py`) with specialized visualizations per benchmark suite
* Multi-platform benchmark composition (`update_benchmarks.py --compose`) for unified documentation
* Prefer system-installed GoogleTest, Taskflow, and TBB in CMake with FetchContent fallback
* Added oneTBB compatibility via `tbb_compat.h` wrapper for `task_scheduler_init`
* Added BUCK targets for `idle_pool_benchmark`, `nested_pool_benchmark`, `for_each_benchmark`, and `locality_benchmark`

### Documentation
* Added examples directory with compilable example programs for each feature
* Added Getting Started guide (`docs/getting_started.md`) with inline code snippets from examples
* Added OpenMP migration guide (`docs/migrating_from_openmp.md`)
* Improved README clarity, discoverability, and feature descriptions

### CI and build improvements
* Comprehensive CI matrix: 11 jobs covering 3 architectures (x64, x86, ARM64), 3 OSes, 3 compilers (GCC, Clang, MSVC), C++14/20, TSan/ASan, code coverage, and Doxygen builds
* Added codecov.yml for enforcing 92% code coverage threshold

### Bug fixes
* Fixed ABI mismatch between exception and no-exception builds: `TaskSetBase` and `FutureImplResultMember` had conditionally compiled members that shifted struct layout depending on `-fno-exceptions`, causing crashes when translation units disagreed. Exception-related data members are now always present in the layout (with zero runtime cost when exceptions are disabled). **Note:** this changes the ABI for builds that previously used `-fno-exceptions`; recompile all code against 1.5 headers if mixing exception modes.
* Fixed `ConcurrentTaskSet` parent stack overflow when tasks recursively schedule to the same task set: self-recursive inlining via `tryExecuteNext()` repeatedly pushed the same `TaskSetBase*` onto the thread-local parent stack (depth limit 64), causing an abort under heavy inlining. Fix skips redundant push/pop when the TaskSet is already the current parent.
* Fixed pipeline `kLimited` scheduler `wait()` losing late-arriving items: the LIMITED path only drained the local queue without waiting for in-flight items, so items enqueued by a previous stage's CTS task after the drain could be permanently orphaned. Fix replaces the drain-only loop with an `outstanding_`-based spin that ensures all items complete, with `tryExecuteNext()` to keep the calling thread productive.
* Fixed `parallel_for` with `kAuto` chunking incorrectly falling back to static chunking when `maxThreads` was left at default
* Fixed `NoOpIter` missing iterator trait typedefs for C++20 compliance
* Fixed `NoOpIter::operator*()` / `operator[]` static local data race
* Fixed SmallBufferAllocator unsigned underflow where `allocSmallBuffer<1/2/3>()` returned nullptr instead of a 4-byte block
* Fixed `cpuRelax()` being a no-op on MSVC (missing `_mm_pause()` / `__yield()` intrinsics)
* Fixed x86 Windows build issues
* Fixed Doxygen documentation warnings
* Fixed pipeline exception safety: exceptions thrown in pipeline stage functors are now caught and propagated to the caller via `ConcurrentTaskSet`. Added RAII guards for stage resource cleanup, `OnceFunction::cleanupNotRun()` for proper deallocation of unexecuted tasks, and a deadlock fix in the `kLimited` scheduler's resource spin loop when exceptions leave no threads to release resources.
* Fixed MSVC lambda capture for constexpr variable
* Fixed `idle_pool_benchmark` fairness (loop bound, static scheduling, and pool placement)
* Fixed `nested_for_benchmark` incorrect loop bound, static scheduling, and pool placement

### Test improvements
* Added comprehensive tests for thread_pool spin-poll with sleep mode
* Added comprehensive task_set edge case tests
* Added comprehensive tests for concurrent_object_arena
* Added edge case tests for pool_allocator
* Added timing tests for getTime() function
* Added tests for Graph/Subgraph accessors and BiPropNode edge cases
* Added `SmallVector` test suite (43 tests)
* Added `SPSCRingBuffer` test suite (47 tests)
* Improved overall test coverage from ~89% to 96.3% (dispenso source only, excluding stdlib and third-party)

1.4.1 (January 5, 2026)

### Bug fixes and build improvements
* Fixed clock frequency calculation for mac-arm platforms
* Addressed potential race condition at TimedTaskScheduler construction
* Adjusted build platforms for better compatibility

1.4 (January 2, 2025)

### Efficiency improvements, bug and warning fixes
* Added some benchmarks and comparison with TaskFlow (thanks andre-nguyen!)
* Fixed compilation when compiling with DISPENSO_DEBUG (thanks EscapeZero!)
* Improved efficiency on Linux for infrequent thread pool usage.  Reduces polling overhead by 10x by switching to event-based wakeup instead of spin polling.
* Fix C++20 compilation issues (thanks aavbsouza!)
* Fix several build warnings (thanks SeaOtocinclus!)
* Add conda package badge, disable gtest install (thanks JeongSeok Lee!)
* Solved rare post-main shutdown issues with NewThreadInvoker
* Fixed test issues for 32-bit builds
* Fixed broken test logic for test thread IDs
* Fixed various build warnings

1.3 (April 25, 2024)

### Bug fixes, portability enhancements, and small functionality enhancements

* Fixed several generic warnings (thanks michel-slm!)
* cpuRelax added for PowerPC and ARM (thanks barracuda156!)
* Added missing header (thanks ryandesign!)
* Try to detect and add libatomic when required (thanks for discussions barracuda156!)
* Enable small buffers from small buffer allocators to go down to 4 bytes (thanks for discussion David Caruso!).  This is handy for 32-bit builds where pointers are typically 4 bytes
* Ensure that NOMINMAX is propagated for CMake Windows builds (thanks SeaOtocinclus!)
* Fix some cases using std::make_shared for types requiring large alignment, which is a bug prior to C++17 (thanks for help finding these SeaOtocinclus!)
* Set up CI on GitHub Actions, including builds for Mac and Windows in addition to Linux (thanks SeaOtocinclus!)
* Add an envinronment variable `DISPENSO_MAX_THREADS_PER_POOL` to limit max number of threads available to any thread pool.  In the spirit of `OMP_NUM_THREADS`.  (thanks Yong-Chull Jang!)
* Slight change of behavior w.r.t. use of `maxThreads` option in `ForEachOptions` and `ParForOptions` to limit concurrency the same way in both blocking and non-blocking `for_each` and `parallel_for` (thanks Arnie Yuan!)
* Various fixes to enable CMake builds on various 32-bit platforms (thanks for discussions barracuda156!)
* Updates to README

Known Issues:
* Large subset of dispenso tests are known to fail on 32-bit PPC Mac.  If you have access to such a machine and are willing to help debug, it would be appreciated!
* NewThreadInvoker can have a program shutdown race on Windows platforms if the threads launched by it are not finished running by end of main()

1.2 (December 27, 2023)

### Bug fixes and functionality enhancements

* Several small bug fixes, especially around 32-bit builds and at-exit shutdown corner cases, and TSAN finding benign races and/or causing timeout due to pathological lock-free behaviors in newer versions of TSAN
* Improve accuracy of `dispenso::getTime`
* Add C++-20-like `Latch` functionality
* Add mechanism for portable thread priorities
* Add a timed task/periodically scheduled task feature.  Average and standard deviation of the accuracy of `dispenso::TimedTaskScheduler` are both much better than `folly::FunctionScheduler` (from 2x to 10x+ depending on settings and platform)
* Enhancements to `parallel_for`
  * Add an option that allows to automatically reduce the number of threads working on a range if the work is too cheap to justify parallelization.  This can result in 3000x+ speedups for very lightweight loops
  * Resuse per-thread state containers across parallel for calls (these must block in-between, or be thread-safe types)
  * `parallel_for` functors may now be called with an input range directly instead of requiring a ChunkedRange.  This is as simple as providing a functor/lambda that takes the additional argument, just as was previously done with `ChunkedRange`.  `ChunkedRange`s still work, and this is fully backward compatible
* `ThreadPool`s have a new option for full spin polling.  This is generally best avoided, and I'd argue never to use this for the default Global thread pool, but can be useful for a subset of threads in systems that require real-time responsivity (especially, can be combined with the thread priority feature also found in this release)
* Task graph execution (thanks Roman Fedotov!).  Building and running dispenso task graphs is typically 25% faster than the (already excellent) `TaskFlow` library in our benchmarks.  Additionally, we have a partial update feature that can enable much faster (e.g. 50x faster) execution in cases where only a small percentage of task inputs are updated (think of per-frame partial scene updates in a game)

1.1 (October 1, 2022)

### Performance and functionality enhancements

* CMake changes to allow install of targets and CMake dispenso target exports (thanks jeffamstutz!)
* Addition of typical container type definitions for ConcurrentVector (thanks Michael Jung!)
* Large performance improvements for Futures and CompletionEvents on MacOs.  Resulted in order-of-magnitude speedups for those use cases on MacOs.
* Addition of new benchmark for performance with infrequent use of `parallel_for`, `for_latency_benchmark`
* Fixes to ensure `parallel_for` works with thread pools with zero threads (thanks kevinbchen!).  Further work has been done to ensure that thread pools with zero threads simply always run code inline.
* By default, the global thread pool uses one fewer thread than the machine has hardware threads.  This behavior was introduced because dispenso very often runs on the calling thread as well as pool threads, and so one fewer thread in the pool can lead to better performance.
* Update googletest version to 1.12.1 (thanks porumbes!)
* Add a utility in dispenso to get a thread ID, `threadId`.  These 64-bit IDs are unique per thread, and will not be recyled.  These values grow from zero, ensuring the caller can assume they are small if number of threads also is small (e.g. you won't have an ID of `0xdeadbeef` if you only run hundreds or thousands of threads in the lifetime of the process).
* Add a utility, `getTime`, to get time quickly.  This provides the double-precision time in seconds since the first call to `getTime` after process start.
* Use a new scheduling mechanism in the thread pool when in Windows.  This resulted in up to a 13x improvement in latency between putting items in the pool and having those items run.  This scheduling is optional, but turned off for Linux and MacOs since scheduling was already fast on those platforms.
* Optimizations to enable faster scheduling in thread pools.  This resulted in a range of 5% to 45% speedup across multiple benchmarks including `future_benchmark` and `pipeline_benchmark`.
* Fixed a performance bug in work stealing logic; now dispenso outperforms TBB in the `pipeline_benchmark`
* Added a task set cancellation feature, with a relatively simple mechanism for submitted work to check if it's owning task set has been cancelled.  When creating a task set, you can optionally opt into parent cancellation propagation as well.  While this propagation is fairly efficient, it did create a noticeable impact on performance in some cases, and thus it was decided to allow this behavior, but not penalize performance for those who don't need the behavior.

1.0 (November 24, 2021)

### dispenso initial release
