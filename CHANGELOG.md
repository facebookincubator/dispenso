1.7.0 (December 8, 2026)

dispenso 1.7 rebuilds the thread pool's scheduling around fork-join jobs and work stealing. A blocking loop publishes one job that pool threads claim work from, instead of queuing a task per thread; task sets, the new waiting `parallel_invoke` and graphs spread work through per-thread work-stealing deques; and pipelines run as one job of participants. Waking, idling and memory placement were reworked to match, and an external review of the code (by [@bigerl](https://github.com/bigerl), among others) led to fixes for many long-standing bugs, mostly in exception safety and in waits. Times below are from a two-socket 112-thread Xeon unless they say otherwise; the benchmark dashboard compares dispenso with TBB, OpenMP, Taskflow and folly on Linux, Windows, macOS and Android.

### Compatibility
* Code compiled against an earlier dispenso must be rebuilt. Public types change layout, among them `ThreadPool` (1408 to 1664 bytes on Linux x86-64), `TaskSet` (256 to 640), `ConcurrentTaskSet` (256 to 512), `CompletionEvent` and `Latch` (4 to 8), and inline code in the headers changes with them. The shared library's soname now carries the minor version, `libdispenso.so.1.7` (was `libdispenso.so.1`; `libdispenso.1.7.dylib` on macOS), so a program or library built against another minor release fails to load rather than misbehave; packages that ship dispenso as a shared library should rebuild everything that links it. Each later minor release gets its own soname, since dispenso's ABI may change in minor releases.
* A thread waiting in a blocking `parallel_for`, `for_each` or another fork-join algorithm now runs only work its loop depends on (the loop's own chunks, and loops opened from inside them), and a `TaskSet` or `ConcurrentTaskSet` wait stops running other queued work once its own tasks are done. Work taken on otherwise kept the caller from returning for as long as it ran, and could deadlock (a hang a test hit on Windows). Code that counted on a waiting thread running unrelated work should not; see the new page on blocking and deadlock below.
* `globalThreadPool()` starts with `CpuSet::availableCount() - 1` threads instead of `std::thread::hardware_concurrency() - 1`: one per hardware thread the process may run on, so a process confined by `taskset`, a cpuset or a Windows job object no longer oversubscribes, and on Windows machines with several processor groups the pool counts every group. Unrestricted, the count is the same.
* On Linux machines with several NUMA nodes, a `ThreadPool` binds each thread to one node's CPUs (within the process's affinity mask; threads move freely within the node): a pool of up to 8 threads stays on its creator's node when that node has CPUs to spare, a larger one spreads over the nodes starting with the creator's. Build with `DISPENSO_POOL_NUMA_SPREAD=0` to leave placement to the OS. See Performance below for what it gains and costs.
* `setCurrentThreadPriority()` and `getCurrentThreadPriority()` are deprecated and not recommended for new code; they keep working through 1.x. One four-level scale cannot say what the platforms offer (CPU share, wake-up latency, real-time deadlines), and on Windows `kHigh` and `kRealtime` change the priority class of the whole process; `priority.h` says what to use meanwhile, and a per-thread replacement that reports what it applied is planned (`docs/development/proposals/thread_priority.md`). `ThreadPriority`, as `TimedTaskScheduler` takes it, is not deprecated, and its docs now recommend the default `kNormal`. `setCurrentThreadPriority()` also now returns false where it used to report success without doing what was asked (Windows `kRealtime` in a process that is not elevated; Linux `kLow` back to `kNormal` without `CAP_SYS_NICE`); see Bug fixes.
* Deprecations now warn in C++14 builds too (`DISPENSO_DEPRECATED` is `[[deprecated]]` in every language mode; enumerators such as `ParForChunking::kAuto` use the compiler's own attribute before C++17). Define `DISPENSO_NO_DEPRECATION_WARNINGS` to silence them, e.g. in a build that treats warnings as errors.

### Performance improvements

**Loops as fork-join jobs.** Blocking `parallel_for` (static, `kAdaptive` and explicit chunks) and `for_each_n` publish one job that pool threads claim from, instead of queuing a task per thread. The pool tracks completion with per-chunk mailboxes (a cache line each, no shared counter), a technique from [citor](https://github.com/Lallapallooza/citor) by [@Lallapallooza](https://github.com/Lallapallooza), whose fork-join numbers were also the bar this work set out to reach.
* Static loops: a back-to-back loop over 1M elements takes 26-27 us at 64-112 threads instead of 70-97 us with a task per thread. Each chunk still calls its own copy of the functor.
* `kAdaptive` loops: each slot owns a contiguous stripe and claims from its front in pieces sized to about 5 us at the stripe's measured rate; a slot that runs dry steals half a victim's remaining range, trying SMT siblings, then its L3, then the rest, in an order built from the machine's actual nesting of caches and NUMA nodes. `locality_benchmark`'s adaptive loop over 100K elements takes 0.43 ms at 128 threads instead of 8.4 ms with tasks.
* Explicit-chunk loops run on the adaptive job with the chunk as the unit (each call still gets exactly one chunk): `chunked_simd_benchmark` runs 2-7x faster than with tasks on one socket and 8-16x faster at 64-112 threads. `for_each_n` is 48-67% faster at 4-32 threads over 1000 elements.
* Threads stay warm between jobs that come close together (a spin window from moving averages of the gap between jobs and their length, only while both are at most 300 us), so a loop after a 20-50 us serial gap takes about 28 us, and isolated or long jobs cost no extra CPU. A loop with no more items than one thread needs runs inline (about 30 ns for one item).
* A pool keeps 8 job entries, so loops started at the same time from tasks, graph nodes or region tasks still run as jobs, and a job opened while another runs wakes every sleeping group itself: five tasks each running a 10M-element loop take 8.9 ms (TBB's `task_group`: 8.3 ms).

**Work stealing for task sets.** A `ConcurrentTaskSet` task that schedules more tasks from a pool thread pushes them onto that thread's own deque and runs them itself, newest first, when its body returns (as TBB's and Cilk's workers do); idle threads steal through steal tokens, and each thread counts its own pushes and completions, so a spawn writes no line other threads write. A `TaskSet` used on a pool thread runs on one work-stealing job the pool shares among its task sets, so a set still costs nothing to make. `nested_pool` (task sets inside tasks) is now ahead of TBB in every case (112 threads, 10000 tasks: 10.5 ms against TBB's 16.5 ms). A pool thread also runs a task it schedules inline only once 3x the thread count of work is outstanding (was 1.5x), and reads the pool's shared count of queued work less often, so work scheduled from many pool threads at once keeps spreading.

**Job regions, graphs and pipelines.**
* Waiting `parallel_invoke` and `JobRegionExecutor` (new, below) run on job regions: per-participant deques, with idle participants helping other open jobs (a loop a region task started), leaving the region after a wait learned per thread (ski-rental, after Karlin et al.) and coming back through rejoin tokens. Each region takes one block from a new cache of job descriptor blocks.
* `ConcurrentTaskSetExecutor` splits a graph's many start nodes into ranges that threads pass through their deques, splitting again while their deque is empty (lazy binary splitting, Tzannes et al., PPoPP 2010), instead of a task per start node: `graph_benchmark`'s big tree runs in 1.1 ms (Taskflow 54-68 ms, TBB's flow graph 149 ms). Adjacent runs of expensive start nodes can be slower; `JobRegionExecutor` handles those shapes best.
* `pipeline` with stages after its generator runs as one job of participants instead of a task per item per stage: a participant carries its item through the following stages while each has a free slot (as TBB carries tokens, and PIPER, Lee et al., SPAA 2013), items wait on per-core lanes of the stage they are queued for, and idle participants drain later stages before generating more (Sanchez et al., PACT 2011). `mixed_workload`'s pipeline frame takes 550 us at 112 threads (TBB 2116 us). The API and its guarantees are unchanged.

**Waking and idling.**
* Tasks from `TaskCost::kHeavy` task sets and futures go to the pool's central queue, where whichever thread is free first takes them, instead of being reserved for the thread being woken (each waited for that thread's wake-up, about 10 us). Sleepers wake through a wake chain after the Go runtime scheduler's spinning threads (D. Vyukov, *Scalable Go Scheduler Design Doc*): a producer wakes a thread only while fewer than two are looking for work, and a thread that finds work wakes the next (two, for a deep backlog), so bursts ramp up without waking threads that find nothing. Bulk schedules to the central queue wake the same way.
* Wakes go to the waker's NUMA node first, so light work stays on a few threads near the waker and the rest stay asleep; on Windows a group wake wakes one thread per wake asked for instead of the whole group.
* Completing a `Future`, `CompletionEvent` or `Latch`, or releasing an `RWLock` reader, skips the futex wake system call when nobody waits (the event counts its waiters in its status word), and `Future::wait()` spins briefly before sleeping.

**Memory placement and startup.**
* Hot scheduler state is spaced by the new `kDestructiveInterferenceSize` (128 bytes on x86, where the prefetcher fetches lines in pairs). What pool threads read of a task set shares its first line, so a caller's data next to the set does not slow it; a `ConcurrentTaskSet`'s counts, job descriptors and a pool's job entries sit in 4 KB isolation blocks (several to a page where pages are larger), and `DISPENSO_NO_REGION_ISOLATION` trades the isolation for memory.
* NUMA placement (see Compatibility) keeps a new pool's threads from crowding one node; small pools kept beside their creator run queue-fed work 1.4-2x faster than spread over both sockets. A 4-thread loop whose data fits two sockets' L3 but not one is 20-45% slower than with the OS's placement (about level with TBB).
* In shared-library builds, scheduling and small-buffer allocation no longer call into the library: each module keeps a thread-local pointer to the thread's scheduler records and buffer caches. With indirect-branch mitigations each of those calls mispredicted.
* `ConcurrentVector` keeps freed buckets of 64 KB or more for reuse in a per-NUMA-node cache (budgeted from the memory available to the process; `DISPENSO_BUFFER_CACHE_BYTES` overrides it), and indexes with no branches: appending 1M `int`s from all threads takes 50 ms instead of 87-97 ms (TBB 57-62 ms), indexing 1M elements 1.04 ms instead of 1.56 ms (TBB 1.22 ms).
* A process using dispenso's timer starts about 45 ms sooner on x86 Linux and Windows: the timestamp counter's rate is measured over 5 ms instead of 50 ms, pairing each counter reading with the tightest of a few clock readings so no accuracy is lost (reported by [@bigerl](https://github.com/bigerl)).
* Timed tasks keep their deadlines under load: the timer thread spins through the last stretch before a deadline, sleeps on a high-resolution timer on Windows (mean lateness 50-140 us instead of 180-390 us), and runs at raised priority at `kNormal` on Windows and macOS.
* `SPSCRingBuffer` starts its elements on a cache line of their own, away from the producer's index (reported by [@bigerl](https://github.com/bigerl)).

### New features
* `parallel_invoke(f...)` and `parallel_invoke(pool, f...)` return once every functor has finished, like `tbb::parallel_invoke`, so recursive divide-and-conquer needs no task set; nested calls wait only for their own functors. `tree_benchmark`'s light binary tree builds in 0.13 ms (small) and 2.5 ms (large), against 0.18 and 3.7 ms for TBB. For short bursts at high thread counts the `ConcurrentTaskSet` form is still cheaper.
* `JobRegionExecutor` runs a `Graph` or `BiPropGraph` on a `ThreadPool` and returns when it is done, with no task set: `graph_benchmark`'s big tree runs in 0.64 ms (Taskflow 59 ms, TBB's flow graph 206 ms).
* `ParForOptions::nestedFanOut` lets a `parallel_for` nested in another on the same pool fan out across the pool instead of running inline (`nestedFanOutMinItems`, default 1024, keeps small ones inline): nested loops over a few large inner loops run 3.5-13x faster, level with TBB.
* `CpuSet` placement queries: `currentNumaNode()`, `numaNodeOf(cpu)`, `l2GroupOf(cpu)`, `l3GroupOf(cpu)`, `cpuQueryIsCheap()` and `proactiveTryCacheCpuId()`. On Linux with glibc's rseq registration `currentHardwareThread()` reads the kernel's value directly (about 6 ns instead of 15 ns); on macOS 11 and later it returns the calling thread's CPU (it was always unknown), and on Apple silicon `cacheGroups(1)` and `cacheGroups(2)` report the performance and efficiency clusters.
* `kDestructiveInterferenceSize` (`platform.h`): the spacing that keeps one thread's writes from slowing another's reads.
* `ChaseLevDeque::bottomIndex()` returns the position of the owner's next push, so a scheduler can mark it before pushing a group and later pop only above the mark.

### Bug fixes

**Scheduling and waits**
* Pool threads no longer sleep through wakes meant for them: a targeted wake marked one sleeper but signalled the group's shared futex, which may wake another, and the marked thread slept on until its wait timed out (queued tasks waited up to 18 ms under heavy task-set trees). Wakes are now claimed per group.
* A task scheduled onto a mostly idle pool no longer waits up to 100 ms for a sleeping thread's timeout: a thread finding the central queue empty could clear the pool's "queue has work" flag over a task just enqueued. Each enqueue now pairs with the last thread going to sleep, which looks at the queue once more (as in the Go runtime scheduler). To keep enqueues cheap, the producer's side is a compiler barrier and the parking thread issues a process-wide barrier (`membarrier` on Linux and FreeBSD 14.1+, `FlushProcessWriteBuffers` on Windows; elsewhere a full fence), shared among small pools parking at once.
* Work scheduled while another thread resizes the pool is no longer stranded.
* Timed waits last the time asked. On Apple silicon with macOS 14.4 or later every timed wait lasted a 42nd of it since 1.5.0 (nanoseconds passed as mach ticks), so `CompletionEvent::waitFor` returned early and idle pool threads woke about 400 times a second (an idle 10-thread pool on an M5 now uses 1.3 ms of CPU a second instead of 48.5 ms). On 32-bit Linux targets built with a 64-bit `time_t` (Debian and Ubuntu armhf since 2024, musl 1.2 and later) the futex call read the timeout as zero, so every timed wait returned at once and idle threads spun; this was also in 1.6.
* `TaskSet::wait()` and `ConcurrentTaskSet::wait()` reset the set's canceled state once every task has finished, as documented, including when they rethrow a task's exception; before, every task scheduled on the set afterwards was skipped. A `scheduleBulk` whose generator throws, a `schedule` whose task throws while it is moved into the set, and a `Future::then` on a set whose continuation throws while being placed no longer leave `wait()` waiting forever (a throwing bulk schedule to the central queue also no longer breaks the queue).
* `when_any(...).get()` returns as soon as any input is ready; it waited for the first input, so speculative search gained nothing (127 us against 120 us serial; now 43-55 us). It runs an unstarted input itself when nothing else can, so it cannot strand.
* A `Latch`, `CompletionEvent` or `RWLock` can be destroyed as soon as a wait on it returns (the releasing operation touched the object after the waiter could see it complete), and `Latch` counts above `INT_MAX` and `count_down(n)` with `n > 1` work. The portable `EpochWaiter` no longer misses a wake between a waiter's check and its wait. The new `DISPENSO_PORTABLE_NOTIFIERS` option tests the portable waits on any platform.
* A `Future`'s shared state is freed only after the destroying thread has seen every other owner's writes (on ARM and POWER the result's destructor could miss them; reported by [@bigerl](https://github.com/bigerl)), and continuations no longer leak small buffers.
* `ChaseLevDeque` no longer races between a thief's read of a slot and the owner overwriting it after a wrap (slots are relaxed atomic words, as in Lê et al., PPoPP 2013).
* `parallel_for` over explicit chunks is exception safe when it falls back to tasks (a throwing chunk left workers claiming from the caller's stack frame, and a non-waiting loop leaked its index; reported by [@bigerl](https://github.com/bigerl)), and a non-waiting one no longer races with freeing its index. Adaptive loops no longer hang intermittently under ThreadSanitizer.
* Task sets nested more than 64 deep on one thread no longer write past the thread's record of parents (memory corruption in release builds; also in earlier releases).
* Destroying a `TimedTask` on the pool thread that would run its next invocation no longer hangs; a periodic task whose callback returns `false` while another invocation runs no longer destroys the callback under it; move-assigning a `TimedTask` cancels the one it replaces; a callback may replace or drop its own handle; and a task whose callback throws can be destroyed. A `TimedTaskScheduler` whose priority the OS refuses no longer retries it on every pass with its queue locked.

**Containers, allocators and utilities** (most reported by [@bigerl](https://github.com/bigerl))
* Exception safety throughout: `ConcurrentVector` (constructors, `assign`, `insert`, `erase` and growth; a throw during growth leaves gaps that `clear()` and the destructor skip), `SmallVector` (growth, `resize` and constructors leave the vector unchanged and leak nothing; moves are `noexcept` only when `T`'s are), `OnceFunction`, `OpResult` (no double destruction, and a moved-from value is destroyed, as with `std::optional`), `ConcurrentObjectArena`, `ResourcePool`, `SPSCRingBuffer`'s batch operations, `Graph::addNode`, `AsyncRequest::tryEmplaceUpdate`, and `PoolAllocator` and the small buffer allocator (they released no lock when allocating a slab threw).
* `OnceFunction` no longer corrupts callables whose captures point into themselves (a short `std::string` under libstdc++): moves byte-copied them, which crashed `pipeline_example` and affected every `OnceFunction`-based API.
* `ConcurrentVector`: `insert` and `erase` destroy what they replace and remove; `ConcurrentVector<int> v(5, 3)` makes five 3s; single-pass input iterators work; ranged growth no longer sleeps while waiting for another thread's bucket (since 1.2.0).
* `SmallVector` appends and resizes from one of its own elements correctly, and honours `alignof(T)` on the heap. `ResourcePool` and `ThreadPool`'s per-thread data (in C++14 builds) honour over-alignment.
* `ConcurrentObjectArena` destroys its elements, copies without reading uninitialized pointers, and frees what a throwing constructor built.
* `ResourcePool` destroyed with a resource still out reports it and aborts (release builds waited forever). `MpmcRingBuffer` keeps 64-bit positions on every target (a non-power-of-two buffer stopped working after 2^32 operations with a 32-bit `size_t`). `PoolAllocator` with a slab smaller than a chunk no longer overruns the slab. `allocSmallBuffer` rejects block sizes that are not powers of two at compile time (they got a block from the class below).
* `dispenso::alignedMalloc` returns `nullptr` on failure as documented, and allocations built on it throw `std::bad_alloc` instead of crashing.
* Pipelines: a single-stage pipeline on a pool with no threads runs its stage, and `stage(f, limit)` accepts a named functor. Graphs: `biPropDependsOn` merging two bidirectional sets moves every member, so `ForwardPropagator` no longer leaves nodes stale.

**Thread priority**
* On Linux, `setCurrentThreadPriority()` sets the nice value outright (asking for `kLow` twice gave 19), leaving `kRealtime` leaves `SCHED_FIFO`, and `kHigh` uses `CAP_SYS_NICE` where the thread has it; on macOS leaving `kRealtime` restores the standard policy; and the calls now report the cases where the OS refused (see Compatibility).

**Headers and portability**
* Headers no longer leak names into user code: `DO_PRAGMA` is `DISPENSO_DO_PRAGMA`, `graph.h` and `graph_dot.h` no longer declare a global `detail` namespace, and on Windows no dispenso header includes `<windows.h>` parts (`near`, `far`, `min`, `max`) or leaves `_AMD64_`-style macros defined. `graph_dot.h` can be included on its own.
* MSVC builds get C++17 and C++20 features without `/Zc:__cplusplus` (the new `DISPENSO_CPLUSPLUS` uses `_MSVC_LANG`). `fast_math` compiles with MSVC without `_USE_MATH_DEFINES` (double constants added) and without GCC's `-Wignored-attributes` warnings (new `SseRawFloat`, `AvxRawFloat`, `Avx512RawFloat` aliases).
* GCC builds targeting macOS before 11 (Intel Macs on 10.15, say) load there: `pthread_cpu_number_np`, which exists from macOS 11, is now looked up at run time under GCC, as Clang already did. Bulk scheduling falls back to tokenless enqueue when a producer token could not allocate (and GCC 14's 369 `-Wstringop-overflow` warnings are gone).

### Documentation
* A new page, "Blocking and deadlock" (`docs/blocking_and_deadlock.md`), states what tasks may block on and lists the ways to deadlock; `Future`'s docs no longer claim `get()` work-steals.
* The TBB migration guide maps `serial_in_order` correctly (dispenso stages do not keep order) and explains stage limits (reported by [@bigerl](https://github.com/bigerl)). The Latch example no longer deadlocks on small machines. The README leads with installation and choosing an API; broken API reference links are fixed; the documentation site has a dark mode.
* The benchmark dashboard was corrected throughout: dispenso lines were missing from simple_for and nested_for, three pool charts showed times 1000x too small, missing results were drawn as zero-time bars, zoomed ranges were shifted, `_reference` cases were charted, and several suites had empty or misleading charts. It now publishes the recommended dispenso method per workload, shows process CPU for idle_pool, and records each run's setup.

### Build system
* Shared builds export `DISPENSO_SHARED_LIB` on `Dispenso::dispenso`, so consumers share the library's static state (Windows consumers, and those built with `-fvisibility=hidden`, kept private copies).
* Better as a subproject (`add_subdirectory`, `FetchContent`): the `Dispenso::dispenso` alias, the parent's C++ standard instead of a forced C++14, `DISPENSO_WERROR` off by default, and options settable as normal variables (CMP0077, CMP0126).
* New options: `DISPENSO_JCC_MITIGATION` (default on; pads jumps for Intel's JCC erratum, which made builds that differed only in code placement 1.3-1.4x apart), `DISPENSO_ASYMMETRIC_FENCE`, `DISPENSO_NO_REGION_ISOLATION` and `DISPENSO_ISOLATION_CACHE_BYTES`, `DISPENSO_POOL_NUMA_SPREAD`, `DISPENSO_BUFFER_CACHE_BYTES`, `DISPENSO_PORTABLE_NOTIFIERS`; `docs/building.md` describes them.
* CI runs the examples as smoke tests, builds and starts every benchmark, builds an external project against installed packages, and adds musl, Intel macOS and 32-bit jobs. Benchmarks and examples build with the library's warning flags, and `DISPENSO_WERROR=OFF` now also applies to the tests. The benchmarks build with the Android NDK.

### Benchmarks
* New: `overlap_benchmark` (jobs launched from several threads on one pool), `mixed_workload_benchmark` (pipeline, kd-tree builds, a graph and nested loops in one frame), `chunked_simd_benchmark`, mixed-cost chains in `idle_pool_benchmark`, and 8-ary trees in `tree_benchmark`, which now measures the same programming models on every tree.
* Every benchmark sizes its pools and thread sweeps from the CPUs the process may run on. Serial baselines no longer get optimised away under Clang, and `for_each`'s does the same per-element work as `for_each_n`. `rw_lock_benchmark`'s diagnostic cases are opt-in (`DISPENSO_BENCH_ALL_RWLOCK`). `run_benchmarks.py --adb` runs on Android devices.
* The published results cover the 1.7 code on a two-socket Xeon Platinum 8173M under Linux and Windows 11, an Apple M5 and a Pixel 10 Pro, each with a "Run Setup" note on the dashboard.


### Known issues
* A task that `schedule` runs inline on the calling thread (which 1.7's work-stealing paths do routinely: after 16 waiting pushes, or with every pool thread busy) runs without its task set as the thread's parent. Inside it, `parentTaskSet()` returns the enclosing set, and a task set created there with `ParentCascadeCancel::kOn` registers that enclosing set as its parent: cancelling an outer set still reaches it, but cancelling the set the task was scheduled on does not. Queued and stolen tasks are not affected. To cancel such nested sets reliably, cancel them directly, or pass the set explicitly rather than relying on `parentTaskSet()`. A fix is planned for 1.8.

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
