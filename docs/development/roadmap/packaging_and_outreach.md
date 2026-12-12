<!-- Part of the dispenso roadmap; index at ../roadmap.md -->

# Roadmap: release, packaging, and outreach

Package managers, listings, and the tooling around publishing a release.
Per-release steps live in [process/release_checklist.md](../process/release_checklist.md).

## Planned

| Feature | Description | Priority |
|---------|-------------|----------|
| Benchmark automation | Script to run benchmarks and generate charts | High |
| Release benchmarks without hand assembly (1.8) | For 1.7 the published data was assembled by hand: one Linux run plus a suite rerun merged in, a macOS run likewise, and Windows as the interquartile mean of five comparison rounds because processor-group placement makes single runs bimodal. Make one command per platform produce the dashboard file from several rounds (the comparison method on `bench/robust-compare`: trimmed means over shuffled rounds, recorded placement), with the machine setup recorded alongside | High |
| folly on every platform (1.8) | The 1.7 dashboard has folly only on Linux and macOS: the Windows comparison builds with `-DBENCHMARK_WITHOUT_FOLLY=ON`, and the Android run skips it because the earlier Android data came from Meta's internal build. Build folly for Windows (vcpkg's `folly` port) and cross-build it for Android with the NDK, so every platform compares against the same peers | High |
| Android runner (1.8) | Cross-build with the NDK's CMake toolchain, push the binaries with `adb`, run them with `adb shell` and pull the JSON back, so `run_benchmarks.py` covers Android (the published Android data came from Meta's internal build system) | High |
| Faster test builds (1.8) | The sanitizer CI jobs spend most of their time on about ten `parallel_for`-heavy test files (`chunked_for*`, `greedy_for*`, `parallel_for_exception`, `pipeline`, `task_set`). It is instantiation, not length: the 157-line `chunked_for_test.cpp` takes 54 s at plain `-O2`, 116 s at `-O0`, 339 s with UBSan, 380 s with ASan and 956 s with both (clang, 112-thread Xeon, 2026-12-04, measured with six compiles at once), and a full ASan rebuild took about 50 minutes. Split them as the ConcurrentVector tests are: the bodies in a shared header of typed tests over chunking, index type and state, and small `.cpp` files that each instantiate one slice, under `tests/parallel_for/`, `tests/task_set/` and so on with names saying what each part covers. Same assertions and test count; success is the ASan job's wall time and the slowest single file, before and after | High |
| Smaller `parallel_for` instantiations (1.8, try, time-boxed) | Profile of the 157-line `chunked_for_test.cpp` at `-O2` (clang `-ftime-trace`, 2026-12-04): front end 5.5 s, back end 47 s (optimizer 21 s, mostly the inliner; codegen 26 s), 470 KB of code in 526 functions. About 38% is the bulk task-scheduling machinery (`ThreadPool::scheduleBulkToRings` 19%, `TaskSetBase::enqueueBulkChunk` 10%, `scheduleBulkImpl`, `scheduleBulkEnqueue`, `BulkGenIter`), copied for every body, state container and fallback path because the task generator's type carries the body's. Erase it: the bulk paths take a function pointer and context that builds the `OnceFunction` for index i (one indirect call per task, beside the `OnceFunction` construction each task already pays). Leaves `runBody` and the single body call site alone, and keeps the body's type wherever the body runs: the thunk behind the pointer is a template that builds each task's `OnceFunction` from the concrete body, so a task's loop still inlines and vectorizes the body; only the scheduling loop loses the type. The context must point at the job's own copy of the body (or at state that holds it), never the caller's: once the caller's body escapes, the inline single-chunk and no-pool paths go scalar under hardened libc++ (the 4x FreeBSD loss fixed in #210 by giving the static job and tasks a copy of the body). Check the inline paths' codegen, not only the timings, and include the FreeBSD `simple_for` static case in the A/B. Measure compile time and object size on the test files and a user-style file, and A/B `simple_pool` (bulk), `nested_pool`, `nested_for` and the `parallel_for` suites; ship only if level, else 2.1. The deeper erasure above `runBody` stays 2.1 ([parallel algorithms](parallel_algorithms.md)) | High |
| Release benchmark audit (1.8) | The 1.7 Linux release run took 58 minutes for 27 suites (112-thread Xeon, 2026-11-25), and every new algorithm adds a suite. Measured time in that run (iterations x time per case, 47 of the 58 minutes): two suites take 60% of it. `rw_lock_benchmark` takes 17.7 min, 14.8 of them in four `DistributedRWLock<16>` cases with few reads per write at 32 and 56 threads (56 threads, 2 reads per write: one iteration of 520 s; 32/2: 140 s; 56/8: 177 s; 32/8: 54 s); these cases show where a distributed lock is the wrong choice (with frequent writes no shared lock of any kind is), so in 1.8 move the suite to the diagnostic tier and publish only a short sweep of reads per write against threads that shows where `DistributedRWLock` goes from winning to losing, stated in its docs. `mandelbrot_benchmark` takes 10.5 min, 6 of them in the 4096 image at 2 threads (87-106 s per library) and 8 threads; make it faster in 1.8 (smaller image or lower iteration limit at low thread counts, or a time-boxed region), keeping what it shows: load imbalance across the boundary region. The other 25 suites take 0.1-3 min each. The audit: (1) give each suite a time budget (about 3 min on the 112-thread box) and fix the outliers above first (cap a case's size by thread count, or drop low thread counts on the big inputs); (2) sort suites into tiers: *release* (published on the dashboard), *A/B* (run for scheduler changes, per the benchmark scope rule) and *diagnostic* (kept in the tree, run by hand: candidates are `once_function`, `small_buffer`, `pool_allocator`, `simple_pool`'s variants), and give `run_benchmarks.py` a `--tier` option; (3) trim cases within release suites: publish the best dispenso method and show variants only where they illustrate something, and drop cases whose ratio to the peers moved together with another case's across the 1.7 A/B history (keep one of each such group); (4) make the runner record each suite's and case's wall time in its output, so the next audit starts from data, and fail (or warn) a suite that goes over its budget. Goal: the release run under 30 minutes per platform, with room for new algorithm suites | High |
| Compiler Explorer examples | Godbolt links in README for try-it-now experience | High |

## External submissions

| Target | Status | Notes |
|--------|--------|-------|
| awesome-cpp | Listed | fffaraz/awesome-cpp |
| awesome-modern-cpp | Listed | rigtorp/awesome-modern-cpp |
| awesome-high-performance-computing | Listed | Already present in dstansby/awesome-high-performance-computing |
| awesome-scientific-computing | Not applicable | Focus is numerical methods, not parallelism libraries |
| awesome-hpc | Not applicable | Focus is cluster infrastructure, not app-level parallelism |
| vcpkg | In progress | PR to microsoft/vcpkg |
| Conan | In progress | PR to conan-center-index |

## Patches against vendored dependencies

**We carry none, and adding one should be a deliberate decision.** The bundled
moodycamel is byte-identical to upstream, so updating it is a straight
overwrite.

It was not always so. Three local edits accumulated in `concurrentqueue.h` —
`override` on two producer destructors, and a clang `-Wglobal-constructors`
suppression — every one of them there only to keep a warning quiet under
`-Werror`. Nothing recorded that they existed, so they had to be rediscovered
by diffing against the upstream ref, and the v1.0.5 update nearly dropped them
silently.

They are gone because the directory is now a SYSTEM include: the compiler does
not diagnose code we do not maintain, so our warning flags cannot force a patch
there. That covers any warning we enable in future, not just the three we
happened to hit.

The rule that falls out of it, for the next person tempted to patch a vendored
header:

- **A patch that only silences a diagnostic is not worth carrying.** It says
  nothing about dispenso, and it has to be re-applied on every update forever.
  Mark the include SYSTEM instead.
- **A patch that changes behaviour belongs upstream**, and should be sent there
  rather than vendored — otherwise we own a fork of someone else's library.

## Backlog

- Integration examples (game engines, scientific computing)
- **Build times of tests and benchmarks** (a short sprint). A few translation units take far
  longer than the rest and set the length of a parallel build. Measured alone (GCC 14, -O3, the
  112-thread Xeon), the 1.7 stack doubled the slowest: `tests/chunked_for_test.cpp` 73 -> 143 s,
  `tests/greedy_for_test.cpp` 59 -> 116 s, `tests/greedy_for_ranges_test.cpp` 56 -> 83 s,
  `benchmarks/cascading_parallel_for_benchmark.cpp` 34 -> 91 s. Those three tests are now split by
  section (the slowest piece about 60 s). Clang's `-ftime-trace` of `chunked_for_test` shows why
  explicit instantiation would not help: parsing and instantiation are 11 s of 146 s, and the
  optimizer the rest. Each `parallel_for` call site has its own lambda type, so the scheduler
  around it is generated and optimized again per call site, about 4 s each (2 s before the
  stack); nothing repeats across call sites to instantiate once. Users' translation units that
  call `parallel_for` often pay the same. The fix is less code per call site: only the parts that
  run the body depend on its type, and the scheduling around them goes through code that does not.
  Keep one call site of the body and never take its address: a second call site stopped bodies
  inlining (18-80% slower loops), and taking the address stopped vectorization (4x on FreeBSD).
- Discord/Slack community channel
- Benchmark dashboard follow-ups:
  - Report what `timed_task` and `for_latency` measure, not their runtime: wake error (mean and spread) for timed tasks, and the loop's latency from an idle pool (mean and spread) for `for_latency`. Their runtimes are fixed by design (100 ms per timed-task iteration; a 30 ms sleep before each loop), so runtime ratios between libraries say nothing. Add CPU per iteration for `idle_pool` (its CPU counters are totals over the timed loop, so divide by iterations), `overlap` and `mixed_workload`.
  - Windows result runs: build folly (Windows has had no folly rows), and run the suites that exist only in the candidate. `compare_refs.py` runs only suites both sides have, so 1.7's Windows results lack `chunked_simd`, `mixed_workload` and `overlap`; a candidate-only pass (or comparing the candidate with itself) closes that.
  - Tree benchmark: give TBB the join-once structure too. dispenso's `taskset_tree_parallel_invoke` variants (binary, kd-tree, 8-ary) schedule into one `ConcurrentTaskSet` and wait once at the top, while every TBB tree uses `tbb::parallel_invoke`, which joins at each level (and the 8-ary one sums its children on the way up). Where dispenso's best is that variant (in the 1.7 runs: macOS large binary tree 0.50x TBB, light work 0.70x; elsewhere within 2%), TBB never got the same structure. Add a `tbb::task_group` variant (`run()` per child, one `wait()` at the top) and take TBB's best as for dispenso.
  - In every rw_lock chart, on all four platforms, each lock is missing results at some thread counts, and `std::shared_mutex` and `dispenso::RWLock` are missing different ones. The sweeps differ on purpose (the `RWLock` spin lock stops at the small-pool counts; the read-heavy periods of the scalable locks also run the machine's thread count), so the chart should say so or plot each lock's own counts.
  - Windows builds with Ninja instead of the Visual Studio generator, which builds projects in parallel but not the files within one: `chunked_for_test` needs `/bigobj`, and benchmark builds `-DDISPENSO_WERROR=OFF`.
  - On macOS (M4 Pro) the plain binary tree builds fastest serially, about 2.4x ahead of every parallel version, TBB included. The tree sizes may be too small for that machine to be a useful comparison.

### Code TODOs

Open `TODO` comments in the source, each named by file and function. See
[the README](../README.md#conventions) for how these are kept in step.

- **CI coverage for `-fno-exceptions`** (`tests/CMakeLists.txt`). The library guards its throwing paths with `__cpp_exceptions`, but no CI job builds without exceptions.
