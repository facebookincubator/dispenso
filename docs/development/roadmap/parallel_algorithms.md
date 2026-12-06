<!-- Part of the dispenso roadmap; index at ../roadmap.md -->

# Roadmap: parallel algorithms

`parallel_for`, sorting, and std-style parallel algorithms.

Design: [parallel_algorithms](../proposals/parallel_algorithms.md).

## Planned

| Feature | Description | Priority |
|---------|-------------|----------|
| Parallel sorting | `dispenso::sort` and MSD radix hybrid | High |
| Parallel algorithms (Phase 1) | for_each, transform, fill, reduce | High |
| Parallel algorithms (Phase 2-3) | Search, count, copy, replace | Medium |
| Parallel algorithms (Phase 4-5) | Sorting, scan, unique | Lower |

## Backlog

- SIMD-optimized algorithms
- **Small loops over many threads.** Re-measured 2026-11-16 on the 112-thread Xeon: `for_each_n` and `parallel_for` now cost the same on small inputs (the earlier gap, 230 us for `for_each_n` at 1K elements on 166 EPYC threads, is gone). Both pay about 7 us for a fork-join across all 112 threads, so a loop of tiny elements gets slower past about 32 threads: 10K square roots take 3.0 us on 32 threads and 10-12 us on 112. Picking fewer threads automatically needs the per-element cost, which an element count does not give; `kAdaptive`'s timing or a learned per-call-site table (as tried for pipelines) could supply it. Design question, not scheduled.
- Range-based API wrappers (explicit opt-in)
- **`parallel_for` nested in tasks (cascaded).** In `cascading_parallel_for_benchmark` at 10M elements on a 112-thread Xeon (2026-11-16), after fork-join jobs opened alongside another started waking every sleeping group: at 112 threads every dispenso variant is ahead of TBB `task_group` (6.8-7.0 ms against 7.45 ms), including `BM_dispenso_task_group`, the same shape as TBB's (tasks each running a blocking `parallel_for`), which took 34 ms before. At 32 threads, pinned to one socket, blocking and `kAdaptive` take 12.3-12.5 ms against TBB's 11.9 ms, and the task-group shape 15.6 ms, still 32% behind. At 100K elements dispenso is ahead.
- **From an external code review (Alexander Bigerl, 2026-12), still to do:**
  - The stripe cursor widens only narrow index types (`par_for_stripe.h`), so for a 64-bit range that ends within one claim of the type's maximum, `fetch_add` past `end` can wrap. Detect such ranges and take a path without the stripe cursor.
  - Explicit-chunk loops on the task path (all fork-join job entries busy, or non-waiting) with more than 16 participants split the chunks into fixed groups with no stealing between them, so a slow group finishes alone. Blocking loops normally run on the adaptive job, which steals; the fallback does not.
  - Pipelines: the review found an item that can wait in a limited stage's queue until the next `schedule()` or `wait()` (completion and schedule can both miss it), and items enqueued by in-flight tasks after an exception that are never run or freed. It read the task-per-item implementation, which since 1.7 runs only single-stage pipelines; check both findings against the pipeline job (`pipeline_job.h`) and fix what still applies.

### Code TODOs

Open `TODO` comments in the source, each named by file and function. See
[the README](../README.md#conventions) for how these are kept in step.

- **C++20 ranges overloads of `for_each` and `for_each_n`** (`dispenso/for_each.h`). Part of the range-based wrappers item above.
- **Nested `for_each_n` with `maxThreads`** (`dispenso/for_each.h`). Called from inside another parallel loop, `for_each_n` runs serially. Consider allowing a small fan-out when the caller sets `options.maxThreads`.
