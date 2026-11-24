# Dispenso {#mainpage}

**A high-performance C++14 library for task parallelism**

Dispenso provides mechanisms for thread pools, task sets, parallel for loops,
futures, pipelines, task graphs, and more.

## Quick Start

```cpp
#include <dispenso/parallel_for.h>

dispenso::parallel_for(0, 1000, [](size_t i) {
    // Process item i in parallel
});
```

## Getting Started

New to dispenso? Start with the @ref getting_started "Getting Started Guide" for
step-by-step tutorials and working examples.

## API Modules

- @ref group_core "Core Components" - Thread pools and task sets
- @ref group_parallel "Parallel Loops" - parallel_for and for_each
- @ref group_async "Async & Futures" - Futures and async operations
- @ref group_graph "Graphs & Pipelines" - Task graphs and pipelines
- @ref group_containers "Concurrent Containers" - Thread-safe data structures
- @ref group_sync "Synchronization" - Locks, latches, and events
- @ref group_alloc "Allocators" - Memory allocation utilities
- @ref group_util "Utilities" - Platform, timing, and helpers

## Resources

- @ref building "Building and Installing" - CMake options, platforms, testing
- @ref faq "FAQ" - Common questions, chunking, platform support
- @ref blocking_and_deadlock "Blocking, Waiting, and Deadlock" - What tasks may wait on, and what to avoid
- [Migrating from TBB](migrating_from_tbb.md)
- [Migrating from OpenMP](migrating_from_openmp.md)
- [GitHub Repository](https://github.com/facebookincubator/dispenso)
