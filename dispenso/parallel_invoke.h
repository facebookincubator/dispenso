/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <type_traits>
#include <utility>

#include <dispenso/detail/job_region.h>
#include <dispenso/platform.h>
#include <dispenso/task_set.h>

namespace dispenso {

/**
 * Fork-join invocation of two or more functors using a ConcurrentTaskSet for
 * scheduling.  The last functor runs inline on the calling thread while the
 * preceding ones are submitted to the pool for parallel execution.
 *
 * This is the canonical fork-join idiom: submit siblings, do useful work on
 * the calling thread instead of just waiting.  Composes naturally with
 * recursive divide-and-conquer code (parallel tree builds, kd-tree
 * construction, parallel quicksort, etc.).
 *
 * Implementation: recursively peels the first functor as a schedule() and
 * tail-recurses on the rest.  The compiler unrolls this at the call site
 * for a fixed arity, producing N-1 schedule() calls followed by an inline
 * invocation of the last functor.  No type erasure or staging buffer.
 *
 * @param tasks A ConcurrentTaskSet whose pool will execute the queued tasks.
 *              The caller is responsible for calling tasks.wait() (typically
 *              once at the top of an algorithm) to synchronize completion.
 * @param fs    Two or more nullary functors to execute concurrently.
 *
 * @note parallel_invoke does not call wait() internally.  This keeps it
 * composable with recursive divide-and-conquer where the caller drives a
 * single wait at the top of the algorithm.
 **/
template <typename F>
DISPENSO_INLINE void parallel_invoke(ConcurrentTaskSet& /*tasks*/, F&& f) {
  // Single-functor base case: run inline.
  std::forward<F>(f)();
}

template <typename F1, typename F2, typename... Fs>
DISPENSO_INLINE void parallel_invoke(ConcurrentTaskSet& tasks, F1&& f1, F2&& f2, Fs&&... fs) {
  // skipRecheck=true: the per-call inline gate's TaskSet check is enough; the
  // pool-level recheck is redundant when the caller is in a fork-join
  // pattern.
  tasks.schedule(std::forward<F1>(f1), /*skipRecheck=*/true);
  parallel_invoke(tasks, std::forward<F2>(f2), std::forward<Fs>(fs)...);
}

namespace detail {
template <typename F>
DISPENSO_INLINE void invokeSpawnRest(F&& f) {
  std::forward<F>(f)();
}

template <typename F1, typename F2, typename... Fs>
DISPENSO_INLINE void invokeSpawnRest(F1&& f1, F2&& f2, Fs&&... fs) {
  // Captured by reference: the enclosing region or scope waits for the spawn.
  jobSpawn([&f1]() { f1(); });
  invokeSpawnRest(std::forward<F2>(f2), std::forward<Fs>(fs)...);
}

template <typename T>
using IsInvokeTarget = std::integral_constant<
    bool,
    !std::is_base_of<ThreadPool, std::decay_t<T>>::value &&
        !std::is_base_of<ConcurrentTaskSet, std::decay_t<T>>::value &&
        !std::is_base_of<TaskSet, std::decay_t<T>>::value>;
} // namespace detail

/**
 * Invokes two or more functors in parallel on <code>pool</code> and returns once all of them have
 * finished. The last functor usually runs on the calling thread, and the others are spawned for
 * idle pool threads to take; the caller runs any still waiting when it is done with its own. Any
 * functor, the last one included, may run on a pool thread instead (an idle thread can start the
 * call's work when the caller is slow to), so do not rely on which thread runs which functor
 * (thread-local state, a lock the caller holds); the <code>ConcurrentTaskSet</code> overload always
 * runs the last functor inline. Either way the caller waits only for this call's functors.
 *
 * Calls may nest (for recursive divide and conquer): a nested call on the same pool waits only for
 * its own functors, running queued work meanwhile, and spawns into the outermost call's job instead
 * of starting a new one. A nested call on another pool runs as a call of its own on that pool. If a
 * functor throws, the exception is rethrown once the functors have finished: by the outermost call,
 * or (for the functor a nested call runs itself) by that call.
 *
 * Built on dispenso's job region (work-stealing deques); see
 * docs/development/architecture/scheduling_references.md.
 *
 * @param pool The pool whose threads may run the functors.
 * @param fs   Nullary functors to execute concurrently.
 **/
template <typename... Fs>
void parallel_invoke(ThreadPool& pool, Fs&&... fs) {
  static_assert(sizeof...(Fs) >= 1, "parallel_invoke needs at least one functor");
  if (sizeof...(Fs) == 1) {
    detail::invokeSpawnRest(std::forward<Fs>(fs)...);
    return;
  }
  detail::jobRegion(pool, [&]() { detail::invokeSpawnRest(std::forward<Fs>(fs)...); });
}

/**
 * Invokes two or more functors in parallel on the global thread pool and returns once all of them
 * have finished. See <code>parallel_invoke(ThreadPool&, ...)</code>.
 *
 * @param f  The first functor.
 * @param fs The remaining nullary functors.
 **/
template <typename F, typename... Fs, typename = std::enable_if_t<detail::IsInvokeTarget<F>::value>>
void parallel_invoke(F&& f, Fs&&... fs) {
  parallel_invoke(globalThreadPool(), std::forward<F>(f), std::forward<Fs>(fs)...);
}

} // namespace dispenso
