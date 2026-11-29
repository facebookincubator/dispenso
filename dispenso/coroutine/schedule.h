/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file schedule.h
 * @ingroup group_coroutine
 * Awaitable that moves a coroutine's continuation onto a dispenso ThreadPool.
 **/

#pragma once

#if defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#include <coroutine>

#include <dispenso/thread_pool.h>

namespace dispenso {
namespace detail {

struct ScheduleOnAwaitable {
  explicit ScheduleOnAwaitable(ThreadPool& pool) noexcept : pool_m(&pool) {}

  // An explicit redistribution point: always yield, even if already on pool_m.
  bool await_ready() const noexcept {
    return false;
  }

  // Queue the continuation rather than resuming inline. The lambda captures
  // only the handle, so the awaiter is never touched after scheduling.
  void await_suspend(std::coroutine_handle<> h) const {
    pool_m->schedule([h] { h.resume(); }, ForceQueuingTag());
  }

  void await_resume() const noexcept {}

 private:
  ThreadPool* pool_m;
};

} // namespace detail

inline auto schedule_on(ThreadPool& pool) noexcept {
  return detail::ScheduleOnAwaitable(pool);
}

inline auto schedule_on() noexcept {
  return schedule_on(globalThreadPool());
}

} // namespace dispenso

#endif // defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L
