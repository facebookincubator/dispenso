/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file future_awaitable.h
 * @ingroup group_coroutine
 * `operator co_await` for `dispenso::Future<T>`.
 **/

#pragma once

#if defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#ifndef DISPENSO_HAS_COROUTINES
#define DISPENSO_HAS_COROUTINES 1
#endif

#include <atomic>
#include <coroutine>
#include <memory>
#include <utility>

#include <dispenso/future.h>
#include <dispenso/schedulable.h>

namespace dispenso {
namespace detail {

/** Awaiter that resumes the coroutine when a Future becomes ready. */
template <typename T>
struct FutureAwaiter {
  explicit FutureAwaiter(Future<T> future) : future_m(std::move(future)) {}

  bool await_ready() const {
    return future_m.is_ready();
  }

  std::coroutine_handle<> await_suspend(std::coroutine_handle<> handle) {
    auto state = std::make_shared<ResumeState>(handle);
    future_m.then(
        [state](Future<T>&&) {
          auto previous = state->status.exchange(kCallbackDone, std::memory_order_acq_rel);
          if (previous == kSuspended) {
            state->handle.resume();
          }
        },
        kImmediateInvoker);

    if (state->status.exchange(kSuspended, std::memory_order_acq_rel) == kCallbackDone) {
      return state->handle;
    }
    return std::noop_coroutine();
  }

  decltype(auto) await_resume() {
    return future_m.get();
  }

 private:
  enum Status : int { kSuspending, kSuspended, kCallbackDone };

  struct ResumeState {
    explicit ResumeState(std::coroutine_handle<> h) : handle(h) {}

    std::atomic<int> status{kSuspending};
    std::coroutine_handle<> handle;
  };

  Future<T> future_m;
};

} // namespace detail

template <typename T>
auto operator co_await(Future<T>& future) {
  return detail::FutureAwaiter<T>{future};
}

template <typename T>
auto operator co_await(Future<T>&& future) {
  return detail::FutureAwaiter<T>{std::move(future)};
}

} // namespace dispenso

#endif // defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L
