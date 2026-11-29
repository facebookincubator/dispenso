/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file future_awaitable.h
 * `operator co_await` for `dispenso::Future<T>`.
 */

#ifndef DISPENSO_COROUTINE_FUTURE_AWAITABLE_H
#define DISPENSO_COROUTINE_FUTURE_AWAITABLE_H

#if defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#ifndef DISPENSO_HAS_COROUTINES
#define DISPENSO_HAS_COROUTINES 1
#endif

#include <coroutine>
#include <utility>

#include <dispenso/future.h>

namespace dispenso {
namespace detail {

/** Awaiter that resumes the coroutine when a Future becomes ready. */
template <typename T>
struct FutureAwaiter {
  explicit FutureAwaiter(Future<T> future) : future_m(std::move(future)) {}

  bool await_ready() const {
    return future_m.is_ready();
  }

  void await_suspend(std::coroutine_handle<> handle) {
    future_m.then([handle](Future<T>&&) { handle.resume(); });
  }

  decltype(auto) await_resume() {
    return future_m.get();
  }

 private:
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

#endif // DISPENSO_COROUTINE_FUTURE_AWAITABLE_H
