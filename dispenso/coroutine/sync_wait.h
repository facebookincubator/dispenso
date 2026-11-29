/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file sync_wait.h
 * Blocking bridge from non-coroutine code to `Task<T>`.
 */

#ifndef DISPENSO_COROUTINE_SYNC_WAIT_H
#define DISPENSO_COROUTINE_SYNC_WAIT_H

#if defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#ifndef DISPENSO_HAS_COROUTINES
#define DISPENSO_HAS_COROUTINES 1
#endif

#include <coroutine>
#include <exception>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include <dispenso/completion_event.h>
#include <dispenso/coroutine/schedule.h>
#include <dispenso/coroutine/task.h>
#include <dispenso/thread_pool.h>

namespace dispenso {

/**
 * Handoff between the entry coroutine and the blocking caller. The coroutine
 * writes its result or exception here and notifies event_m; the caller waits on
 * event_m, then takes the stored result.
 */
template <typename T>
struct SyncWaitState {
  void setValue(T value) noexcept(std::is_nothrow_move_constructible_v<T>) {
    value_m.emplace(std::move(value));
  }

  void setException(std::exception_ptr exception) noexcept {
    exception_m = std::move(exception);
  }

  void rethrowIfFailed() {
    if (exception_m) {
      std::rethrow_exception(exception_m);
    }
  }

  T take() {
    rethrowIfFailed();
    return std::move(*value_m);
  }

  CompletionEvent& event() noexcept {
    return event_m;
  }

 private:
  CompletionEvent event_m;
  std::optional<T> value_m{};
  std::exception_ptr exception_m{};
};

/** Void-result handoff; no value member is needed. */
template <>
struct SyncWaitState<void> {
  void setException(std::exception_ptr exception) noexcept {
    exception_m = std::move(exception);
  }

  void rethrowIfFailed() {
    if (exception_m) {
      std::rethrow_exception(exception_m);
    }
  }

  void take() {
    rethrowIfFailed();
  }

  CompletionEvent& event() noexcept {
    return event_m;
  }

 private:
  CompletionEvent event_m;
  std::exception_ptr exception_m{};
};

namespace detail {

template <typename T>
struct SyncWaitEntry;
template <typename T>
struct SyncWaitPromise;

/** Notifies the blocking waiter, then destroys the entry coroutine frame. */
struct SyncWaitFinalAwaiter {
  bool await_ready() const noexcept {
    return false;
  }

  template <typename Promise>
  void await_suspend(std::coroutine_handle<Promise> handle) noexcept {
    auto* state = handle.promise().state();
    state->event().notify();
    handle.destroy();
  }

  void await_resume() const noexcept {}
};

/** Promise that forwards the awaited task result into SyncWaitState. */
template <typename T>
struct SyncWaitPromise {
  // Ignore the task parameter; the coroutine frame owns it until the awaiter moves it.
  SyncWaitPromise(Task<T>&, SyncWaitState<T>& state) noexcept : state_m(&state) {}

  SyncWaitEntry<T> get_return_object() noexcept;

  std::suspend_never initial_suspend() noexcept {
    return {};
  }

  SyncWaitFinalAwaiter final_suspend() noexcept {
    return {};
  }

  void return_value(T value) noexcept(std::is_nothrow_move_constructible_v<T>) {
    state_m->setValue(std::move(value));
  }

  void unhandled_exception() noexcept {
    state_m->setException(std::current_exception());
  }

  SyncWaitState<T>* state() const noexcept {
    return state_m;
  }

 private:
  SyncWaitState<T>* state_m;
};

template <>
struct SyncWaitPromise<void> {
  // Ignore the task parameter; the coroutine frame owns it until the awaiter moves it.
  SyncWaitPromise(Task<void>&, SyncWaitState<void>& state) noexcept : state_m(&state) {}

  SyncWaitEntry<void> get_return_object() noexcept;

  std::suspend_never initial_suspend() noexcept {
    return {};
  }

  SyncWaitFinalAwaiter final_suspend() noexcept {
    return {};
  }

  void return_void() noexcept {}

  void unhandled_exception() noexcept {
    state_m->setException(std::current_exception());
  }

  SyncWaitState<void>* state() const noexcept {
    return state_m;
  }

 private:
  SyncWaitState<void>* state_m;
};

template <typename T>
struct SyncWaitEntry {
  using promise_type = SyncWaitPromise<T>;

  SyncWaitPromise<T>* promise;
};

template <typename T>
SyncWaitEntry<T> SyncWaitPromise<T>::get_return_object() noexcept {
  return SyncWaitEntry<T>{
      std::addressof(std::coroutine_handle<SyncWaitPromise<T>>::from_promise(*this).promise())};
}

inline SyncWaitEntry<void> SyncWaitPromise<void>::get_return_object() noexcept {
  return SyncWaitEntry<void>{
      std::addressof(std::coroutine_handle<SyncWaitPromise<void>>::from_promise(*this).promise())};
}

// The task stays in the coroutine parameter; TaskAwaiter takes ownership when awaited.
template <typename T>
SyncWaitEntry<T> syncWaitEntry(Task<T> task, SyncWaitState<T>& state) {
  (void)state;
  if constexpr (std::is_void_v<T>) {
    co_await std::move(task);
    co_return;
  } else {
    co_return co_await std::move(task);
  }
}

// Wrapper that moves the task to the pool before driving it to completion.
template <typename T>
Task<T> startOnPool(ThreadPool& pool, Task<T> task) {
  co_await schedule_on(pool);
  if constexpr (std::is_void_v<T>) {
    co_await std::move(task);
    co_return;
  } else {
    co_return co_await std::move(task);
  }
}

} // namespace detail

/**
 * Run `task` on the current thread and block until it completes. Exceptions
 * from the task are rethrown to the caller.
 */
template <typename T>
T sync_wait(Task<T> task) {
  SyncWaitState<T> state;
  detail::syncWaitEntry(std::move(task), state);
  state.event().wait();
  return state.take();
}

/** Queue `task` on `pool`, then block until it completes. */
template <typename T>
T sync_wait(Task<T> task, ThreadPool& pool) {
  return sync_wait(detail::startOnPool(pool, std::move(task)));
}

} // namespace dispenso

#endif // defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#endif // DISPENSO_COROUTINE_SYNC_WAIT_H
