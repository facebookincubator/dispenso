/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file task.h
 * Minimal lazy C++20 coroutine task.
 */

#ifndef DISPENSO_COROUTINE_TASK_H
#define DISPENSO_COROUTINE_TASK_H

#if defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#ifndef DISPENSO_HAS_COROUTINES
#define DISPENSO_HAS_COROUTINES 1
#endif

#include <coroutine>
#include <exception>
#include <optional>
#include <type_traits>
#include <utility>

namespace dispenso {

template <typename T = void>
class Task;

namespace detail {

struct DetachedTask;

struct DetachedPromise {
  DetachedTask get_return_object() noexcept;

  std::suspend_never initial_suspend() noexcept {
    return {};
  }
  std::suspend_never final_suspend() noexcept {
    return {};
  }
  void return_void() noexcept {}
  void unhandled_exception() noexcept {
    std::terminate();
  }
};

struct DetachedTask {
  using promise_type = DetachedPromise;
};

inline DetachedTask DetachedPromise::get_return_object() noexcept {
  return DetachedTask{};
}

template <typename T, bool IsVoid = std::is_void_v<T>>
struct TaskAwaiter;

struct TaskPromiseBase {
  std::coroutine_handle<> continuation_m{};
  std::exception_ptr exception_m{};

  void continuation(std::coroutine_handle<> handle) noexcept {
    continuation_m = handle;
  }

  void unhandled_exception() noexcept {
    exception_m = std::current_exception();
  }

  void rethrowIfFailed() {
    if (exception_m) {
      std::rethrow_exception(exception_m);
    }
  }

  std::suspend_always initial_suspend() noexcept {
    return {};
  }
};

struct final_awaitable {
  bool await_ready() const noexcept {
    return false;
  }

  template <typename Promise>
  std::coroutine_handle<> await_suspend(std::coroutine_handle<Promise> handle) noexcept {
    if (handle.promise().continuation_m) {
      return handle.promise().continuation_m;
    }
    return std::noop_coroutine();
  }

  void await_resume() const noexcept {}
};

template <typename T>
struct TaskPromise : TaskPromiseBase {
  static_assert(!std::is_reference_v<T>, "Task<T&> is not supported");

  Task<T> get_return_object() noexcept;

  void return_value(T value) noexcept(std::is_nothrow_move_constructible_v<T>) {
    value_m.emplace(std::move(value));
  }

  T value() noexcept(std::is_nothrow_move_constructible_v<T>) {
    return std::move(*value_m);
  }

  final_awaitable final_suspend() noexcept {
    return {};
  }

 private:
  std::optional<T> value_m{};
};

template <>
struct TaskPromise<void> : TaskPromiseBase {
  Task<void> get_return_object() noexcept;

  void return_void() noexcept {}

  final_awaitable final_suspend() noexcept {
    return {};
  }
};

template <typename T>
detail::DetachedTask detachEntry(Task<T> task);

} // namespace detail

/**
 * A lazy, single-consumer coroutine task.
 *
 * The body does not run until the task is awaited or detached. Copying is
 * forbidden; moves transfer ownership of the coroutine frame. Awaiting consumes
 * the task. `T` must be move-constructible; reference types are rejected.
 */
template <typename T>
class Task {
 public:
  using promise_type = detail::TaskPromise<T>;
  using value_type = T;

  static_assert(!std::is_reference_v<T>, "Task<T&> is not supported");

  Task(const Task&) = delete;
  Task& operator=(const Task&) = delete;

  Task(Task&& other) noexcept : handle_m(std::exchange(other.handle_m, {})) {}

  Task& operator=(Task&& other) noexcept {
    if (this != &other) {
      if (handle_m) {
        handle_m.destroy();
      }
      handle_m = std::exchange(other.handle_m, {});
    }
    return *this;
  }

  ~Task() {
    if (handle_m) {
      handle_m.destroy();
    }
  }

  explicit operator bool() const noexcept {
    return static_cast<bool>(handle_m);
  }

  /**
   * Start the task and abandon ownership. Exceptions cannot be observed and
   * terminate the process.
   */
  void detach() noexcept {
    if (handle_m) {
      detail::detachEntry(std::move(*this));
    }
  }

  auto operator co_await() && noexcept;

 protected:
  explicit Task(std::coroutine_handle<promise_type> handle) noexcept : handle_m(handle) {}

  std::coroutine_handle<promise_type> handle_m{};

 private:
  friend struct detail::TaskPromise<T>;
  friend struct detail::TaskAwaiter<T, false>;
  friend struct detail::TaskAwaiter<T, true>;
};

namespace detail {

template <typename T>
struct TaskAwaiter<T, false> {
  explicit TaskAwaiter(Task<T>&& task) noexcept : task_m(std::move(task)) {}

  bool await_ready() const noexcept {
    return !task_m || task_m.handle_m.done();
  }

  std::coroutine_handle<> await_suspend(std::coroutine_handle<> continuation) noexcept {
    task_m.handle_m.promise().continuation(continuation);
    return task_m.handle_m;
  }

  T await_resume() {
    task_m.handle_m.promise().rethrowIfFailed();
    return task_m.handle_m.promise().value();
  }

 private:
  Task<T> task_m;
};

template <typename T>
struct TaskAwaiter<T, true> {
  explicit TaskAwaiter(Task<void>&& task) noexcept : task_m(std::move(task)) {}

  bool await_ready() const noexcept {
    return !task_m || task_m.handle_m.done();
  }

  std::coroutine_handle<> await_suspend(std::coroutine_handle<> continuation) noexcept {
    task_m.handle_m.promise().continuation(continuation);
    return task_m.handle_m;
  }

  void await_resume() {
    task_m.handle_m.promise().rethrowIfFailed();
  }

 private:
  Task<void> task_m;
};

template <typename T>
DetachedTask detachEntry(Task<T> task) {
  co_await std::move(task);
}

} // namespace detail

template <typename T>
inline Task<T> detail::TaskPromise<T>::get_return_object() noexcept {
  return Task<T>{std::coroutine_handle<TaskPromise<T>>::from_promise(*this)};
}

inline Task<void> detail::TaskPromise<void>::get_return_object() noexcept {
  return Task<void>{std::coroutine_handle<TaskPromise<void>>::from_promise(*this)};
}

template <typename T>
auto Task<T>::operator co_await() && noexcept {
  return detail::TaskAwaiter<T>{std::move(*this)};
}

} // namespace dispenso

#endif // defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#endif // DISPENSO_COROUTINE_TASK_H
