/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file coroutine_task.h
 * @ingroup group_coroutine
 * A lazy C++20 coroutine task type.
 **/

#pragma once

#if defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#include <coroutine>
#include <exception>
#include <utility>

template <typename T>
class Task;

// Shared coroutine machinery; result storage lives in the derived promises.
struct TaskPromiseBase {
 public:
  struct final_awaitable {
    bool await_ready() const noexcept {
      return false;
    }

    template <typename Promise>
    std::coroutine_handle<> await_suspend(std::coroutine_handle<Promise> h) noexcept {
      auto& promise = h.promise();
      return promise.continuation_m ? promise.continuation_m : std::noop_coroutine();
    }

    void await_resume() const noexcept {}
  };

  TaskPromiseBase() noexcept = default;
  ~TaskPromiseBase() = default;

  // Lazy start; the body runs only when the task is awaited.
  std::suspend_always initial_suspend() noexcept {
    return {};
  }

  final_awaitable final_suspend() noexcept {
    return {};
  }

  // Set by the awaiting coroutine; final_awaitable transfers back to it.
  void continuation(std::coroutine_handle<> h) noexcept {
    continuation_m = h;
  }

  // Capture the exception into the promise instead of terminating; the
  // parent rethrows it from await_resume, mirroring FutureImplResultMember
  // in detail/future_impl.h. Must not throw itself.
  void unhandled_exception() noexcept {
#if defined(__cpp_exceptions)
    exception_ = std::current_exception();
#else
    std::terminate();
#endif
  }

  void rethrow_if_failed() const {
#if defined(__cpp_exceptions)
    if (exception_) {
      std::rethrow_exception(exception_);
    }
#endif
  }

  // Always present to ensure stable ABI layout regardless of __cpp_exceptions.
  std::exception_ptr exception_{};

  std::coroutine_handle<> continuation_m{};
};

template <typename T>
struct TaskPromise : TaskPromiseBase {
  Task<T> get_return_object() noexcept;

  void return_value(T v) {
    value = std::move(v);
  }

  decltype(auto) result() {
    rethrow_if_failed();
    return std::move(value);
  }

  T value{};
};

template <>
struct TaskPromise<void> : TaskPromiseBase {
  Task<void> get_return_object() noexcept;

  void return_void() noexcept {}

  void result() {
    rethrow_if_failed();
  }
};

template <typename T>
class Task {
 public:
  using promise_type = TaskPromise<T>;

  explicit Task(std::coroutine_handle<promise_type> handle) : handle_m{handle} {}

  // A Task uniquely owns its coroutine frame; copies are forbidden.
  Task(const Task&) = delete;
  Task& operator=(const Task&) = delete;

  Task(Task&& obj) noexcept : handle_m{std::exchange(obj.handle_m, {})} {}

  // Steal the other frame (destroying ours first); the source is left null
  // so its destructor is a no-op.
  Task& operator=(Task&& obj) noexcept {
    if (this != &obj) {
      if (handle_m != nullptr) {
        handle_m.destroy();
      }
      handle_m = std::exchange(obj.handle_m, {});
    }
    return *this;
  }

  ~Task() {
    if (handle_m != nullptr) {
      handle_m.destroy();
    }
  }

  // Awaiter handed back by operator co_await; uses symmetric transfer so
  // awaiting a task never grows the stack.
  struct awaiter {
    explicit awaiter(std::coroutine_handle<promise_type> h) noexcept : coro_(h) {}

    // Ready only if there is no frame to run or it already ran.
    bool await_ready() noexcept {
      return !coro_ || coro_.done();
    }

    // Suspend the awaiting coroutine and transfer control to the task; the
    // awaiting handle is stashed in the promise so final_awaitable can resume
    // it when the task finishes.
    std::coroutine_handle<promise_type> await_suspend(std::coroutine_handle<> h) noexcept {
      coro_.promise().continuation(h);
      return coro_;
    }

    decltype(auto) await_resume() {
      return coro_.promise().result();
    }

   private:
    std::coroutine_handle<promise_type> coro_;
  };

  awaiter operator co_await() noexcept {
    return awaiter(handle_m);
  }

 protected:
  std::coroutine_handle<promise_type> handle_m;
};

template <typename T>
Task<T> TaskPromise<T>::get_return_object() noexcept {
  return Task<T>(std::coroutine_handle<TaskPromise<T>>::from_promise(*this));
}

inline Task<void> TaskPromise<void>::get_return_object() noexcept {
  return Task<void>(std::coroutine_handle<TaskPromise<void>>::from_promise(*this));
}

#endif // defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L
