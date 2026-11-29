/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#if defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L

#include <dispenso/completion_event.h>
#include <dispenso/coroutine/future_awaitable.h>
#include <dispenso/coroutine/schedule.h>
#include <dispenso/coroutine/sync_wait.h>
#include <dispenso/coroutine/task.h>
#include <dispenso/future.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace {

using dispenso::Task;

template <typename T>
class ExposedTask : public Task<T> {
 public:
  explicit ExposedTask(Task<T>&& task) : Task<T>(std::move(task)) {}
  using Task<T>::handle_m;

  auto handle() const noexcept {
    return handle_m;
  }
};

template <typename T>
struct TaskResult {
  dispenso::CompletionEvent event;
  std::exception_ptr exception;
  std::optional<T> value;
};

template <>
struct TaskResult<void> {
  dispenso::CompletionEvent event;
  std::exception_ptr exception;
};

template <typename T>
Task<void> captureResult(Task<T> task, TaskResult<T>& result) {
  try {
    if constexpr (std::is_void_v<T>) {
      co_await std::move(task);
    } else {
      result.value.emplace(co_await std::move(task));
    }
  } catch (...) {
    result.exception = std::current_exception();
  }
  result.event.notify();
}

template <typename T>
auto runTask(Task<T> task) {
  TaskResult<T> result;
  ExposedTask<void> exposed(captureResult(std::move(task), result));
  exposed.handle().resume();
  result.event.wait();

  if (result.exception) {
    std::rethrow_exception(result.exception);
  }
  if constexpr (!std::is_void_v<T>) {
    return std::move(*result.value);
  }
}

Task<int> countRuns(int& runs) {
  ++runs;
  co_return 42;
}

Task<int> answer(int v) {
  co_return v;
}

Task<int> threeDeep(int v) {
  const int a = co_await answer(v);
  const int b = co_await answer(a + 1);
  co_return co_await answer(b + 1);
}

Task<int> throwingValue() {
  throw std::runtime_error("value boom");
  co_return 0;
}

Task<void> writeValue(int& out) {
  out = 7;
  co_return;
}

Task<void> throwingVoid() {
  throw std::runtime_error("void boom");
  co_return;
}

Task<std::unique_ptr<int>> moveOnly() {
  co_return std::make_unique<int>(42);
}

Task<int> deep(int n) {
  if (n == 0) {
    co_return 0;
  }
  co_return (co_await deep(n - 1)) + 1;
}

Task<int>
switchThreads(dispenso::ThreadPool& pool, std::thread::id& before, std::thread::id& after) {
  before = std::this_thread::get_id();
  co_await dispenso::schedule_on(pool);
  after = std::this_thread::get_id();
  co_return 1;
}

Task<int>
nestedSchedule(dispenso::ThreadPool& pool, std::thread::id& first, std::thread::id& second) {
  co_await dispenso::schedule_on(pool);
  first = std::this_thread::get_id();
  co_await dispenso::schedule_on(pool);
  second = std::this_thread::get_id();
  co_return 2;
}

Task<int> loadedTask(dispenso::ThreadPool& pool, int v) {
  co_await dispenso::schedule_on(pool);
  co_return v + 1;
}

Task<int> awaitFuture(dispenso::Future<int> future) {
  co_return co_await future;
}

Task<int> awaitReadyFutureRvalue() {
  co_return co_await dispenso::make_ready_future(6);
}

Task<int> awaitPendingFuture(std::atomic<int>& gate) {
  dispenso::Future<int> future(
      [&gate]() {
        while (gate.load(std::memory_order_relaxed) < 10) {
          std::this_thread::yield();
        }
        return 77;
      },
      dispenso::globalThreadPool(),
      std::launch::async,
      dispenso::kNotDeferred);
  co_return co_await future;
}

Task<void> awaitVoidFuture(dispenso::Future<void> future) {
  co_await future;
  co_return;
}

struct NoDefault {
  explicit NoDefault(int v) : value(v) {}
  int value;
};

Task<NoDefault> noDefault() {
  co_return NoDefault{9};
}

Task<void> setFlag(std::atomic<bool>& flag) {
  flag.store(true, std::memory_order_release);
  co_return;
}

TEST(Task, LazyStart) {
  int runs = 0;
  Task<int> task = countRuns(runs);
  EXPECT_EQ(runs, 0);
  EXPECT_EQ(runTask(std::move(task)), 42);
  EXPECT_EQ(runs, 1);
}

TEST(Task, NeverAwaitedDoesNotRun) {
  int runs = 0;
  {
    Task<int> task = countRuns(runs);
  }
  EXPECT_EQ(runs, 0);
}

TEST(Task, Move) {
  Task<int> first = answer(3);
  Task<int> second = std::move(first);
  EXPECT_EQ(runTask(std::move(second)), 3);
}

TEST(Task, BoolAndMovedFrom) {
  Task<int> first = answer(1);
  EXPECT_TRUE(static_cast<bool>(first));

  Task<int> second = std::move(first);
  EXPECT_FALSE(static_cast<bool>(first));
  EXPECT_TRUE(static_cast<bool>(second));
  EXPECT_EQ(runTask(std::move(second)), 1);
}

TEST(Task, NonDefaultConstructibleResult) {
  EXPECT_EQ(runTask(noDefault()).value, 9);
}

TEST(Task, DetachRunsToCompletion) {
  std::atomic<bool> done{false};
  setFlag(done).detach();

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!done.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(done.load(std::memory_order_acquire));
}

TEST(Task, NestedAwait) {
  EXPECT_EQ(runTask(threeDeep(10)), 12);
}

TEST(Task, ExceptionPropagation) {
  EXPECT_THROW(runTask(throwingValue()), std::runtime_error);
}

TEST(Task, VoidResult) {
  int out = 0;
  runTask(writeValue(out));
  EXPECT_EQ(out, 7);
}

TEST(Task, VoidExceptionPropagation) {
  EXPECT_THROW(runTask(throwingVoid()), std::runtime_error);
}

TEST(Task, MoveOnlyResult) {
  auto result = runTask(moveOnly());
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(*result, 42);
}

TEST(Task, DeepChainUsesSymmetricTransfer) {
  EXPECT_EQ(runTask(deep(100000)), 100000);
}

TEST(SyncWait, Value) {
  EXPECT_EQ(dispenso::sync_wait(answer(11)), 11);
}

TEST(SyncWait, Void) {
  int out = 0;
  dispenso::sync_wait(writeValue(out));
  EXPECT_EQ(out, 7);
}

TEST(SyncWait, ExceptionPropagation) {
  EXPECT_THROW(dispenso::sync_wait(throwingValue()), std::runtime_error);
  EXPECT_THROW(dispenso::sync_wait(throwingVoid()), std::runtime_error);
}

TEST(SyncWait, MoveOnlyResult) {
  auto result = dispenso::sync_wait(moveOnly());
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(*result, 42);
}

TEST(SyncWait, PoolOverload) {
  dispenso::ThreadPool pool(1);
  std::thread::id before;
  std::thread::id after;

  EXPECT_EQ(dispenso::sync_wait(switchThreads(pool, before, after), pool), 1);
  EXPECT_NE(after, std::this_thread::get_id());
}

TEST(FutureAwaitable, ReadyLvalue) {
  auto future = dispenso::make_ready_future(5);
  EXPECT_EQ(runTask(awaitFuture(future)), 5);
}

TEST(FutureAwaitable, ReadyRvalue) {
  EXPECT_EQ(runTask(awaitReadyFutureRvalue()), 6);
}

TEST(FutureAwaitable, Void) {
  runTask(awaitVoidFuture(dispenso::make_ready_future()));
}

TEST(FutureAwaitable, ExceptionPropagation) {
  auto future = dispenso::async([]() -> int { throw std::runtime_error("future boom"); });
  EXPECT_THROW(runTask(awaitFuture(std::move(future))), std::runtime_error);
}

TEST(FutureAwaitable, Pending) {
  std::atomic<int> gate{0};
  std::thread feeder([&gate] {
    for (int i = 0; i < 10; ++i) {
      gate.fetch_add(1, std::memory_order_relaxed);
      std::this_thread::yield();
    }
  });

  EXPECT_EQ(dispenso::sync_wait(awaitPendingFuture(gate)), 77);
  feeder.join();
}

TEST(ScheduleOn, SwitchesThread) {
  dispenso::ThreadPool pool(1);
  std::thread::id before;
  std::thread::id after;

  EXPECT_EQ(runTask(switchThreads(pool, before, after)), 1);
  EXPECT_EQ(before, std::this_thread::get_id());
  EXPECT_NE(after, std::this_thread::get_id());
}

TEST(ScheduleOn, NestedScheduling) {
  dispenso::ThreadPool pool(1);
  std::thread::id first;
  std::thread::id second;

  EXPECT_EQ(runTask(nestedSchedule(pool, first, second)), 2);
  EXPECT_NE(first, std::this_thread::get_id());
  EXPECT_EQ(second, first);
}

TEST(ScheduleOn, UnderLoad) {
  dispenso::ThreadPool pool(4);
  constexpr int kCount = 64;
  std::vector<std::unique_ptr<TaskResult<int>>> results;
  std::vector<std::unique_ptr<ExposedTask<void>>> tasks;
  results.reserve(static_cast<size_t>(kCount));
  tasks.reserve(static_cast<size_t>(kCount));

  for (int i = 0; i < kCount; ++i) {
    results.push_back(std::make_unique<TaskResult<int>>());
    tasks.push_back(
        std::make_unique<ExposedTask<void>>(captureResult(loadedTask(pool, i), *results.back())));
  }
  for (auto& task : tasks) {
    task->handle().resume();
  }
  for (auto& result : results) {
    result->event.wait();
  }
  for (int i = 0; i < kCount; ++i) {
    EXPECT_EQ(*results[static_cast<size_t>(i)]->value, i + 1);
  }
}

} // namespace

#endif // defined(__cpp_impl_coroutine) && __cpp_impl_coroutine >= 201902L
