/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/future.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

TEST(Future, Invalid) {
  dispenso::Future<void> future;
  EXPECT_FALSE(future.valid());
  future = dispenso::make_ready_future();
  EXPECT_TRUE(future.valid());
}

TEST(Future, MakeReady) {
  auto voidFuture = dispenso::make_ready_future();
  EXPECT_TRUE(voidFuture.is_ready());
  voidFuture.get();

  int valueA = 66;
  auto intFuture = dispenso::make_ready_future(valueA);
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_EQ(valueA, intFuture.get());

  auto intRefFuture = dispenso::make_ready_future(std::ref(valueA));
  EXPECT_TRUE(intRefFuture.is_ready());
  EXPECT_EQ(valueA, intRefFuture.get());
  --valueA;
  EXPECT_EQ(valueA, intRefFuture.get());

  EXPECT_EQ(&valueA, &intRefFuture.get());
}

TEST(Future, ThreadPool) {
  int foo = 10;
  dispenso::Future<void> voidFuture([&foo]() { foo = 7; }, dispenso::globalThreadPool());
  EXPECT_TRUE(voidFuture.valid());
  voidFuture.get();
  EXPECT_EQ(foo, 7);

  dispenso::Future<int> intFuture([]() { return 33; }, dispenso::globalThreadPool());
  EXPECT_TRUE(intFuture.valid());
  int result = intFuture.get();
  EXPECT_EQ(result, 33);

  int refTo = 77;
  dispenso::Future<int&> refFuture(
      [&refTo]() -> int& { return refTo; }, dispenso::globalThreadPool());
  EXPECT_TRUE(refFuture.valid());
  int& ref = refFuture.get();
  EXPECT_EQ(&ref, &refTo);
  EXPECT_EQ(77, ref);
}

TEST(Future, ThreadPoolForceQueuing) {
  int foo = 10;
  dispenso::Future<void> voidFuture(
      [&foo]() { foo = 7; }, dispenso::globalThreadPool(), std::launch::async);
  EXPECT_TRUE(voidFuture.valid());
  voidFuture.get();
  EXPECT_EQ(foo, 7);

  dispenso::Future<int> intFuture(
      []() { return 33; }, dispenso::globalThreadPool(), std::launch::async);
  EXPECT_TRUE(intFuture.valid());
  int result = intFuture.get();
  EXPECT_EQ(result, 33);

  int refTo = 77;
  dispenso::Future<int&> refFuture(
      [&refTo]() -> int& { return refTo; }, dispenso::globalThreadPool(), std::launch::async);
  EXPECT_TRUE(refFuture.valid());
  int& ref = refFuture.get();
  EXPECT_EQ(&ref, &refTo);
  EXPECT_EQ(77, ref);
}

TEST(Future, TaskSet) {
  dispenso::TaskSet tasks(dispenso::globalThreadPool());
  int foo = 10;
  dispenso::Future<void> voidFuture([&foo]() { foo = 7; }, tasks);
  EXPECT_TRUE(voidFuture.valid());
  voidFuture.get();
  EXPECT_EQ(foo, 7);

  dispenso::Future<int> intFuture([]() { return 33; }, tasks);
  EXPECT_TRUE(intFuture.valid());
  int result = intFuture.get();
  EXPECT_EQ(result, 33);

  int refTo = 77;
  dispenso::Future<int&> refFuture([&refTo]() -> int& { return refTo; }, tasks);
  EXPECT_TRUE(refFuture.valid());
  int& ref = refFuture.get();
  EXPECT_EQ(&ref, &refTo);
  EXPECT_EQ(77, ref);
}

TEST(Future, TaskSetForceQueuing) {
  dispenso::TaskSet tasks(dispenso::globalThreadPool());
  int foo = 10;
  dispenso::Future<void> voidFuture([&foo]() { foo = 7; }, tasks, std::launch::async);
  EXPECT_TRUE(voidFuture.valid());
  voidFuture.get();
  EXPECT_EQ(foo, 7);

  dispenso::Future<int> intFuture([]() { return 33; }, tasks, std::launch::async);
  EXPECT_TRUE(intFuture.valid());
  int result = intFuture.get();
  EXPECT_EQ(result, 33);

  int refTo = 77;
  dispenso::Future<int&> refFuture([&refTo]() -> int& { return refTo; }, tasks, std::launch::async);
  EXPECT_TRUE(refFuture.valid());
  int& ref = refFuture.get();
  EXPECT_EQ(&ref, &refTo);
  EXPECT_EQ(77, ref);
}

TEST(Future, TaskSetWaitImpliesImmediatelyAvailable) {
  dispenso::TaskSet tasks(dispenso::globalThreadPool());
  int foo = 10;
  dispenso::Future<void> voidFuture([&foo]() { foo = 7; }, tasks);
  EXPECT_TRUE(voidFuture.valid());
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_EQ(std::future_status::ready, voidFuture.wait_for(std::chrono::microseconds(1)));
  EXPECT_EQ(foo, 7);

  dispenso::Future<int> intFuture([]() { return 33; }, tasks);
  EXPECT_TRUE(intFuture.valid());
  tasks.wait();
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_EQ(std::future_status::ready, intFuture.wait_for(std::chrono::microseconds(1)));
  int result = intFuture.get();
  EXPECT_EQ(result, 33);

  int refTo = 77;
  dispenso::Future<int&> refFuture([&refTo]() -> int& { return refTo; }, tasks);
  EXPECT_TRUE(refFuture.valid());
  tasks.wait();
  EXPECT_TRUE(refFuture.is_ready());
  EXPECT_EQ(std::future_status::ready, refFuture.wait_for(std::chrono::microseconds(1)));
  int& ref = refFuture.get();
  EXPECT_EQ(&ref, &refTo);
  EXPECT_EQ(77, ref);
}

TEST(Future, ConcurrentTaskSetWaitImpliesImmediatelyAvailable) {
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  int foo = 10;
  dispenso::Future<void> voidFuture([&foo]() { foo = 7; }, tasks);
  EXPECT_TRUE(voidFuture.valid());
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_EQ(std::future_status::ready, voidFuture.wait_for(std::chrono::microseconds(1)));
  EXPECT_EQ(foo, 7);

  dispenso::Future<int> intFuture([]() { return 33; }, tasks, std::launch::async);
  EXPECT_TRUE(intFuture.valid());
  tasks.wait();
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_EQ(std::future_status::ready, intFuture.wait_for(std::chrono::microseconds(1)));
  int result = intFuture.get();
  EXPECT_EQ(result, 33);

  int refTo = 77;
  dispenso::Future<int&> refFuture([&refTo]() -> int& { return refTo; }, tasks);
  EXPECT_TRUE(refFuture.valid());
  tasks.wait();
  EXPECT_TRUE(refFuture.is_ready());
  EXPECT_EQ(std::future_status::ready, refFuture.wait_for(std::chrono::microseconds(1)));
  int& ref = refFuture.get();
  EXPECT_EQ(&ref, &refTo);
  EXPECT_EQ(77, ref);
}

TEST(Future, LongRunMultipleWaitFor) {
  std::atomic<int> synchronizer(0);
  dispenso::Future<int> intFuture(
      [&synchronizer]() {
        while (synchronizer.load(std::memory_order_relaxed) < 10) {
        }
        return 77;
      },
      dispenso::globalThreadPool(),
      std::launch::async,
      // Note that kNotDeferred is required in this case, because otherwise the functor could run on
      // the current thread in wait_for below, which will hang because the synchronizer will never
      // be incemented.  This is not a common pattern, but it is the reason why kNotDeferred exists.
      dispenso::kNotDeferred);

  size_t loopCount = 0;
  while (intFuture.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {
    synchronizer.fetch_add(1, std::memory_order_relaxed);
    ++loopCount;
  }
  int result = intFuture.get();

  EXPECT_GE(loopCount, 10);
  EXPECT_EQ(77, result);
}

TEST(Future, ShareInnerScopeWaits) {
  dispenso::Future<int> intFuture([]() { return 7; }, dispenso::globalThreadPool());

  const int* address;
  {
    auto sharedFuture = intFuture;

    EXPECT_EQ(7, sharedFuture.get());
    address = &sharedFuture.get();
  }
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_EQ(address, &intFuture.get());
}

TEST(Future, BasicLoop) {
  constexpr int kWorkItems = 10000;
  std::vector<dispenso::Future<int>> outputs;

  dispenso::ThreadPool pool(10);
  for (int i = 0; i < kWorkItems; ++i) {
    outputs.emplace_back([i]() { return i * i; }, pool);
  }

  int i = 0;
  for (auto& o : outputs) {
    EXPECT_EQ(o.get(), i * i);
    ++i;
  }
}

TEST(Future, CheckBackwards) {
  constexpr int kWorkItems = 10000;
  std::vector<dispenso::Future<int>> outputs;

  dispenso::ThreadPool pool(10);
  for (int i = 0; i < kWorkItems; ++i) {
    outputs.emplace_back([i]() { return i * i; }, pool);
  }

  for (size_t i = kWorkItems; i--;) {
    EXPECT_EQ(outputs[i].get(), i * i);
  }
}

TEST(Future, Async) {
  int value = 0;
  auto voidFuture = dispenso::async([&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture = dispenso::async([]() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture = dispenso::async([&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotDeferred) {
  int value = 0;
  auto voidFuture = dispenso::async(dispenso::kNotDeferred, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture = dispenso::async(dispenso::kNotDeferred, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture = dispenso::async(dispenso::kNotDeferred, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotAsync) {
  int value = 0;
  auto voidFuture = dispenso::async(dispenso::kNotAsync, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture = dispenso::async(dispenso::kNotAsync, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture = dispenso::async(dispenso::kNotAsync, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncSpecifyThreadPool) {
  dispenso::ThreadPool pool(4);
  int value = 0;
  auto voidFuture = dispenso::async(pool, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture = dispenso::async(pool, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture = dispenso::async(pool, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotDeferredSpecifyThreadPool) {
  dispenso::ThreadPool pool(4);
  int value = 0;
  auto voidFuture = dispenso::async(pool, dispenso::kNotDeferred, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture = dispenso::async(pool, dispenso::kNotDeferred, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture =
      dispenso::async(pool, dispenso::kNotDeferred, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotAsyncSpecifyThreadPool) {
  dispenso::ThreadPool pool(4);
  int value = 0;
  auto voidFuture = dispenso::async(pool, dispenso::kNotAsync, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture = dispenso::async(pool, dispenso::kNotAsync, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture = dispenso::async(pool, dispenso::kNotAsync, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncSpecifyNewThread) {
  int value = 0;
  auto voidFuture = dispenso::async(dispenso::kNewThreadInvoker, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture = dispenso::async(dispenso::kNewThreadInvoker, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture =
      dispenso::async(dispenso::kNewThreadInvoker, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotDeferredSpecifyNewThread) {
  int value = 0;
  auto voidFuture = dispenso::async(
      dispenso::kNewThreadInvoker, dispenso::kNotDeferred, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture =
      dispenso::async(dispenso::kNewThreadInvoker, dispenso::kNotDeferred, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture = dispenso::async(
      dispenso::kNewThreadInvoker, dispenso::kNotDeferred, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotAsyncSpecifyNewThread) {
  int value = 0;
  auto voidFuture =
      dispenso::async(dispenso::kNewThreadInvoker, dispenso::kNotAsync, [&value]() { value = 66; });
  voidFuture.get();
  EXPECT_EQ(66, value);

  auto intFuture =
      dispenso::async(dispenso::kNewThreadInvoker, dispenso::kNotAsync, []() { return 77; });
  EXPECT_EQ(77, intFuture.get());

  auto refFuture = dispenso::async(
      dispenso::kNewThreadInvoker, dispenso::kNotAsync, [&value]() -> int& { return value; });
  EXPECT_EQ(&value, &refFuture.get());
}

// Regression test: NewThreadInvoker threads still running at
// process exit used to fault in ntdll's wait machinery on Windows shared-lib
// builds (EXCEPTION_ACCESS_VIOLATION 0xC0000005) -- after the test itself had
// already passed, so the symptom is a non-zero process exit, not a failed
// assertion. This exercises ThreadTracker's at-exit drain.
//
// Deliberately does NOT wait on the futures: process exit must race the threads'
// teardown for this to cover the bug. Do not "tidy" this by adding get()/wait()
// -- that removes the race and silently guts the test.
//
// 64 was picked by measuring the fault rate against the pre-fix code on
// @arvr/mode/win/clang/release (--stress-runs, isolated): 512 threads -> 84%,
// 128 -> 44%, 64 -> 52%, 32 -> 14%. 64 keeps ~50% detection per run at a
// fraction of the cost; going lower falls off a cliff.
TEST(Future, NewThreadInvokerSynchronizedBeforeExit) {
  // The well-behaved counterpart to NewThreadInvokerOutstandingAtExit below:
  // every future is waited on, so nothing is outstanding when the process
  // exits and the at-exit drain has nothing to do.
  constexpr int kNumThreads = 64;
  std::vector<dispenso::Future<int>> futures;
  futures.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    futures.push_back(dispenso::async(dispenso::kNewThreadInvoker, [i]() { return i; }));
  }
  for (int i = 0; i < kNumThreads; ++i) {
    EXPECT_EQ(i, futures[i].get());
  }
}

// Deliberately leaves threads running at process exit, with nothing
// synchronizing on them, to cover the at-exit drain. Do not "fix" this by
// waiting on the futures -- that is what the test above is for, and removing
// the outstanding-at-exit case would delete the only coverage of the drain.
TEST(Future, NewThreadInvokerOutstandingAtExit) {
  constexpr int kNumThreads = 64;
  std::vector<dispenso::Future<int>> futures;
  futures.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    futures.push_back(dispenso::async(dispenso::kNewThreadInvoker, []() {
      // Keep the burst alive together so threads are still outstanding at exit.
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
      return 0;
    }));
  }
}

TEST(Future, NewThreadInvokerManyConcurrent) {
  // Exercise NewThreadInvoker across several concurrent threads (not just a single
  // invocation), covering the multi-thread schedule() + at-exit join/reap path.
  // Deterministic: every future is waited on and its result checked.
  constexpr int kNum = 16;
  std::vector<dispenso::Future<int>> futures;
  futures.reserve(kNum);
  for (int i = 0; i < kNum; ++i) {
    futures.push_back(dispenso::async(dispenso::kNewThreadInvoker, [i]() { return i * i; }));
  }
  for (int i = 0; i < kNum; ++i) {
    EXPECT_EQ(i * i, futures[i].get());
  }
}

TEST(Future, AsyncSpecifyTaskSet) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet tasks(pool);
  int value = 0;
  auto voidFuture = dispenso::async(tasks, [&value]() { value = 66; });
  auto intFuture = dispenso::async(tasks, []() { return 77; });
  auto refFuture = dispenso::async(tasks, [&value]() -> int& { return value; });
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_TRUE(refFuture.is_ready());

  EXPECT_EQ(66, value);
  EXPECT_EQ(77, intFuture.get());
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotDeferredSpecifyTaskSet) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet tasks(pool);
  int value = 0;
  auto voidFuture = dispenso::async(tasks, dispenso::kNotDeferred, [&value]() { value = 66; });
  auto intFuture = dispenso::async(tasks, dispenso::kNotDeferred, []() { return 77; });
  auto refFuture =
      dispenso::async(tasks, dispenso::kNotDeferred, [&value]() -> int& { return value; });
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_TRUE(refFuture.is_ready());

  EXPECT_EQ(66, value);
  EXPECT_EQ(77, intFuture.get());
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotAsyncSpecifyTaskSet) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet tasks(pool);
  int value = 0;
  auto voidFuture = dispenso::async(tasks, dispenso::kNotAsync, [&value]() { value = 66; });
  auto intFuture = dispenso::async(tasks, dispenso::kNotAsync, []() { return 77; });
  auto refFuture =
      dispenso::async(tasks, dispenso::kNotAsync, [&value]() -> int& { return value; });
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_TRUE(refFuture.is_ready());

  EXPECT_EQ(66, value);
  EXPECT_EQ(77, intFuture.get());
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncSpecifyConcurrentTaskSet) {
  dispenso::ThreadPool pool(4);
  dispenso::ConcurrentTaskSet tasks(pool);
  int value = 0;
  auto voidFuture = dispenso::async(tasks, [&value]() { value = 66; });
  auto intFuture = dispenso::async(tasks, []() { return 77; });
  auto refFuture = dispenso::async(tasks, [&value]() -> int& { return value; });
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_TRUE(refFuture.is_ready());

  EXPECT_EQ(66, value);
  EXPECT_EQ(77, intFuture.get());
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotDeferredSpecifyConcurrentTaskSet) {
  dispenso::ThreadPool pool(4);
  dispenso::ConcurrentTaskSet tasks(pool);
  int value = 0;
  auto voidFuture = dispenso::async(tasks, dispenso::kNotDeferred, [&value]() { value = 66; });
  auto intFuture = dispenso::async(tasks, dispenso::kNotDeferred, []() { return 77; });
  auto refFuture =
      dispenso::async(tasks, dispenso::kNotDeferred, [&value]() -> int& { return value; });
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_TRUE(refFuture.is_ready());

  EXPECT_EQ(66, value);
  EXPECT_EQ(77, intFuture.get());
  EXPECT_EQ(&value, &refFuture.get());
}

TEST(Future, AsyncNotAsyncSpecifyConcurrentTaskSet) {
  dispenso::ThreadPool pool(4);
  dispenso::ConcurrentTaskSet tasks(pool);
  int value = 0;
  auto voidFuture = dispenso::async(tasks, dispenso::kNotAsync, [&value]() { value = 66; });
  auto intFuture = dispenso::async(tasks, dispenso::kNotAsync, []() { return 77; });
  auto refFuture =
      dispenso::async(tasks, dispenso::kNotAsync, [&value]() -> int& { return value; });
  tasks.wait();
  EXPECT_TRUE(voidFuture.is_ready());
  EXPECT_TRUE(intFuture.is_ready());
  EXPECT_TRUE(refFuture.is_ready());

  EXPECT_EQ(66, value);
  EXPECT_EQ(77, intFuture.get());
  EXPECT_EQ(&value, &refFuture.get());
}

struct Node {
  int value;
  std::unique_ptr<Node> left, right;
};

static void validateTree(Node* node, int val, int depth) {
  if (!node) {
    return;
  }

  EXPECT_EQ(node->value, val);

  validateTree(node->left.get(), val + depth, depth + 1);
  validateTree(node->right.get(), val + depth, depth + 1);
}

static void buildTree(Node* node, int depth) {
  if (depth == 16) {
    return;
  }

  node->left = std::make_unique<Node>();
  node->right = std::make_unique<Node>();
  node->left->value = node->right->value = node->value + depth;
  auto lres = dispenso::async([left = node->left.get(), depth]() { buildTree(left, depth + 1); });
  auto rres =
      dispenso::async([right = node->right.get(), depth]() { buildTree(right, depth + 1); });

  lres.get();
  rres.get();
}

TEST(Future, RecursivelyBuildTree) {
  Node root;
  root.value = 77;
  buildTree(&root, 0);

  validateTree(&root, 77, 0);
}

TEST(Future, BasicThenUsage) {
  int value;
  auto voidFuture = dispenso::async([]() {
                      return 77;
                    }).then([&value](dispenso::Future<int>&& parent) { value = parent.get(); });
  voidFuture.get();
  EXPECT_EQ(77, value);
  auto intFuture = dispenso::async([]() { return 55; }).then([](dispenso::Future<int>&& parent) {
    return parent.get();
  });
  EXPECT_EQ(55, intFuture.get());
  auto int2Future = dispenso::async([&value]() -> int& {
                      return value;
                    }).then([](dispenso::Future<int&>&& parent) { return parent.get(); });
  EXPECT_EQ(77, int2Future.get());

  auto refFuture = dispenso::async([&value]() -> int& {
                     return value;
                   }).then([](dispenso::Future<int&>&& parent) -> int& { return parent.get(); });
  EXPECT_EQ(77, refFuture.get());
  EXPECT_EQ(&value, &refFuture.get());

  intFuture = dispenso::async([&value]() {
                value = 33;
              }).then([&value](dispenso::Future<void>&& /*parent*/) { return value; });
  EXPECT_EQ(33, intFuture.get());

  int* valuePtr;
  voidFuture = dispenso::async([&value]() -> int& {
                 return value;
               }).then([&valuePtr](dispenso::Future<int&>&& parent) { valuePtr = &parent.get(); });
  voidFuture.get();
  EXPECT_EQ(valuePtr, &value);
}

TEST(Future, LongerThenChain) {
  int inval = 123;
  int outval;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4172) // returning address of local variable or temporary
#endif
  auto intFuture = dispenso::async([&inval]() -> const int& {
                     return inval;
                   }).then([](dispenso::Future<const int&>&& parent) {
                       return parent.get();
                     }).then([&outval](dispenso::Future<int>&& parent) {
    outval = parent.get();
    return parent.get();
  });
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
  EXPECT_EQ(inval, intFuture.get());
  EXPECT_EQ(inval, outval);
}

TEST(Future, MultiThenReadyAllInline) {
  dispenso::Future<int> intFuture = dispenso::make_ready_future(128);
  auto a = intFuture.then(
      [](dispenso::Future<int>&& parent) { return parent.get(); }, dispenso::kImmediateInvoker);
  auto b = intFuture.then(
      [](dispenso::Future<int>&& parent) { return parent.get() * parent.get(); },
      dispenso::kImmediateInvoker);
  EXPECT_EQ(intFuture.get(), 128);
  EXPECT_EQ(a.get(), 128);
  EXPECT_EQ(b.get(), 128 * 128);
}

TEST(Future, MultiThenReadyDelayedOrigin) {
  dispenso::Future<int> intFuture = dispenso::async([]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return 128;
  });
  auto a = intFuture.then(
      [](dispenso::Future<int>&& parent) { return parent.get(); }, dispenso::kImmediateInvoker);
  auto b = intFuture.then(
      [](dispenso::Future<int>&& parent) { return parent.get() * parent.get(); },
      dispenso::kImmediateInvoker);
  EXPECT_EQ(intFuture.get(), 128);
  EXPECT_EQ(a.get(), 128);
  EXPECT_EQ(b.get(), 128 * 128);
}

TEST(Future, MultiThenReadyDelayedOriginNotImmediateThen) {
  dispenso::Future<int> intFuture = dispenso::async([]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return 128;
  });
  auto a = intFuture.then([](dispenso::Future<int>&& parent) { return parent.get(); });
  auto b =
      intFuture.then([](dispenso::Future<int>&& parent) { return parent.get() * parent.get(); });
  EXPECT_EQ(intFuture.get(), 128);
  EXPECT_EQ(a.get(), 128);
  EXPECT_EQ(b.get(), 128 * 128);
}

TEST(Future, MultiThenReadyDelayedOriginTightLoop) {
  std::atomic<bool> originReady{false};
  dispenso::Future<int> intFuture = dispenso::async([&originReady]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    originReady.store(true);
    return 128;
  });

  std::vector<dispenso::Future<int>> futureVec;

  int extraLoops = 100;
  while (true) {
    futureVec.emplace_back(
        intFuture.then([](dispenso::Future<int>&& parent) { return parent.get() * parent.get(); }));
    if (originReady.load(std::memory_order_relaxed)) {
      if (extraLoops) {
        --extraLoops;
      } else {
        break;
      }
    }
  }

  EXPECT_GE(futureVec.size(), 101);

  for (auto& f : futureVec) {
    EXPECT_EQ(f.get(), 128 * 128);
  }
}

TEST(Future, ImmediateInvoker) {
  // Don't write code like this in real life.  It is (much) cheaper to use make_ready_future.
  dispenso::Future<int> future([]() { return 333; }, dispenso::kImmediateInvoker);
  EXPECT_TRUE(future.is_ready());
  EXPECT_EQ(333, future.get());

  int val = 5;
  dispenso::Future<void> vfuture([&val]() { val = 7; }, dispenso::kImmediateInvoker);
  EXPECT_TRUE(vfuture.is_ready());
  EXPECT_EQ(7, val);
}

TEST(Future, NewThreadInvoker) {
  // Nearly always it should be better to use async/ThreadPool/TaskSet, but there may be occasions
  // where you actually want the work done on a new thread.
  dispenso::Future<int> future([]() { return 333; }, dispenso::kNewThreadInvoker);
  EXPECT_EQ(333, future.get());
}

#if defined(__cpp_exceptions)
TEST(Future, SimpleExceptions) {
  bool handledException = false;
  auto intFuture = dispenso::async([]() {
    throw(std::logic_error("oops"));
    return 333;
  });

  try {
    EXPECT_EQ(777, intFuture.get());
  } catch (const std::logic_error&) {
    handledException = true;
  }
  EXPECT_TRUE(handledException);
}

TEST(Future, SimpleExceptionsReference) {
  bool handledException = false;
  int val = 333;
  auto refFuture = dispenso::async([&val]() -> int& {
    throw(std::logic_error("oops"));
    return val;
  });

  try {
    EXPECT_EQ(777, refFuture.get());
  } catch (const std::logic_error&) {
    handledException = true;
  }
  EXPECT_TRUE(handledException);
}

TEST(Future, SimpleExceptionsVoid) {
  bool handledException = false;
  int val = 333;
  auto voidFuture = dispenso::async([]() { throw(std::logic_error("oops")); });

  try {
    voidFuture.get();
    EXPECT_EQ(999, val);
  } catch (const std::logic_error&) {
    handledException = true;
  }
  EXPECT_TRUE(handledException);
}

TEST(Future, ThenExceptions) {
  bool handledException = false;
  auto intFuture = dispenso::async([]() {
    throw(std::logic_error("oops"));
    return 333;
  });

  try {
    auto resultingFuture = intFuture.then([](auto&& parent) { return parent.get(); });

    EXPECT_EQ(777, resultingFuture.get());
  } catch (const std::logic_error&) {
    handledException = true;
  }
  EXPECT_TRUE(handledException);
}

struct SomeType {
  SomeType(int init) : ptr(new int(init)) {}

  SomeType(const SomeType& oth) : ptr(new int(*oth.ptr)) {}

  SomeType& operator=(const SomeType& oth) {
    if (&oth != this) {
      ptr = new int(*oth.ptr);
    }
    return *this;
  }

  ~SomeType() {
    delete ptr;
  }
  int* ptr;
};

TEST(Future, ExceptionShouldntDestroyResultIfNotCreated) {
  auto noExcept = dispenso::async([]() { return SomeType(5); });

  auto res = noExcept.get();
  EXPECT_EQ(*res.ptr, 5);

  auto withExcept = dispenso::async([]() {
    throw(std::logic_error("oops"));
    return SomeType(5);
  });

  bool handledException = false;
  try {
    res = withExcept.get();
    EXPECT_EQ(777, *res.ptr);
  } catch (const std::logic_error&) {
    handledException = true;
  }
  EXPECT_TRUE(handledException);
}
#endif //__cpp_exceptions

TEST(Future, WhenAllEmptyVector) {
  std::deque<dispenso::Future<int>> items;
  auto dummy = dispenso::when_all(items.begin(), items.end()).then([](auto&& readyFutures) {
    EXPECT_TRUE(readyFutures.is_ready());
    auto& vec = readyFutures.get();
    EXPECT_EQ(0, vec.size());
  });

  dummy.wait();
}

TEST(Future, WhenAllVector) {
  constexpr int kWorkItems = 10000;
  std::deque<dispenso::Future<int>> items;

  dispenso::ThreadPool pool(10);
  int64_t expectedSum = 0;
  for (int i = 0; i < kWorkItems; ++i) {
    items.emplace_back([i]() { return i * i; }, pool);
    expectedSum += i * i;
  }

  auto finalSum = dispenso::when_all(items.begin(), items.end()).then([](auto&& readyFutures) {
    EXPECT_TRUE(readyFutures.is_ready());
    auto& vec = readyFutures.get();
    int64_t sum = 0;
    for (auto& f : vec) {
      EXPECT_TRUE(f.is_ready());
      sum += f.get();
    }
    return sum;
  });

  EXPECT_EQ(finalSum.get(), expectedSum);
}

TEST(Future, WhenAllEmptyTuple) {
  auto dummy =
      dispenso::when_all().then([](auto&& readyFutures) { EXPECT_TRUE(readyFutures.is_ready()); });
  dummy.wait();
}

TEST(Future, WhenAllTuple) {
  int value = 16;
  int value2 = 1024;

  dispenso::Future<int> intFuture([]() { return 77; }, dispenso::globalThreadPool());
  dispenso::Future<void> voidFuture([&value]() { value = 88; }, dispenso::globalThreadPool());
  dispenso::Future<float> floatFuture([]() { return 99.0f; }, dispenso::globalThreadPool());
  dispenso::Future<int&> refFuture(
      [&value2]() -> int& { return value2; }, dispenso::globalThreadPool());

  auto finalSum = dispenso::when_all(intFuture, voidFuture, floatFuture, refFuture)
                      .then([&value, &value2](auto&& readyFutures) {
                        EXPECT_TRUE(readyFutures.is_ready());

                        auto& tuple = readyFutures.get();
                        EXPECT_EQ(std::get<0>(tuple).get(), 77);
                        EXPECT_EQ(value, 88);
                        EXPECT_EQ(std::get<2>(tuple).get(), 99.0f);
                        EXPECT_EQ(&std::get<3>(tuple).get(), &value2);
                        return std::get<0>(tuple).get() + value +
                            static_cast<int>(std::get<2>(tuple).get()) + std::get<3>(tuple).get();
                      });

  EXPECT_EQ(finalSum.get(), 1288);
}

inline std::unique_ptr<Node> nodeMove(const std::unique_ptr<Node>& current) {
  return std::move(const_cast<std::unique_ptr<Node>&>(current));
}

static dispenso::Future<std::unique_ptr<Node>> makeTree(
    uint32_t depth,
    std::atomic<uint32_t>& cur) {
  --depth;
  auto node = std::make_unique<Node>();
  node->value = static_cast<int>(cur.fetch_add(1, std::memory_order_relaxed));
  if (!depth) {
    return dispenso::make_ready_future(std::move(node));
  }

  // TODO(bbudge): Can we make this nicer via unwrapping constructor?
  auto left = dispenso::async([depth, &cur]() { return makeTree(depth, cur); });
  auto right = dispenso::async([depth, &cur]() { return makeTree(depth, cur); });

  return dispenso::when_all(left, right).then([node = std::move(node)](auto&& both) mutable {
    auto& tuple = both.get();
    auto& futFutLeft = std::get<0>(tuple);
    auto& futFutRight = std::get<1>(tuple);
    node->left = nodeMove(futFutLeft.get().get());
    node->right = nodeMove(futFutRight.get().get());
    return std::move(node);
  });
}

static void fillVector(std::unique_ptr<Node>& node, std::vector<uint32_t>& values) {
  if (!node) {
    return;
  }

  size_t val = static_cast<size_t>(node->value);

  if (values.size() <= val) {
    values.resize(val + 1, 0);
  }
  ++values[val];
  fillVector(node->left, values);
  fillVector(node->right, values);
}

TEST(Future, WhenAllTreeBuild) {
  std::atomic<uint32_t> val(0);
  auto result = makeTree(6, val);

  std::vector<uint32_t> values(16, 0);

  std::unique_ptr<Node> root = nodeMove(result.get());

  fillVector(root, values);

  for (auto& v : values) {
    EXPECT_EQ(v, 1);
  }
}

static dispenso::Future<std::unique_ptr<Node>> makeTreeIters(
    uint32_t depth,
    std::atomic<uint32_t>& cur) {
  --depth;
  auto node = std::make_unique<Node>();
  node->value = static_cast<int>(cur.fetch_add(1, std::memory_order_relaxed));
  if (!depth) {
    return dispenso::make_ready_future(std::move(node));
  }

  // TODO(bbudge): Can we make this nicer via unwrapping constructor?
  auto left = dispenso::async([depth, &cur]() { return makeTree(depth, cur); });
  auto right = dispenso::async([depth, &cur]() { return makeTree(depth, cur); });

  std::array<decltype(left), 2> children = {left, right};

  return dispenso::when_all(std::begin(children), std::end(children))
      .then([node = std::move(node)](auto&& both) mutable {
        auto& vec = both.get();
        EXPECT_EQ(vec.size(), 2);
        auto& futFutLeft = vec[0];
        auto& futFutRight = vec[1];
        node->left = nodeMove(futFutLeft.get().get());
        node->right = nodeMove(futFutRight.get().get());
        return std::move(node);
      });
}

TEST(Future, WhenAnyEmptyVector) {
  std::deque<dispenso::Future<int>> items;
  auto winner = dispenso::when_any(items.begin(), items.end());
  EXPECT_EQ(winner.get(), SIZE_MAX);
}

TEST(Future, WhenAnyEmptyTuple) {
  auto winner = dispenso::when_any();
  EXPECT_EQ(winner.get(), SIZE_MAX);
}

TEST(Future, WhenAnySingleVector) {
  std::deque<dispenso::Future<int>> items;
  items.emplace_back([]() { return 42; }, dispenso::globalThreadPool());
  auto winner = dispenso::when_any(items.begin(), items.end());
  EXPECT_EQ(winner.get(), 0u);
  EXPECT_EQ(items[0].get(), 42);
}

TEST(Future, WhenAnyVectorReturnsValidIndex) {
  // Launch many futures racing in the pool. Don't assert which wins (the
  // ordering depends on scheduling and is not deterministic), only that the
  // returned index is in range and the corresponding future is in fact ready.
  constexpr size_t kN = 64;
  std::deque<dispenso::Future<int>> items;
  for (size_t i = 0; i < kN; ++i) {
    items.emplace_back([i]() { return static_cast<int>(i); }, dispenso::globalThreadPool());
  }
  auto winner = dispenso::when_any(items.begin(), items.end());
  size_t idx = winner.get();
  ASSERT_LT(idx, kN);
  EXPECT_TRUE(items[idx].is_ready());
}

TEST(Future, WhenAnyTupleReturnsValidIndex) {
  // Mixed-type tuple — exercises the tuple variant's index tracking.
  dispenso::Future<int> intF([]() { return 1; }, dispenso::globalThreadPool());
  dispenso::Future<float> floatF([]() { return 2.0f; }, dispenso::globalThreadPool());
  dispenso::Future<void> voidF([]() {}, dispenso::globalThreadPool());

  auto winner = dispenso::when_any(intF, floatF, voidF);
  size_t idx = winner.get();
  ASSERT_LT(idx, 3u);
  // The winning future must be ready by the time when_any's continuation fires.
  if (idx == 0)
    EXPECT_TRUE(intF.is_ready());
  else if (idx == 1)
    EXPECT_TRUE(floatF.is_ready());
  else
    EXPECT_TRUE(voidF.is_ready());
}

// With exactly two same-typed futures, when_any/when_all must select the
// variadic overload, not the (first, last) iterator overload.
TEST(Future, WhenAnyTwoFuturesResolvesToVariadic) {
  dispenso::Future<int> a([]() { return 1; }, dispenso::globalThreadPool());
  dispenso::Future<int> b([]() { return 2; }, dispenso::globalThreadPool());

  auto winner = dispenso::when_any(a, b);
  const size_t idx = winner.get();
  ASSERT_LT(idx, 2u);
  EXPECT_TRUE(idx == 0 ? a.is_ready() : b.is_ready());
}

TEST(Future, WhenAnyTwoFuturesTaskSetResolvesToVariadic) {
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::Future<int> a([]() { return 1; }, taskSet);
  dispenso::Future<int> b([]() { return 2; }, taskSet);

  auto winner = dispenso::when_any(taskSet, a, b);
  taskSet.wait();
  EXPECT_TRUE(winner.is_ready());
  const size_t idx = winner.get();
  ASSERT_LT(idx, 2u);
  EXPECT_TRUE(idx == 0 ? a.is_ready() : b.is_ready());
}

TEST(Future, WhenAnyTwoFuturesConcurrentTaskSetResolvesToVariadic) {
  dispenso::ConcurrentTaskSet taskSet(dispenso::globalThreadPool());
  dispenso::Future<int> a([]() { return 1; }, taskSet);
  dispenso::Future<int> b([]() { return 2; }, taskSet);

  auto winner = dispenso::when_any(taskSet, a, b);
  taskSet.wait();
  EXPECT_TRUE(winner.is_ready());
  const size_t idx = winner.get();
  ASSERT_LT(idx, 2u);
  EXPECT_TRUE(idx == 0 ? a.is_ready() : b.is_ready());
}

TEST(Future, WhenAllTwoFuturesResolvesToVariadic) {
  dispenso::Future<int> a([]() { return 1; }, dispenso::globalThreadPool());
  dispenso::Future<int> b([]() { return 2; }, dispenso::globalThreadPool());

  auto both = dispenso::when_all(a, b).get();
  EXPECT_EQ(std::get<0>(both).get(), 1);
  EXPECT_EQ(std::get<1>(both).get(), 2);
}

// The iterator (first, last) overloads are selected for real iterators,
// including the exactly-two-element case.
TEST(Future, WhenAnyTwoElementIteratorRangeUsesIteratorOverload) {
  std::vector<dispenso::Future<int>> futures;
  futures.emplace_back([]() { return 1; }, dispenso::globalThreadPool());
  futures.emplace_back([]() { return 2; }, dispenso::globalThreadPool());

  auto winner = dispenso::when_any(futures.begin(), futures.end());
  const size_t idx = winner.get();
  ASSERT_LT(idx, futures.size());
  EXPECT_TRUE(futures[idx].is_ready());
}

// when_any's result is ready once any input is ready, so get() must not wait for an input that is
// still running. Input 0 is running and blocked until get() returns; input 1 finishes at once.
template <typename MakeWinner>
void whenAnyDoesNotWaitForRunningInput(MakeWinner makeWinner) {
  dispenso::ThreadPool pool(4);
  std::atomic<bool> started(false);
  std::atomic<bool> release(false);
  dispenso::Future<int> blocked(
      [&]() {
        started.store(true, std::memory_order_release);
        while (!release.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        return 0;
      },
      pool);
  while (!started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  dispenso::Future<int> quick([]() { return 1; }, pool);
  EXPECT_EQ(makeWinner(blocked, quick).get(), 1u);
  release.store(true, std::memory_order_release);
  blocked.wait();
}

TEST(Future, WhenAnyDoesNotWaitForRunningInputIters) {
  whenAnyDoesNotWaitForRunningInput([](dispenso::Future<int>& a, dispenso::Future<int>& b) {
    std::vector<dispenso::Future<int>> v{a, b};
    return dispenso::when_any(v.begin(), v.end());
  });
}

TEST(Future, WhenAnyDoesNotWaitForRunningInputTuple) {
  whenAnyDoesNotWaitForRunningInput(
      [](dispenso::Future<int>& a, dispenso::Future<int>& b) { return dispenso::when_any(a, b); });
}

// An input running on the waiting thread itself cannot finish while it waits: inside future a, on
// a pool with one thread, wait for when_any(a, b) where b is queued behind a. b alone satisfies
// the wait, so the waiting thread must get to it.
template <typename MakeWinner>
void whenAnyRunsQueuedInputWhileRunningOneWaits(MakeWinner makeWinner) {
  dispenso::ThreadPool pool(1);
  std::atomic<bool> published(false);
  std::atomic<bool> running(false);
  dispenso::Future<int> a;
  a = dispenso::Future<int>(
      [&]() {
        while (!published.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        running.store(true, std::memory_order_release);
        dispenso::Future<int> b([]() { return 17; }, pool);
        return static_cast<int>(makeWinner(a, b).get());
      },
      pool);
  published.store(true, std::memory_order_release);
  // a runs on the pool's thread, not inline in get() below.
  while (!running.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  EXPECT_EQ(a.get(), 1);
}

TEST(Future, WhenAnyRunsQueuedInputWhileRunningOneWaitsIters) {
  whenAnyRunsQueuedInputWhileRunningOneWaits(
      [](dispenso::Future<int>& a, dispenso::Future<int>& b) {
        std::vector<dispenso::Future<int>> v{a, b};
        return dispenso::when_any(v.begin(), v.end());
      });
}

TEST(Future, WhenAnyRunsQueuedInputWhileRunningOneWaitsTuple) {
  whenAnyRunsQueuedInputWhileRunningOneWaits(
      [](dispenso::Future<int>& a, dispenso::Future<int>& b) { return dispenso::when_any(a, b); });
}

// A plain task on a pool with one thread waits for when_any(a, b): a runs on another pool and
// finishes only after the wait returns; b is queued behind the waiting task. b alone satisfies the
// wait, so the waiting thread must get to it.
template <typename MakeWinner>
void whenAnyRunsQueuedInputFromPlainTask(MakeWinner makeWinner) {
  dispenso::ThreadPool occupied(1);
  dispenso::ThreadPool independent(1);
  std::atomic<bool> aStarted(false);
  std::atomic<bool> release(false);
  dispenso::Future<int> a(
      [&]() {
        aStarted.store(true, std::memory_order_release);
        while (!release.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        return 1;
      },
      independent,
      std::launch::async);
  while (!aStarted.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::atomic<bool> bPublished(false);
  std::atomic<size_t> winner(SIZE_MAX);
  dispenso::Future<int> b;
  dispenso::TaskSet tasks(occupied);
  tasks.schedule(
      [&]() {
        while (!bPublished.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        winner.store(makeWinner(a, b).get());
        release.store(true, std::memory_order_release);
      },
      dispenso::ForceQueuingTag());
  b = dispenso::Future<int>([]() { return 2; }, occupied, std::launch::async);
  bPublished.store(true, std::memory_order_release);
  tasks.wait();
  EXPECT_EQ(winner.load(), 1u);
  a.wait();
  b.wait();
}

TEST(Future, WhenAnyRunsQueuedInputFromPlainTaskIters) {
  whenAnyRunsQueuedInputFromPlainTask([](dispenso::Future<int>& a, dispenso::Future<int>& b) {
    std::vector<dispenso::Future<int>> v{a, b};
    return dispenso::when_any(v.begin(), v.end());
  });
}

TEST(Future, WhenAnyRunsQueuedInputFromPlainTaskTuple) {
  whenAnyRunsQueuedInputFromPlainTask(
      [](dispenso::Future<int>& a, dispenso::Future<int>& b) { return dispenso::when_any(a, b); });
}

TEST(Future, WhenAllTreeBuildIters) {
  std::atomic<uint32_t> val(0);
  auto result = makeTreeIters(6, val);

  std::vector<uint32_t> values(16, 0);

  std::unique_ptr<Node> root = nodeMove(result.get());

  fillVector(root, values);

  for (auto& v : values) {
    EXPECT_EQ(v, 1);
  }
}

// Pretty convoluted, but there was a bug where taskset wait does not imply the future is finished.
TEST(Future, TaskSetWaitImpliesFinished) {
  std::atomic<int> status(0);
  std::atomic<int> sidelineResult(0);
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());

  std::thread waiterThread([&tasks, &status, &sidelineResult]() {
    while (status.load(std::memory_order_acquire) == 0) {
    }
    tasks.wait();
    EXPECT_EQ(sidelineResult.load(std::memory_order_acquire), 1);
  });

  dispenso::Future<int> intFuture(
      [&sidelineResult, &status]() {
        status.store(1, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        sidelineResult.store(1, std::memory_order_release);
        return 77;
      },
      tasks);

  EXPECT_EQ(77, intFuture.get());

  waiterThread.join();
}

TEST(Future, TaskSetWaitImpliesWhenAllFinished) {
  std::vector<dispenso::Future<int>> futures;
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());

  for (int i = 0; i < 100; ++i) {
    futures.emplace_back(dispenso::Future<int>([i]() { return i; }, taskSet));
  }

  auto result = dispenso::when_all(taskSet, futures.begin(), futures.end())
                    .then(
                        [](auto&& future) {
                          auto& vec = future.get();
                          int total = 0;
                          for (auto& f : vec) {
                            total += f.get();
                          }
                        },
                        taskSet);

  taskSet.wait();
  EXPECT_TRUE(result.is_ready());
}

TEST(Future, ConcurrentTaskSetWaitImpliesWhenAllFinished) {
  std::vector<dispenso::Future<int>> futures;
  dispenso::ConcurrentTaskSet taskSet(dispenso::globalThreadPool());

  for (int i = 0; i < 100; ++i) {
    futures.emplace_back(dispenso::Future<int>([i]() { return i; }, taskSet));
  }

  auto result = dispenso::when_all(taskSet, futures.begin(), futures.end())
                    .then(
                        [](auto&& future) {
                          auto& vec = future.get();
                          int total = 0;
                          for (auto& f : vec) {
                            total += f.get();
                          }
                        },
                        taskSet);

  taskSet.wait();
  EXPECT_TRUE(result.is_ready());
}

TEST(Future, TaskSetWaitImpliesWhenAnyFinished) {
  std::vector<dispenso::Future<int>> futures;
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());

  for (int i = 0; i < 100; ++i) {
    futures.emplace_back(dispenso::Future<int>([i]() { return i; }, taskSet));
  }

  auto winner = dispenso::when_any(taskSet, futures.begin(), futures.end());

  taskSet.wait();
  EXPECT_TRUE(winner.is_ready());
  size_t idx = winner.get();
  ASSERT_LT(idx, futures.size());
  EXPECT_TRUE(futures[idx].is_ready());
}

TEST(Future, ConcurrentTaskSetWaitImpliesWhenAnyFinished) {
  std::vector<dispenso::Future<int>> futures;
  dispenso::ConcurrentTaskSet taskSet(dispenso::globalThreadPool());

  for (int i = 0; i < 100; ++i) {
    futures.emplace_back(dispenso::Future<int>([i]() { return i; }, taskSet));
  }

  auto winner = dispenso::when_any(taskSet, futures.begin(), futures.end());

  taskSet.wait();
  EXPECT_TRUE(winner.is_ready());
  size_t idx = winner.get();
  ASSERT_LT(idx, futures.size());
  EXPECT_TRUE(futures[idx].is_ready());
}

TEST(Future, TaskSetWaitImpliesWhenAnyTupleFinished) {
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::Future<int> a([]() { return 1; }, taskSet);
  dispenso::Future<float> b([]() { return 2.0f; }, taskSet);
  dispenso::Future<void> c([]() {}, taskSet);

  auto winner = dispenso::when_any(taskSet, a, b, c);

  taskSet.wait();
  EXPECT_TRUE(winner.is_ready());
  EXPECT_LT(winner.get(), 3u);
}

TEST(Future, ConcurrentTaskSetWaitImpliesWhenAnyTupleFinished) {
  dispenso::ConcurrentTaskSet taskSet(dispenso::globalThreadPool());
  dispenso::Future<int> a([]() { return 1; }, taskSet);
  dispenso::Future<float> b([]() { return 2.0f; }, taskSet);
  dispenso::Future<void> c([]() {}, taskSet);

  auto winner = dispenso::when_any(taskSet, a, b, c);

  taskSet.wait();
  EXPECT_TRUE(winner.is_ready());
  EXPECT_LT(winner.get(), 3u);
}

TEST(Future, Copy) {
  std::shared_ptr<int> sp = std::make_shared<int>(5);

  {
    auto fut = dispenso::make_ready_future(sp);

    const std::shared_ptr<int>& sp2 = fut.get();
    EXPECT_EQ(*sp2, 5);
    EXPECT_EQ(sp.use_count(), 2);
  }
  EXPECT_EQ(sp.use_count(), 1);

  {
    auto fut = dispenso::make_ready_future(sp);
    auto fut2 = fut;

    const std::shared_ptr<int>& sp2 = fut2.get();
    EXPECT_EQ(*sp2, 5);
    EXPECT_EQ(sp.use_count(), 2);
  }

  {
    auto fut = dispenso::make_ready_future(sp);
    decltype(fut) fut2;
    fut2 = fut;

    const std::shared_ptr<int>& sp2 = fut2.get();
    EXPECT_EQ(*sp2, 5);
    EXPECT_EQ(sp.use_count(), 2);
  }
  EXPECT_EQ(sp.use_count(), 1);
}

TEST(Future, Move) {
  std::shared_ptr<int> sp = std::make_shared<int>(5);

  {
    auto fut = dispenso::make_ready_future(sp);

    const std::shared_ptr<int>& sp2 = fut.get();
    EXPECT_EQ(*sp2, 5);
    EXPECT_EQ(sp.use_count(), 2);
  }
  EXPECT_EQ(sp.use_count(), 1);

  {
    auto fut = dispenso::make_ready_future(sp);
    auto fut2 = std::move(fut);

    EXPECT_FALSE(fut.valid());

    const std::shared_ptr<int>& sp2 = fut2.get();
    EXPECT_EQ(*sp2, 5);
    EXPECT_EQ(sp.use_count(), 2);
  }

  {
    auto fut = dispenso::make_ready_future(sp);
    decltype(fut) fut2;
    fut2 = std::move(fut);

    EXPECT_FALSE(fut.valid());

    const std::shared_ptr<int>& sp2 = fut2.get();
    EXPECT_EQ(*sp2, 5);
    EXPECT_EQ(sp.use_count(), 2);
  }

  {
    auto fut = dispenso::make_ready_future(sp);
    decltype(fut) fut2;
    fut2 = std::move(fut);

    EXPECT_FALSE(fut.valid());

    const std::shared_ptr<int>& sp2 = fut2.get();
    EXPECT_EQ(*sp2, 5);
    EXPECT_EQ(sp.use_count(), 2);
  }

  EXPECT_EQ(sp.use_count(), 1);
}

TEST(Future, ThenRefCountImmediate) {
  std::shared_ptr<int> sp = std::make_shared<int>(5);

  {
    auto fut = dispenso::make_ready_future(sp);
    fut = fut.then(
        [](auto&& prev) {
          auto sp2 = prev.get();
          *sp2 = 7;
          return sp2;
        },
        dispenso::kImmediateInvoker);

    const std::shared_ptr<int>& sp3 = fut.get();
    EXPECT_EQ(*sp3, 7);
    EXPECT_EQ(sp.use_count(), 2);
  }
  EXPECT_EQ(sp.use_count(), 1);
}

TEST(Future, MoveThenRefCountImmediate) {
  std::shared_ptr<int> sp = std::make_shared<int>(5);

  {
    auto fut = dispenso::make_ready_future(sp);
    fut = std::move(fut).then(
        [](auto&& prev) {
          auto sp2 = prev.get();
          *sp2 = 7;
          return sp2;
        },
        dispenso::kImmediateInvoker);

    const std::shared_ptr<int>& sp2 = fut.get();
    EXPECT_EQ(*sp2, 7);
    EXPECT_EQ(sp.use_count(), 2);
  }
  EXPECT_EQ(sp.use_count(), 1);
}

TEST(Future, ThenRefCountThreadPool) {
  std::shared_ptr<int> sp = std::make_shared<int>(5);

  {
    dispenso::ThreadPool pool(1);
    {
      auto fut = dispenso::make_ready_future(sp);
      fut = fut.then(
          [](auto&& prev) {
            auto sp2 = prev.get();
            *sp2 = 7;
            return sp2;
          },
          pool);

      const std::shared_ptr<int>& sp3 = fut.get();
      EXPECT_EQ(*sp3, 7);
      EXPECT_EQ(sp.use_count(), 2);
    }
    // Warning, implementation detail :)
    // At this point, it is possible that the second future still has a reference count > 0, as it
    // is held in the OnceFunction submitted to the pool.  If the pool hasn't executed the
    // OnceFunction yet, the sp.use_count() will be 2.  If it has, it will be 1.
    EXPECT_LE(sp.use_count(), 2);
  }
  EXPECT_EQ(sp.use_count(), 1);
}

TEST(Future, MoveThenRefCountThreadPool) {
  std::shared_ptr<int> sp = std::make_shared<int>(5);

  {
    dispenso::ThreadPool pool(1);
    {
      auto fut = dispenso::make_ready_future(sp);
      fut = std::move(fut).then(
          [](auto&& prev) {
            auto sp2 = prev.get();
            *sp2 = 7;
            return sp2;
          },
          pool);

      const std::shared_ptr<int>& sp2 = fut.get();
      EXPECT_EQ(*sp2, 7);
      EXPECT_EQ(sp.use_count(), 2);
    }
    // Warning, implementation detail :)
    // At this point, it is possible that the second future still has a reference count > 0, as it
    // is held in the OnceFunction submitted to the pool.  If the pool hasn't executed the
    // OnceFunction yet, the sp.use_count() will be 2.  If it has, it will be 1.
    EXPECT_LE(sp.use_count(), 2);
  }
  EXPECT_EQ(sp.use_count(), 1);
}

// A set's wait stops helping once its own work is done. On a one-thread pool, future a waits for a
// nested set whose last task queues an unrelated task b that waits for a. The dependency is
// one-way (b needs a, a needs only its set), but a waiter that went on running queued work after
// its set finished would run b on a's stack, and b would wait for a forever.
template <typename SetT>
void setWaitStopsOnceDone() {
  dispenso::ThreadPool pool(1);
  std::atomic<bool> published(false);
  std::atomic<bool> running(false);
  std::atomic<bool> bDone(false);
  dispenso::Future<int> a;
  a = dispenso::Future<int>(
      [&]() {
        while (!published.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        running.store(true, std::memory_order_release);
        SetT nested(pool);
        nested.schedule(
            [&]() {
              pool.schedule(
                  [&]() {
                    a.wait();
                    bDone.store(true, std::memory_order_release);
                  },
                  dispenso::ForceQueuingTag());
            },
            dispenso::ForceQueuingTag());
        nested.wait();
        return 17;
      },
      pool);
  published.store(true, std::memory_order_release);
  while (!running.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  EXPECT_EQ(a.get(), 17);
  // b uses a: let it finish before a goes away.
  while (!bDone.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
}

TEST(Future, ConcurrentTaskSetWaitStopsOnceDone) {
  setWaitStopsOnceDone<dispenso::ConcurrentTaskSet>();
}

TEST(Future, TaskSetWaitStopsOnceDone) {
  setWaitStopsOnceDone<dispenso::TaskSet>();
}

#if defined(__cpp_exceptions)
namespace {
// A continuation whose throwAt'th move throws (0: none).
struct MoveThrowsContinuation {
  MoveThrowsContinuation(std::atomic<int>& m, int at) : moves(&m), throwAt(at) {}
  MoveThrowsContinuation(MoveThrowsContinuation&& o) : moves(o.moves), throwAt(o.throwAt) {
    if (moves->fetch_add(1) + 1 == throwAt) {
      throw std::runtime_error("move");
    }
  }
  int operator()(dispenso::Future<int>&& in) {
    return in.get() + 1;
  }
  std::atomic<int>* moves;
  int throwAt;
};

// then() whose continuation throws while it is moved into place: the exception reaches the
// caller, and the task set's wait returns.
template <typename SetT>
void thenMoveThrows() {
  dispenso::ThreadPool pool(1);
  std::atomic<int> moves(0);
  {
    SetT tasks(pool);
    auto next = dispenso::make_ready_future(1).then(MoveThrowsContinuation(moves, 0), tasks);
    EXPECT_EQ(next.get(), 2);
    tasks.wait();
  }
  const int total = moves.load();
  for (int throwAt = 1; throwAt <= total; ++throwAt) {
    SetT tasks(pool);
    moves.store(0);
    bool caught = false;
    try {
      auto next =
          dispenso::make_ready_future(1).then(MoveThrowsContinuation(moves, throwAt), tasks);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    EXPECT_TRUE(caught);
    tasks.wait();
  }
}
} // namespace

TEST(Future, ThenMoveThrowsTaskSet) {
  thenMoveThrows<dispenso::TaskSet>();
}
TEST(Future, ThenMoveThrowsConcurrentTaskSet) {
  thenMoveThrows<dispenso::ConcurrentTaskSet>();
}
#endif // __cpp_exceptions
