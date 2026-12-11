/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/task_set.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

// Add a shim to account for older gtest
#if !defined INSTANTIATE_TEST_SUITE_P
#define INSTANTIATE_TEST_SUITE_P INSTANTIATE_TEST_CASE_P
#endif // INSTANTIATE_TEST_CASE_P

enum ScheduleType { kDefault, kForceQueue, kMixed };

class TaskSetTest : public ::testing::TestWithParam<ScheduleType> {
 protected:
  void SetUp() override {}
  void TearDown() override {}

  template <typename TaskSetT, typename F>
  void schedule(TaskSetT& taskSet, F&& f) {
    switch (GetParam()) {
      case kDefault:
        taskSet.schedule(std::forward<F>(f));
        break;
      case kForceQueue:
        taskSet.schedule(std::forward<F>(f), dispenso::ForceQueuingTag());
        break;
      case kMixed:
        if (count_++ & 1) {
          taskSet.schedule(std::forward<F>(f));
        } else {
          taskSet.schedule(std::forward<F>(f), dispenso::ForceQueuingTag());
        }
        break;
    }
  }

 private:
  size_t count_ = 0;
};

INSTANTIATE_TEST_SUITE_P(
    TaskSetTestParameters,
    TaskSetTest,
    testing::Values(kDefault, kForceQueue, kMixed));

TEST_P(TaskSetTest, MixedWork) {
  constexpr size_t kWorkItems = 10000;
  std::vector<size_t> outputsA(kWorkItems, 0);
  std::vector<size_t> outputsB(kWorkItems, 0);
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet taskSet(pool);
  for (size_t i = 0; i < kWorkItems; ++i) {
    auto& a = outputsA[i];
    auto& b = outputsB[i];
    schedule(taskSet, [i, &a]() { a = i * i; });
    schedule(taskSet, [i, &b]() { b = i * i * i; });
  }

  taskSet.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsA[i], i * i);
    EXPECT_EQ(outputsB[i], i * i * i);
  }
}

TEST_P(TaskSetTest, MultiWait) {
  constexpr size_t kWorkItems = 10000;
  std::vector<size_t> outputsA(kWorkItems, 0);
  std::vector<size_t> outputsB(kWorkItems, 0);
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet taskSet(pool);
  for (size_t i = 0; i < kWorkItems; ++i) {
    auto& a = outputsA[i];
    auto& b = outputsB[i];
    schedule(taskSet, [i, &a]() { a = i * i; });
    schedule(taskSet, [i, &b]() { b = i * i * i; });
  }

  taskSet.wait();

  std::vector<int64_t> outputsC(kWorkItems, 0);
  std::vector<int64_t> outputsD(kWorkItems, 0);
  for (size_t i = 0; i < kWorkItems; ++i) {
    auto& c = outputsC[i];
    auto& d = outputsD[i];
    schedule(taskSet, [i, &c]() { c = static_cast<int64_t>(i * i - 5); });
    schedule(taskSet, [i, &d]() { d = static_cast<int64_t>(i * i * i - 5); });
  }

  taskSet.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsA[i], i * i);
    EXPECT_EQ(outputsB[i], i * i * i);
    EXPECT_EQ(outputsC[i], i * i - 5);
    EXPECT_EQ(outputsD[i], i * i * i - 5);
  }
}

TEST_P(TaskSetTest, MultiSet) {
  constexpr size_t kWorkItems = 10000;
  std::vector<size_t> outputsA(kWorkItems, 0);
  std::vector<size_t> outputsB(kWorkItems, 0);
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet taskSetA(pool);
  for (size_t i = 0; i < kWorkItems; ++i) {
    auto& a = outputsA[i];
    auto& b = outputsB[i];
    schedule(taskSetA, [i, &a]() { a = i * i; });
    schedule(taskSetA, [i, &b]() { b = i * i * i; });
  }

  std::vector<int64_t> outputsC(kWorkItems, 0);
  std::vector<int64_t> outputsD(kWorkItems, 0);
  dispenso::TaskSet taskSetB(pool);
  for (size_t i = 0; i < kWorkItems; ++i) {
    auto& c = outputsC[i];
    auto& d = outputsD[i];
    schedule(taskSetB, [i, &c]() { c = static_cast<int64_t>(i * i - 5); });
    schedule(taskSetB, [i, &d]() { d = static_cast<int64_t>(i * i * i - 5); });
  }

  taskSetA.wait();
  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsA[i], i * i);
    EXPECT_EQ(outputsB[i], i * i * i);
  }

  taskSetB.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsC[i], i * i - 5);
    EXPECT_EQ(outputsD[i], i * i * i - 5);
  }
}

TEST_P(TaskSetTest, MultiSetTryWait) {
  constexpr size_t kWorkItems = 10000;
  std::vector<size_t> outputsA(kWorkItems, 0);
  std::vector<size_t> outputsB(kWorkItems, 0);
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet taskSetA(pool);
  for (size_t i = 0; i < kWorkItems; ++i) {
    auto& a = outputsA[i];
    auto& b = outputsB[i];
    schedule(taskSetA, [i, &a]() { a = i * i; });
    schedule(taskSetA, [i, &b]() { b = i * i * i; });
    (void)taskSetA.tryWait(1);
  }

  std::vector<int64_t> outputsC(kWorkItems, 0);
  std::vector<int64_t> outputsD(kWorkItems, 0);
  dispenso::TaskSet taskSetB(pool);
  for (size_t i = 0; i < kWorkItems; ++i) {
    auto& c = outputsC[i];
    auto& d = outputsD[i];
    schedule(taskSetB, [i, &c]() { c = static_cast<int64_t>(i * i - 5); });
    schedule(taskSetB, [i, &d]() { d = static_cast<int64_t>(i * i * i - 5); });
    (void)taskSetB.tryWait(1);
  }

  while (!taskSetA.tryWait(1)) {
  }
  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsA[i], i * i);
    EXPECT_EQ(outputsB[i], i * i * i);
  }

  taskSetB.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsC[i], i * i - 5);
    EXPECT_EQ(outputsD[i], i * i * i - 5);
  }
}

TEST(TaskSet, ParamConstruction) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet taskSetA(pool);
  dispenso::TaskSet taskSetB(pool, 4);
  dispenso::TaskSet taskSetC(pool, dispenso::ParentCascadeCancel::kOn);
  dispenso::TaskSet taskSetD(pool, dispenso::ParentCascadeCancel::kOff, 4);
}

TEST(ConcurrentTaskSetTest, ParamConstruction) {
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet taskSetA(pool);
  dispenso::ConcurrentTaskSet taskSetB(pool, 4);
  dispenso::ConcurrentTaskSet taskSetC(pool, dispenso::ParentCascadeCancel::kOn);
  dispenso::ConcurrentTaskSet taskSetD(pool, dispenso::ParentCascadeCancel::kOff, 4);
}

static void recursiveFunc(dispenso::ThreadPool& pool, int num) {
  if (num <= 0)
    return;
  std::atomic<int> value(0);
  dispenso::TaskSet taskSet(pool);
  for (int i = 0; i < num; ++i) {
    taskSet.schedule([i, &value, &pool]() {
      recursiveFunc(pool, i - 1);
      ++value;
    });
  }
  taskSet.wait();
  EXPECT_EQ(value.load(), num);
}

TEST(TaskSet, Recursive) {
  dispenso::ThreadPool pool(10);
  recursiveFunc(pool, 20);
}

struct Node {
  int val;
  std::unique_ptr<Node> left, right;
};

static void buildTree(dispenso::ConcurrentTaskSet& tasks, std::unique_ptr<Node>& node, int depth) {
  if (depth) {
    node = std::make_unique<Node>();
    node->val = depth;
    tasks.schedule([&tasks, &left = node->left, depth]() { buildTree(tasks, left, depth - 1); });
    tasks.schedule([&tasks, &right = node->right, depth]() { buildTree(tasks, right, depth - 1); });
  }
}

static void verifyTree(const std::unique_ptr<Node>& node, int depthRemaining) {
  if (depthRemaining) {
    ASSERT_EQ(node->val, depthRemaining);
    verifyTree(node->left, depthRemaining - 1);
    verifyTree(node->right, depthRemaining - 1);
  }
}

TEST(ConcurrentTaskSet, DoTree) {
  std::unique_ptr<Node> root;
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);
  buildTree(tasks, root, 20);
  tasks.wait();
  verifyTree(root, 20);
}

TEST(TaskSet, OneChildCancels) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  tasks.schedule(
      []() {
        while (!dispenso::parentTaskSet()->canceled())
          ;
      },
      dispenso::ForceQueuingTag());

  tasks.schedule([]() { dispenso::parentTaskSet()->cancel(); }, dispenso::ForceQueuingTag());
  EXPECT_TRUE(tasks.wait());
}

TEST(TaskSet, ParentThreadCancels) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  tasks.schedule(
      []() {
        while (!dispenso::parentTaskSet()->canceled())
          ;
      },
      dispenso::ForceQueuingTag());

  tasks.cancel();
  EXPECT_TRUE(tasks.wait());
}

TEST(TaskSet, CascadingCancelOne) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  tasks.schedule(
      [&pool]() {
        dispenso::TaskSet tasks2(pool, dispenso::ParentCascadeCancel::kOn);
        tasks2.schedule([]() {
          while (!dispenso::parentTaskSet()->canceled())
            ;
        });
      },
      dispenso::ForceQueuingTag());

  tasks.cancel();
  EXPECT_TRUE(tasks.wait());
}

TEST(TaskSet, CascadingOne) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  int a = 5;

  tasks.schedule(
      [&pool, &a]() {
        dispenso::TaskSet tasks2(pool);
        tasks2.schedule([&a]() { a = 7; });
      },
      dispenso::ForceQueuingTag());

  EXPECT_FALSE(tasks.wait());
  EXPECT_EQ(a, 7);
}

TEST(TaskSet, CascadingManyCancel) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  // Use nonconst instead of constexpr to avoid older MSVC error
  size_t kBranchFactor = 200;

  std::vector<size_t> values(kBranchFactor * kBranchFactor);

  for (size_t i = 0; i < kBranchFactor; ++i) {
    tasks.schedule(
        [&pool, kBranchFactor]() {
          dispenso::TaskSet tasks2(pool, dispenso::ParentCascadeCancel::kOn);
          for (size_t j = 0; j < kBranchFactor; ++j) {
            tasks2.schedule([]() {
              while (!dispenso::parentTaskSet()->canceled()) {
              }
            });
          }
        },
        dispenso::ForceQueuingTag());
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  tasks.cancel();

  EXPECT_TRUE(tasks.wait());
}

TEST(TaskSet, CascadingMany) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  // Use nonconst instead of constexpr to avoid older MSVC error
  size_t kBranchFactor = 200;

  std::vector<size_t> values(kBranchFactor * kBranchFactor);

  for (size_t i = 0; i < kBranchFactor; ++i) {
    tasks.schedule(
        [&pool, &values, i, kBranchFactor]() {
          dispenso::TaskSet tasks2(pool);
          for (size_t j = 0; j < kBranchFactor; ++j) {
            tasks2.schedule(
                [&values, i, j, kBranchFactor]() { values[i * kBranchFactor + j] = i + j; });
          }
        },
        dispenso::ForceQueuingTag());
  }
  EXPECT_FALSE(tasks.wait());
  for (size_t i = 0; i < kBranchFactor; ++i) {
    for (size_t j = 0; j < kBranchFactor; ++j) {
      EXPECT_EQ(i + j, values[i * kBranchFactor + j]);
    }
  }
}

#if defined(__cpp_exceptions)
TEST(TaskSet, Exception) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  int data = 3;

  tasks.schedule([]() { throw std::logic_error("oops"); }, dispenso::ForceQueuingTag());

  bool caught = false;
  try {
    tasks.wait();
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(ConcurrentTaskSet, Exception) {
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  int data = 3;

  tasks.schedule([]() { throw std::logic_error("oops"); }, dispenso::ForceQueuingTag());

  bool caught = false;
  try {
    tasks.wait();
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(TaskSet, ExceptionNoForceQueuing) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  int data = 3;

  tasks.schedule([]() { throw std::logic_error("oops"); });

  bool caught = false;
  try {
    tasks.wait();
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(ConcurrentTaskSet, ExceptionNoForceQueuing) {
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  int data = 3;

  tasks.schedule([]() { throw std::logic_error("oops"); });

  bool caught = false;
  try {
    tasks.wait();
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(TaskSet, ExceptionTryWait) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  int data = 32767;

  tasks.schedule([]() { throw std::logic_error("oops"); }, dispenso::ForceQueuingTag());

  bool caught = false;
  try {
    while (!tasks.tryWait(1)) {
    }
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(ConcurrentTaskSet, ExceptionTryWait) {
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  int data = 3;

  tasks.schedule([]() { throw std::logic_error("oops"); }, dispenso::ForceQueuingTag());

  bool caught = false;
  try {
    while (!tasks.tryWait(1)) {
    }
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(TaskSet, ExceptionNoForceQueuingTryWait) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  int data = 3;

  tasks.schedule([]() { throw std::logic_error("oops"); });

  bool caught = false;
  try {
    while (!tasks.tryWait(1)) {
    }
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(ConcurrentTaskSet, ExceptionNoForceQueuingTryWait) {
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  int data = 3;

  tasks.schedule([]() { throw std::logic_error("oops"); });

  bool caught = false;
  try {
    while (!tasks.tryWait(1)) {
    }
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

TEST(TaskSet, ExceptionCancels) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  int data = 3;

  tasks.schedule(
      []() {
        while (!dispenso::parentTaskSet()->canceled())
          ;
      },
      dispenso::ForceQueuingTag());

  tasks.schedule([]() { throw std::logic_error("oops"); }, dispenso::ForceQueuingTag());

  bool caught = false;
  try {
    tasks.wait();
    EXPECT_EQ(data, 12);
  } catch (...) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}

#endif // __cpp_exceptions

TEST(TaskSet, EmptyTaskSet) {
  // Test that an empty TaskSet can be waited on without issues
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet tasks(pool);

  // wait() on empty TaskSet should return immediately with no cancellation
  EXPECT_FALSE(tasks.wait());

  // Should be able to reuse after empty wait
  std::atomic<int> counter{0};
  tasks.schedule([&counter]() { counter.fetch_add(1); });
  EXPECT_FALSE(tasks.wait());
  EXPECT_EQ(counter.load(), 1);
}

TEST(TaskSet, TryWaitOnEmpty) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet tasks(pool);

  // tryWait on empty TaskSet should return true immediately
  EXPECT_TRUE(tasks.tryWait(0));
  EXPECT_TRUE(tasks.tryWait(1));
  EXPECT_TRUE(tasks.tryWait(100));
}

TEST(TaskSet, CanceledStateBeforeCancellation) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet tasks(pool);

  // Before any cancellation, canceled() should return false
  EXPECT_FALSE(tasks.canceled());

  std::atomic<bool> sawNotCanceled{false};
  tasks.schedule([&sawNotCanceled]() {
    if (dispenso::parentTaskSet() && !dispenso::parentTaskSet()->canceled()) {
      sawNotCanceled.store(true);
    }
  });

  tasks.wait();
  EXPECT_TRUE(sawNotCanceled.load());
  EXPECT_FALSE(tasks.canceled());
}

TEST(TaskSet, SingleTask) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet tasks(pool);

  int result = 0;
  tasks.schedule([&result]() { result = 42; });
  tasks.wait();

  EXPECT_EQ(result, 42);
}

TEST(TaskSet, GlobalThreadPool) {
  // Explicitly test with globalThreadPool()
  dispenso::TaskSet tasks(dispenso::globalThreadPool());

  std::atomic<int> sum{0};
  for (int i = 0; i < 100; ++i) {
    tasks.schedule([&sum, i]() { sum.fetch_add(i); });
  }
  tasks.wait();

  // Sum of 0..99 = 4950
  EXPECT_EQ(sum.load(), 4950);
}

TEST(ConcurrentTaskSet, EmptyTaskSet) {
  dispenso::ThreadPool pool(4);
  dispenso::ConcurrentTaskSet tasks(pool);

  // wait() on empty ConcurrentTaskSet should return immediately
  EXPECT_FALSE(tasks.wait());
}

TEST(ConcurrentTaskSet, TryWaitOnEmpty) {
  dispenso::ThreadPool pool(4);
  dispenso::ConcurrentTaskSet tasks(pool);

  EXPECT_TRUE(tasks.tryWait(0));
  EXPECT_TRUE(tasks.tryWait(1));
}

TEST(ConcurrentTaskSet, ConcurrentScheduling) {
  // Test that multiple threads can schedule to a ConcurrentTaskSet simultaneously
  dispenso::ThreadPool pool(8);
  dispenso::ConcurrentTaskSet tasks(pool);

  std::atomic<int> counter{0};
  static constexpr int kTasksPerThread = 100;
  static constexpr int kNumSchedulers = 4;

  // Create threads that will concurrently schedule tasks
  std::vector<std::thread> schedulers;
  for (int t = 0; t < kNumSchedulers; ++t) {
    schedulers.emplace_back([&]() {
      for (int i = 0; i < kTasksPerThread; ++i) {
        tasks.schedule([&counter]() { counter.fetch_add(1); });
      }
    });
  }

  // Wait for all schedulers to finish
  for (auto& t : schedulers) {
    t.join();
  }

  // Wait for all tasks to complete
  tasks.wait();

  EXPECT_EQ(counter.load(), kTasksPerThread * kNumSchedulers);
}

TEST(TaskSet, LargeBatchOfTasks) {
  dispenso::ThreadPool pool(8);
  dispenso::TaskSet tasks(pool);

  constexpr int kNumTasks = 10000;
  std::vector<int> results(kNumTasks, 0);

  for (int i = 0; i < kNumTasks; ++i) {
    tasks.schedule([&results, i]() { results[static_cast<size_t>(i)] = i * i; });
  }

  tasks.wait();

  for (int i = 0; i < kNumTasks; ++i) {
    EXPECT_EQ(results[static_cast<size_t>(i)], i * i);
  }
}

TEST(ConcurrentTaskSet, CanceledState) {
  dispenso::ThreadPool pool(4);
  dispenso::ConcurrentTaskSet tasks(pool);

  EXPECT_FALSE(tasks.canceled());

  tasks.schedule(
      []() {
        while (!dispenso::parentTaskSet()->canceled()) {
          std::this_thread::yield();
        }
      },
      dispenso::ForceQueuingTag());

  // Give the task time to start
  std::this_thread::sleep_for(std::chrono::milliseconds(1));

  tasks.cancel();
  EXPECT_TRUE(tasks.canceled());
  EXPECT_TRUE(tasks.wait());
}

TEST(TaskSet, ScheduleBulkBasic) {
  constexpr size_t kWorkItems = 1000;
  std::vector<size_t> outputs(kWorkItems, 0);
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  tasks.scheduleBulk(
      kWorkItems, [&outputs](size_t i) { return [i, &outputs]() { outputs[i] = i * i; }; });

  tasks.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputs[i], i * i);
  }
}

TEST(TaskSet, ScheduleBulkEdgeCases) {
  dispenso::ThreadPool pool(10);

  // Count=0: no-op
  {
    dispenso::TaskSet tasks(pool);
    bool called = false;
    tasks.scheduleBulk(0, [&called](size_t) {
      called = true;
      return []() {};
    });
    EXPECT_FALSE(tasks.wait());
    EXPECT_FALSE(called);
  }

  // Count=1: single task
  {
    dispenso::TaskSet tasks(pool);
    int result = 0;
    tasks.scheduleBulk(
        1, [&result](size_t i) { return [i, &result]() { result = static_cast<int>(i) + 42; }; });
    EXPECT_FALSE(tasks.wait());
    EXPECT_EQ(result, 42);
  }

  // Count=2: two tasks
  {
    dispenso::TaskSet tasks(pool);
    std::vector<int> outputs(2, 0);
    tasks.scheduleBulk(2, [&outputs](size_t i) {
      return [i, &outputs]() { outputs[i] = static_cast<int>(i) + 1; };
    });
    EXPECT_FALSE(tasks.wait());
    EXPECT_EQ(outputs[0], 1);
    EXPECT_EQ(outputs[1], 2);
  }
}

TEST(TaskSet, ScheduleBulkLarge) {
  constexpr size_t kWorkItems = 10000;
  std::vector<size_t> outputs(kWorkItems, 0);
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  tasks.scheduleBulk(
      kWorkItems, [&outputs](size_t i) { return [i, &outputs]() { outputs[i] = i * i; }; });

  tasks.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputs[i], i * i);
  }
}

TEST(TaskSet, ScheduleBulkMultipleWaits) {
  constexpr size_t kWorkItems = 1000;
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  std::vector<size_t> outputsA(kWorkItems, 0);
  tasks.scheduleBulk(
      kWorkItems, [&outputsA](size_t i) { return [i, &outputsA]() { outputsA[i] = i + 1; }; });
  tasks.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsA[i], i + 1);
  }

  std::vector<size_t> outputsB(kWorkItems, 0);
  tasks.scheduleBulk(
      kWorkItems, [&outputsB](size_t i) { return [i, &outputsB]() { outputsB[i] = i * 2; }; });
  tasks.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputsB[i], i * 2);
  }
}

TEST(TaskSet, ScheduleBulkMixedWithSchedule) {
  static constexpr size_t kBulkItems = 500;
  static constexpr size_t kScheduleItems = 500;
  static constexpr size_t kTotal = kBulkItems + kScheduleItems + kBulkItems;
  std::vector<size_t> outputs(kTotal, 0);
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  // First bulk batch
  tasks.scheduleBulk(
      kBulkItems, [&outputs](size_t i) { return [i, &outputs]() { outputs[i] = i + 1; }; });

  // Individual schedule
  for (size_t i = kBulkItems; i < kBulkItems + kScheduleItems; ++i) {
    tasks.schedule([i, &outputs]() { outputs[i] = i + 1; });
  }

  // Second bulk batch
  tasks.scheduleBulk(kBulkItems, [&outputs](size_t i) {
    size_t idx = i + kBulkItems + kScheduleItems;
    return [idx, &outputs]() { outputs[idx] = idx + 1; };
  });

  tasks.wait();

  for (size_t i = 0; i < kTotal; ++i) {
    EXPECT_EQ(outputs[i], i + 1);
  }
}

TEST(TaskSet, ScheduleBulkCancellation) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  // Schedule spinning tasks via individual schedule with ForceQueuingTag
  // to ensure they land on pool threads
  for (int i = 0; i < 4; ++i) {
    tasks.schedule(
        []() {
          while (!dispenso::parentTaskSet()->canceled()) {
            std::this_thread::yield();
          }
        },
        dispenso::ForceQueuingTag());
  }

  // Bulk-schedule more work
  std::vector<int> outputs(100, 0);
  tasks.scheduleBulk(100, [&outputs](size_t i) {
    return [i, &outputs]() { outputs[i] = static_cast<int>(i) + 1; };
  });

  tasks.cancel();
  EXPECT_TRUE(tasks.wait());
}

#if defined(__cpp_exceptions)
TEST(TaskSet, ScheduleBulkException) {
  dispenso::ThreadPool pool(10);
  dispenso::TaskSet tasks(pool);

  tasks.scheduleBulk(100, [](size_t i) {
    return [i]() {
      if (i == 50) {
        throw std::logic_error("bulk oops");
      }
    };
  });

  bool caught = false;
  try {
    tasks.wait();
  } catch (const std::logic_error&) {
    caught = true;
  }

  EXPECT_TRUE(caught);
}
#endif // __cpp_exceptions

TEST(ConcurrentTaskSet, ScheduleBulkBasic) {
  constexpr size_t kWorkItems = 1000;
  std::vector<size_t> outputs(kWorkItems, 0);
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  tasks.scheduleBulk(
      kWorkItems, [&outputs](size_t i) { return [i, &outputs]() { outputs[i] = i * i; }; });

  tasks.wait();

  for (size_t i = 0; i < kWorkItems; ++i) {
    EXPECT_EQ(outputs[i], i * i);
  }
}

TEST(ConcurrentTaskSet, ScheduleBulkEdgeCases) {
  dispenso::ThreadPool pool(10);

  // Count=0: no-op
  {
    dispenso::ConcurrentTaskSet tasks(pool);
    bool called = false;
    tasks.scheduleBulk(0, [&called](size_t) {
      called = true;
      return []() {};
    });
    EXPECT_FALSE(tasks.wait());
    EXPECT_FALSE(called);
  }

  // Count=1: single task
  {
    dispenso::ConcurrentTaskSet tasks(pool);
    std::atomic<int> result{0};
    tasks.scheduleBulk(1, [&result](size_t i) {
      return [i, &result]() { result.store(static_cast<int>(i) + 42); };
    });
    EXPECT_FALSE(tasks.wait());
    EXPECT_EQ(result.load(), 42);
  }

  // Count=2: two tasks
  {
    dispenso::ConcurrentTaskSet tasks(pool);
    std::atomic<int> count{0};
    tasks.scheduleBulk(2, [&count](size_t) { return [&count]() { count.fetch_add(1); }; });
    EXPECT_FALSE(tasks.wait());
    EXPECT_EQ(count.load(), 2);
  }
}

TEST(ConcurrentTaskSet, ScheduleBulkConcurrent) {
  static constexpr int kTasksPerThread = 100;
  static constexpr int kNumSchedulers = 4;
  std::atomic<int> counter{0};
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  std::vector<std::thread> schedulers;
  for (int t = 0; t < kNumSchedulers; ++t) {
    schedulers.emplace_back([&tasks, &counter]() {
      tasks.scheduleBulk(static_cast<size_t>(kTasksPerThread), [&counter](size_t) {
        return [&counter]() { counter.fetch_add(1, std::memory_order_relaxed); };
      });
    });
  }

  for (auto& t : schedulers) {
    t.join();
  }

  tasks.wait();
  EXPECT_EQ(counter.load(), kTasksPerThread * kNumSchedulers);
}

TEST(ConcurrentTaskSet, ScheduleBulkMixedWithSchedule) {
  static constexpr size_t kBulkItems = 500;
  static constexpr size_t kScheduleItems = 500;
  static constexpr size_t kTotal = kBulkItems + kScheduleItems + kBulkItems;
  std::vector<std::atomic<int>> outputs(kTotal);
  for (auto& o : outputs) {
    o.store(0);
  }
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  // First bulk batch
  tasks.scheduleBulk(kBulkItems, [&outputs](size_t i) {
    return [i, &outputs]() { outputs[i].store(static_cast<int>(i) + 1); };
  });

  // Individual schedule
  for (size_t i = kBulkItems; i < kBulkItems + kScheduleItems; ++i) {
    tasks.schedule([i, &outputs]() { outputs[i].store(static_cast<int>(i) + 1); });
  }

  // Second bulk batch
  tasks.scheduleBulk(kBulkItems, [&outputs](size_t i) {
    size_t idx = i + kBulkItems + kScheduleItems;
    return [idx, &outputs]() { outputs[idx].store(static_cast<int>(idx) + 1); };
  });

  tasks.wait();

  for (size_t i = 0; i < kTotal; ++i) {
    EXPECT_EQ(outputs[i].load(), static_cast<int>(i) + 1);
  }
}

TEST(ConcurrentTaskSet, ScheduleBulkCancellation) {
  dispenso::ThreadPool pool(10);
  dispenso::ConcurrentTaskSet tasks(pool);

  // Schedule spinning tasks via individual schedule with ForceQueuingTag
  for (int i = 0; i < 4; ++i) {
    tasks.schedule(
        []() {
          while (!dispenso::parentTaskSet()->canceled()) {
            std::this_thread::yield();
          }
        },
        dispenso::ForceQueuingTag());
  }

  // Bulk-schedule more work
  std::atomic<int> bulkCounter{0};
  tasks.scheduleBulk(
      100, [&bulkCounter](size_t) { return [&bulkCounter]() { bulkCounter.fetch_add(1); }; });

  tasks.cancel();
  EXPECT_TRUE(tasks.wait());
}

// Waits run other tasks, so task sets can nest deeper on one thread than the parent stack
// records. Past that depth, nesting must keep working and report no parent instead of writing
// past the stack.
namespace {
void nestTaskSets(dispenso::ThreadPool& pool, int depth, int& deepest, int& parentsSeen) {
  dispenso::TaskSet tasks(pool);
  tasks.schedule([&pool, depth, &deepest, &parentsSeen]() {
    if (dispenso::parentTaskSet() != nullptr) {
      ++parentsSeen;
    }
    deepest = std::max(deepest, depth);
    if (depth > 1) {
      nestTaskSets(pool, depth - 1, deepest, parentsSeen);
    }
  });
  tasks.wait();
}
} // namespace

TEST(TaskSet, NestingDeeperThanParentStack) {
  // With no pool threads every task runs inline on this thread, one task set per level.
  dispenso::ThreadPool pool(0);
  int deepest = 0;
  int parentsSeen = 0;
  nestTaskSets(pool, 100, deepest, parentsSeen);
  EXPECT_EQ(deepest, 100);
  // Recorded levels report their set as parent; the levels past the stack report none.
  const int recorded = dispenso::detail::ThreadTaskStack::kMaxSize;
  EXPECT_EQ(parentsSeen, recorded);
}

// wait() resets the set: after a cancel, or after rethrowing a task's exception, tasks scheduled
// next run, and the following wait() reports no cancellation.
template <typename Set>
void expectWaitResetsCancel() {
  dispenso::ThreadPool pool(4);
  Set tasks(pool);
  tasks.cancel();
  tasks.schedule([]() {});
  EXPECT_TRUE(tasks.wait());
  EXPECT_FALSE(tasks.canceled());
  std::atomic<int> ran{0};
  for (int i = 0; i < 100; ++i) {
    tasks.schedule([&ran]() { ran.fetch_add(1); });
  }
  EXPECT_FALSE(tasks.wait());
  EXPECT_EQ(ran.load(), 100);
}

TEST(TaskSet, WaitResetsCancel) {
  expectWaitResetsCancel<dispenso::TaskSet>();
}

TEST(ConcurrentTaskSet, WaitResetsCancel) {
  expectWaitResetsCancel<dispenso::ConcurrentTaskSet>();
}

#if defined(__cpp_exceptions)
template <typename Set>
void expectWaitResetsAfterException() {
  dispenso::ThreadPool pool(4);
  Set tasks(pool);
  for (int round = 0; round < 3; ++round) {
    // schedule() may run a task inline under load and rethrow from there; otherwise wait() does.
    bool threw = false;
    for (int i = 0; i < 50; ++i) {
      try {
        tasks.schedule([i]() {
          if (i == 25) {
            throw std::runtime_error("task");
          }
        });
      } catch (const std::runtime_error&) {
        threw = true;
      }
    }
    try {
      tasks.wait();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    EXPECT_TRUE(threw);
    EXPECT_FALSE(tasks.canceled());
    std::atomic<int> ran{0};
    for (int i = 0; i < 100; ++i) {
      tasks.schedule([&ran]() { ran.fetch_add(1); });
    }
    EXPECT_FALSE(tasks.wait());
    EXPECT_EQ(ran.load(), 100);
  }
}

TEST(TaskSet, WaitResetsAfterException) {
  expectWaitResetsAfterException<dispenso::TaskSet>();
}

TEST(ConcurrentTaskSet, WaitResetsAfterException) {
  expectWaitResetsAfterException<dispenso::ConcurrentTaskSet>();
}
#endif // __cpp_exceptions

// A set made with ParentCascadeCancel::kOn inside a task of a canceled parent stays canceled across
// its own wait(): the parent's cancellation still cascades to it.
TEST(TaskSet, WaitKeepsCancelCascadedFromParent) {
  dispenso::ThreadPool pool(4);
  dispenso::TaskSet outer(pool);
  std::atomic<int> childRan{0};
  std::atomic<bool> stillCanceled{false};
  outer.schedule([&]() {
    dispenso::parentTaskSet()->cancel();
    dispenso::TaskSet inner(pool, dispenso::ParentCascadeCancel::kOn);
    inner.schedule([&childRan]() { childRan.fetch_add(1); });
    inner.wait();
    stillCanceled.store(inner.canceled());
    inner.schedule([&childRan]() { childRan.fetch_add(1); });
    inner.wait();
  });
  outer.wait();
  EXPECT_TRUE(stillCanceled.load());
  EXPECT_EQ(childRan.load(), 0);
}

namespace {
// Tasks of the outer set currently running on this thread.
thread_local int t_outerDepth = 0;
} // namespace

// A wait inside one of a set's tasks never runs, on its own thread, work that thread scheduled
// before the waiting task started: the set's earlier tasks stay with the set's own wait (or another
// thread), so its siblings are not nested inside it there. (Waits may still steal work from other
// threads, as the caller's waits here steal the outer set's tasks.) A pool of one thread, which
// schedules the outer set's tasks itself: no other pool thread pushes work, so an outer task
// starting inside another on that thread can only have come from its own earlier work.
TEST(TaskSet, WaitInsideTaskDoesNotRunEarlierSiblings) {
  dispenso::ThreadPool pool(1);
  const std::thread::id caller = std::this_thread::get_id();
  std::atomic<int> nested(0);
  std::atomic<int> outerRan(0);
  for (int rep = 0; rep < 20; ++rep) {
    dispenso::TaskSet root(pool);
    std::atomic<bool> started(false);
    root.schedule(
        [&]() {
          started.store(true);
          // On the pool thread: the outer set's tasks wait on this thread's own queue.
          dispenso::TaskSet outer(pool);
          for (int i = 0; i < 12; ++i) {
            outer.schedule([&]() {
              if (t_outerDepth > 0 && std::this_thread::get_id() != caller) {
                nested.fetch_add(1);
              }
              ++t_outerDepth;
              outerRan.fetch_add(1);
              dispenso::TaskSet inner(pool);
              for (int j = 0; j < 4; ++j) {
                // Long enough that the caller takes some of these, so the wait below keeps looking
                // for work while they run.
                inner.schedule(
                    []() { std::this_thread::sleep_for(std::chrono::microseconds(200)); });
              }
              inner.wait();
              --t_outerDepth;
            });
          }
          outer.wait();
        },
        dispenso::ForceQueuingTag());
    // Let the pool thread take the root task (a waiting caller would run it itself).
    while (!started.load()) {
      std::this_thread::yield();
    }
    root.wait();
  }
  EXPECT_EQ(outerRan.load(), 20 * 12);
  EXPECT_EQ(nested.load(), 0);
}

// A set filled on a pool thread and waited on by another thread finishes all its tasks, also when
// the pool is resized in between and the thread that filled it stops before it could run them.
TEST(TaskSet, HandedOffSetFinishesAcrossResize) {
  for (int rep = 0; rep < 5; ++rep) {
    dispenso::ThreadPool pool(1);
    std::unique_ptr<dispenso::TaskSet> handed;
    std::atomic<int> ran(0);
    std::atomic<bool> filled(false);
    std::atomic<bool> release(false);
    dispenso::TaskSet root(pool);
    root.schedule(
        [&]() {
          handed = std::make_unique<dispenso::TaskSet>(pool);
          for (int i = 0; i < 8; ++i) {
            handed->schedule([&ran]() { ran.fetch_add(1); });
          }
          filled.store(true);
          // Hold the thread until the resize below has asked it to stop, so it leaves its loop
          // without running what it scheduled.
          while (!release.load()) {
            std::this_thread::yield();
          }
        },
        dispenso::ForceQueuingTag());
    while (!filled.load()) {
      std::this_thread::yield();
    }
    std::thread resizer([&pool]() { pool.resize(2); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    release.store(true);
    resizer.join();
    root.wait();
    handed->wait();
    EXPECT_EQ(ran.load(), 8);
    handed.reset();
  }
}

// A task queued on the pool runs while a TaskSet on a pool thread keeps scheduling work, rather
// than once that stream ends: idle threads taking the set's tasks look at the pool's queue between
// them. Counted in stream tasks those threads started while the queued task waited, not in time,
// so a slow machine does not fail it. Tasks the producer runs inline (when the set is over its
// load factor) are not counted: the producer never looks at the queue, and it keeps going while
// the other threads are off the CPU (likely how a 3-CPU macOS runner counted 1587, 2026-12-04).
TEST(TaskSet, QueuedTaskRunsDuringTaskSetStream) {
  dispenso::ThreadPool pool(3);
  std::atomic<bool> stop(false);
  std::atomic<int> streamed(0);
  std::atomic<int> inline_(0);
  std::atomic<bool> streaming(false);
  dispenso::TaskSet outer(pool);
  outer.schedule(
      [&]() {
        dispenso::TaskSet stream(pool);
        const std::thread::id producer = std::this_thread::get_id();
        while (!stop.load()) {
          stream.schedule([&, producer]() {
            streaming.store(true);
            if (std::this_thread::get_id() != producer) {
              streamed.fetch_add(1);
            } else {
              inline_.fetch_add(1);
            }
            auto start = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - start < std::chrono::microseconds(200)) {
            }
          });
        }
        stream.wait();
      },
      dispenso::ForceQueuingTag());
  while (!streaming.load()) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  std::atomic<bool> ran(false);
  const int before = streamed.load();
  const int inlineBefore = inline_.load();
  pool.schedule([&ran]() { ran.store(true); }, dispenso::ForceQueuingTag());
  auto start = std::chrono::steady_clock::now();
  // Sleep rather than spin: on a 3-CPU runner a spinning main thread takes a CPU from the pool.
  while (!ran.load() && std::chrono::steady_clock::now() - start < std::chrono::seconds(10)) {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  const int during = streamed.load() - before;
  std::printf(
      "QUEUEDSTREAM stream tasks started while the queued task waited: %d by idle threads, %d run "
      "inline by the producer\n",
      during,
      inline_.load() - inlineBefore);
  stop.store(true);
  outer.wait();
  EXPECT_TRUE(ran.load());
  // The threads run a bounded batch of stream tasks between looks at the queue (1-40 on 2-8 CPUs,
  // about 100 on a small loaded VM); taking the set's tasks until it ran out started 220-100000 on
  // 2-3 CPUs.
  EXPECT_LT(during, 500);
}

#if defined(__cpp_exceptions)
namespace {
// scheduleBulk whose generator throws at index throwAt: the exception reaches the caller (from
// scheduleBulk, or from wait() when the set ran that index inline), the tasks made before it run
// or are dropped, and wait() still returns (it must not wait for tasks that were never queued).
// The set then works as before.
template <typename SetT, typename... Tag>
void bulkGeneratorThrows(size_t count, size_t throwAt, Tag... tag) {
  dispenso::ThreadPool pool(4);
  SetT tasks(pool);
  std::atomic<size_t> ran(0);
  bool caught = false;
  try {
    tasks.scheduleBulk(
        count,
        [&](size_t i) {
          if (i == throwAt) {
            throw std::runtime_error("generator");
          }
          return [&ran]() { ran.fetch_add(1); };
        },
        tag...);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  try {
    tasks.wait();
  } catch (const std::runtime_error&) {
    EXPECT_FALSE(caught);
    caught = true;
  }
  EXPECT_TRUE(caught);
  EXPECT_LE(ran.load(), throwAt);
  const size_t before = ran.load();
  tasks.scheduleBulk(10, [&](size_t) { return [&ran]() { ran.fetch_add(1); }; });
  tasks.wait();
  EXPECT_EQ(ran.load(), before + 10);
}
// A throw in the middle of a chunk that goes to the pool's queue (a pool big enough for chunks of
// 24): every task the generator made is run or destroyed, and the set and pool keep working. A
// task's functor may be destroyed just after wait() sees it done, so the copies are counted once
// the pool is gone.
template <typename SetT, typename... Tag>
void bulkGeneratorThrowsMidChunk(Tag... tag) {
  auto pool = std::make_unique<dispenso::ThreadPool>(16);
  auto alive = std::make_shared<int>(0);
  std::atomic<size_t> made(0);
  std::atomic<size_t> ran(0);
  for (size_t throwAt = 1; throwAt < 24; ++throwAt) {
    SetT tasks(*pool);
    bool caught = false;
    try {
      tasks.scheduleBulk(
          24,
          [&](size_t i) {
            if (i == throwAt) {
              throw std::runtime_error("generator");
            }
            made.fetch_add(1);
            return [&ran, alive]() { ran.fetch_add(1); };
          },
          tag...);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    try {
      tasks.wait();
    } catch (const std::runtime_error&) {
      EXPECT_FALSE(caught);
      caught = true;
    }
    EXPECT_TRUE(caught);
    EXPECT_EQ(ran.load(), made.load());
    std::atomic<size_t> after(0);
    tasks.scheduleBulk(50, [&](size_t) { return [&after]() { after.fetch_add(1); }; }, tag...);
    tasks.wait();
    EXPECT_EQ(after.load(), 50u);
  }
  pool.reset();
  EXPECT_EQ(alive.use_count(), 1);
}
} // namespace

TEST(TaskSet, BulkGeneratorThrowsMidChunk) {
  bulkGeneratorThrowsMidChunk<dispenso::TaskSet>();
  bulkGeneratorThrowsMidChunk<dispenso::TaskSet>(dispenso::ForceQueuingTag());
}
TEST(ConcurrentTaskSet, BulkGeneratorThrowsMidChunk) {
  bulkGeneratorThrowsMidChunk<dispenso::ConcurrentTaskSet>();
  bulkGeneratorThrowsMidChunk<dispenso::ConcurrentTaskSet>(dispenso::ForceQueuingTag());
}

namespace {
// A task whose throwAt'th move throws (0: none).
struct MoveThrowsTask {
  MoveThrowsTask(std::atomic<int>& m, int at, std::atomic<int>& r)
      : moves(&m), throwAt(at), ran(&r) {}
  MoveThrowsTask(const MoveThrowsTask&) = delete;
  MoveThrowsTask(MoveThrowsTask&& o) : moves(o.moves), throwAt(o.throwAt), ran(o.ran) {
    if (moves->fetch_add(1) + 1 == throwAt) {
      throw std::runtime_error("move");
    }
  }
  void operator()() const {
    ran->fetch_add(1);
  }
  std::atomic<int>* moves;
  int throwAt;
  std::atomic<int>* ran;
};

// A single schedule whose task throws while it is moved into the set's queue: the exception
// reaches the caller, wait() returns, and the set keeps working.
template <typename SetT, typename... Tag>
void scheduleMoveThrows(Tag... tag) {
  dispenso::ThreadPool pool(2);
  std::atomic<int> moves(0);
  {
    // How many moves a schedule makes.
    SetT tasks(pool);
    std::atomic<int> ran(0);
    tasks.schedule(MoveThrowsTask(moves, 0, ran), tag...);
    tasks.wait();
    EXPECT_EQ(ran.load(), 1);
  }
  const int total = moves.load();
  for (int throwAt = 1; throwAt <= total; ++throwAt) {
    SetT tasks(pool);
    std::atomic<int> ran(0);
    moves.store(0);
    bool caught = false;
    try {
      tasks.schedule(MoveThrowsTask(moves, throwAt, ran), tag...);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    tasks.wait();
    EXPECT_TRUE(caught);
    EXPECT_EQ(ran.load(), 0);
    tasks.schedule([&ran]() { ran.fetch_add(1); }, tag...);
    tasks.wait();
    EXPECT_EQ(ran.load(), 1);
  }
}
} // namespace

TEST(TaskSet, ScheduleMoveThrows) {
  scheduleMoveThrows<dispenso::TaskSet>();
  scheduleMoveThrows<dispenso::TaskSet>(dispenso::ForceQueuingTag());
}
TEST(ConcurrentTaskSet, ScheduleMoveThrows) {
  scheduleMoveThrows<dispenso::ConcurrentTaskSet>();
  scheduleMoveThrows<dispenso::ConcurrentTaskSet>(dispenso::ForceQueuingTag());
}

TEST(TaskSet, BulkGeneratorThrowsSmall) {
  bulkGeneratorThrows<dispenso::TaskSet>(3, 1);
}
TEST(TaskSet, BulkGeneratorThrowsLarge) {
  bulkGeneratorThrows<dispenso::TaskSet>(200, 150);
}
TEST(TaskSet, BulkGeneratorThrowsForceQueue) {
  bulkGeneratorThrows<dispenso::TaskSet>(2, 1, dispenso::ForceQueuingTag());
  bulkGeneratorThrows<dispenso::TaskSet>(200, 150, dispenso::ForceQueuingTag());
}
TEST(ConcurrentTaskSet, BulkGeneratorThrowsSmall) {
  bulkGeneratorThrows<dispenso::ConcurrentTaskSet>(3, 1);
}
TEST(ConcurrentTaskSet, BulkGeneratorThrowsLarge) {
  bulkGeneratorThrows<dispenso::ConcurrentTaskSet>(200, 150);
}
TEST(ConcurrentTaskSet, BulkGeneratorThrowsForceQueue) {
  bulkGeneratorThrows<dispenso::ConcurrentTaskSet>(2, 1, dispenso::ForceQueuingTag());
  bulkGeneratorThrows<dispenso::ConcurrentTaskSet>(200, 150, dispenso::ForceQueuingTag());
}
#endif // __cpp_exceptions
