/*
 * Copyright (c) The dispenso Authors.
 *
 * SPDX-License-Identifier: MIT
 */

// Work that fails to start after part of it was published: a pipeline whose participants cannot
// all be scheduled, and a then() continuation that cannot be registered. These paths are reached
// only when an allocation fails, so this file turns on dispenso's fault points
// (detail/fault_injection.h) and throws std::bad_alloc at a chosen one. Run under ASan and TSan:
// the failure they guard against is a use-after-free or a wait that never returns.

#define DISPENSO_FAULT_INJECTION 1

#include <atomic>
#include <cstring>
#include <new>
#include <thread>

#include <dispenso/future.h>
#include <dispenso/pipeline.h>
#include <dispenso/task_set.h>
#include <dispenso/thread_pool.h>

#include <gtest/gtest.h>

namespace {
// Read and written only by the test's own thread: every fault point below is on the thread that
// starts the work.
const char* gFaultSite = nullptr;
size_t gFaultIndex = 0;
int gFaults = 0;

// Arms one fault point for its lifetime.
struct FaultAt {
  FaultAt(const char* site, size_t index) {
    gFaultSite = site;
    gFaultIndex = index;
    gFaults = 0;
  }
  ~FaultAt() {
    gFaultSite = nullptr;
  }
};
} // namespace

namespace dispenso {
namespace detail {
void faultPoint(const char* site, size_t index) {
  if (gFaultSite != nullptr && std::strcmp(site, gFaultSite) == 0 && index == gFaultIndex) {
    ++gFaults;
    throw std::bad_alloc();
  }
}
} // namespace detail
} // namespace dispenso

namespace {
constexpr int kItems = 20000;

// A three-stage pipeline with parallel stages, so its start schedules several participants.
void runThreeStages(dispenso::ThreadPool& pool, std::atomic<int>& sunk) {
  std::atomic<int> produced(0);
  dispenso::pipeline(
      pool,
      dispenso::stage(
          [&produced]() -> dispenso::OpResult<int> {
            int i = produced.fetch_add(1, std::memory_order_relaxed);
            if (i >= kItems) {
              return {};
            }
            return i;
          },
          4),
      dispenso::stage([](int i) { return i * 2; }, dispenso::kStageNoLimit),
      dispenso::stage(
          [&sunk](int) { sunk.fetch_add(1, std::memory_order_relaxed); }, dispenso::kStageNoLimit));
}
} // namespace

// The pipeline's start fails after some participants are queued: the error reaches the caller once
// they have left, nothing touches the pipeline after it returns, and the pool still works.
TEST(PartialPublication, PipelineStart) {
  dispenso::ThreadPool pool(8);
  for (size_t at : {size_t{0}, size_t{1}, size_t{3}}) {
    std::atomic<int> sunk(0);
    {
      FaultAt fault("pipeline_start", at);
      EXPECT_THROW(runThreeStages(pool, sunk), std::bad_alloc) << "fault at participant " << at;
      EXPECT_EQ(gFaults, 1);
    }
    EXPECT_LE(sunk.load(), kItems);

    std::atomic<int> again(0);
    runThreeStages(pool, again);
    EXPECT_EQ(again.load(), kItems);
  }
}

// The same for a single-stage pipeline, which schedules its copies of the stage one by one.
TEST(PartialPublication, SingleStageStart) {
  dispenso::ThreadPool pool(8);
  for (size_t at : {size_t{0}, size_t{1}, size_t{3}}) {
    std::atomic<int> calls(0);
    auto oneStage = [&pool, &calls]() {
      dispenso::pipeline(
          pool,
          dispenso::stage(
              [&calls]() { return calls.fetch_add(1, std::memory_order_relaxed) < kItems; }, 4));
    };
    {
      FaultAt fault("single_stage_start", at);
      EXPECT_THROW(oneStage(), std::bad_alloc) << "fault at copy " << at;
      EXPECT_EQ(gFaults, 1);
    }
    calls.store(0);
    oneStage();
    EXPECT_GE(calls.load(), kItems);
  }
}

namespace {
// A future that stays pending until released, so then() has to register on its then-chain.
struct Gate {
  std::atomic<bool> open{false};
  void release() {
    open.store(true, std::memory_order_release);
  }
  int wait() const {
    while (!open.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    return 7;
  }
};

template <typename TaskSetT>
void thenFailsToRegister(const char* site) {
  dispenso::ThreadPool pool(4);
  TaskSetT tasks(pool);
  Gate gate;
  bool pending = std::strcmp(site, "then_link") == 0;
  dispenso::Future<int> input = pending
      ? dispenso::Future<int>([&gate]() { return gate.wait(); }, pool, std::launch::async)
      : dispenso::make_ready_future(7);
  std::atomic<int> ran(0);
  {
    FaultAt fault(site, 0);
    EXPECT_THROW(
        input.then(
            [&ran](dispenso::Future<int>&&) {
              ran.fetch_add(1);
              return 1;
            },
            tasks),
        std::bad_alloc);
    EXPECT_EQ(gFaults, 1);
  }
  gate.release();
  EXPECT_EQ(input.get(), 7);
  // The continuation was uncounted: wait() returns, and it never runs.
  tasks.wait();
  EXPECT_EQ(ran.load(), 0);

  // The set still counts and runs continuations that do register.
  auto ok = input.then([](dispenso::Future<int>&& f) { return f.get() + 1; }, tasks);
  tasks.wait();
  EXPECT_EQ(ok.get(), 8);
}
} // namespace

TEST(PartialPublication, ThenOnTaskSetPendingInput) {
  thenFailsToRegister<dispenso::TaskSet>("then_link");
}

TEST(PartialPublication, ThenOnTaskSetReadyInput) {
  thenFailsToRegister<dispenso::TaskSet>("then_schedule");
}

TEST(PartialPublication, ThenOnConcurrentTaskSetPendingInput) {
  thenFailsToRegister<dispenso::ConcurrentTaskSet>("then_link");
}

TEST(PartialPublication, ThenOnConcurrentTaskSetReadyInput) {
  thenFailsToRegister<dispenso::ConcurrentTaskSet>("then_schedule");
}

// On a plain pool nothing is counted, but the continuation must still be freed (LeakSanitizer).
TEST(PartialPublication, ThenOnPool) {
  dispenso::ThreadPool pool(4);
  auto input = dispenso::make_ready_future(3);
  {
    FaultAt fault("then_schedule", 0);
    EXPECT_THROW(
        input.then([](dispenso::Future<int>&& f) { return f.get(); }, pool), std::bad_alloc);
    EXPECT_EQ(gFaults, 1);
  }
  auto ok = input.then([](dispenso::Future<int>&& f) { return f.get() * 2; }, pool);
  EXPECT_EQ(ok.get(), 6);
}
