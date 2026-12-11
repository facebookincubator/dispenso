/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/pipeline.h>
#include <dispenso/task_set.h>

#include <atomic>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <thread>

#include <gtest/gtest.h>

#if DISPENSO_CPLUSPLUS >= 201703L
template <typename T>
using TestOptional = std::optional<T>;
#else
template <typename T>
using TestOptional = dispenso::OpResult<T>;
#endif // C++17

TEST(Pipeline, SingleStageSerial) {
  int counter = 0;

  dispenso::pipeline([&counter]() {
    if (counter++ < 10) {
      return true;
    }
    return false;
  });

  EXPECT_EQ(counter, 11);
}

// A single-stage pipeline on a pool with no threads runs on the caller, as a multi-stage one does.
TEST(Pipeline, SingleStageOnPoolWithoutThreads) {
  for (dispenso::ssize_t limit : {dispenso::ssize_t{1}, dispenso::ssize_t{4}}) {
    dispenso::ThreadPool pool(0);
    int runs = 0;
    dispenso::pipeline(pool, dispenso::stage([&runs]() { return ++runs < 10; }, limit));
    EXPECT_EQ(runs, 10) << "limit " << limit;
  }
}

TEST(Pipeline, SingleStageSerialPassRefObject) {
  int counter = 0;

  auto single = [&counter]() {
    if (counter++ < 10) {
      return true;
    }
    return false;
  };

  dispenso::pipeline(single);

  EXPECT_EQ(counter, 11);
}

TEST(Pipeline, MultiStageReferences) {
  struct Source {
    int calls = 0;
    TestOptional<int> operator()() {
      ++calls;
      return calls <= 3 ? TestOptional<int>(calls) : TestOptional<int>();
    }
  } source;
  struct Transform {
    int calls = 0;
    int operator()(int value) {
      ++calls;
      return 2 * value;
    }
  } transform;
  struct Sink {
    Sink() = default;
    Sink(const Sink&) = delete;
    int sum = 0;
    void operator()(int n) {
      sum += n;
    }
  } sink;
  dispenso::ThreadPool pool(2);
  dispenso::pipeline(pool, source, transform, sink);
  EXPECT_EQ(source.calls, 4);
  EXPECT_EQ(transform.calls, 3);
  EXPECT_EQ(sink.sum, 12);
}

TEST(Pipeline, MultiStageSerial) {
  std::vector<int> inputs(10);
  std::iota(inputs.begin(), inputs.end(), 0);
  std::atomic<int> sum(0);
  dispenso::pipeline(
      [&inputs, it = inputs.begin()]() mutable -> TestOptional<int> {
        if (it != inputs.end()) {
          return *it++;
        }
        return {};
      },
      [](auto num) -> TestOptional<int> {
        if (num > 2 && num < 5) {
          return {};
        }
        return num * num;
      },
      [](int num) { return num + 5; },
      [&sum](auto num) { sum.fetch_add(num, std::memory_order_relaxed); });

  int actualSum = 0;
  for (int i = 0; i < 10; ++i) {
    if (i <= 2 || i >= 5) {
      actualSum += i * i + 5;
    }
  }

  EXPECT_EQ(sum.load(std::memory_order_acquire), actualSum);
}

#if DISPENSO_CPLUSPLUS >= 201703L
// This test is nearly identical to the one above, but ensures that we always are testing
// dispenso::OpResult, because the rest of the tests use std::optional if we are in C++17 mode.
TEST(Pipeline, MultiStageSerialOpResult) {
  std::vector<int> inputs(10);
  std::iota(inputs.begin(), inputs.end(), 0);
  std::atomic<int> sum(0);
  dispenso::pipeline(
      [&inputs, it = inputs.begin()]() mutable -> dispenso::OpResult<int> {
        if (it != inputs.end()) {
          return *it++;
        }
        return {};
      },
      [](auto num) -> dispenso::OpResult<int> {
        if (num > 2 && num < 5) {
          return {};
        }
        return num * num;
      },
      [](int num) { return num + 5; },
      [&sum](auto num) { sum.fetch_add(num, std::memory_order_relaxed); });

  int actualSum = 0;
  for (int i = 0; i < 10; ++i) {
    if (i <= 2 || i >= 5) {
      actualSum += i * i + 5;
    }
  }

  EXPECT_EQ(sum.load(std::memory_order_acquire), actualSum);
}
#endif // C++17

TEST(Pipeline, SingleStageParallel) {
  std::atomic<int> counter(0);

  constexpr int kMaxConcurrency = 4;

  dispenso::pipeline(
      dispenso::stage(
          [&counter]() {
            if (counter.fetch_add(1, std::memory_order_acq_rel) < 10) {
              return true;
            }
            return false;
          },
          kMaxConcurrency));

  EXPECT_LE(counter.load(std::memory_order_acquire), 10 + kMaxConcurrency);
}

TEST(Pipeline, SingleStageParallelPassPrebuiltStage) {
  std::atomic<int> counter(0);

  constexpr int kMaxConcurrency = 4;

  auto stage = dispenso::stage(
      [&counter]() {
        if (counter.fetch_add(1, std::memory_order_acq_rel) < 10) {
          return true;
        }
        return false;
      },
      kMaxConcurrency);

  dispenso::pipeline(stage);

  EXPECT_LE(counter.load(std::memory_order_acquire), 10 + kMaxConcurrency);
}

// A stage passed by name to stage() is the caller's object, as one passed without stage() is: the
// same functor serves several pipelines, and its state is the caller's to read afterwards.
TEST(Pipeline, NamedStageWithLimitIsReused) {
  struct Square {
    std::atomic<int> calls{0}; // not copyable: a copy would not compile
    int operator()(int x) {
      calls.fetch_add(1, std::memory_order_relaxed);
      return x * x;
    }
  } square;
  for (int run = 0; run < 2; ++run) {
    int i = 0;
    std::atomic<int> sum(0);
    dispenso::pipeline(
        [&i]() -> dispenso::OpResult<int> {
          if (i < 100) {
            return i++;
          }
          return {};
        },
        dispenso::stage(square, 4),
        [&sum](int x) { sum.fetch_add(x, std::memory_order_relaxed); });
    EXPECT_EQ(sum.load(), 328350);
  }
  EXPECT_EQ(square.calls.load(), 200);
}

TEST(Pipeline, ConstNamedStageWithLimit) {
  const auto twice = [](int x) { return 2 * x; };
  int i = 0;
  std::atomic<int> sum(0);
  dispenso::pipeline(
      [&i]() -> dispenso::OpResult<int> {
        if (i < 100) {
          return i++;
        }
        return {};
      },
      dispenso::stage(twice, dispenso::kStageNoLimit),
      [&sum](int x) { sum.fetch_add(x, std::memory_order_relaxed); });
  EXPECT_EQ(sum.load(), 9900);
}

TEST(Pipeline, MultiStageGenIsParallel) {
  constexpr int kNumInputs = 1000;
  std::vector<int> inputs(kNumInputs);
  std::iota(inputs.begin(), inputs.end(), 0);
  std::atomic<int> sum(0);
  std::atomic<size_t> counter(0);

  dispenso::pipeline(
      dispenso::stage(
          [&counter, &inputs]() -> TestOptional<int> {
            size_t cur = counter.fetch_add(1, std::memory_order_acq_rel);
            if (cur < inputs.size()) {
              return inputs[cur];
            }
            return {};
          },
          3),
      [](auto num) -> TestOptional<int> {
        if (num > 2 && num < 5) {
          return {};
        }
        return num * num;
      },
      [](int num) { return num + 5; },
      [&sum](auto num) { sum.fetch_add(num, std::memory_order_relaxed); });

  int actualSum = 0;
  for (int i = 0; i < kNumInputs; ++i) {
    if (i <= 2 || i >= 5) {
      actualSum += i * i + 5;
    }
  }

  EXPECT_EQ(sum.load(std::memory_order_acquire), actualSum);
}

struct Gen {
  Gen(std::atomic<size_t>& c, std::vector<int>& i) : counter(c), inputs(i) {}
  TestOptional<int*> operator()() {
    size_t cur = counter.fetch_add(1, std::memory_order_acq_rel);
    if (cur < inputs.size()) {
      return &inputs[cur];
    }
    return {};
  };

  std::atomic<size_t>& counter;
  std::vector<int>& inputs;
};

struct Xform0 {
  TestOptional<int*> operator()(int* n) {
    int& num = *n;
    if (num > 2 && num < 5) {
      return {};
    }
    num *= num;
    return n;
  };
};

struct Xform1 {
  int* operator()(int* num) {
    *num += 5;
    return num;
  }
};

struct Sink {
  void operator()(int* num) {
    *num /= 2;
  }
};

TEST(Pipeline, MultiStageCarryPointers) {
  constexpr size_t kNumInputs = 1000;
  std::vector<int> inputs(kNumInputs);
  std::iota(inputs.begin(), inputs.end(), 0);
  std::atomic<size_t> counter(0);

  Gen gen(counter, inputs);
  Xform0 xform0;
  Xform1 xform1;
  Sink sink;
  dispenso::pipeline(gen, xform0, xform1, sink);

  for (size_t i = 0; i < kNumInputs; ++i) {
    if (i <= 2 || i >= 5) {
      EXPECT_EQ(inputs[i], ((i * i) + 5) / 2);
    }
  }
}

TEST(Pipeline, MultiStageCarryPointers2) {
  constexpr size_t kNumInputs = 1000;
  std::vector<int> inputs(kNumInputs);
  std::iota(inputs.begin(), inputs.end(), 0);
  std::atomic<size_t> counter(0);

  dispenso::pipeline(Gen(counter, inputs), Xform0(), Xform1(), Sink());

  for (size_t i = 0; i < kNumInputs; ++i) {
    if (i <= 2 || i >= 5) {
      EXPECT_EQ(inputs[i], ((i * i) + 5) / 2);
    }
  }
}

TEST(Pipeline, MultiStageCarryPointersMultiFilterParallel) {
  constexpr size_t kPar = 8;
  constexpr size_t kNumInputs = 1000;
  std::vector<int> inputs(kNumInputs);
  std::iota(inputs.begin(), inputs.end(), 0);
  std::atomic<size_t> counter(0);

  dispenso::pipeline(
      dispenso::stage(Gen(counter, inputs), kPar),
      dispenso::stage(Xform0(), kPar),
      dispenso::stage(
          [&inputs](int* in) -> TestOptional<int*> {
            if (in - inputs.data() > 75 && in - inputs.data() < 80) {
              return {};
            }
            return in;
          },
          kPar),
      dispenso::stage(Xform1(), kPar),
      dispenso::stage(Sink(), kPar));

  for (size_t i = 0; i < kNumInputs; ++i) {
    if (i > 2 && i < 5) {
      EXPECT_EQ(inputs[i], i) << " at index " << i;
    } else if (i > 75 && i < 80) {
      EXPECT_EQ(inputs[i], i * i) << " at index " << i;
    } else {
      EXPECT_EQ(inputs[i], ((i * i) + 5) / 2) << " at index " << i;
    }
  }
}

TEST(Pipeline, MultiStageCarryPointersMultiFilterUnlimitedParallel) {
  constexpr size_t kPar = dispenso::kStageNoLimit;
  constexpr size_t kNumInputs = 1000;
  std::vector<int> inputs(kNumInputs);
  std::iota(inputs.begin(), inputs.end(), 0);
  std::atomic<size_t> counter(0);

  dispenso::pipeline(
      dispenso::stage(Gen(counter, inputs), kPar),
      dispenso::stage(Xform0(), kPar),
      dispenso::stage(
          [&inputs](int* in) -> TestOptional<int*> {
            if (in - inputs.data() > 75 && in - inputs.data() < 80) {
              return {};
            }
            return in;
          },
          kPar),
      dispenso::stage(Xform1(), kPar),
      dispenso::stage(Sink(), kPar));

  for (size_t i = 0; i < kNumInputs; ++i) {
    if (i > 2 && i < 5) {
      EXPECT_EQ(inputs[i], i) << " at index " << i;
    } else if (i > 75 && i < 80) {
      EXPECT_EQ(inputs[i], i * i) << " at index " << i;
    } else {
      EXPECT_EQ(inputs[i], ((i * i) + 5) / 2) << " at index " << i;
    }
  }
}

static size_t g_count = 0;

static TestOptional<size_t> funkGen() {
  if (g_count < 10) {
    return g_count++;
  }
  return {};
}

static std::atomic<size_t> g_sum(0);
static void funkSink(size_t in) {
  g_sum.fetch_add(in, std::memory_order_acq_rel);
}

TEST(Pipeline, PipelineFunctions) {
  g_count = 0;
  g_sum.store(0);

  dispenso::pipeline(funkGen, funkSink);

  EXPECT_EQ(45, g_sum.load(std::memory_order_acquire));
}

TEST(Pipeline, PipelineMoveOnly) {
  std::atomic<size_t> sum(0);

  dispenso::pipeline(
      [counter = 0]() mutable -> TestOptional<std::unique_ptr<size_t>> {
        if (counter < 10) {
          return std::make_unique<size_t>(counter++);
        }
        return {};
      },
      [](std::unique_ptr<size_t> val) {
        *val += 1;
        return val;
      },
      [&sum](std::unique_ptr<size_t> val) { sum.fetch_add(*val); });

  EXPECT_EQ(55, sum.load(std::memory_order_acquire));
}

TEST(Pipeline, PipelineMoveOnlyWithFiltering) {
  std::atomic<size_t> sum(0);

  dispenso::pipeline(
      [counter = 0]() mutable -> TestOptional<std::unique_ptr<size_t>> {
        if (counter < 10) {
          return std::make_unique<size_t>(counter++);
        }
        return {};
      },
      [](std::unique_ptr<size_t> val) -> TestOptional<std::unique_ptr<size_t>> {
        if (*val == 5) {
          return {};
        }
        *val += 1;
        return val;
      },
      [&sum](std::unique_ptr<size_t> val) { sum.fetch_add(*val); });

  EXPECT_EQ(49, sum.load(std::memory_order_acquire));
}

TEST(Pipeline, ZeroSizeThreadPool) {
  g_count = 0;
  g_sum.store(0);

  dispenso::ThreadPool pool(0);

  dispenso::pipeline(pool, funkGen, funkSink);

  EXPECT_EQ(45, g_sum.load(std::memory_order_acquire));
}

TEST(Pipeline, SerialStageStackBound) {
  constexpr int kNumItems = 100000;
  dispenso::ThreadPool pool(4);
  std::atomic<int> processed{0};
  dispenso::pipeline(
      pool,
      [n = 0, numItems = kNumItems]() mutable -> dispenso::OpResult<int> {
        return n < numItems ? dispenso::OpResult<int>(n++) : dispenso::OpResult<int>();
      },
      [&](int) { processed.fetch_add(1, std::memory_order_relaxed); });
  EXPECT_EQ(processed.load(), kNumItems);
}

#if defined(__cpp_exceptions)

// Helper: run a throwing pipeline multiple times, then verify recovery by running
// a non-throwing pipeline on the same pool and checking all items are processed.
template <typename PipelineFunc>
void runExceptionSafetyTest(
    dispenso::ThreadPool& pool,
    int numItems,
    int numRounds,
    PipelineFunc&& throwingPipeline) {
  for (int round = 0; round < numRounds; ++round) {
    try {
      throwingPipeline(pool, numItems);
    } catch (...) {
    }
  }

  // Recovery: run a clean pipeline on the same pool to verify it's still usable.
  std::atomic<int> processed{0};
  dispenso::pipeline(
      pool,
      [n = 0, numItems]() mutable -> dispenso::OpResult<int> {
        return n < numItems ? dispenso::OpResult<int>(n++) : dispenso::OpResult<int>();
      },
      dispenso::stage([&](int) { processed.fetch_add(1, std::memory_order_relaxed); }, 1));
  EXPECT_EQ(processed.load(), numItems);
}

// Sink stage throws (serial, limit=1)
TEST(Pipeline, ExceptionSafety_SinkSerial) {
  dispenso::ThreadPool pool(1);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        dispenso::stage([](int) { throw std::runtime_error("sink"); }, 1));
  });
}

// Sink stage throws (parallel, limit=4)
TEST(Pipeline, ExceptionSafety_SinkParallel) {
  dispenso::ThreadPool pool(4);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        dispenso::stage([](int) { throw std::runtime_error("sink_par"); }, 4));
  });
}

// Sink stage throws (unlimited)
TEST(Pipeline, ExceptionSafety_SinkUnlimited) {
  dispenso::ThreadPool pool(4);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        dispenso::stage(
            [](int) { throw std::runtime_error("sink_unlim"); }, dispenso::kStageNoLimit));
  });
}

// Transform stage throws (serial)
TEST(Pipeline, ExceptionSafety_TransformSerial) {
  dispenso::ThreadPool pool(2);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        dispenso::stage([](int) -> int { throw std::runtime_error("transform"); }, 1),
        [](int) {});
  });
}

// Transform stage throws (parallel)
TEST(Pipeline, ExceptionSafety_TransformParallel) {
  dispenso::ThreadPool pool(4);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        dispenso::stage([](int) -> int { throw std::runtime_error("transform_par"); }, 4),
        [](int) {});
  });
}

// Filtering (OpTransform) stage throws
TEST(Pipeline, ExceptionSafety_OpTransform) {
  dispenso::ThreadPool pool(2);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        dispenso::stage(
            [](int) -> dispenso::OpResult<int> { throw std::runtime_error("op_transform"); }, 2),
        [](int) {});
  });
}

// Generator throws
TEST(Pipeline, ExceptionSafety_Generator) {
  dispenso::ThreadPool pool(2);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int) {
    dispenso::pipeline(
        p, []() -> dispenso::OpResult<int> { throw std::runtime_error("generator"); }, [](int) {});
  });
}

// SingleStage pipeline throws
TEST(Pipeline, ExceptionSafety_SingleStage) {
  dispenso::ThreadPool pool(1);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int) {
    dispenso::pipeline(p, []() -> bool { throw std::runtime_error("single"); });
  });
}

// Multi-stage pipeline: middle transform throws
TEST(Pipeline, ExceptionSafety_MultiStageMiddle) {
  dispenso::ThreadPool pool(4);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        dispenso::stage([](int v) -> int { return v * 2; }, 2),
        dispenso::stage([](int) -> int { throw std::runtime_error("middle"); }, 2),
        dispenso::stage([](int v) -> int { return v + 1; }, 2),
        [](int) {});
  });
}

// Sink throws with unrelated function as generator (no stage wrapper)
TEST(Pipeline, ExceptionSafety_PlainFunctionSink) {
  dispenso::ThreadPool pool(2);
  runExceptionSafetyTest(pool, 50, 40, [](auto& p, int n) {
    dispenso::pipeline(
        p,
        [n, i = 0]() mutable -> dispenso::OpResult<int> {
          return i < n ? dispenso::OpResult<int>(i++) : dispenso::OpResult<int>();
        },
        [](int) { throw std::runtime_error("plain_sink"); });
  });
}

#endif // __cpp_exceptions

// A stage limit bounds the stage's concurrent calls even when it is larger than the pool, and even
// while another thread helps the pool (waiting on a task set of its own, it runs queued tasks,
// which can include the pipeline's).
TEST(Pipeline, StageLimitHoldsWithOutsideHelpers) {
  dispenso::ThreadPool pool(2);
  constexpr dispenso::ssize_t kLimit = 3;
  std::atomic<int> running(0);
  std::atomic<int> maxRunning(0);
  std::atomic<bool> done(false);

  std::thread helper([&]() {
    while (!done.load(std::memory_order_acquire)) {
      dispenso::TaskSet tasks(pool);
      tasks.schedule([]() { std::this_thread::sleep_for(std::chrono::microseconds(200)); });
      tasks.wait();
    }
  });

  int produced = 0;
  std::atomic<int> consumed(0);
  dispenso::pipeline(
      pool,
      [&produced]() -> TestOptional<int> {
        if (produced < 400) {
          return produced++;
        }
        return {};
      },
      dispenso::stage(
          [&](int v) {
            int now = running.fetch_add(1, std::memory_order_acq_rel) + 1;
            int seen = maxRunning.load(std::memory_order_relaxed);
            while (now > seen && !maxRunning.compare_exchange_weak(seen, now)) {
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            running.fetch_sub(1, std::memory_order_acq_rel);
            return v;
          },
          kLimit),
      dispenso::stage([&consumed](int) { consumed.fetch_add(1); }, dispenso::kStageNoLimit));

  done.store(true, std::memory_order_release);
  helper.join();
  EXPECT_EQ(consumed.load(), 400);
  EXPECT_LE(maxRunning.load(), kLimit);
}

namespace {
// An over-aligned item whose move may throw (so the pipeline boxes it between stages).
struct alignas(64) AlignedItem {
  AlignedItem() = default;
  explicit AlignedItem(int v) : value(v) {}
  AlignedItem(AlignedItem&& o) noexcept(false) : value(o.value) {}
  AlignedItem& operator=(AlignedItem&& o) noexcept(false) {
    value = o.value;
    return *this;
  }
  int value = 0;
};
} // namespace

TEST(Pipeline, OverAlignedItemsWithThrowingMoves) {
  dispenso::ThreadPool pool(4);
  static constexpr int kItems = 1000;
  int produced = 0;
  std::atomic<int64_t> sum(0);
  std::atomic<int> misaligned(0);
  dispenso::pipeline(
      pool,
      [&produced]() -> dispenso::OpResult<AlignedItem> {
        if (produced == kItems) {
          return {};
        }
        return AlignedItem(produced++);
      },
      dispenso::stage(
          [&misaligned](AlignedItem&& item) {
            if (reinterpret_cast<uintptr_t>(&item) % alignof(AlignedItem) != 0) {
              misaligned.fetch_add(1);
            }
            return AlignedItem(item.value * 2);
          },
          dispenso::kStageNoLimit),
      [&sum, &misaligned](AlignedItem&& item) {
        if (reinterpret_cast<uintptr_t>(&item) % alignof(AlignedItem) != 0) {
          misaligned.fetch_add(1);
        }
        sum.fetch_add(item.value);
      });
  EXPECT_EQ(sum.load(), int64_t{kItems} * (kItems - 1));
  EXPECT_EQ(misaligned.load(), 0);
}

namespace {
// An item whose move may throw: the Nth move made by any item throws (none when N is 0). Counts
// live items, so a lost or doubly destroyed item shows.
struct ThrowingMoveItem {
  static std::atomic<int> moves;
  static std::atomic<int> throwAt;
  static std::atomic<int> live;
  explicit ThrowingMoveItem(int v) : value(v) {
    live.fetch_add(1);
  }
  ThrowingMoveItem(ThrowingMoveItem&& o) noexcept(false) : value(o.value) {
    const int n = moves.fetch_add(1) + 1;
    if (n == throwAt.load()) {
      throw std::runtime_error("move");
    }
    live.fetch_add(1);
  }
  ThrowingMoveItem& operator=(ThrowingMoveItem&& o) noexcept(false) {
    value = o.value;
    return *this;
  }
  ~ThrowingMoveItem() {
    live.fetch_sub(1);
  }
  int value;
};
std::atomic<int> ThrowingMoveItem::moves(0);
std::atomic<int> ThrowingMoveItem::throwAt(0);
std::atomic<int> ThrowingMoveItem::live(0);

// A serial middle stage that takes a little time, so items queue in its lanes.
void runThrowingMovePipeline(dispenso::ThreadPool& pool, int items, int64_t& sum) {
  int produced = 0;
  std::atomic<int64_t> total(0);
  dispenso::pipeline(
      pool,
      [&produced, items]() -> dispenso::OpResult<ThrowingMoveItem> {
        if (produced == items) {
          return {};
        }
        return ThrowingMoveItem(produced++);
      },
      dispenso::stage(
          [](ThrowingMoveItem&& item) {
            auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(20);
            while (std::chrono::steady_clock::now() < end) {
            }
            return ThrowingMoveItem(item.value + 1);
          },
          1),
      dispenso::stage(
          [](ThrowingMoveItem&& item) { return ThrowingMoveItem(item.value * 2); },
          dispenso::kStageNoLimit),
      [&total](ThrowingMoveItem&& item) { total.fetch_add(item.value); });
  sum = total.load();
}
} // namespace

// Items whose moves may throw are queued like any other; nothing throws here.
TEST(Pipeline, ThrowingMoveItemsQueueAndRun) {
  dispenso::ThreadPool pool(4);
  ThrowingMoveItem::moves.store(0);
  ThrowingMoveItem::throwAt.store(0);
  constexpr int kItems = 500;
  int64_t sum = 0;
  runThrowingMovePipeline(pool, kItems, sum);
  // sum of 2 * (i + 1) for i in [0, kItems)
  EXPECT_EQ(sum, int64_t{kItems} * (kItems + 1));
  EXPECT_EQ(ThrowingMoveItem::live.load(), 0);
}

// A move that throws anywhere (returned from the generator or a stage, into or out of a lane)
// stops the run and is rethrown from pipeline(), with every item destroyed and no hang.
TEST(Pipeline, ThrowingMoveStopsTheRun) {
  dispenso::ThreadPool pool(4);
  constexpr int kItems = 200;
  int thrown = 0;
  for (int at = 1; at <= 400; ++at) {
    ThrowingMoveItem::moves.store(0);
    ThrowingMoveItem::throwAt.store(at);
    int64_t sum = 0;
    try {
      runThrowingMovePipeline(pool, kItems, sum);
      EXPECT_EQ(sum, int64_t{kItems} * (kItems + 1)) << "throw at move " << at;
    } catch (const std::runtime_error& e) {
      EXPECT_STREQ(e.what(), "move");
      ++thrown;
    }
    EXPECT_EQ(ThrowingMoveItem::live.load(), 0) << "throw at move " << at;
  }
  EXPECT_GT(thrown, 0);
}
