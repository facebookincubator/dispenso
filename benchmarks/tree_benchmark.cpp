/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <array>
#include <cmath>
#include <iostream>
#include <random>

#include <dispenso/detail/job_region.h>
#include <dispenso/future.h>
#include <dispenso/parallel_for.h>
#include <dispenso/parallel_invoke.h>

#if !defined(BENCHMARK_WITHOUT_TBB)
#include <tbb/parallel_invoke.h>
#include "tbb_compat.h"
#endif // !BENCHMARK_WITHOUT_TBB

#if !defined(BENCHMARK_WITHOUT_FOLLY)
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/futures/Future.h>
#endif // !BENCHMARK_WITHOUT_FOLLY

#include "thread_benchmark_common.h"

constexpr size_t kSmallSize = 13;
constexpr size_t kMediumSize = 16;
constexpr size_t kLargeSize = 19;

// Note that there are many optimizations that could be made for these tree build routines.  The
// goal was to make these as apples-to-apples as possible.
//
// dispenso is measured with the same programming models on every tree workload, so the published
// results compare models rather than per-workload tricks:
//   - waiting parallel_invoke(f...), which returns once its functors finish, as
//     tbb::parallel_invoke does (BM_*dispenso_invoke*);
//   - parallel_invoke(ConcurrentTaskSet&, f...), which schedules into a task set waited on once
//     at the top;
//   - TaskSet::schedule of one child plus inline recursion into the other, the more flexible
//     model that also suits graphs and irregular recursion;
//   - parallel_for over a serially built frontier (plain and work trees only), restructuring the
//     algorithm rather than expressing the recursion.
// Other dispenso variants end in _reference: kept for development comparisons, never published,
// and skipped by scripts/run_benchmarks.py unless asked for.

uint32_t busyWork(uint32_t seed, size_t iterations) {
  uint32_t h = seed;
  for (size_t i = 0; i < iterations; ++i) {
    h *= 2654435761u;
    h ^= h >> 16;
  }
  return h;
}

struct Node {
  Node* left;
  Node* right;
  uint32_t value;
  uint32_t workResult;

  void setValue(uint32_t unique_bitset, uint32_t modulo) {
    value = 0;
    for (uint32_t i = 0; i < 32; ++i) {
      value += unique_bitset % modulo;
      unique_bitset /= modulo;
    }
  }

  void setValueWithWork(uint32_t unique_bitset, uint32_t modulo, size_t workIters) {
    setValue(unique_bitset, modulo);
    workResult = busyWork(unique_bitset, workIters);
  }
};

// Hands out tree nodes from one array. Threads claim kAllocChunk nodes at a time from the shared
// counter and hand them out locally: one shared fetch_add per node made every library's results
// measure contention on that counter rather than scheduling.
constexpr size_t kAllocChunk = 64;

class Allocator {
 public:
  void reset(size_t depth) {
    // Slack for the partly used chunks of up to 1024 threads.
    nodes_.resize(static_cast<size_t>(std::pow(2, depth)) - 1 + 1024 * kAllocChunk);
    next_.store(0, std::memory_order_release);
    // Unique across Allocators, not just within one: a thread's chunk is keyed by owner and epoch,
    // and each benchmark constructs its Allocator at the same stack address, so a per-object count
    // let a long-lived thread (the main thread, a pool's) match an earlier benchmark's owner and
    // epoch and allocate from its stale chunk: nodes another thread also had, or past the end of a
    // smaller tree's array (BM_folly_tree<13> runs right after BM_serial_tree<19>).
    static std::atomic<uint64_t> lastEpoch{0};
    epoch_.store(lastEpoch.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_release);
  }

  Node* alloc() {
    struct Local {
      const Allocator* owner = nullptr;
      uint64_t epoch = 0;
      size_t next = 0;
      size_t end = 0;
    };
    static thread_local Local local;
    const uint64_t e = epoch_.load(std::memory_order_acquire);
    if (local.owner != this || local.epoch != e || local.next == local.end) {
      local.owner = this;
      local.epoch = e;
      local.next = next_.fetch_add(kAllocChunk, std::memory_order_relaxed);
      local.end = local.next + kAllocChunk;
    }
    return &nodes_[local.next++];
  }

 private:
  std::vector<Node> nodes_;
  std::atomic<uint64_t> epoch_{0};
  // Claimed by every thread, so kept off the lines every alloc reads (128 bytes: lines are
  // prefetched in pairs). As the last member, alignas also pads the class to 128 bytes, so
  // nothing after an Allocator shares the pair either.
  alignas(128) std::atomic<size_t> next_{0};
};

const std::vector<uint32_t>& getModulos() {
  static const std::vector<uint32_t> modulos = []() {
    std::mt19937 mt;
    std::uniform_int_distribution<> dis(2, 55);
    std::vector<uint32_t> m;
    for (size_t i = 0; i < 64; ++i) {
      m.emplace_back(dis(mt));
    }
    return m;
  }();
  return modulos;
}

uint64_t sumTree(Node* root) {
  if (!root) {
    return 0;
  }
  return root->value + sumTree(root->left) + sumTree(root->right);
}

void checkTree(Node* root, uint32_t depth, uint32_t modulo) {
  uint64_t expectedSum = 0;

  uint32_t num = static_cast<uint32_t>(std::pow(2, depth));
  for (uint32_t i = 0; i < num; ++i) {
    auto bitset = i;
    while (bitset) {
      expectedSum += bitset % modulo;
      bitset /= modulo;
    }
  }

  uint64_t actual = sumTree(root);
  if (actual != expectedSum) {
    std::cerr << "Mismatch! " << expectedSum << " vs " << actual << std::endl;
    std::abort();
  }
}

Node* serialTree(Allocator& allocator, uint32_t depth, uint32_t bitset, uint32_t modulo) {
  --depth;
  Node* node = allocator.alloc();
  node->setValue(bitset, modulo);
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return node;
  }
  node->left = serialTree(allocator, depth, (bitset << 1), modulo);
  node->right = serialTree(allocator, depth, (bitset << 1) | 1, modulo);

  return node;
}

template <size_t depth>
void BM_serial_tree(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();

  uint32_t modulo = 0;

  Node* root = nullptr;

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    root = serialTree(alloc, depth, 1, modulo);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }

  checkTree(root, depth, modulo);
}

Node* dispensoTree(Allocator& allocator, uint32_t depth, uint32_t bitset, uint32_t modulo) {
  --depth;
  Node* node = allocator.alloc();
  node->setValue(bitset, modulo);
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return node;
  }

  auto left = dispenso::async(
      [=, &allocator]() { return dispensoTree(allocator, depth, (bitset << 1), modulo); });
  auto right = dispenso::async(
      [=, &allocator]() { return dispensoTree(allocator, depth, (bitset << 1) | 1, modulo); });
  node->left = left.get();
  node->right = right.get();

  return node;
}

// Naive baseline: forks both children with dispenso::async and blocks on each
// child's .get() at every recursion level, which starves the pool (real_time
// dwarfs cpu_time). Kept only as a cautionary "how not to do it" reference --
// not a representative dispenso fork-join result. See the taskset/parallel_invoke
// variants for the real idioms.
template <size_t depth>
void BM_dispenso_tree_naive_reference(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  dispenso::globalThreadPool();

  uint32_t modulo = 0;

  Node* root = nullptr;

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    root = dispensoTree(alloc, depth, 1, modulo);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }

  checkTree(root, depth, modulo);
}

#if !defined(BENCHMARK_WITHOUT_FOLLY)
folly::SemiFuture<folly::Unit> follyTree(
    folly::Executor* exec,
    Node* node,
    Allocator* allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo) {
  --depth;
  node->setValue(bitset, modulo);

  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return folly::Unit{};
  }

  node->left = allocator->alloc();
  node->right = allocator->alloc();

  return folly::via(
             exec,
             [=]() {
               return folly::collectAll(
                          follyTree(exec, node->left, allocator, depth, bitset << 1, modulo),
                          follyTree(exec, node->right, allocator, depth, bitset << 1 | 1, modulo))
                   .unit();
             })
      .semi();
}

template <size_t depth>
void BM_folly_tree(benchmark::State& state) {
  folly::CPUThreadPoolExecutor follyExec{static_cast<size_t>(benchmarkMaxThreads())};
  Allocator alloc;
  alloc.reset(depth);

  uint32_t modulo = 0;

  Node root;

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    follyTree(&follyExec, &root, &alloc, depth, 1, modulo).via(&follyExec).get();
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(&root, depth, modulo);
}
#endif // !BENCHMARK_WITHOUT_FOLLY

void dispensoTaskSetTreeInline(
    dispenso::ConcurrentTaskSet& tasks,
    Node* node,
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo) {
  node->setValue(bitset, modulo);
  --depth;

  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }

  tasks.schedule(
      [&tasks, &allocator, node, depth, bitset, modulo]() {
        node->left = allocator.alloc();
        dispensoTaskSetTreeInline(tasks, node->left, allocator, depth, (bitset << 1), modulo);
      },
      true);
  node->right = allocator.alloc();
  dispensoTaskSetTreeInline(tasks, node->right, allocator, depth, (bitset << 1) | 1, modulo);
}

template <size_t depth>
void BM_dispenso_taskset_tree_inline(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();

  uint32_t modulo = 0;
  Node root;

  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(), dispenso::ParentCascadeCancel::kOff, 2);

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    dispensoTaskSetTreeInline(tasks, &root, alloc, depth, 1, modulo);
    tasks.wait();
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }

  checkTree(&root, depth, modulo);
}

// dispenso::parallel_invoke (binary): one child is scheduled and the other runs inline on the
// calling thread. Completion is joined by tasks.wait() at the top.
void dispensoTaskSetTreeParInvoke(
    dispenso::ConcurrentTaskSet& tasks,
    Node* node,
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo) {
  node->setValue(bitset, modulo);
  --depth;
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }
  dispenso::parallel_invoke(
      tasks,
      [&tasks, &allocator, node, depth, bitset, modulo]() {
        node->left = allocator.alloc();
        dispensoTaskSetTreeParInvoke(tasks, node->left, allocator, depth, (bitset << 1), modulo);
      },
      [&tasks, &allocator, node, depth, bitset, modulo]() {
        node->right = allocator.alloc();
        dispensoTaskSetTreeParInvoke(
            tasks, node->right, allocator, depth, (bitset << 1) | 1, modulo);
      });
}

template <size_t depth>
void BM_dispenso_taskset_tree_parallel_invoke(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();

  uint32_t modulo = 0;
  Node root;

  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(), dispenso::ParentCascadeCancel::kOff, 2);

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    dispensoTaskSetTreeParInvoke(tasks, &root, alloc, depth, 1, modulo);
    tasks.wait();
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }

  checkTree(&root, depth, modulo);
}

#if !defined(BENCHMARK_WITHOUT_TBB)
Node* tbbTree(Allocator& allocator, uint32_t depth, uint32_t bitset, uint32_t modulo) {
  --depth;
  Node* node = allocator.alloc();
  node->setValue(bitset, modulo);
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return node;
  }
  tbb::parallel_invoke(
      [&]() { node->left = tbbTree(allocator, depth, (bitset << 1), modulo); },
      [&]() { node->right = tbbTree(allocator, depth, (bitset << 1) | 1, modulo); });
  return node;
}

template <size_t depth>
void BM_tbb_tree(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node* root = nullptr;
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    root = tbbTree(alloc, depth, 1, modulo);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(root, depth, modulo);
}

Node* tbbTreeWork(
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    size_t workIters) {
  --depth;
  Node* node = allocator.alloc();
  node->setValueWithWork(bitset, modulo, workIters);
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return node;
  }
  tbb::parallel_invoke(
      [&]() { node->left = tbbTreeWork(allocator, depth, (bitset << 1), modulo, workIters); },
      [&]() { node->right = tbbTreeWork(allocator, depth, (bitset << 1) | 1, modulo, workIters); });
  return node;
}

template <size_t depth, size_t workIters>
void BM_tbb_tree_work(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node* root = nullptr;
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    root = tbbTreeWork(alloc, depth, 1, modulo, workIters);
    benchmark::DoNotOptimize(root->workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(root, depth, modulo);
}
#endif // !BENCHMARK_WITHOUT_TBB

// ============================================================================
// Graduated-work tree benchmarks
//
// Same fork-join tree structure, but with tunable per-node work. This reveals
// whether scheduling overhead regressions are visible when nodes do real work.
// ============================================================================

constexpr size_t kLightWork = 100;
constexpr size_t kHeavyWork = 10000;

// Pick the dispenso TaskCost hint that best matches a given per-task work
// budget.  Heavy workloads benefit from locality-aware scheduling; light/medium
// workloads are dominated by submission overhead and prefer the cheaper path.
constexpr dispenso::TaskCost taskCostFor(size_t workIters) {
  return workIters >= kHeavyWork ? dispenso::TaskCost::kHeavy : dispenso::TaskCost::kLightweight;
}

Node* serialTreeWork(
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    size_t workIters) {
  --depth;
  Node* node = allocator.alloc();
  node->setValueWithWork(bitset, modulo, workIters);
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return node;
  }
  node->left = serialTreeWork(allocator, depth, (bitset << 1), modulo, workIters);
  node->right = serialTreeWork(allocator, depth, (bitset << 1) | 1, modulo, workIters);
  return node;
}

template <size_t depth, size_t workIters>
void BM_serial_tree_work(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node* root = nullptr;
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    root = serialTreeWork(alloc, depth, 1, modulo, workIters);
    benchmark::DoNotOptimize(root->workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(root, depth, modulo);
}

// dispenso::parallel_invoke (binary) — fork-join idiom: schedule one sibling,
// run the other inline on the calling thread.
void dispensoTaskSetTreeParInvokeWork(
    dispenso::ConcurrentTaskSet& tasks,
    Node* node,
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    size_t workIters) {
  node->setValueWithWork(bitset, modulo, workIters);
  --depth;
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }
  dispenso::parallel_invoke(
      tasks,
      [&tasks, &allocator, node, depth, bitset, modulo, workIters]() {
        node->left = allocator.alloc();
        dispensoTaskSetTreeParInvokeWork(
            tasks, node->left, allocator, depth, (bitset << 1), modulo, workIters);
      },
      [&tasks, &allocator, node, depth, bitset, modulo, workIters]() {
        node->right = allocator.alloc();
        dispensoTaskSetTreeParInvokeWork(
            tasks, node->right, allocator, depth, (bitset << 1) | 1, modulo, workIters);
      });
}

template <size_t depth, size_t workIters>
void BM_dispenso_taskset_tree_parallel_invoke_work(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node root;
  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(), dispenso::ParentCascadeCancel::kOff, 2, taskCostFor(workIters));
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    dispensoTaskSetTreeParInvokeWork(tasks, &root, alloc, depth, 1, modulo, workIters);
    tasks.wait();
    benchmark::DoNotOptimize(root.workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(&root, depth, modulo);
}

// TaskSet::schedule of the left child plus inline recursion into the right, as in
// dispensoTaskSetTreeInline, with per-node work.
void dispensoTaskSetTreeInlineWork(
    dispenso::ConcurrentTaskSet& tasks,
    Node* node,
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    size_t workIters) {
  node->setValueWithWork(bitset, modulo, workIters);
  --depth;
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }
  tasks.schedule(
      [&tasks, &allocator, node, depth, bitset, modulo, workIters]() {
        node->left = allocator.alloc();
        dispensoTaskSetTreeInlineWork(
            tasks, node->left, allocator, depth, (bitset << 1), modulo, workIters);
      },
      true);
  node->right = allocator.alloc();
  dispensoTaskSetTreeInlineWork(
      tasks, node->right, allocator, depth, (bitset << 1) | 1, modulo, workIters);
}

template <size_t depth, size_t workIters>
void BM_dispenso_taskset_tree_inline_work(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node root;
  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(), dispenso::ParentCascadeCancel::kOff, 2, taskCostFor(workIters));
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    dispensoTaskSetTreeInlineWork(tasks, &root, alloc, depth, 1, modulo, workIters);
    tasks.wait();
    benchmark::DoNotOptimize(root.workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(&root, depth, modulo);
}

void dispensoTaskSetTreeHybridWork(
    dispenso::ConcurrentTaskSet& tasks,
    Node* node,
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    uint32_t serialThreshold,
    size_t workIters) {
  node->setValueWithWork(bitset, modulo, workIters);
  --depth;

  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }

  if (depth <= serialThreshold) {
    node->left = serialTreeWork(allocator, depth, (bitset << 1), modulo, workIters);
    node->right = serialTreeWork(allocator, depth, (bitset << 1) | 1, modulo, workIters);
    return;
  }

  tasks.schedule(
      [&tasks, &allocator, node, depth, bitset, modulo, serialThreshold, workIters]() {
        node->left = allocator.alloc();
        dispensoTaskSetTreeHybridWork(
            tasks, node->left, allocator, depth, (bitset << 1), modulo, serialThreshold, workIters);
      },
      true);
  node->right = allocator.alloc();
  dispensoTaskSetTreeHybridWork(
      tasks, node->right, allocator, depth, (bitset << 1) | 1, modulo, serialThreshold, workIters);
}

template <size_t depth, size_t workIters>
void BM_dispenso_taskset_tree_hybrid_work_reference(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node root;

  auto& pool = dispenso::globalThreadPool();
  dispenso::ConcurrentTaskSet tasks(
      pool, dispenso::ParentCascadeCancel::kOff, 2, taskCostFor(workIters));

  uint32_t serialThreshold = (depth > 10) ? depth - 10 : 0;

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    dispensoTaskSetTreeHybridWork(
        tasks, &root, alloc, depth, 1, modulo, serialThreshold, workIters);
    tasks.wait();
    benchmark::DoNotOptimize(root.workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }

  checkTree(&root, depth, modulo);
}

// ============================================================================
// Parallel-for tree experiment
//
// Serially build the top levels of the tree, collecting frontier nodes into
// a vector.  Then dispenso::parallel_for over those entries, calling
// serialTree (or serialTreeWork) to complete each subtree.  This is the
// optimal scheduling pattern for this workload and establishes a lower bound.
// ============================================================================

struct ParForLeaf {
  Node** dest;
  uint32_t depth;
  uint32_t bitset;
  uint32_t modulo = 0;
};

void collectTreeLeaves(
    Allocator& allocator,
    Node* node,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    uint32_t parallelDepth,
    std::vector<ParForLeaf>& leaves) {
  node->setValue(bitset, modulo);
  --depth;
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }
  if (depth <= parallelDepth) {
    leaves.push_back({&node->left, depth, (bitset << 1), modulo});
    leaves.push_back({&node->right, depth, (bitset << 1) | 1, modulo});
    return;
  }
  node->left = allocator.alloc();
  node->right = allocator.alloc();
  collectTreeLeaves(allocator, node->left, depth, (bitset << 1), modulo, parallelDepth, leaves);
  collectTreeLeaves(
      allocator, node->right, depth, (bitset << 1) | 1, modulo, parallelDepth, leaves);
}

void collectTreeLeavesWork(
    Allocator& allocator,
    Node* node,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    size_t workIters,
    uint32_t parallelDepth,
    std::vector<ParForLeaf>& leaves) {
  node->setValueWithWork(bitset, modulo, workIters);
  --depth;
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }
  if (depth <= parallelDepth) {
    leaves.push_back({&node->left, depth, (bitset << 1), modulo});
    leaves.push_back({&node->right, depth, (bitset << 1) | 1, modulo});
    return;
  }
  node->left = allocator.alloc();
  node->right = allocator.alloc();
  collectTreeLeavesWork(
      allocator, node->left, depth, (bitset << 1), modulo, workIters, parallelDepth, leaves);
  collectTreeLeavesWork(
      allocator, node->right, depth, (bitset << 1) | 1, modulo, workIters, parallelDepth, leaves);
}

template <size_t depth>
void BM_dispenso_parfor_tree(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  dispenso::globalThreadPool();

  uint32_t modulo = 0;
  Node root;

  constexpr uint32_t kSerialLevels = 9;
  constexpr uint32_t parallelDepth = (depth > kSerialLevels) ? depth - kSerialLevels : 0;

  std::vector<ParForLeaf> leaves;
  leaves.reserve(size_t{1} << kSerialLevels);

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    leaves.clear();
    collectTreeLeaves(alloc, &root, depth, 1, modulo, parallelDepth, leaves);
    dispenso::parallel_for(size_t{0}, leaves.size(), [&alloc, &leaves](size_t i) {
      auto& task = leaves[i];
      *task.dest = serialTree(alloc, task.depth, task.bitset, task.modulo);
    });
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }

  checkTree(&root, depth, modulo);
}

template <size_t depth, size_t workIters>
void BM_dispenso_parfor_tree_work(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  dispenso::globalThreadPool();

  uint32_t modulo = 0;
  Node root;

  constexpr uint32_t kSerialLevels = 9;
  constexpr uint32_t parallelDepth = (depth > kSerialLevels) ? depth - kSerialLevels : 0;

  std::vector<ParForLeaf> leaves;
  leaves.reserve(size_t{1} << kSerialLevels);

  size_t m = 0;

  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    leaves.clear();
    collectTreeLeavesWork(alloc, &root, depth, 1, modulo, workIters, parallelDepth, leaves);
    dispenso::parallel_for(size_t{0}, leaves.size(), [&alloc, &leaves, wi = workIters](size_t i) {
      auto& task = leaves[i];
      *task.dest = serialTreeWork(alloc, task.depth, task.bitset, task.modulo, wi);
    });
    benchmark::DoNotOptimize(root.workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }

  checkTree(&root, depth, modulo);
}

// Sizes bracket the overhead-amortization curve: small is scheduling-overhead
// dominated, large is converged. (Medium interpolates and is omitted.)
BENCHMARK_TEMPLATE(BM_serial_tree, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_serial_tree, kLargeSize)->UseRealTime();

#if !defined(BENCHMARK_WITHOUT_FOLLY)
BENCHMARK_TEMPLATE(BM_folly_tree, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_folly_tree, kLargeSize)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_FOLLY

#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK_TEMPLATE(BM_tbb_tree, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_tbb_tree, kLargeSize)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_parallel_invoke, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_parallel_invoke, kLargeSize)->UseRealTime();

BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_inline, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_inline, kLargeSize)->UseRealTime();

// "Outside the box" restructured variant: flatten to a frontier and run one
// parallel_for. A performance ceiling, not the general fork-join idiom.
BENCHMARK_TEMPLATE(BM_dispenso_parfor_tree, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_parfor_tree, kLargeSize)->UseRealTime();

// Cautionary reference: naive async + blocking .get() at every level.
BENCHMARK_TEMPLATE(BM_dispenso_tree_naive_reference, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_tree_naive_reference, kLargeSize)->UseRealTime();

// Graduated-work benchmarks at kMediumSize (depth 16, ~65K nodes). Light and
// heavy work bracket the range where dynamic balancing starts to matter;
// medium interpolates and is omitted.
BENCHMARK_TEMPLATE(BM_serial_tree_work, kMediumSize, kLightWork)->UseRealTime();
BENCHMARK_TEMPLATE(BM_serial_tree_work, kMediumSize, kHeavyWork)->UseRealTime();

#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK_TEMPLATE(BM_tbb_tree_work, kMediumSize, kLightWork)->UseRealTime();
BENCHMARK_TEMPLATE(BM_tbb_tree_work, kMediumSize, kHeavyWork)->UseRealTime();
#endif // !BENCHMARK_WITHOUT_TBB

BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_parallel_invoke_work, kMediumSize, kLightWork)
    ->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_parallel_invoke_work, kMediumSize, kHeavyWork)
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_inline_work, kMediumSize, kLightWork)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_inline_work, kMediumSize, kHeavyWork)->UseRealTime();

// Granularity control: serial cutoff near the leaves.
BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_hybrid_work_reference, kMediumSize, kLightWork)
    ->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_taskset_tree_hybrid_work_reference, kMediumSize, kHeavyWork)
    ->UseRealTime();

// Restructured frontier variant (ceiling; note it degrades under heavy work).
BENCHMARK_TEMPLATE(BM_dispenso_parfor_tree_work, kMediumSize, kLightWork)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_parfor_tree_work, kMediumSize, kHeavyWork)->UseRealTime();

// ============================================================================
// KD-tree-style top-heavy fork-join benchmark.
//
// Real KD-tree partition: at each node, std::nth_element along a cycling
// dimension (x → y → z → x …) finds the median, then recurse on the two
// halves until chunk size <= kKdMinChunk. Total work O(N log N) — heavy at
// the root (full N partition), halving at each level. Counterpoint to piTree
// (leaf-heavy) and representative of real workloads where the root operation
// dominates.
//
// Per iteration, the working buffer is reset from a precomputed master so
// every variant sees identical input. The reset (memcpy of N * sizeof(Point3))
// is included in measured time but is small relative to the partition work.
// ============================================================================

struct KdPoint {
  float x, y, z;
};

DISPENSO_INLINE float kdDim(const KdPoint& p, int dim) {
  return dim == 0 ? p.x : (dim == 1 ? p.y : p.z);
}

constexpr size_t kKdN = 1u << 20; // 1M points
constexpr size_t kKdMinChunk = 1024; // serial below this size

const std::vector<KdPoint>& kdMaster() {
  static const std::vector<KdPoint> v = [] {
    std::vector<KdPoint> tmp(kKdN);
    std::mt19937 rng(0xc0ffeeULL);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& p : tmp) {
      p.x = dist(rng);
      p.y = dist(rng);
      p.z = dist(rng);
    }
    return tmp;
  }();
  return v;
}

DISPENSO_INLINE void kdNodePartition(KdPoint* begin, KdPoint* mid, KdPoint* end, int dim) {
  std::nth_element(begin, mid, end, [dim](const KdPoint& a, const KdPoint& b) {
    return kdDim(a, dim) < kdDim(b, dim);
  });
}

void kdSerial(KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kKdMinChunk) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  kdNodePartition(begin, mid, end, depth % 3);
  kdSerial(begin, mid, depth + 1);
  kdSerial(mid + 1, end, depth + 1);
}

void BM_kdtree_serial(benchmark::State& state) {
  const auto& master = kdMaster();
  std::vector<KdPoint> work(master.size());
  for (auto UNUSED_VAR : state) {
    std::copy(master.begin(), master.end(), work.begin());
    kdSerial(work.data(), work.data() + work.size(), 0);
    benchmark::DoNotOptimize(work.data());
  }
}

#if !defined(BENCHMARK_WITHOUT_TBB)
void kdTbb(KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kKdMinChunk) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  kdNodePartition(begin, mid, end, depth % 3);
  tbb::parallel_invoke(
      [=] { kdTbb(begin, mid, depth + 1); }, [=] { kdTbb(mid + 1, end, depth + 1); });
}

void BM_kdtree_tbb(benchmark::State& state) {
  const auto& master = kdMaster();
  std::vector<KdPoint> work(master.size());
  for (auto UNUSED_VAR : state) {
    std::copy(master.begin(), master.end(), work.begin());
    kdTbb(work.data(), work.data() + work.size(), 0);
    benchmark::DoNotOptimize(work.data());
  }
}
#endif

void kdTaskSetInline(dispenso::ConcurrentTaskSet& ts, KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kKdMinChunk) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  kdNodePartition(begin, mid, end, depth % 3);
  ts.schedule([&ts, begin, mid, depth] { kdTaskSetInline(ts, begin, mid, depth + 1); });
  kdTaskSetInline(ts, mid + 1, end, depth + 1);
}

void BM_kdtree_dispenso_taskset_inline(benchmark::State& state) {
  const auto& master = kdMaster();
  std::vector<KdPoint> work(master.size());
  dispenso::ConcurrentTaskSet ts(dispenso::globalThreadPool());
  for (auto UNUSED_VAR : state) {
    std::copy(master.begin(), master.end(), work.begin());
    kdTaskSetInline(ts, work.data(), work.data() + work.size(), 0);
    ts.wait();
    benchmark::DoNotOptimize(work.data());
  }
}

void kdParallelInvoke(dispenso::ConcurrentTaskSet& ts, KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kKdMinChunk) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  kdNodePartition(begin, mid, end, depth % 3);
  dispenso::parallel_invoke(
      ts,
      [&ts, begin, mid, depth] { kdParallelInvoke(ts, begin, mid, depth + 1); },
      [&ts, mid, end, depth] { kdParallelInvoke(ts, mid + 1, end, depth + 1); });
}

void BM_kdtree_dispenso_parallel_invoke(benchmark::State& state) {
  const auto& master = kdMaster();
  std::vector<KdPoint> work(master.size());
  dispenso::ConcurrentTaskSet ts(dispenso::globalThreadPool());
  for (auto UNUSED_VAR : state) {
    std::copy(master.begin(), master.end(), work.begin());
    kdParallelInvoke(ts, work.data(), work.data() + work.size(), 0);
    ts.wait();
    benchmark::DoNotOptimize(work.data());
  }
}

void kdTaskSetBulk(dispenso::ConcurrentTaskSet& ts, KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kKdMinChunk) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  kdNodePartition(begin, mid, end, depth % 3);
  std::array<std::pair<KdPoint*, KdPoint*>, 2> ranges = {
      std::make_pair(begin, mid), std::make_pair(mid + 1, end)};
  ts.scheduleBulk(2, [&ts, ranges, depth](size_t i) {
    return [&ts, ranges, i, depth]() {
      kdTaskSetBulk(ts, ranges[i].first, ranges[i].second, depth + 1);
    };
  });
}

void BM_kdtree_dispenso_taskset_bulk_reference(benchmark::State& state) {
  const auto& master = kdMaster();
  std::vector<KdPoint> work(master.size());
  dispenso::ConcurrentTaskSet ts(dispenso::globalThreadPool());
  for (auto UNUSED_VAR : state) {
    std::copy(master.begin(), master.end(), work.begin());
    kdTaskSetBulk(ts, work.data(), work.data() + work.size(), 0);
    ts.wait();
    benchmark::DoNotOptimize(work.data());
  }
}

BENCHMARK(BM_kdtree_serial)->UseRealTime();
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_kdtree_tbb)->UseRealTime();
#endif
BENCHMARK(BM_kdtree_dispenso_parallel_invoke)->UseRealTime();
BENCHMARK(BM_kdtree_dispenso_taskset_inline)->UseRealTime();
BENCHMARK(BM_kdtree_dispenso_taskset_bulk_reference)->UseRealTime();

// ============================================================================
// 4-ary tree benchmark (heavy work).
//
// Counterpoint to the binary tree benchmarks: each internal node has 4
// children rather than 2, producing the same total leaf count (4^8 = 65536)
// at half the depth.  The 4-arity is where parallel_invoke's variadic
// atomic-batching is expected to pay off vs. four individual schedule()
// calls or scheduleBulk(4).
// ============================================================================

constexpr size_t k4AryDepth = 8;

DISPENSO_INLINE uint32_t fourAryKernel(uint32_t bitset, size_t workIters) {
  return busyWork(bitset, workIters);
}

uint32_t serialFourAry(uint32_t depth, uint32_t bitset, size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  if (depth == 0) {
    return v;
  }
  --depth;
  uint32_t s = v;
  for (uint32_t i = 0; i < 4; ++i) {
    s += serialFourAry(depth, (bitset << 2) | i, workIters);
  }
  return s;
}

void BM_4ary_serial(benchmark::State& state) {
  uint32_t result = 0;
  for (auto UNUSED_VAR : state) {
    result = serialFourAry(k4AryDepth, 1, kHeavyWork);
    benchmark::DoNotOptimize(result);
  }
}

#if !defined(BENCHMARK_WITHOUT_TBB)
uint32_t tbbFourAry(uint32_t depth, uint32_t bitset, size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  if (depth == 0) {
    return v;
  }
  --depth;
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  tbb::parallel_invoke(
      [&] { s0 = tbbFourAry(depth, (bitset << 2) | 0, workIters); },
      [&] { s1 = tbbFourAry(depth, (bitset << 2) | 1, workIters); },
      [&] { s2 = tbbFourAry(depth, (bitset << 2) | 2, workIters); },
      [&] { s3 = tbbFourAry(depth, (bitset << 2) | 3, workIters); });
  return v + s0 + s1 + s2 + s3;
}

void BM_4ary_tbb(benchmark::State& state) {
  uint32_t result = 0;
  for (auto UNUSED_VAR : state) {
    result = tbbFourAry(k4AryDepth, 1, kHeavyWork);
    benchmark::DoNotOptimize(result);
  }
}
#endif

// dispenso 4-ary via parallel_invoke (variadic).  Each call peels the last
// functor to run inline; the other three siblings are queued via the bulk
// path for atomic batching.  parallel_invoke does NOT wait — completion is
// joined by tasks.wait() at the top of the algorithm.  No aggregation: each
// leaf does its work and feeds the result through DoNotOptimize.
void dispensoFourAryParInvoke(
    dispenso::ConcurrentTaskSet& tasks,
    uint32_t depth,
    uint32_t bitset,
    size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  benchmark::DoNotOptimize(v);
  if (depth == 0) {
    return;
  }
  --depth;
  dispenso::parallel_invoke(
      tasks,
      [&tasks, depth, bitset, workIters]() {
        dispensoFourAryParInvoke(tasks, depth, (bitset << 2) | 0, workIters);
      },
      [&tasks, depth, bitset, workIters]() {
        dispensoFourAryParInvoke(tasks, depth, (bitset << 2) | 1, workIters);
      },
      [&tasks, depth, bitset, workIters]() {
        dispensoFourAryParInvoke(tasks, depth, (bitset << 2) | 2, workIters);
      },
      [&tasks, depth, bitset, workIters]() {
        dispensoFourAryParInvoke(tasks, depth, (bitset << 2) | 3, workIters);
      });
}

void BM_4ary_dispenso_parallel_invoke(benchmark::State& state) {
  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(),
      dispenso::ParentCascadeCancel::kOff,
      2,
      taskCostFor(kHeavyWork));
  for (auto UNUSED_VAR : state) {
    dispensoFourAryParInvoke(tasks, k4AryDepth, 1, kHeavyWork);
    tasks.wait();
  }
}

// dispenso 4-ary via manual schedule()×3 + inline recurse: equivalent of
// the binary "inline" idiom, generalized.  Mirrors what parallel_invoke does
// internally but without the OnceFunction array indirection.
void dispensoFourAryManualInline(
    dispenso::ConcurrentTaskSet& tasks,
    uint32_t depth,
    uint32_t bitset,
    size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  benchmark::DoNotOptimize(v);
  if (depth == 0) {
    return;
  }
  --depth;
  tasks.schedule(
      [&tasks, depth, bitset, workIters]() {
        dispensoFourAryManualInline(tasks, depth, (bitset << 2) | 0, workIters);
      },
      /*skipRecheck=*/true);
  tasks.schedule(
      [&tasks, depth, bitset, workIters]() {
        dispensoFourAryManualInline(tasks, depth, (bitset << 2) | 1, workIters);
      },
      /*skipRecheck=*/true);
  tasks.schedule(
      [&tasks, depth, bitset, workIters]() {
        dispensoFourAryManualInline(tasks, depth, (bitset << 2) | 2, workIters);
      },
      /*skipRecheck=*/true);
  dispensoFourAryManualInline(tasks, depth, (bitset << 2) | 3, workIters);
}

void BM_4ary_dispenso_manual_inline(benchmark::State& state) {
  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(),
      dispenso::ParentCascadeCancel::kOff,
      2,
      taskCostFor(kHeavyWork));
  for (auto UNUSED_VAR : state) {
    dispensoFourAryManualInline(tasks, k4AryDepth, 1, kHeavyWork);
    tasks.wait();
  }
}

// dispenso 4-ary via scheduleBulk(4).  Same workload, but all 4 siblings are
// queued (no inline peel), so the calling thread is idle until tasks.wait().
void dispensoFourAryBulk(
    dispenso::ConcurrentTaskSet& tasks,
    uint32_t depth,
    uint32_t bitset,
    size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  benchmark::DoNotOptimize(v);
  if (depth == 0) {
    return;
  }
  --depth;
  tasks.scheduleBulk(4, [&tasks, depth, bitset, workIters](size_t i) {
    return [&tasks, depth, bitset, workIters, i]() {
      dispensoFourAryBulk(tasks, depth, (bitset << 2) | static_cast<uint32_t>(i), workIters);
    };
  });
}

void BM_4ary_dispenso_bulk_reference(benchmark::State& state) {
  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(),
      dispenso::ParentCascadeCancel::kOff,
      2,
      taskCostFor(kHeavyWork));
  for (auto UNUSED_VAR : state) {
    dispensoFourAryBulk(tasks, k4AryDepth, 1, kHeavyWork);
    tasks.wait();
  }
}

BENCHMARK(BM_4ary_serial)->UseRealTime();
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_4ary_tbb)->UseRealTime();
#endif
BENCHMARK(BM_4ary_dispenso_parallel_invoke)->UseRealTime();
BENCHMARK(BM_4ary_dispenso_manual_inline)->UseRealTime();
BENCHMARK(BM_4ary_dispenso_bulk_reference)->UseRealTime();

// ============================================================================
// 8-ary tree: the 4-ary workload with eight children per node, to check that results on wide
// fan-out generalize beyond four. Depth 5: 37449 nodes, each running fourAryKernel.
// ============================================================================
constexpr uint32_t k8AryDepth = 5;

#if !defined(BENCHMARK_WITHOUT_TBB)
uint32_t tbbEightAry(uint32_t depth, uint32_t bitset, size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  if (depth == 0) {
    return v;
  }
  --depth;
  uint32_t s[8] = {};
  tbb::parallel_invoke(
      [&] { s[0] = tbbEightAry(depth, (bitset << 3) | 0, workIters); },
      [&] { s[1] = tbbEightAry(depth, (bitset << 3) | 1, workIters); },
      [&] { s[2] = tbbEightAry(depth, (bitset << 3) | 2, workIters); },
      [&] { s[3] = tbbEightAry(depth, (bitset << 3) | 3, workIters); },
      [&] { s[4] = tbbEightAry(depth, (bitset << 3) | 4, workIters); },
      [&] { s[5] = tbbEightAry(depth, (bitset << 3) | 5, workIters); },
      [&] { s[6] = tbbEightAry(depth, (bitset << 3) | 6, workIters); },
      [&] { s[7] = tbbEightAry(depth, (bitset << 3) | 7, workIters); });
  return v + s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

void BM_8ary_tbb(benchmark::State& state) {
  uint32_t result = 0;
  for (auto UNUSED_VAR : state) {
    result = tbbEightAry(k8AryDepth, 1, kHeavyWork);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_8ary_tbb)->UseRealTime();
#endif

void dispensoEightAryParInvoke(
    dispenso::ConcurrentTaskSet& tasks,
    uint32_t depth,
    uint32_t bitset,
    size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  benchmark::DoNotOptimize(v);
  if (depth == 0) {
    return;
  }
  --depth;
  auto child = [&tasks, depth, bitset, workIters](uint32_t i) {
    return [&tasks, depth, bitset, workIters, i]() {
      dispensoEightAryParInvoke(tasks, depth, (bitset << 3) | i, workIters);
    };
  };
  dispenso::parallel_invoke(
      tasks, child(0), child(1), child(2), child(3), child(4), child(5), child(6), child(7));
}

void BM_8ary_dispenso_parallel_invoke(benchmark::State& state) {
  dispenso::ConcurrentTaskSet tasks(
      dispenso::globalThreadPool(),
      dispenso::ParentCascadeCancel::kOff,
      2,
      taskCostFor(kHeavyWork));
  for (auto UNUSED_VAR : state) {
    dispensoEightAryParInvoke(tasks, k8AryDepth, 1, kHeavyWork);
    tasks.wait();
  }
}
BENCHMARK(BM_8ary_dispenso_parallel_invoke)->UseRealTime();

// ============================================================================
// Job region with non-blocking spawns (dispenso::detail::jobRegion / jobSpawn), structured like
// the parallel_invoke(ConcurrentTaskSet) builders: children are spawned, the last runs inline,
// and the region (not each level) waits.
//
// Not published (_reference): jobRegion and jobSpawn are internal (detail::). These builders show
// what fire-and-forget spawns with one join at the end are worth against the waiting
// parallel_invoke, which joins at every node (light-work tree on the 112-thread Xeon: 421 vs
// 698 us). They become the public region-and-spawn API's builders when it lands (roadmap, 1.8).
// ============================================================================
void rgTree(Node* node, Allocator& allocator, uint32_t depth, uint32_t bitset, uint32_t modulo) {
  node->setValue(bitset, modulo);
  --depth;
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }
  dispenso::detail::jobSpawn([&allocator, node, depth, bitset, modulo]() {
    node->left = allocator.alloc();
    rgTree(node->left, allocator, depth, (bitset << 1), modulo);
  });
  node->right = allocator.alloc();
  rgTree(node->right, allocator, depth, (bitset << 1) | 1, modulo);
}

template <size_t depth>
void BM_dispenso_rg_tree_reference(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node root;
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    dispenso::detail::jobRegion(
        dispenso::globalThreadPool(), [&]() { rgTree(&root, alloc, depth, 1, modulo); });
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(&root, depth, modulo);
}

void rgTreeWork(
    Node* node,
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    size_t workIters) {
  node->setValueWithWork(bitset, modulo, workIters);
  --depth;
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return;
  }
  dispenso::detail::jobSpawn([&allocator, node, depth, bitset, modulo, workIters]() {
    node->left = allocator.alloc();
    rgTreeWork(node->left, allocator, depth, (bitset << 1), modulo, workIters);
  });
  node->right = allocator.alloc();
  rgTreeWork(node->right, allocator, depth, (bitset << 1) | 1, modulo, workIters);
}

template <size_t depth, size_t workIters>
void BM_dispenso_rg_tree_work_reference(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node root;
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    dispenso::detail::jobRegion(dispenso::globalThreadPool(), [&]() {
      rgTreeWork(&root, alloc, depth, 1, modulo, workIters);
    });
    benchmark::DoNotOptimize(root.workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(&root, depth, modulo);
}

void kdRg(KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kKdMinChunk) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  kdNodePartition(begin, mid, end, depth % 3);
  dispenso::detail::jobSpawn([begin, mid, depth]() { kdRg(begin, mid, depth + 1); });
  kdRg(mid + 1, end, depth + 1);
}

void BM_kdtree_dispenso_rg_reference(benchmark::State& state) {
  const auto& master = kdMaster();
  std::vector<KdPoint> work(master.size());
  for (auto UNUSED_VAR : state) {
    std::copy(master.begin(), master.end(), work.begin());
    dispenso::detail::jobRegion(
        dispenso::globalThreadPool(), [&]() { kdRg(work.data(), work.data() + work.size(), 0); });
    benchmark::DoNotOptimize(work.data());
  }
}

void rgFourAry(uint32_t depth, uint32_t bitset, size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  benchmark::DoNotOptimize(v);
  if (depth == 0) {
    return;
  }
  --depth;
  for (uint32_t i = 0; i < 3; ++i) {
    dispenso::detail::jobSpawn(
        [depth, bitset, workIters, i]() { rgFourAry(depth, (bitset << 2) | i, workIters); });
  }
  rgFourAry(depth, (bitset << 2) | 3, workIters);
}

void BM_4ary_dispenso_rg_reference(benchmark::State& state) {
  for (auto UNUSED_VAR : state) {
    dispenso::detail::jobRegion(
        dispenso::globalThreadPool(), [&]() { rgFourAry(k4AryDepth, 1, kHeavyWork); });
  }
}

BENCHMARK_TEMPLATE(BM_dispenso_rg_tree_reference, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_rg_tree_reference, kLargeSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_rg_tree_work_reference, kMediumSize, kLightWork)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_rg_tree_work_reference, kMediumSize, kHeavyWork)->UseRealTime();
BENCHMARK(BM_kdtree_dispenso_rg_reference)->UseRealTime();
BENCHMARK(BM_4ary_dispenso_rg_reference)->UseRealTime();

void rgEightAry(uint32_t depth, uint32_t bitset, size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  benchmark::DoNotOptimize(v);
  if (depth == 0) {
    return;
  }
  --depth;
  for (uint32_t i = 0; i < 7; ++i) {
    dispenso::detail::jobSpawn(
        [depth, bitset, workIters, i]() { rgEightAry(depth, (bitset << 3) | i, workIters); });
  }
  rgEightAry(depth, (bitset << 3) | 7, workIters);
}

void BM_8ary_dispenso_rg_reference(benchmark::State& state) {
  for (auto UNUSED_VAR : state) {
    dispenso::detail::jobRegion(
        dispenso::globalThreadPool(), [&]() { rgEightAry(k8AryDepth, 1, kHeavyWork); });
  }
}
BENCHMARK(BM_8ary_dispenso_rg_reference)->UseRealTime();

// ============================================================================
// Waiting parallel_invoke (parallel_invoke(f...)): each call returns once its functors finish,
// the same shape as the TBB builders. Runs on the job region; nested calls are scopes.
// ============================================================================
Node* dispensoInvokeTree(Allocator& allocator, uint32_t depth, uint32_t bitset, uint32_t modulo) {
  --depth;
  Node* node = allocator.alloc();
  node->setValue(bitset, modulo);
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return node;
  }
  dispenso::parallel_invoke(
      [&]() { node->left = dispensoInvokeTree(allocator, depth, (bitset << 1), modulo); },
      [&]() { node->right = dispensoInvokeTree(allocator, depth, (bitset << 1) | 1, modulo); });
  return node;
}

template <size_t depth>
void BM_dispenso_invoke_tree(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node* root = nullptr;
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    root = dispensoInvokeTree(alloc, depth, 1, modulo);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(root, depth, modulo);
}

Node* dispensoInvokeTreeWork(
    Allocator& allocator,
    uint32_t depth,
    uint32_t bitset,
    uint32_t modulo,
    size_t workIters) {
  --depth;
  Node* node = allocator.alloc();
  node->setValueWithWork(bitset, modulo, workIters);
  if (!depth) {
    node->left = nullptr;
    node->right = nullptr;
    return node;
  }
  dispenso::parallel_invoke(
      [&]() {
        node->left = dispensoInvokeTreeWork(allocator, depth, (bitset << 1), modulo, workIters);
      },
      [&]() {
        node->right =
            dispensoInvokeTreeWork(allocator, depth, (bitset << 1) | 1, modulo, workIters);
      });
  return node;
}

template <size_t depth, size_t workIters>
void BM_dispenso_invoke_tree_work(benchmark::State& state) {
  Allocator alloc;
  alloc.reset(depth);
  getModulos();
  uint32_t modulo = 0;
  Node* root = nullptr;
  size_t m = 0;
  for (auto UNUSED_VAR : state) {
    alloc.reset(depth);
    modulo = getModulos()[m];
    root = dispensoInvokeTreeWork(alloc, depth, 1, modulo, workIters);
    benchmark::DoNotOptimize(root->workResult);
    m = (m + 1 == getModulos().size()) ? 0 : m + 1;
  }
  checkTree(root, depth, modulo);
}

BENCHMARK_TEMPLATE(BM_dispenso_invoke_tree, kSmallSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_invoke_tree, kLargeSize)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_invoke_tree_work, kMediumSize, kLightWork)->UseRealTime();
BENCHMARK_TEMPLATE(BM_dispenso_invoke_tree_work, kMediumSize, kHeavyWork)->UseRealTime();

void kdInvoke(KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kKdMinChunk) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  kdNodePartition(begin, mid, end, depth % 3);
  dispenso::parallel_invoke(
      [=] { kdInvoke(begin, mid, depth + 1); }, [=] { kdInvoke(mid + 1, end, depth + 1); });
}

void BM_kdtree_dispenso_invoke(benchmark::State& state) {
  const auto& master = kdMaster();
  std::vector<KdPoint> work(master.size());
  for (auto UNUSED_VAR : state) {
    std::copy(master.begin(), master.end(), work.begin());
    kdInvoke(work.data(), work.data() + work.size(), 0);
    benchmark::DoNotOptimize(work.data());
  }
}
BENCHMARK(BM_kdtree_dispenso_invoke)->UseRealTime();

uint32_t dispensoFourAryInvoke(uint32_t depth, uint32_t bitset, size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  if (depth == 0) {
    return v;
  }
  --depth;
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  dispenso::parallel_invoke(
      [&] { s0 = dispensoFourAryInvoke(depth, (bitset << 2) | 0, workIters); },
      [&] { s1 = dispensoFourAryInvoke(depth, (bitset << 2) | 1, workIters); },
      [&] { s2 = dispensoFourAryInvoke(depth, (bitset << 2) | 2, workIters); },
      [&] { s3 = dispensoFourAryInvoke(depth, (bitset << 2) | 3, workIters); });
  return v + s0 + s1 + s2 + s3;
}

void BM_4ary_dispenso_invoke(benchmark::State& state) {
  uint32_t result = 0;
  for (auto UNUSED_VAR : state) {
    result = dispensoFourAryInvoke(k4AryDepth, 1, kHeavyWork);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_4ary_dispenso_invoke)->UseRealTime();

uint32_t dispensoEightAryInvoke(uint32_t depth, uint32_t bitset, size_t workIters) {
  uint32_t v = fourAryKernel(bitset, workIters);
  if (depth == 0) {
    return v;
  }
  --depth;
  uint32_t s[8] = {};
  dispenso::parallel_invoke(
      [&] { s[0] = dispensoEightAryInvoke(depth, (bitset << 3) | 0, workIters); },
      [&] { s[1] = dispensoEightAryInvoke(depth, (bitset << 3) | 1, workIters); },
      [&] { s[2] = dispensoEightAryInvoke(depth, (bitset << 3) | 2, workIters); },
      [&] { s[3] = dispensoEightAryInvoke(depth, (bitset << 3) | 3, workIters); },
      [&] { s[4] = dispensoEightAryInvoke(depth, (bitset << 3) | 4, workIters); },
      [&] { s[5] = dispensoEightAryInvoke(depth, (bitset << 3) | 5, workIters); },
      [&] { s[6] = dispensoEightAryInvoke(depth, (bitset << 3) | 6, workIters); },
      [&] { s[7] = dispensoEightAryInvoke(depth, (bitset << 3) | 7, workIters); });
  return v + s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

void BM_8ary_dispenso_invoke(benchmark::State& state) {
  uint32_t result = 0;
  for (auto UNUSED_VAR : state) {
    result = dispensoEightAryInvoke(k8AryDepth, 1, kHeavyWork);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_8ary_dispenso_invoke)->UseRealTime();

BENCHMARK_MAIN();
