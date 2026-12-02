/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Mixed workload: one "frame" made of four different kinds of parallel work, run either all at
// once (concurrent) or one after another (sequential). Every other benchmark runs a single kind of
// work on an otherwise idle pool; this one measures how a scheduler composes them.
//
//   pipeline  generate (parallel) -> reduce (serial) -> transform (parallel), kPipeItems items
//   trees     kTrees kd-tree builds (think one per mesh), each by recursive two-way fork
//   graph     layered DAG of kGraphLayers x kGraphWidth nodes; every fourth node runs a
//             parallel_for, the rest run serially
//   nested    parallel_for over kNestedObjects objects of varying size, each a parallel_for
//
// Each library uses its own idiomatic primitive for each part. All kernels are integer hashes, so
// every library's result is checked exactly against a serial reference. Besides wall time, each
// case reports the process CPU time per frame, which exposes schedulers that buy latency by
// spinning.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <dispenso/graph.h>
#include <dispenso/graph_executor.h>
#include <dispenso/parallel_for.h>
#include <dispenso/parallel_invoke.h>
#include <dispenso/pipeline.h>
#include <dispenso/task_set.h>

#include "thread_benchmark_common.h"

#if !defined(BENCHMARK_WITHOUT_TBB)
#include <tbb/flow_graph.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>
#include "tbb_compat.h"
#endif // !BENCHMARK_WITHOUT_TBB

#include <taskflow/taskflow.hpp>
#if TF_VERSION > 300000
#include <taskflow/algorithm/for_each.hpp>
#include <taskflow/algorithm/pipeline.hpp>
#endif // TF_VERSION

namespace {

// Sizes give each part roughly 6-15 ms of single-threaded work (about 35 ms per frame), so a frame
// takes 1-2 ms at 100+ threads: short enough that scheduling overhead counts, long enough for the
// parts to overlap.
constexpr size_t kPipeItems = 256;
constexpr size_t kPipeItemSize = 16384;
// The serial stage reads only the head of each item. Reading the whole buffer would pull every
// cache line another core just wrote and make that stage the frame's critical path.
constexpr size_t kPipeSampleSize = 256;
constexpr size_t kTrees = 8;
constexpr size_t kTreeSize = 1 << 14;
constexpr size_t kTreePoints = kTrees * kTreeSize;
constexpr size_t kTreeLeaf = 512;
constexpr size_t kGraphLayers = 8;
constexpr size_t kGraphWidth = 16;
constexpr size_t kGraphWideSize = 65536;
constexpr size_t kGraphNarrowSize = 16384;
constexpr size_t kNestedObjects = 128;
constexpr size_t kNestedMinSize = 1024;
constexpr size_t kNestedMaxSize = 131072;
constexpr size_t kInnerChunk = 1024;

inline uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// About 3 ns per element.
inline uint64_t sumRange(uint64_t seed, size_t begin, size_t end) {
  uint64_t s = 0;
  for (size_t i = begin; i < end; ++i) {
    s += mix(seed ^ i);
  }
  return s;
}

// ---- Shared state for one frame. Each part writes only its own fields. ----

struct KdPoint {
  uint32_t c[3];
};

struct Frame {
  // Pipeline: one buffer per item, preallocated so no library allocates per item.
  std::vector<std::vector<uint32_t>> pipeBuf;
  std::vector<uint64_t> pipeOut;
  uint64_t pipeReduced = 0;

  // Tree.
  std::vector<KdPoint> treeMaster;
  std::vector<KdPoint> tree;

  // Graph: one value per node, a function of the node and its inputs.
  std::vector<std::atomic<uint64_t>> graphVal;
  std::vector<std::vector<size_t>> graphPreds;

  // Nested.
  std::vector<size_t> nestedSize;
  std::vector<std::atomic<uint64_t>> nestedOut;

  Frame()
      : pipeBuf(kPipeItems, std::vector<uint32_t>(kPipeItemSize)),
        pipeOut(kPipeItems),
        tree(kTreePoints),
        graphVal(kGraphLayers * kGraphWidth),
        graphPreds(kGraphLayers * kGraphWidth),
        nestedSize(kNestedObjects),
        nestedOut(kNestedObjects) {
    treeMaster.resize(kTreePoints);
    for (size_t i = 0; i < kTreePoints; ++i) {
      uint64_t h = mix(i);
      treeMaster[i] = {
          {static_cast<uint32_t>(h), static_cast<uint32_t>(h >> 32), static_cast<uint32_t>(i)}};
    }
    for (size_t layer = 1; layer < kGraphLayers; ++layer) {
      for (size_t w = 0; w < kGraphWidth; ++w) {
        auto& preds = graphPreds[layer * kGraphWidth + w];
        size_t base = (layer - 1) * kGraphWidth;
        preds.push_back(base + w);
        preds.push_back(base + (w + 1) % kGraphWidth);
        if (w % 3 == 0) {
          preds.push_back(base + (w + 5) % kGraphWidth);
        }
      }
    }
    // Sizes spread over [kNestedMinSize, kNestedMaxSize], skewed toward small objects.
    for (size_t i = 0; i < kNestedObjects; ++i) {
      double t = static_cast<double>(mix(i + 1000) % 1000) / 1000.0;
      nestedSize[i] = kNestedMinSize +
          static_cast<size_t>(t * t * t * static_cast<double>(kNestedMaxSize - kNestedMinSize));
    }
  }

  uint64_t checksum() const {
    uint64_t s = pipeReduced;
    for (auto v : pipeOut) {
      s += v;
    }
    for (size_t i = 0; i < tree.size(); i += 61) {
      s += mix(tree[i].c[2] + (static_cast<uint64_t>(i) << 32));
    }
    for (auto& v : graphVal) {
      s += v.load(std::memory_order_relaxed);
    }
    for (auto& v : nestedOut) {
      s += v.load(std::memory_order_relaxed);
    }
    return s;
  }
};

// ---- Kernels shared by every library. ----

void pipeGenerate(Frame& f, size_t item) {
  auto& buf = f.pipeBuf[item];
  for (size_t i = 0; i < kPipeItemSize; ++i) {
    buf[i] = static_cast<uint32_t>(mix((item << 32) | i));
  }
}

// Serial stage. Commutative, since not every library's serial stage keeps item order.
void pipeReduce(Frame& f, size_t item) {
  const auto& buf = f.pipeBuf[item];
  uint64_t s = 0;
  for (size_t i = 0; i < kPipeSampleSize; ++i) {
    s += buf[i];
  }
  f.pipeReduced += s;
}

void pipeTransform(Frame& f, size_t item) {
  const auto& buf = f.pipeBuf[item];
  uint64_t s = 0;
  for (size_t i = 0; i < kPipeItemSize; ++i) {
    s += mix(buf[i] ^ item);
  }
  f.pipeOut[item] = s;
}

// Points of tree t, restored from the master copy.
KdPoint* treeReset(Frame& f, size_t t) {
  std::copy(
      f.treeMaster.begin() + static_cast<std::ptrdiff_t>(t * kTreeSize),
      f.treeMaster.begin() + static_cast<std::ptrdiff_t>((t + 1) * kTreeSize),
      f.tree.begin() + static_cast<std::ptrdiff_t>(t * kTreeSize));
  return f.tree.data() + t * kTreeSize;
}

inline void treePartition(KdPoint* begin, KdPoint* mid, KdPoint* end, int dim) {
  std::nth_element(
      begin, mid, end, [dim](const KdPoint& a, const KdPoint& b) { return a.c[dim] < b.c[dim]; });
}

void treeSerial(KdPoint* begin, KdPoint* end, int depth) {
  size_t n = static_cast<size_t>(end - begin);
  if (n <= kTreeLeaf) {
    return;
  }
  KdPoint* mid = begin + n / 2;
  treePartition(begin, mid, end, depth % 3);
  treeSerial(begin, mid, depth + 1);
  treeSerial(mid + 1, end, depth + 1);
}

bool graphIsWide(size_t node) {
  return node % 4 == 0;
}

uint64_t graphSeed(const Frame& f, size_t node) {
  uint64_t seed = mix(node);
  for (size_t p : f.graphPreds[node]) {
    seed ^= f.graphVal[p].load(std::memory_order_relaxed);
  }
  return seed;
}

void graphNarrow(Frame& f, size_t node) {
  f.graphVal[node].store(
      sumRange(graphSeed(f, node), 0, kGraphNarrowSize), std::memory_order_relaxed);
}

void runSerialFrame(Frame& f) {
  for (size_t i = 0; i < kPipeItems; ++i) {
    pipeGenerate(f, i);
    pipeReduce(f, i);
    pipeTransform(f, i);
  }
  for (size_t t = 0; t < kTrees; ++t) {
    KdPoint* pts = treeReset(f, t);
    treeSerial(pts, pts + kTreeSize, 0);
  }
  for (size_t n = 0; n < f.graphVal.size(); ++n) {
    if (graphIsWide(n)) {
      f.graphVal[n].store(sumRange(graphSeed(f, n), 0, kGraphWideSize), std::memory_order_relaxed);
    } else {
      graphNarrow(f, n);
    }
  }
  for (size_t o = 0; o < kNestedObjects; ++o) {
    f.nestedOut[o].store(sumRange(mix(o), 0, f.nestedSize[o]), std::memory_order_relaxed);
  }
}

void resetFrame(Frame& f) {
  f.pipeReduced = 0;
  for (auto& v : f.graphVal) {
    v.store(0, std::memory_order_relaxed);
  }
  for (auto& v : f.nestedOut) {
    v.store(0, std::memory_order_relaxed);
  }
}

uint64_t referenceChecksum() {
  static const uint64_t sum = [] {
    Frame f;
    runSerialFrame(f);
    return f.checksum();
  }();
  return sum;
}

void check(const Frame& f, const char* who) {
  if (f.checksum() != referenceChecksum()) {
    std::cerr << who << ": result mismatch" << std::endl;
    std::abort();
  }
}

// Process CPU time per frame, in milliseconds (all threads, user + system).
struct CpuMeter {
  double start = 0;
  static double now() {
#if defined(_POSIX_C_SOURCE) || defined(__APPLE__)
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return duration({0, 0}, r.ru_utime) + duration({0, 0}, r.ru_stime);
#else
    return 0;
#endif
  }
  CpuMeter() : start(now()) {}
  void report(benchmark::State& state) const {
    double perFrame = (now() - start) * 1e3 / static_cast<double>(state.iterations());
    state.counters["cpu_ms"] = perFrame;
  }
};

// kConcurrent and kSequential run the whole frame; the others run one part alone, which shows how
// much each part contributes.
enum Mode : int64_t {
  kConcurrent = 0,
  kSequential = 1,
  kPipelineOnly = 2,
  kTreesOnly = 3,
  kGraphOnly = 4,
  kNestedOnly = 5,
};

template <typename Parts>
bool runOnePart(Parts& parts, Mode mode) {
  switch (mode) {
    case kPipelineOnly:
      parts.pipeline();
      return true;
    case kTreesOnly:
      parts.tree();
      return true;
    case kGraphOnly:
      parts.runGraph();
      return true;
    case kNestedOnly:
      parts.nested();
      return true;
    default:
      return false;
  }
}

// ---- dispenso ----

struct DispensoParts {
  Frame& f;
  dispenso::ThreadPool& pool;
  dispenso::Graph graph;
  dispenso::ConcurrentTaskSetExecutor executor;

  DispensoParts(Frame& frame, dispenso::ThreadPool& p) : f(frame), pool(p) {
    std::vector<dispenso::Node*> nodes;
    for (size_t n = 0; n < f.graphVal.size(); ++n) {
      if (graphIsWide(n)) {
        nodes.push_back(&graph.addNode([this, n]() {
          uint64_t seed = graphSeed(f, n);
          dispenso::parallel_for(
              dispenso::makeChunkedRange(size_t{0}, kGraphWideSize, kInnerChunk),
              [this, n, seed](size_t b, size_t e) {
                f.graphVal[n].fetch_add(sumRange(seed, b, e), std::memory_order_relaxed);
              });
        }));
      } else {
        nodes.push_back(&graph.addNode([this, n]() { graphNarrow(f, n); }));
      }
    }
    for (size_t n = 0; n < f.graphVal.size(); ++n) {
      for (size_t p : f.graphPreds[n]) {
        nodes[n]->dependsOn(*nodes[p]);
      }
    }
  }

  void pipeline() {
    std::atomic<size_t> next(0);
    dispenso::pipeline(
        pool,
        dispenso::stage(
            [this, &next]() -> dispenso::OpResult<size_t> {
              size_t i = next.fetch_add(1, std::memory_order_relaxed);
              if (i >= kPipeItems) {
                return {};
              }
              pipeGenerate(f, i);
              return i;
            },
            dispenso::kStageNoLimit),
        dispenso::stage(
            [this](size_t i) {
              pipeReduce(f, i);
              return i;
            },
            1),
        dispenso::stage([this](size_t i) { pipeTransform(f, i); }, dispenso::kStageNoLimit));
  }

  void treeRec(dispenso::ConcurrentTaskSet& ts, KdPoint* begin, KdPoint* end, int depth) {
    size_t n = static_cast<size_t>(end - begin);
    if (n <= kTreeLeaf) {
      return;
    }
    KdPoint* mid = begin + n / 2;
    treePartition(begin, mid, end, depth % 3);
    dispenso::parallel_invoke(
        ts,
        [this, &ts, begin, mid, depth] { treeRec(ts, begin, mid, depth + 1); },
        [this, &ts, mid, end, depth] { treeRec(ts, mid + 1, end, depth + 1); });
  }

  void tree() {
    dispenso::ConcurrentTaskSet ts(pool);
    for (size_t t = 0; t < kTrees; ++t) {
      ts.schedule([this, &ts, t] {
        KdPoint* pts = treeReset(f, t);
        treeRec(ts, pts, pts + kTreeSize, 0);
      });
    }
    ts.wait();
  }

  void runGraph() {
    // Declared only as a friend of the node type, so it is found by argument-dependent lookup.
    setAllNodesIncomplete(graph);
    dispenso::ConcurrentTaskSet ts(pool);
    executor(ts, graph);
  }

  void nested() {
    dispenso::parallel_for(size_t{0}, kNestedObjects, [this](size_t o) {
      uint64_t seed = mix(o);
      dispenso::parallel_for(
          dispenso::makeChunkedRange(size_t{0}, f.nestedSize[o], kInnerChunk),
          [this, o, seed](size_t b, size_t e) {
            f.nestedOut[o].fetch_add(sumRange(seed, b, e), std::memory_order_relaxed);
          });
    });
  }
};

void BM_dispenso(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const auto mode = static_cast<Mode>(state.range(1));
  dispenso::resizeGlobalThreadPool(static_cast<size_t>(numThreads - 1));
  auto& pool = dispenso::globalThreadPool();
  Frame f;
  DispensoParts parts(f, pool);
  CpuMeter cpu;
  for (auto UNUSED_VAR : state) {
    resetFrame(f);
    if (runOnePart(parts, mode)) {
      continue;
    }
    if (mode == kConcurrent) {
      dispenso::TaskSet ts(pool);
      ts.schedule([&] { parts.pipeline(); });
      ts.schedule([&] { parts.tree(); });
      ts.schedule([&] { parts.runGraph(); });
      parts.nested();
      ts.wait();
    } else {
      parts.pipeline();
      parts.tree();
      parts.runGraph();
      parts.nested();
    }
  }
  cpu.report(state);
  if (mode == kConcurrent || mode == kSequential) {
    check(f, "dispenso");
  }
}

// ---- TBB ----

#if !defined(BENCHMARK_WITHOUT_TBB)
struct TbbParts {
  Frame& f;
  tbb::flow::graph g;
  tbb::flow::broadcast_node<tbb::flow::continue_msg> start{g};
  std::vector<std::unique_ptr<tbb::flow::continue_node<tbb::flow::continue_msg>>> nodes;

  explicit TbbParts(Frame& frame) : f(frame) {
    using Node = tbb::flow::continue_node<tbb::flow::continue_msg>;
    for (size_t n = 0; n < f.graphVal.size(); ++n) {
      if (graphIsWide(n)) {
        nodes.push_back(std::make_unique<Node>(g, [this, n](const tbb::flow::continue_msg&) {
          uint64_t seed = graphSeed(f, n);
          tbb::parallel_for(
              tbb::blocked_range<size_t>(0, kGraphWideSize, kInnerChunk),
              [this, n, seed](const tbb::blocked_range<size_t>& r) {
                f.graphVal[n].fetch_add(
                    sumRange(seed, r.begin(), r.end()), std::memory_order_relaxed);
              });
        }));
      } else {
        nodes.push_back(std::make_unique<Node>(
            g, [this, n](const tbb::flow::continue_msg&) { graphNarrow(f, n); }));
      }
    }
    for (size_t n = 0; n < f.graphVal.size(); ++n) {
      if (f.graphPreds[n].empty()) {
        tbb::flow::make_edge(start, *nodes[n]);
      }
      for (size_t p : f.graphPreds[n]) {
        tbb::flow::make_edge(*nodes[p], *nodes[n]);
      }
    }
  }

  void pipeline() {
    size_t next = 0;
    tbb::parallel_pipeline(
        kPipeItems,
        tbb::make_filter<void, size_t>(
            tbb_compat::filter::serial,
            [&next](tbb::flow_control& fc) -> size_t {
              if (next >= kPipeItems) {
                fc.stop();
                return 0;
              }
              return next++;
            }) &
            tbb::make_filter<size_t, size_t>(
                tbb_compat::filter::parallel,
                [this](size_t i) {
                  pipeGenerate(f, i);
                  return i;
                }) &
            tbb::make_filter<size_t, size_t>(
                tbb_compat::filter::serial_out_of_order,
                [this](size_t i) {
                  pipeReduce(f, i);
                  return i;
                }) &
            tbb::make_filter<size_t, void>(
                tbb_compat::filter::parallel, [this](size_t i) { pipeTransform(f, i); }));
  }

  void treeRec(KdPoint* begin, KdPoint* end, int depth) {
    size_t n = static_cast<size_t>(end - begin);
    if (n <= kTreeLeaf) {
      return;
    }
    KdPoint* mid = begin + n / 2;
    treePartition(begin, mid, end, depth % 3);
    tbb::parallel_invoke(
        [this, begin, mid, depth] { treeRec(begin, mid, depth + 1); },
        [this, mid, end, depth] { treeRec(mid + 1, end, depth + 1); });
  }

  void tree() {
    tbb::parallel_for(size_t{0}, kTrees, [this](size_t t) {
      KdPoint* pts = treeReset(f, t);
      treeRec(pts, pts + kTreeSize, 0);
    });
  }

  void runGraph() {
    start.try_put(tbb::flow::continue_msg());
    g.wait_for_all();
  }

  void nested() {
    tbb::parallel_for(size_t{0}, kNestedObjects, [this](size_t o) {
      uint64_t seed = mix(o);
      tbb::parallel_for(
          tbb::blocked_range<size_t>(0, f.nestedSize[o], kInnerChunk),
          [this, o, seed](const tbb::blocked_range<size_t>& r) {
            f.nestedOut[o].fetch_add(sumRange(seed, r.begin(), r.end()), std::memory_order_relaxed);
          });
    });
  }
};

void BM_tbb(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const auto mode = static_cast<Mode>(state.range(1));
  tbb_compat::task_scheduler_init initsched(numThreads);
  Frame f;
  TbbParts parts(f);
  CpuMeter cpu;
  for (auto UNUSED_VAR : state) {
    resetFrame(f);
    if (runOnePart(parts, mode)) {
      continue;
    }
    if (mode == kConcurrent) {
      tbb::task_group tg;
      tg.run([&] { parts.pipeline(); });
      tg.run([&] { parts.tree(); });
      tg.run([&] { parts.runGraph(); });
      parts.nested();
      tg.wait();
    } else {
      parts.pipeline();
      parts.tree();
      parts.runGraph();
      parts.nested();
    }
  }
  cpu.report(state);
  if (mode == kConcurrent || mode == kSequential) {
    check(f, "tbb");
  }
}
#endif // !BENCHMARK_WITHOUT_TBB

// ---- Taskflow ----

#if TF_VERSION > 300000
struct TaskflowParts {
  Frame& f;
  tf::Taskflow pipeFlow;
  tf::Taskflow graphFlow;
  tf::Pipeline<
      tf::Pipe<std::function<void(tf::Pipeflow&)>>,
      tf::Pipe<std::function<void(tf::Pipeflow&)>>,
      tf::Pipe<std::function<void(tf::Pipeflow&)>>,
      tf::Pipe<std::function<void(tf::Pipeflow&)>>>
      pipe;
  // Item carried by each pipeline line from one pipe to the next.
  std::vector<size_t> lineItem;

  static constexpr size_t kLines = 64;

  explicit TaskflowParts(Frame& frame)
      : f(frame),
        pipe(
            kLines,
            tf::Pipe<std::function<void(tf::Pipeflow&)>>{
                tf::PipeType::SERIAL,
                [this](tf::Pipeflow& pf) {
                  if (pf.token() >= kPipeItems) {
                    pf.stop();
                    return;
                  }
                  lineItem[pf.line()] = pf.token();
                }},
            tf::Pipe<std::function<void(tf::Pipeflow&)>>{
                tf::PipeType::PARALLEL,
                [this](tf::Pipeflow& pf) { pipeGenerate(f, lineItem[pf.line()]); }},
            tf::Pipe<std::function<void(tf::Pipeflow&)>>{
                tf::PipeType::SERIAL,
                [this](tf::Pipeflow& pf) { pipeReduce(f, lineItem[pf.line()]); }},
            tf::Pipe<std::function<void(tf::Pipeflow&)>>{
                tf::PipeType::PARALLEL,
                [this](tf::Pipeflow& pf) { pipeTransform(f, lineItem[pf.line()]); }}),
        lineItem(kLines) {
    pipeFlow.composed_of(pipe);

    std::vector<tf::Task> nodes;
    for (size_t n = 0; n < f.graphVal.size(); ++n) {
      if (graphIsWide(n)) {
        nodes.push_back(graphFlow.emplace([this, n](tf::Subflow& sf) {
          uint64_t seed = graphSeed(f, n);
          sf.for_each_index(
              size_t{0}, kGraphWideSize / kInnerChunk, size_t{1}, [this, n, seed](size_t c) {
                f.graphVal[n].fetch_add(
                    sumRange(seed, c * kInnerChunk, (c + 1) * kInnerChunk),
                    std::memory_order_relaxed);
              });
          sf.join();
        }));
      } else {
        nodes.push_back(graphFlow.emplace([this, n]() { graphNarrow(f, n); }));
      }
    }
    for (size_t n = 0; n < f.graphVal.size(); ++n) {
      for (size_t p : f.graphPreds[n]) {
        nodes[p].precede(nodes[n]);
      }
    }
  }

  void treeRec(tf::Subflow& sf, KdPoint* begin, KdPoint* end, int depth) {
    size_t n = static_cast<size_t>(end - begin);
    if (n <= kTreeLeaf) {
      return;
    }
    KdPoint* mid = begin + n / 2;
    treePartition(begin, mid, end, depth % 3);
    sf.emplace([this, begin, mid, depth](tf::Subflow& s) { treeRec(s, begin, mid, depth + 1); });
    sf.emplace([this, mid, end, depth](tf::Subflow& s) { treeRec(s, mid + 1, end, depth + 1); });
    sf.join();
  }

  // Each part is one task of a frame-level Taskflow graph.
  tf::Task addTree(tf::Taskflow& flow) {
    return flow.emplace([this](tf::Subflow& sf) {
      for (size_t t = 0; t < kTrees; ++t) {
        sf.emplace([this, t](tf::Subflow& s) {
          KdPoint* pts = treeReset(f, t);
          treeRec(s, pts, pts + kTreeSize, 0);
        });
      }
      sf.join();
    });
  }

  tf::Task addNested(tf::Taskflow& flow) {
    return flow.emplace([this](tf::Subflow& sf) {
      for (size_t o = 0; o < kNestedObjects; ++o) {
        sf.emplace([this, o](tf::Subflow& inner) {
          uint64_t seed = mix(o);
          size_t chunks = (f.nestedSize[o] + kInnerChunk - 1) / kInnerChunk;
          inner.for_each_index(size_t{0}, chunks, size_t{1}, [this, o, seed](size_t c) {
            size_t e = std::min(f.nestedSize[o], (c + 1) * kInnerChunk);
            f.nestedOut[o].fetch_add(sumRange(seed, c * kInnerChunk, e), std::memory_order_relaxed);
          });
          inner.join();
        });
      }
      sf.join();
    });
  }
};

void BM_taskflow(benchmark::State& state) {
  const int numThreads = static_cast<int>(state.range(0));
  const auto mode = static_cast<Mode>(state.range(1));
  tf::Executor executor(static_cast<size_t>(numThreads));
  Frame f;
  TaskflowParts parts(f);

  // Concurrent: four independent tasks. Sequential: the same tasks chained in the order the other
  // libraries run them.
  tf::Taskflow frame;
  bool all = mode == kConcurrent || mode == kSequential;
  tf::Task pipe, tree, graph, nested;
  if (all || mode == kPipelineOnly) {
    pipe = frame.composed_of(parts.pipeFlow);
  }
  if (all || mode == kTreesOnly) {
    tree = parts.addTree(frame);
  }
  if (all || mode == kGraphOnly) {
    graph = frame.composed_of(parts.graphFlow);
  }
  if (all || mode == kNestedOnly) {
    nested = parts.addNested(frame);
  }
  if (mode == kSequential) {
    pipe.precede(tree);
    tree.precede(graph);
    graph.precede(nested);
  }

  CpuMeter cpu;
  for (auto UNUSED_VAR : state) {
    resetFrame(f);
    parts.pipe.reset();
    executor.run(frame).wait();
  }
  cpu.report(state);
  if (mode == kConcurrent || mode == kSequential) {
    check(f, "taskflow");
  }
}
#endif // TF_VERSION

void BM_serial(benchmark::State& state) {
  Frame f;
  CpuMeter cpu;
  for (auto UNUSED_VAR : state) {
    resetFrame(f);
    runSerialFrame(f);
  }
  cpu.report(state);
  check(f, "serial");
}

void threadsAndModes(benchmark::internal::Benchmark* b) {
  for (int64_t mode : {kConcurrent, kSequential}) {
    for (int t : benchmarkThreadCounts()) {
      b->Args({t, mode});
    }
  }
  b->ArgNames({"threads", "mode"});
}

// One part alone, at a few thread counts.
void threadsAndParts(benchmark::internal::Benchmark* b) {
  for (int64_t mode : {kPipelineOnly, kTreesOnly, kGraphOnly, kNestedOnly}) {
    const auto counts = benchmarkThreadCounts();
    for (int t : {1, 8, counts.back()}) {
      b->Args({t, mode});
    }
  }
  b->ArgNames({"threads", "mode"});
}

} // namespace

BENCHMARK(BM_serial)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_dispenso)->Apply(threadsAndModes)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_dispenso)
    ->Name("BM_dispenso_part")
    ->Apply(threadsAndParts)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);
#if !defined(BENCHMARK_WITHOUT_TBB)
BENCHMARK(BM_tbb)->Apply(threadsAndModes)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_tbb)
    ->Name("BM_tbb_part")
    ->Apply(threadsAndParts)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);
#endif // !BENCHMARK_WITHOUT_TBB
#if TF_VERSION > 300000
BENCHMARK(BM_taskflow)->Apply(threadsAndModes)->UseRealTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_taskflow)
    ->Name("BM_taskflow_part")
    ->Apply(threadsAndParts)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);
#endif // TF_VERSION

BENCHMARK_MAIN();
