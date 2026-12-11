/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <atomic>
#include <numeric>
#include <random>
#include <vector>

#include <dispenso/graph.h>
#include <dispenso/graph_executor.h>
#include <dispenso/parallel_for.h>
#include <gtest/gtest.h>

TEST(Graph, Simple) {
  // ┌─────────┐     ┌─────────┐     ┌─────────┐
  // │ 0: v+=1 │ ──▶ │ 1: v*=2 │ ──▶ │ 4: v+=p │
  // └─────────┘     └─────────┘     └─────────┘
  //                                   ▲
  // ┌─────────┐     ┌─────────┐       │
  // │ 2: p+=4 │ ──▶ │ 3: p/=2 │ ──────┘
  // └─────────┘     └─────────┘
  float v = 0.f;
  float p = 0.f;
  dispenso::Graph g;

  dispenso::Node& N0 = g.addNode([&v]() { v += 1; });
  dispenso::Node& N1 = g.addNode([&v]() { v *= 2; });
  dispenso::Node& N2 = g.addNode([&p]() { p += 8; });
  dispenso::Node& N3 = g.addNode([&p]() { p /= 2; });
  dispenso::Node& N4 = g.addNode([&p, &v]() { v += p; });

  N4.dependsOn(N1, N3);
  N1.dependsOn(N0);
  N3.dependsOn(N2);

  dispenso::ConcurrentTaskSet concurrentTaskSet(dispenso::globalThreadPool());
  dispenso::ConcurrentTaskSetExecutor concurrentTaskSetExecutor;
  setAllNodesIncomplete(g);
  concurrentTaskSetExecutor(concurrentTaskSet, g);
  EXPECT_EQ(v, 6.f);

  v = 0.f;
  p = 0.f;
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::ParallelForExecutor parallelForExecutor;
  setAllNodesIncomplete(g);
  parallelForExecutor(taskSet, g);
  EXPECT_EQ(v, 6.f);

  dispenso::SingleThreadExecutor singleThreadExecutor;
  v = 0.f;
  p = 0.f;
  setAllNodesIncomplete(g);
  singleThreadExecutor(g);
  EXPECT_EQ(v, 6.f);

  EXPECT_EQ(g.numNodes(), 5);
}
enum class EvalMode : uint8_t { singleThread, parallelFor, concurrentTaskSet, jobRegion };

template <class T>
std::string modeName(const testing::TestParamInfo<typename T::ParamType>& info) {
  static std::string names[4] = {"singleThread", "parallelFor", "concurrentTaskSet", "jobRegion"};
  return names[static_cast<uint8_t>(info.param)];
}

class Executor {
 public:
  Executor()
      : taskSet(dispenso::globalThreadPool()), concurrentTaskSet(dispenso::globalThreadPool()) {}

  template <typename G>
  void operator()(EvalMode mode, const G& graph) {
    if (mode == EvalMode::singleThread) {
      singleThreadExecutor(graph);
    } else if (mode == EvalMode::parallelFor) {
      parallelForExecutor(taskSet, graph);
    } else if (mode == EvalMode::concurrentTaskSet) {
      concurrentTaskSetExecutor(concurrentTaskSet, graph);
    } else if (mode == EvalMode::jobRegion) {
      jobRegionExecutor(dispenso::globalThreadPool(), graph);
    }
  }

 private:
  dispenso::TaskSet taskSet;
  dispenso::ConcurrentTaskSet concurrentTaskSet;
  dispenso::ConcurrentTaskSetExecutor concurrentTaskSetExecutor;
  dispenso::JobRegionExecutor jobRegionExecutor;
  dispenso::SingleThreadExecutor singleThreadExecutor;
  dispenso::ParallelForExecutor parallelForExecutor;
};

struct SingleThreadMode {
  static constexpr EvalMode mode = EvalMode::singleThread;
};
struct ParallelForMode {
  static constexpr EvalMode mode = EvalMode::parallelFor;
};
struct ConcurrentTaskSetMode {
  static constexpr EvalMode mode = EvalMode::concurrentTaskSet;
};
struct JobRegionMode {
  static constexpr EvalMode mode = EvalMode::jobRegion;
};

// gtest allocates fixtures with plain new, which before C++17 ignores over-alignment, and these
// fixtures hold task sets, which are cache-line aligned: allocate them aligned (as ThreadPool does
// for itself).
template <typename T>
struct AlignedNew {
#if DISPENSO_CPLUSPLUS < 201703L
  static void* operator new(size_t sz) {
    return dispenso::detail::alignedMallocOrThrow(sz, alignof(T));
  }
  static void operator delete(void* ptr) {
    dispenso::detail::alignedFree(ptr);
  }
#endif // DISPENSO_CPLUSPLUS
};

class TwoSubgraphs : public testing::TestWithParam<EvalMode>, public AlignedNew<TwoSubgraphs> {
 protected:
  void SetUp() override {
    //
    // ∙----subgraph1---∙ ∙---subgraph2-------∙
    // ¦ ┌────────────┐ ¦ ¦ ┌───────────────┐ ¦   ┌───────────────────┐
    // ¦ │ 0: r[0]+=1 │ ──▶ │ 1: r[1]=r[0]*2│ ──▶ │ 4: r[4]=r[1]+r[3] │
    // ¦ └────────────┘ ¦ ¦ └───────────────┘ ¦   └───────────────────┘
    // ¦                ¦ ¦                   ¦     ▲
    // ¦ ┌────────────┐ ¦ ¦ ┌───────────────┐ ¦     │
    // ¦ │ 2: r[2]+=8 │ ──▶ │ 3: r[3]=r[2]/2│ ──────┘
    // ¦ └────────────┘ ¦ ¦ └───────────────┘ ¦
    // ∙----------------∙ ∙-------------------∙

    EXPECT_EQ(graph_.numSubgraphs(), 1); // graph has subgraph 0 by default
    subgraph1_ = &graph_.addSubgraph();
    subgraph2_ = &graph_.addSubgraph();

    N_[0] = &subgraph1_->addNode([&]() { r_[0] += 1; });
    N_[2] = &subgraph1_->addNode([&]() { r_[2] += 8; });
    N_[1] = &subgraph2_->addNode([&]() { r_[1] += r_[0] * 2; });
    N_[3] = &subgraph2_->addNode([&]() { r_[3] += r_[2] / 2; });
    N_[4] = &graph_.addNode([&]() { r_[4] += r_[1] + r_[3]; });

    N_[4]->dependsOn(*N_[1], *N_[3]);
    N_[1]->dependsOn(*N_[0]);
    N_[3]->dependsOn(*N_[2]);
  }

  void evaluateGraph(const dispenso::Graph& graph) {
    executor_(GetParam(), graph);
  }

  std::array<float, 5> r_;
  std::array<dispenso::Node*, 5> N_;
  dispenso::Graph graph_;
  dispenso::Subgraph* subgraph1_;
  dispenso::Subgraph* subgraph2_;
  Executor executor_;
  dispenso::ForwardPropagator forwardPropagator_;
};
TEST_P(TwoSubgraphs, ReplaceSourceGraph) {
  setAllNodesIncomplete(graph_);
  r_ = {0, 0, 0, 0, 0};
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);
  EXPECT_EQ(graph_.numSubgraphs(), 3);
  EXPECT_EQ(subgraph1_->numNodes(), 2);
  EXPECT_EQ(subgraph2_->numNodes(), 2);

  subgraph1_->clear();
  EXPECT_EQ(subgraph1_->numNodes(), 0);

  N_[0] = &subgraph1_->addNode([&]() { r_[0] += 1; });
  EXPECT_EQ(subgraph1_->numNodes(), 1);
  N_[2] = &subgraph1_->addNode([&]() { r_[2] += 8; });
  EXPECT_EQ(subgraph1_->numNodes(), 2);
  N_[1]->dependsOn(*N_[0]);
  N_[3]->dependsOn(*N_[2]);

  setAllNodesIncomplete(graph_);
  r_ = {0, 0, 0, 0, 0};
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);
}

TEST_P(TwoSubgraphs, ReplaceMiddleGraph) {
  setAllNodesIncomplete(graph_);
  r_ = {0, 0, 0, 0, 0};
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  dispenso::Graph movedGraph(std::move(graph_));
  subgraph2_->clear();

  N_[1] = &subgraph2_->addNode([&]() { r_[1] += r_[0] * 2; });
  N_[3] = &subgraph2_->addNode([&]() { r_[3] += r_[2] / 2; });
  N_[1]->dependsOn(*N_[0]);
  N_[3]->dependsOn(*N_[2]);
  N_[4]->dependsOn(*N_[1], *N_[3]);

  setAllNodesIncomplete(movedGraph);
  r_ = {0, 0, 0, 0, 0};
  evaluateGraph(movedGraph);
  EXPECT_EQ(r_[4], 6.f);
}

TEST_P(TwoSubgraphs, ReplaceBothGraphs) {
  setAllNodesIncomplete(graph_);
  r_ = {0, 0, 0, 0, 0};
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  subgraph2_->clear();
  dispenso::Graph movedGraph = std::move(graph_);
  subgraph1_->clear();

  N_[0] = &subgraph1_->addNode([&]() { r_[0] += 1; });
  N_[2] = &subgraph1_->addNode([&]() { r_[2] += 8; });
  N_[1] = &subgraph2_->addNode([&]() { r_[1] += r_[0] * 2; });
  N_[3] = &subgraph2_->addNode([&]() { r_[3] += r_[2] / 2; });

  N_[4]->dependsOn(*N_[1], *N_[3]);
  N_[1]->dependsOn(*N_[0]);
  N_[3]->dependsOn(*N_[2]);

  setAllNodesIncomplete(movedGraph);
  r_ = {0, 0, 0, 0, 0};
  evaluateGraph(movedGraph);
  EXPECT_EQ(r_[4], 6.f);
}

TEST_P(TwoSubgraphs, PartialEvaluation) {
  setAllNodesIncomplete(graph_);
  r_ = {0, 0, 0, 0, 0};
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  graph_.forEachNode([](const dispenso::Node& node) { EXPECT_FALSE(!node.isCompleted()); });
  N_[1]->setIncomplete();
  r_[1] = r_[4] = 0;
  forwardPropagator_(graph_);
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  N_[2]->setIncomplete();
  r_[2] = r_[3] = r_[4] = 0;
  forwardPropagator_(graph_);
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  N_[1]->setIncomplete();
  N_[3]->setIncomplete();
  r_[1] = r_[3] = r_[4] = 0;
  forwardPropagator_(graph_);
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  N_[4]->setIncomplete();
  r_[4] = 0;
  forwardPropagator_(graph_);
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  N_[2]->setIncomplete();
  N_[0]->setIncomplete();
  r_ = {0, 0, 0, 0, 0};
  forwardPropagator_(graph_);
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  N_[0]->setIncomplete();
  N_[1]->setIncomplete();
  N_[4]->setIncomplete();
  r_[0] = r_[1] = r_[4] = 0;
  forwardPropagator_(graph_);
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);

  N_[2]->setIncomplete();
  N_[3]->setIncomplete();
  N_[4]->setIncomplete();
  r_[2] = r_[3] = r_[4] = 0;
  forwardPropagator_(graph_);
  evaluateGraph(graph_);
  EXPECT_EQ(r_[4], 6.f);
}

INSTANTIATE_TEST_SUITE_P(
    GraphEvaluation,
    TwoSubgraphs,
    testing::Values(
        EvalMode::singleThread,
        EvalMode::parallelFor,
        EvalMode::concurrentTaskSet,
        EvalMode::jobRegion),
    modeName<TwoSubgraphs>);

class BiPropGraphTest : public testing::TestWithParam<EvalMode>,
                        public AlignedNew<BiPropGraphTest> {
 protected:
  void SetUp() override {
    //                                     ┌─────────────────┐
    //                                     │ 5: m5+=m3*m4    │◀─────────────────────┐
    //                                     └─────────────────┘                      │
    //                                       ▲                                      │
    // ┌−−−−−−−−−−−−−−−−Group1 (a,b)−−−−−−−−−│−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−┐ │
    // ╎ ┌─────────┐     ┌───────────┐     ┌─┴───────────────┐     ┌────────────┐ ╎ │
    // ╎ │         │     │  0: a+=1  │     │     3: b+=5     │     │            │ ╎ │
    // ╎ │ 2: a+=3 │     │   b+=5    │     │     m3+=b       │     │ 6: b/=m4   │ ╎ │
    // ╎ │         │ ◁───┤ m0+=a+b   ├───▷ │                 ├───▷ │            │ ╎ │
    // ╎ └─────────┘     └─┬─────────┘     └─────────────────┘     └────────────┘ ╎ │
    // └−−−−−−−−−−−−−−−−−−−│−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−▲−−−−−−−−−−−−┘ │
    //                     └─────────────────┐                       │              │
    //                 ┌−−−−−−−Group2 (c)−−−−▼−−−−−−−−−−−−−−−−−┐     │              │
    //                 ╎ ┌───────────┐     ┌─────────────────┐ ╎   ┌─┴──────────┐   │
    //                 ╎ │  7: c+=5  ├───▷ │   1: c+=m0      │ ╎   │ 4: m4+=3   ├───┘
    //                 ╎ └───────────┘     └─────────────────┘ ╎   └────────────┘
    //                 └−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−┘
    //  Legend:
    //  ──▶ Normal dependency
    //  ──▷ Bidirectional propagation dependency
    //  m4  variable modified only in node 4
    N[0] = &g.addNode([&]() {
      a += 1;
      b += 5;
      m0 += a + b;
    });
    N[1] = &g.addNode([&]() { c += m0; });
    N[2] = &g.addNode([&]() { a += 3; });
    N[3] = &g.addNode([&]() {
      b += 5;
      m3 += b;
    });
    N[4] = &g.addNode([&]() { m4 += 3; });
    N[5] = &g.addNode([&]() { m5 += m3 * m4; });
    N[6] = &g.addNode([&]() { b /= m4; });
    N[7] = &g.addNode([&]() { c += 5; });

    N[5]->dependsOn(*N[3], *N[4]);
    N[1]->dependsOn(*N[0]);
    N[6]->dependsOn(*N[4]);

    N[2]->biPropDependsOn(*N[0]);
    N[3]->biPropDependsOn(*N[0]);
    N[6]->biPropDependsOn(*N[3]);
    N[1]->biPropDependsOn(*N[7]);
  }

  void checkResults() {
    EXPECT_EQ(a, 4.f);
    EXPECT_EQ(b, 10.f / 3.f);
    EXPECT_EQ(c, 11.f);
    EXPECT_EQ(m5, 30.f);
  }

  float a, b, c, m0, m3, m4, m5;
  dispenso::BiPropGraph g;
  std::array<dispenso::BiPropNode*, 8> N;
  Executor executor_;
  dispenso::ForwardPropagator forwardPropagator_;
};

TEST_P(BiPropGraphTest, SimpleEvaluation) {
  a = b = c = m0 = m3 = m4 = m5 = 0.f;
  setAllNodesIncomplete(g);
  executor_(GetParam(), g);
  checkResults();

  a = b = c = m0 = m3 = m4 = m5 = 0.f;
  setAllNodesIncomplete(g);
  executor_(GetParam(), g);
  checkResults();

  N[4]->setIncomplete();
  m5 = m4 = m3 = m0 = a = b = 0.f;
  forwardPropagator_(g);
  executor_(GetParam(), g);
  checkResults();

  N[1]->setIncomplete();
  c = 0.f;
  forwardPropagator_(g);
  executor_(GetParam(), g);
  checkResults();

  N[7]->setIncomplete();
  c = 0.f;
  forwardPropagator_(g);
  executor_(GetParam(), g);
  checkResults();

  N[0]->setIncomplete();
  a = b = c = m0 = m3 = m5 = 0.f;
  forwardPropagator_(g);
  executor_(GetParam(), g);
  checkResults();

  N[5]->setIncomplete();
  m5 = 0.f;
  forwardPropagator_(g);
  executor_(GetParam(), g);
  checkResults();

  N[4]->setIncomplete();
  N[6]->setIncomplete();
  m5 = m4 = m3 = m0 = a = b = 0.f;
  forwardPropagator_(g);
  executor_(GetParam(), g);
  checkResults();
}

INSTANTIATE_TEST_SUITE_P(
    BiPropEvaluation,
    BiPropGraphTest,
    testing::Values(
        EvalMode::singleThread,
        EvalMode::parallelFor,
        EvalMode::concurrentTaskSet,
        EvalMode::jobRegion),
    modeName<BiPropGraphTest>);

template <class T>
class BigTree : public testing::Test, public AlignedNew<BigTree<T>> {
 protected:
  static size_t sizeOfLevel(size_t level) {
    return size_t(1) << (numBits_ - shiftStep_ * level);
  }
  void SetUp() override {
    // the goal of this task is to calculate the sum of the numbers in this array
    for (size_t level = 1; level < numLevels_; ++level) {
      const size_t s = sizeOfLevel(level);
      data_[level].resize(s, size_t(0));
    }

    // zero level data is input data for calcualtion
    data_[0].resize(size_t(1) << numBits_);
    std::iota(data_[0].begin(), data_[0].end(), 0);

    for (size_t level = 1; level < numLevels_; ++level) {
      SubGraphType* subgraph = &g_.addSubgraph();
      subgraphs_[level] = subgraph;
      buildLevel(level);
    }
  }

  void rebuildLevel(size_t level) {
    buildLevel(level);
    if (level == numLevels_ - 1) {
      return;
    }

    const size_t level1 = level + 1;
    const size_t numNodes = size_t(1) << (numBits_ - shiftStep_ * level1);

    for (size_t n = 0; n < numNodes; ++n) {
      if (level1 > 1) {
        for (size_t j = 0; j < numPredecessors_; ++j) {
          const size_t index = (n << shiftStep_) | j;
          subgraphs_[level1]->node(n).dependsOn(subgraphs_[level1 - 1]->node(index));
        }
      }
    }
  }

  void buildLevel(size_t level) {
    SubGraphType* subgraph = subgraphs_[level];

    const size_t numNodes = size_t(1) << (numBits_ - shiftStep_ * level);

    for (size_t n = 0; n < numNodes; ++n) {
      subgraph->addNode([this, level, n]() {
        for (size_t j = 0; j < numPredecessors_; ++j) {
          const size_t index = (n << shiftStep_) | j;
          data_[level][n] += data_[level - 1][index];
        }
      });
      if (level > 1) {
        for (size_t j = 0; j < numPredecessors_; ++j) {
          const size_t index = (n << shiftStep_) | j;
          subgraphs_[level]->node(n).dependsOn(subgraphs_[level - 1]->node(index));
        }
      }
    }
  }
  static constexpr size_t shiftStep_ = 4; // 4
  static constexpr size_t numBits_ = 5 * shiftStep_; // 5 // should be divisible by shiftStep
  static constexpr size_t numPredecessors_ = 1 << shiftStep_;
  static constexpr size_t startShnft_ = shiftStep_;
  static constexpr size_t numLevels_ = numBits_ / shiftStep_ + 1;
  static constexpr size_t level0Size_ = size_t(1) << numBits_;

  using GraphType = std::tuple_element_t<0, T>;
  using SubGraphType = typename GraphType::SubgraphType;
  static constexpr EvalMode mode_ = std::tuple_element_t<1, T>::mode;

  std::array<std::vector<size_t>, numLevels_> data_;
  std::array<SubGraphType*, numLevels_> subgraphs_;
  GraphType g_;
  Executor executor_;
  dispenso::ForwardPropagator forwardPropagator_;
};

using GraphCases = ::testing::Types<
    std::tuple<dispenso::Graph, SingleThreadMode>,
    std::tuple<dispenso::Graph, ParallelForMode>,
    std::tuple<dispenso::Graph, ConcurrentTaskSetMode>,
    std::tuple<dispenso::Graph, JobRegionMode>,
    std::tuple<dispenso::BiPropGraph, SingleThreadMode>,
    std::tuple<dispenso::BiPropGraph, ParallelForMode>,
    std::tuple<dispenso::BiPropGraph, ConcurrentTaskSetMode>,
    std::tuple<dispenso::BiPropGraph, JobRegionMode>>;

TYPED_TEST_SUITE(BigTree, GraphCases, );

TYPED_TEST(BigTree, FullAndPartialEvaluation) {
  size_t result = std::accumulate(this->data_[0].begin(), this->data_[0].end(), size_t(0));

  setAllNodesIncomplete(this->g_);
  this->executor_(this->mode_, this->g_);

  EXPECT_EQ(this->data_[this->numLevels_ - 1][0], result);

  std::random_device dev;
  std::mt19937 rng(dev());
  std::uniform_int_distribution<std::mt19937::result_type> dist(0, this->level0Size_ - 1);
  std::uniform_int_distribution<std::mt19937::result_type> numValuesDist(1, this->level0Size_ / 16);

  const size_t numExperiments = 20;
  for (uint32_t i = 0; i < numExperiments; ++i) {
    const size_t numValues = numValuesDist(rng);

    for (size_t j = 0; j < numValues; ++j) {
      const size_t dataIndex = dist(rng);
      const size_t node1Index = dataIndex >> this->shiftStep_;
      this->data_[0][dataIndex] = dist(rng);
      this->subgraphs_[1]->node(node1Index).setIncomplete();
      // clean up nodes data. We don't touch other nodes' data so that the test fail if we evaluated
      // more than necessary.
      for (size_t level = 1; level < this->numLevels_; ++level) {
        this->data_[level][dataIndex >> (this->shiftStep_ * level)] = 0;
      }
    }

    result = std::accumulate(this->data_[0].begin(), this->data_[0].end(), size_t(0));

    this->forwardPropagator_(this->g_);
    this->executor_(this->mode_, this->g_);
    EXPECT_EQ(this->data_[this->numLevels_ - 1][0], result);
  }
}

TYPED_TEST(BigTree, SubgraphClearAndRebuild) {
  size_t result = std::accumulate(this->data_[0].begin(), this->data_[0].end(), size_t(0));

  setAllNodesIncomplete(this->g_);
  this->executor_(this->mode_, this->g_);
  EXPECT_EQ(this->data_[this->numLevels_ - 1][0], result);

  std::random_device dev;
  std::mt19937 rng(dev());
  std::uniform_int_distribution<std::mt19937::result_type> distLevel(1, this->numLevels_ - 1);

  const size_t numExperiments = 20;
  for (uint32_t i = 0; i < numExperiments; ++i) {
    const size_t level = distLevel(rng);

    this->subgraphs_[level]->clear();
    this->rebuildLevel(level);
    this->forwardPropagator_(this->g_);
    // clean up nodes data.
    for (size_t l = level; l < this->numLevels_; ++l) {
      std::fill(this->data_[l].begin(), this->data_[l].end(), size_t(0));
    }

    this->executor_(this->mode_, this->g_);

    EXPECT_EQ(this->data_[this->numLevels_ - 1][0], result);
  }
}

// Test BiPropNode edge cases to exercise set_union code path
// This happens when two nodes with existing biPropSets are connected
TEST(BiPropNode, SetUnionMerge) {
  dispenso::BiPropGraph g;
  int a = 0, b = 0, c = 0, d = 0;

  // Create two separate biProp chains first
  // Chain 1: N0 <-> N1
  dispenso::BiPropNode& N0 = g.addNode([&]() { a += 1; });
  dispenso::BiPropNode& N1 = g.addNode([&]() { b += a; });
  N1.biPropDependsOn(N0);

  // Chain 2: N2 <-> N3
  dispenso::BiPropNode& N2 = g.addNode([&]() { c += 2; });
  dispenso::BiPropNode& N3 = g.addNode([&]() { d += c; });
  N3.biPropDependsOn(N2);

  // Now connect the two chains - this should trigger set_union
  // because both N1 and N2 already have biPropSets
  N2.biPropDependsOn(N1);

  // Execute and verify
  dispenso::SingleThreadExecutor executor;
  setAllNodesIncomplete(g);
  executor(g);

  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 1);
  EXPECT_EQ(c, 2);
  EXPECT_EQ(d, 2);

  // Verify that marking one node incomplete propagates to all connected nodes
  dispenso::ForwardPropagator forwardPropagator;
  N0.setIncomplete();
  a = b = c = d = 0;
  forwardPropagator(g);
  executor(g);

  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 1);
  EXPECT_EQ(c, 2);
  EXPECT_EQ(d, 2);
}

// Test BiPropNode with node that already has biPropSet connecting to one without
TEST(BiPropNode, ExistingSetToNew) {
  dispenso::BiPropGraph g;
  int a = 0, b = 0, c = 0;

  // Create a biProp chain: N0 <-> N1
  dispenso::BiPropNode& N0 = g.addNode([&]() { a += 1; });
  dispenso::BiPropNode& N1 = g.addNode([&]() { b += a; });
  N1.biPropDependsOn(N0);

  // Create a standalone node N2
  dispenso::BiPropNode& N2 = g.addNode([&]() { c += b; });

  // Connect N2 to the existing chain - N1 has biPropSet, N2 doesn't
  N2.biPropDependsOn(N1);

  // Execute and verify
  dispenso::SingleThreadExecutor executor;
  setAllNodesIncomplete(g);
  executor(g);

  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 1);
  EXPECT_EQ(c, 1);
}

// Test BiPropNode with node without biPropSet connecting to one that has it
TEST(BiPropNode, NewToExistingSet) {
  dispenso::BiPropGraph g;
  int a = 0, b = 0, c = 0;

  // Create a biProp chain: N1 <-> N2
  dispenso::BiPropNode& N1 = g.addNode([&]() { b += 1; });
  dispenso::BiPropNode& N2 = g.addNode([&]() { c += b; });
  N2.biPropDependsOn(N1);

  // Create a standalone node N0
  dispenso::BiPropNode& N0 = g.addNode([&]() { a += 1; });

  // Connect the existing chain to N0 - N1 has biPropSet, N0 doesn't
  N1.biPropDependsOn(N0);

  // Execute and verify
  dispenso::SingleThreadExecutor executor;
  setAllNodesIncomplete(g);
  executor(g);

  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 1);
  EXPECT_EQ(c, 1);
}

// Test Subgraph accessors: numNodes() and node()
TEST(Subgraph, AccessorsBasic) {
  dispenso::Graph g;
  dispenso::Subgraph& subgraph = g.addSubgraph();

  int a = 0, b = 0, c = 0;

  // Add nodes to the subgraph
  dispenso::Node& N0 = subgraph.addNode([&]() { a = 1; });
  dispenso::Node& N1 = subgraph.addNode([&]() { b = 2; });
  dispenso::Node& N2 = subgraph.addNode([&]() { c = 3; });

  // Test numNodes()
  EXPECT_EQ(subgraph.numNodes(), 3u);

  // Test node() accessor (non-const)
  EXPECT_EQ(&subgraph.node(0), &N0);
  EXPECT_EQ(&subgraph.node(1), &N1);
  EXPECT_EQ(&subgraph.node(2), &N2);

  // Test const node() accessor
  const dispenso::Subgraph& constSubgraph = subgraph;
  EXPECT_EQ(&constSubgraph.node(0), &N0);
  EXPECT_EQ(&constSubgraph.node(1), &N1);
  EXPECT_EQ(&constSubgraph.node(2), &N2);

  // Verify nodes work correctly
  N1.dependsOn(N0);
  N2.dependsOn(N1);

  dispenso::SingleThreadExecutor executor;
  setAllNodesIncomplete(g);
  executor(g);

  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 2);
  EXPECT_EQ(c, 3);
}

// Test Subgraph move constructor
TEST(Subgraph, MoveConstructor) {
  dispenso::Graph g;

  // Create a subgraph and add nodes via a function that returns by move
  auto createSubgraphWithNodes = [&g]() -> dispenso::Subgraph& { return g.addSubgraph(); };

  dispenso::Subgraph& subgraph = createSubgraphWithNodes();

  int x = 0;
  subgraph.addNode([&]() { x = 42; });

  EXPECT_EQ(subgraph.numNodes(), 1u);

  // Execute to verify the moved subgraph works
  dispenso::SingleThreadExecutor executor;
  setAllNodesIncomplete(g);
  executor(g);

  EXPECT_EQ(x, 42);
}

// Test Graph-level node() accessors that delegate to subgraph 0
TEST(Graph, NodeAccessors) {
  dispenso::Graph g;

  int a = 0, b = 0;

  // Add nodes directly to the graph (goes to subgraph 0)
  dispenso::Node& N0 = g.addNode([&]() { a = 1; });
  dispenso::Node& N1 = g.addNode([&]() { b = 2; });

  // Test Graph::numNodes()
  EXPECT_EQ(g.numNodes(), 2u);

  // Test non-const node() accessor
  EXPECT_EQ(&g.node(0), &N0);
  EXPECT_EQ(&g.node(1), &N1);

  // Test const node() accessor
  const dispenso::Graph& constGraph = g;
  EXPECT_EQ(&constGraph.node(0), &N0);
  EXPECT_EQ(&constGraph.node(1), &N1);

  // Execute to verify
  dispenso::SingleThreadExecutor executor;
  setAllNodesIncomplete(g);
  executor(g);

  EXPECT_EQ(a, 1);
  EXPECT_EQ(b, 2);
}

// Test Graph::subgraph() accessors
TEST(Graph, SubgraphAccessors) {
  dispenso::Graph g;

  // Graph starts with subgraph 0
  EXPECT_EQ(g.numSubgraphs(), 1u);

  // Add more subgraphs
  dispenso::Subgraph& sg1 = g.addSubgraph();
  dispenso::Subgraph& sg2 = g.addSubgraph();

  EXPECT_EQ(g.numSubgraphs(), 3u);

  // Test non-const subgraph() accessor
  EXPECT_EQ(&g.subgraph(1), &sg1);
  EXPECT_EQ(&g.subgraph(2), &sg2);

  // Test const subgraph() accessor
  const dispenso::Graph& constGraph = g;
  EXPECT_EQ(&constGraph.subgraph(1), &sg1);
  EXPECT_EQ(&constGraph.subgraph(2), &sg2);
}

// Test Graph::clear() method
TEST(Graph, ClearMethod) {
  dispenso::Graph g;

  int x = 0;

  // Add some nodes
  g.addNode([&]() { x += 1; });
  g.addNode([&]() { x += 2; });
  g.addSubgraph();

  EXPECT_EQ(g.numNodes(), 2u);
  EXPECT_EQ(g.numSubgraphs(), 2u);

  // Clear the graph
  g.clear();

  // After clear, graph should have 1 empty subgraph
  EXPECT_EQ(g.numSubgraphs(), 1u);
  EXPECT_EQ(g.numNodes(), 0u);
}

#if defined(__cpp_exceptions)

// Exception safety tests for graph executors.
// Verify that exceptions propagate correctly and that the pool remains usable.

struct GraphTestException : std::runtime_error {
  GraphTestException() : std::runtime_error("graph test exception") {}
};

TEST(GraphExceptionSafety, SingleThreadExecutor) {
  for (int round = 0; round < 10; ++round) {
    dispenso::Graph g;
    int a = 0, b = 0;

    g.addNode([&]() { a = 1; });
    g.addNode([&]() { throw GraphTestException(); });
    g.addNode([&]() { b = 2; });

    dispenso::SingleThreadExecutor executor;
    setAllNodesIncomplete(g);
    EXPECT_THROW(executor(g), GraphTestException);
  }

  // Verify pool is still usable after exceptions
  dispenso::Graph g;
  int result = 0;
  g.addNode([&]() { result = 42; });

  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  dispenso::ConcurrentTaskSetExecutor executor;
  setAllNodesIncomplete(g);
  executor(tasks, g);
  EXPECT_EQ(result, 42);
}

TEST(GraphExceptionSafety, ParallelForExecutor) {
  for (int round = 0; round < 10; ++round) {
    dispenso::Graph g;
    std::atomic<int> count{0};

    // Build a diamond graph:
    //   N0 -> N1 (throws) -> N3
    //   N0 -> N2           -> N3
    dispenso::Node& n0 = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& n1 = g.addNode([&]() { throw GraphTestException(); });
    dispenso::Node& n2 = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& n3 = g.addNode([&]() { count.fetch_add(1); });

    n1.dependsOn(n0);
    n2.dependsOn(n0);
    n3.dependsOn(n1, n2);

    dispenso::TaskSet taskSet(dispenso::globalThreadPool());
    dispenso::ParallelForExecutor executor;
    setAllNodesIncomplete(g);
    EXPECT_THROW(executor(taskSet, g), GraphTestException);
  }

  // Verify pool is still usable
  dispenso::Graph g;
  int result = 0;
  g.addNode([&]() { result = 99; });

  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  dispenso::ParallelForExecutor executor;
  setAllNodesIncomplete(g);
  executor(taskSet, g);
  EXPECT_EQ(result, 99);
}

TEST(GraphExceptionSafety, ConcurrentTaskSetExecutor) {
  for (int round = 0; round < 10; ++round) {
    dispenso::Graph g;
    std::atomic<int> count{0};

    // Build a chain to exercise inline continuation:
    //   N0 -> N1 -> N2 (throws) -> N3
    dispenso::Node& n0 = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& n1 = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& n2 = g.addNode([&]() { throw GraphTestException(); });
    dispenso::Node& n3 = g.addNode([&]() { count.fetch_add(1); });

    n1.dependsOn(n0);
    n2.dependsOn(n1);
    n3.dependsOn(n2);

    dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
    dispenso::ConcurrentTaskSetExecutor executor;
    setAllNodesIncomplete(g);
    EXPECT_THROW(executor(tasks, g), GraphTestException);
  }

  // Verify pool is still usable
  dispenso::Graph g;
  int result = 0;
  g.addNode([&]() { result = 77; });

  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  dispenso::ConcurrentTaskSetExecutor executor;
  setAllNodesIncomplete(g);
  executor(tasks, g);
  EXPECT_EQ(result, 77);
}

TEST(GraphExceptionSafety, ConcurrentTaskSetExecutor_InlineContinuation) {
  // Specifically test the inline continuation path in evaluateNodeConcurrently.
  // Build a wide fan-out followed by a chain, so some nodes run inline.
  for (int round = 0; round < 10; ++round) {
    dispenso::Graph g;
    std::atomic<int> count{0};

    // Fan-out: root -> {A, B, C, D}
    // Chain from A: A -> E -> F (throws)
    dispenso::Node& root = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& nA = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& nB = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& nC = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& nD = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& nE = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& nF = g.addNode([&]() { throw GraphTestException(); });

    nA.dependsOn(root);
    nB.dependsOn(root);
    nC.dependsOn(root);
    nD.dependsOn(root);
    nE.dependsOn(nA);
    nF.dependsOn(nE);

    dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
    dispenso::ConcurrentTaskSetExecutor executor;
    setAllNodesIncomplete(g);
    EXPECT_THROW(executor(tasks, g), GraphTestException);
  }

  // Verify pool is still usable
  dispenso::Graph g;
  int result = 0;
  g.addNode([&]() { result = 55; });

  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  dispenso::ConcurrentTaskSetExecutor executor;
  setAllNodesIncomplete(g);
  executor(tasks, g);
  EXPECT_EQ(result, 55);
}

TEST(GraphExceptionSafety, ConcurrentTaskSetExecutor_DeepGraphException) {
  // Build a "staircase" graph that would cause deep recursion in
  // evaluateNodeConcurrently without the depth guard. Each fork node has
  // 2 ready dependents: a leaf (followed inline by while loop) and the next
  // fork (scheduled, potentially inlined by CTS → recursion).
  //
  //   fork0 → leaf0
  //   fork0 → fork1 → leaf1
  //            fork1 → fork2 → leaf2
  //                     fork2 → fork3 ...
  //
  // With depth 2000 and no depth guard, CTS inline execution would create
  // ~2000 recursive stack frames — enough to overflow worker thread stacks.
  // The depth guard caps recursion by using ForceQueuingTag beyond the limit.
  constexpr int kDepth = 2000;

  for (int round = 0; round < 5; ++round) {
    dispenso::Graph g;
    std::atomic<int> executed{0};
    const int throwAt = kDepth / 2;

    // Create fork and leaf nodes
    std::vector<dispenso::Node*> forks(kDepth);
    std::vector<dispenso::Node*> leaves(kDepth);

    for (int i = 0; i < kDepth; ++i) {
      if (i == throwAt) {
        forks[i] = &g.addNode([&]() {
          executed.fetch_add(1, std::memory_order_relaxed);
          throw GraphTestException();
        });
      } else {
        forks[i] = &g.addNode([&]() { executed.fetch_add(1, std::memory_order_relaxed); });
      }
      leaves[i] = &g.addNode([&]() { executed.fetch_add(1, std::memory_order_relaxed); });
    }

    // Wire up: each fork depends on the previous fork
    // Each leaf depends on its fork
    // Add leaf dependency FIRST so it becomes the inline continuation,
    // and next fork becomes the "scheduled" dependent.
    for (int i = 0; i < kDepth; ++i) {
      leaves[i]->dependsOn(*forks[i]);
      if (i + 1 < kDepth) {
        forks[i + 1]->dependsOn(*forks[i]);
      }
    }

    dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
    dispenso::ConcurrentTaskSetExecutor executor;
    setAllNodesIncomplete(g);
    EXPECT_THROW(executor(tasks, g), GraphTestException);
  }

  // Verify pool is still usable
  dispenso::Graph g;
  int result = 0;
  g.addNode([&]() { result = 123; });

  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  dispenso::ConcurrentTaskSetExecutor executor;
  setAllNodesIncomplete(g);
  executor(tasks, g);
  EXPECT_EQ(result, 123);
}

// A functor too large for the small-buffer pools (so its storage comes straight from
// alignedMalloc and LSan sees a leak) whose copy constructor can be made to throw.
struct ThrowingCopyFunctor {
  static bool& throwOnCopy() {
    static bool b = false;
    return b;
  }
  explicit ThrowingCopyFunctor(int* out) : out_(out) {}
  ThrowingCopyFunctor(const ThrowingCopyFunctor& other) : out_(other.out_) {
    if (throwOnCopy()) {
      throw GraphTestException();
    }
  }
  void operator()() {
    *out_ += 1 + payload_[0];
  }
  int* out_;
  char payload_[1024] = {};
};

TEST(GraphExceptionSafety, AddNodeWithThrowingFunctorCopy) {
  for (int round = 0; round < 2; ++round) {
    dispenso::Graph g;
    int result = 0;
    ThrowingCopyFunctor f(&result);
    g.addNode(f);

    ThrowingCopyFunctor::throwOnCopy() = true;
    EXPECT_THROW(g.addNode(f), GraphTestException);
    ThrowingCopyFunctor::throwOnCopy() = false;
    EXPECT_EQ(g.numNodes(), 1u);

    g.addNode(f);
    EXPECT_EQ(g.numNodes(), 2u);
    dispenso::SingleThreadExecutor executor;
    setAllNodesIncomplete(g);
    executor(g);
    EXPECT_EQ(result, 2);
  }
}

#endif // __cpp_exceptions

// Non-exception deep graph test — verifies depth guard prevents stack overflow
// and all nodes execute correctly.
TEST(GraphDepthGuard, ConcurrentTaskSetExecutor_DeepGraph) {
  constexpr int kDepth = 2000;

  dispenso::Graph g;
  std::atomic<int> executed{0};

  std::vector<dispenso::Node*> forks(kDepth);
  std::vector<dispenso::Node*> leaves(kDepth);

  for (int i = 0; i < kDepth; ++i) {
    forks[i] = &g.addNode([&]() { executed.fetch_add(1, std::memory_order_relaxed); });
    leaves[i] = &g.addNode([&]() { executed.fetch_add(1, std::memory_order_relaxed); });
  }

  for (int i = 0; i < kDepth; ++i) {
    leaves[i]->dependsOn(*forks[i]);
    if (i + 1 < kDepth) {
      forks[i + 1]->dependsOn(*forks[i]);
    }
  }

  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  dispenso::ConcurrentTaskSetExecutor executor;
  setAllNodesIncomplete(g);
  executor(tasks, g);

  // All 2*kDepth nodes must have executed
  EXPECT_EQ(executed.load(), 2 * kDepth);
}

TEST(GraphJobRegionExecutor, Simple) {
  float v = 0.f;
  float p = 0.f;
  dispenso::Graph g;
  dispenso::Node& N0 = g.addNode([&v]() { v += 1; });
  dispenso::Node& N1 = g.addNode([&v]() { v *= 2; });
  dispenso::Node& N2 = g.addNode([&p]() { p += 8; });
  dispenso::Node& N3 = g.addNode([&p]() { p /= 2; });
  dispenso::Node& N4 = g.addNode([&p, &v]() { v += p; });
  N4.dependsOn(N1, N3);
  N1.dependsOn(N0);
  N3.dependsOn(N2);

  dispenso::JobRegionExecutor executor;
  for (int i = 0; i < 10; ++i) {
    v = 0.f;
    p = 0.f;
    setAllNodesIncomplete(g);
    executor(dispenso::globalThreadPool(), g);
    EXPECT_EQ(v, 6.f);
  }
}

TEST(GraphJobRegionExecutor, WideFanOutFanIn) {
  constexpr int kWidth = 1000;
  dispenso::Graph g;
  std::atomic<int> count{0};
  int total = 0;
  dispenso::Node& root = g.addNode([&]() { count.store(0); });
  dispenso::Node& sink = g.addNode([&]() { total = count.load(); });
  for (int i = 0; i < kWidth; ++i) {
    dispenso::Node& n = g.addNode([&]() { count.fetch_add(1, std::memory_order_relaxed); });
    n.dependsOn(root);
    sink.dependsOn(n);
  }
  dispenso::JobRegionExecutor executor;
  setAllNodesIncomplete(g);
  executor(dispenso::globalThreadPool(), g);
  EXPECT_EQ(total, kWidth);
}

TEST(GraphJobRegionExecutor, DeepGraph) {
  constexpr int kDepth = 2000;
  dispenso::Graph g;
  std::atomic<int> executed{0};
  std::vector<dispenso::Node*> forks(kDepth);
  std::vector<dispenso::Node*> leaves(kDepth);
  for (int i = 0; i < kDepth; ++i) {
    forks[i] = &g.addNode([&]() { executed.fetch_add(1, std::memory_order_relaxed); });
    leaves[i] = &g.addNode([&]() { executed.fetch_add(1, std::memory_order_relaxed); });
  }
  for (int i = 0; i < kDepth; ++i) {
    leaves[i]->dependsOn(*forks[i]);
    if (i + 1 < kDepth) {
      forks[i + 1]->dependsOn(*forks[i]);
    }
  }
  dispenso::JobRegionExecutor executor;
  setAllNodesIncomplete(g);
  executor(dispenso::globalThreadPool(), g);
  EXPECT_EQ(executed.load(), 2 * kDepth);
}

#if defined(__cpp_exceptions)
TEST(GraphJobRegionExecutor, ExceptionPropagates) {
  for (int round = 0; round < 10; ++round) {
    dispenso::Graph g;
    std::atomic<int> count{0};
    dispenso::Node& n0 = g.addNode([&]() { count.fetch_add(1); });
    dispenso::Node& n1 = g.addNode([&]() { throw GraphTestException(); });
    dispenso::Node& n2 = g.addNode([&]() { count.fetch_add(1); });
    n1.dependsOn(n0);
    n2.dependsOn(n1);
    dispenso::JobRegionExecutor executor;
    setAllNodesIncomplete(g);
    EXPECT_THROW(executor(dispenso::globalThreadPool(), g), GraphTestException);
  }
  dispenso::Graph g;
  int result = 0;
  g.addNode([&]() { result = 77; });
  dispenso::JobRegionExecutor executor;
  setAllNodesIncomplete(g);
  executor(dispenso::globalThreadPool(), g);
  EXPECT_EQ(result, 77);
}
#endif // __cpp_exceptions

// A graph with many start nodes (a tree evaluated from its leaves, as graph_benchmark's big tree):
// every node runs exactly once, and a dependent of them all runs after them, whether the executor
// waits or the caller does.
TEST(GraphConcurrentTaskSetExecutor, ManyStartNodes) {
  static constexpr size_t kLeaves = 20000;
  dispenso::Graph g;
  std::vector<std::atomic<int>> runs(kLeaves);
  std::atomic<int> sinkSawAll{0};
  dispenso::Node& sink = g.addNode([&]() {
    int all = 1;
    for (auto& r : runs) {
      all &= r.load(std::memory_order_relaxed) > 0;
    }
    sinkSawAll.fetch_add(all);
  });
  for (size_t i = 0; i < kLeaves; ++i) {
    dispenso::Node& leaf = g.addNode([&runs, i]() { runs[i].fetch_add(1); });
    sink.dependsOn(leaf);
  }
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  dispenso::ConcurrentTaskSetExecutor executor;
  for (int round = 0; round < 10; ++round) {
    for (auto& r : runs) {
      r.store(0);
    }
    sinkSawAll.store(0);
    setAllNodesIncomplete(g);
    const bool executorWaits = round % 2 == 0;
    executor(tasks, g, executorWaits);
    if (!executorWaits) {
      tasks.wait();
    }
    for (auto& r : runs) {
      ASSERT_EQ(r.load(), 1);
    }
    EXPECT_EQ(sinkSawAll.load(), 1);
  }
}

#if defined(__cpp_exceptions)
TEST(GraphExceptionSafety, ConcurrentTaskSetExecutor_ManyStartNodes) {
  static constexpr size_t kLeaves = 20000;
  dispenso::Graph g;
  std::atomic<int> count{0};
  for (size_t i = 0; i < kLeaves; ++i) {
    g.addNode([&count, i]() {
      if (i == kLeaves / 3) {
        throw GraphTestException();
      }
      count.fetch_add(1);
    });
  }
  dispenso::ConcurrentTaskSetExecutor executor;
  for (int round = 0; round < 5; ++round) {
    dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
    setAllNodesIncomplete(g);
    EXPECT_THROW(executor(tasks, g), GraphTestException);
  }
  // The executor and pool are still usable.
  dispenso::Graph ok;
  int result = 0;
  ok.addNode([&]() { result = 5; });
  dispenso::ConcurrentTaskSet tasks(dispenso::globalThreadPool());
  setAllNodesIncomplete(ok);
  executor(tasks, ok);
  EXPECT_EQ(result, 5);
}
#endif // __cpp_exceptions

// Nodes that run parallel_for inside: the loop's fork-join job runs while the region is open, and
// its join must not wait inside the region that is waiting on it.
TEST(GraphJobRegionExecutor, NodesWithNestedParallelFor) {
  constexpr int kNodes = 64;
  static constexpr size_t kInner = 4096;
  dispenso::Graph g;
  std::vector<std::atomic<size_t>> sums(kNodes);
  dispenso::Node& root = g.addNode([]() {});
  for (int i = 0; i < kNodes; ++i) {
    dispenso::Node& n = g.addNode([&sums, i]() {
      dispenso::parallel_for(size_t{0}, kInner, [&sums, i](size_t j) {
        sums[i].fetch_add(j, std::memory_order_relaxed);
      });
    });
    n.dependsOn(root);
  }
  dispenso::JobRegionExecutor executor;
  for (int round = 0; round < 20; ++round) {
    for (auto& s : sums) {
      s.store(0);
    }
    setAllNodesIncomplete(g);
    executor(dispenso::globalThreadPool(), g);
    for (auto& s : sums) {
      EXPECT_EQ(s.load(), kInner * (kInner - 1) / 2);
    }
  }
}

// Joining two existing bidirectional sets merges them for every member: a graph built in an order
// that merges sets must propagate exactly as one built node by node.
TEST(BiPropGraph, MergingTwoSetsJoinsEveryMember) {
  for (bool mergeOrder : {false, true}) {
    int ran[4] = {0, 0, 0, 0};
    dispenso::BiPropGraph g;
    auto& n0 = g.addNode([&ran]() { ++ran[0]; });
    auto& n1 = g.addNode([&ran]() { ++ran[1]; });
    auto& n2 = g.addNode([&ran]() { ++ran[2]; });
    auto& n3 = g.addNode([&ran]() { ++ran[3]; });
    if (mergeOrder) {
      n1.biPropDependsOn(n0); // {n0, n1}
      n3.biPropDependsOn(n2); // {n2, n3}
      n2.biPropDependsOn(n0); // merges the two
    } else {
      n1.biPropDependsOn(n0);
      n2.biPropDependsOn(n0);
      n3.biPropDependsOn(n2);
    }
    EXPECT_TRUE(n0.isSameSet(n1)) << "merge order " << mergeOrder;
    EXPECT_TRUE(n1.isSameSet(n2)) << "merge order " << mergeOrder;
    EXPECT_TRUE(n1.isSameSet(n3)) << "merge order " << mergeOrder;

    dispenso::SingleThreadExecutor exec;
    exec(g);
    for (int& r : ran) {
      r = 0;
    }
    n1.setIncomplete();
    dispenso::ForwardPropagator propagate;
    propagate(g);
    exec(g);
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(ran[i], 1) << "node " << i << ", merge order " << mergeOrder;
    }
  }
}
