/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/graph_executor.h>

#include <algorithm>

namespace dispenso {

template <typename G>
void SingleThreadExecutor::operator()(const G& graph) {
  using NodeType = typename G::NodeType;
  nodesToExecute_.clear();
  nodesToExecuteNext_.clear();

  // Count total nodes to estimate capacity needs
  size_t nodeCount = 0;
  graph.forEachNode([&](const NodeType& node) {
    ++nodeCount;
    if (hasNoIncompletePredecessors(node)) {
      nodesToExecute_.emplace_back(&node);
    }
  });

  // Reserve capacity to avoid reallocations during execution
  // Use a fraction of total nodes as estimate for max wave size
  size_t estimatedWaveSize = std::max(nodesToExecute_.size(), nodeCount / 4);
  nodesToExecute_.reserve(estimatedWaveSize);
  nodesToExecuteNext_.reserve(estimatedWaveSize);

  while (!nodesToExecute_.empty()) {
    for (const Node* n : nodesToExecute_) {
      const NodeType* node = static_cast<const NodeType*>(n);
      node->run();
      node->forEachDependent([&](const Node& d) {
        if (decNumIncompletePredecessors(
                static_cast<const NodeType&>(d), std::memory_order_relaxed)) {
          nodesToExecuteNext_.emplace_back(static_cast<const NodeType*>(&d));
        }
      });
    }
    nodesToExecute_.swap(nodesToExecuteNext_);
    nodesToExecuteNext_.clear();
  }
}

template <typename TaskSetT, typename G>
void ParallelForExecutor::operator()(TaskSetT& taskSet, const G& graph) {
  using NodeType = typename G::NodeType;
  nodesToExecute_.clear();
  nodesToExecuteNext_.clear();

  // Count total nodes to estimate capacity needs
  size_t nodeCount = 0;
  graph.forEachNode([&](const NodeType& node) {
    ++nodeCount;
    if (hasNoIncompletePredecessors(node)) {
      nodesToExecute_.emplace_back(&node);
    }
  });

  // Reserve capacity to avoid reallocations during execution
  size_t estimatedWaveSize = std::max(nodesToExecute_.size(), nodeCount / 4);
  nodesToExecute_.reserve(estimatedWaveSize);
  nodesToExecuteNext_.reserve(estimatedWaveSize);

  while (!nodesToExecute_.empty()) {
    // Use stateful parallel_for: each thread collects ready nodes locally
    dispenso::parallel_for(
        taskSet,
        threadStates_,
        []() { return ThreadLocalCollector{}; },
        size_t(0),
        nodesToExecute_.size(),
        [this](ThreadLocalCollector& collector, size_t i) {
          const NodeType* node = static_cast<const NodeType*>(nodesToExecute_[i]);
          {
            // A node is a unit of work of its own, not a slice of this wave's loop: let a
            // parallel_for inside it fan out across the pool rather than run inline as
            // parallel_for's recursion rule would have it. A deep or narrow graph has
            // waves of a few heavy nodes, which otherwise run serially.
            detail::ParForRecursionSuspend suspend(
                detail::PerPoolPerThreadInfo::parForRecursionLevel());
            node->run();
          }

          node->forEachDependent([&](const Node& d) {
            // Relaxed ordering is safe here because the parallel_for wave barrier
            // provides a happens-before relationship, and nodesToExecute_.swap()
            // between waves ensures visibility of all side effects from prior waves.
            if (decNumIncompletePredecessors(
                    static_cast<const NodeType&>(d), std::memory_order_relaxed)) {
              collector.readyNodes.push_back(static_cast<const NodeType*>(&d));
            }
          });
        });

    // Merge thread-local collections into next wave
    for (auto& collector : threadStates_) {
      if (!collector.readyNodes.empty()) {
        nodesToExecuteNext_.insert(
            nodesToExecuteNext_.end(), collector.readyNodes.begin(), collector.readyNodes.end());
        collector.readyNodes.clear();
      }
    }

    nodesToExecute_.swap(nodesToExecuteNext_);
    nodesToExecuteNext_.clear();
  }
}

template <typename G>
void ConcurrentTaskSetExecutor::operator()(
    dispenso::ConcurrentTaskSet& tasks,
    const G& graph,
    bool wait,
    float poolRecursiveLoadFactor) {
  using NodeType = typename G::NodeType;
  startNodes_.clear();

  graph.forEachNode([&](const NodeType& node) {
    if (hasNoIncompletePredecessors(node)) {
      startNodes_.emplace_back(&node);
    }
  });

  // Many start nodes (a tree evaluated from its leaves): one task for the whole range, which pool
  // threads split in halves through their work-stealing deques (see evaluateStartRange), instead
  // of a task per node through the pool's queue. The range refers to startNodes_, which the next
  // call reuses, so only when we wait for the graph here.
  const size_t n = startNodes_.size();
  const size_t threads = static_cast<size_t>(std::max<ssize_t>(1, tasks.numPoolThreads()));
  const size_t grain = std::min<size_t>(64, std::max<size_t>(1, n / (8 * threads)));
  if (wait && n > 2 * grain) {
    const Node* const* nodes = startNodes_.data();
    tasks.schedule(
        [&tasks, nodes, n, grain, poolRecursiveLoadFactor]() {
          evaluateStartRange<NodeType>(tasks, nodes, 0, n, grain, poolRecursiveLoadFactor);
        },
        false,
        poolRecursiveLoadFactor);
    tasks.wait();
    return;
  }
  for (const Node* sn : startNodes_) {
    const NodeType* node = static_cast<const NodeType*>(sn);
    tasks.schedule(
        [&tasks, node, poolRecursiveLoadFactor]() {
          evaluateNodeConcurrently(tasks, node, poolRecursiveLoadFactor);
        },
        false,
        poolRecursiveLoadFactor);
  }
  if (wait) {
    tasks.wait();
  }
}

template <typename G>
void JobRegionExecutor::operator()(ThreadPool& pool, const G& graph) {
  using NodeType = typename G::NodeType;
  startNodes_.clear();

  graph.forEachNode([&](const NodeType& node) {
    if (hasNoIncompletePredecessors(node)) {
      startNodes_.emplace_back(&node);
    }
  });
  if (startNodes_.empty()) {
    return;
  }

  detail::jobRegion(pool, [this]() {
    evaluateNodesInRegion<NodeType>(startNodes_.data(), 0, startNodes_.size());
  });
}

template <typename G>
void setAllNodesIncomplete(const G& graph) {
  using NodeType = typename G::NodeType;

  graph.forEachNode([&](const NodeType& node) {
    node.numIncompletePredecessors_.store(node.numPredecessors(), std::memory_order_relaxed);
  });
}

template <typename G>
void ForwardPropagator::operator()(const G& graph) {
  using NodeType = typename G::NodeType;

  nodesToVisit_.clear();
  nodesToVisitNext_.clear();
  visited_.clear();
  groups_.clear();

  graph.forEachNode([&](const NodeType& node) {
    if (!node.isCompleted()) {
      nodesToVisit_.emplace_back(&node);
      visited_.insert(&node);
      appendGroup(static_cast<const NodeType*>(&node), groups_);
    }
  });

  while (!nodesToVisit_.empty()) {
    for (const Node* node : nodesToVisit_) {
      node->forEachDependent([&](const Node& d) {
        addIncompletePredecessor(d);
        if (visited_.insert(static_cast<const NodeType*>(&d)).second) {
          nodesToVisitNext_.emplace_back(static_cast<const NodeType*>(&d));
          appendGroup(static_cast<const NodeType*>(&d), groups_);
        }
      });
    }
    nodesToVisit_.swap(nodesToVisitNext_);
    nodesToVisitNext_.clear();
  }

  propagateIncompleteStateBidirectionally<NodeType>();
}

template <>
void ForwardPropagator::propagateIncompleteStateBidirectionally<Node>() {}
template <>
void ForwardPropagator::propagateIncompleteStateBidirectionally<BiPropNode>() {
  nodesToVisit_.clear();

  for (const std::vector<const BiPropNode*>* group : groups_) {
    for (const dispenso::BiPropNode* gnode : *group) {
      if (gnode->setIncomplete()) {
        nodesToVisit_.emplace_back(gnode);
      }
    }
  }

  for (const Node* node : nodesToVisit_) {
    const BiPropNode* biPropNode = static_cast<const BiPropNode*>(node);
    biPropNode->forEachDependent([](const Node& d) { ifIncompleteAddIncompletePredecessor(d); });
  }
}

template DISPENSO_DLL_ACCESS void SingleThreadExecutor::operator()<Graph>(const Graph&);
template DISPENSO_DLL_ACCESS void SingleThreadExecutor::operator()<BiPropGraph>(const BiPropGraph&);

template DISPENSO_DLL_ACCESS void ParallelForExecutor::operator()<TaskSet, Graph>(
    TaskSet&,
    const Graph&);
template DISPENSO_DLL_ACCESS void ParallelForExecutor::operator()<TaskSet, BiPropGraph>(
    TaskSet&,
    const BiPropGraph&);
template DISPENSO_DLL_ACCESS void ParallelForExecutor::operator()<ConcurrentTaskSet, Graph>(
    ConcurrentTaskSet& tasks,
    const Graph& graph);
template DISPENSO_DLL_ACCESS void ParallelForExecutor::operator()<ConcurrentTaskSet, BiPropGraph>(
    ConcurrentTaskSet& tasks,
    const BiPropGraph& graph);

template DISPENSO_DLL_ACCESS void ConcurrentTaskSetExecutor::operator()<Graph>(
    dispenso::ConcurrentTaskSet& tasks,
    const Graph& graph,
    bool wait,
    float poolRecursiveLoadFactor);
template DISPENSO_DLL_ACCESS void ConcurrentTaskSetExecutor::operator()<BiPropGraph>(
    dispenso::ConcurrentTaskSet& tasks,
    const BiPropGraph& graph,
    bool wait,
    float poolRecursiveLoadFactor);

template DISPENSO_DLL_ACCESS void JobRegionExecutor::operator()<Graph>(
    ThreadPool& pool,
    const Graph& graph);
template DISPENSO_DLL_ACCESS void JobRegionExecutor::operator()<BiPropGraph>(
    ThreadPool& pool,
    const BiPropGraph& graph);

template DISPENSO_DLL_ACCESS void setAllNodesIncomplete<Graph>(const Graph&);
template DISPENSO_DLL_ACCESS void setAllNodesIncomplete<BiPropGraph>(const BiPropGraph&);
template DISPENSO_DLL_ACCESS void ForwardPropagator::operator()<Graph>(const Graph&);
template DISPENSO_DLL_ACCESS void ForwardPropagator::operator()<BiPropGraph>(const BiPropGraph&);

} // namespace dispenso
