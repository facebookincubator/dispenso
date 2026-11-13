/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file graph_executor.h
 * @ingroup group_graph
 * A file providing executors for running task graphs.
 **/

#pragma once
#include <dispenso/concurrent_vector.h>
#include <dispenso/detail/graph_executor_impl.h>
#include <dispenso/graph.h>
#include <dispenso/parallel_for.h>
#include <dispenso/platform.h>

namespace dispenso {
/**
 * Class to invoke <code>Graph</code> or <code>BiPropGraph</code> on current thread.
 **/
class SingleThreadExecutor : public detail::ExecutorBase {
 public:
  /**
   * Invoke the graph. This is not concurrency safe.
   *
   * @param graph graph to invoke
   **/
  template <typename G>
  void operator()(const G& graph);

 private:
  std::vector<const Node*> nodesToExecute_;
  std::vector<const Node*> nodesToExecuteNext_;
};
/**
 * Class to invoke <code>Graph</code> or <code>BiPropGraph</code> using
 * <code>dispenso::parallel_for</code> for every layer of the graph.
 **/
class ParallelForExecutor : public detail::ExecutorBase {
 public:
  /**
   * Invoke the graph. This is not concurrency safe.
   *
   * @param taskSet taksSet to use with <code>parallel_for</code>.
   * @param graph graph to invoke
   **/
  template <typename TaskSetT, typename G>
  void operator()(TaskSetT& taskSet, const G& graph);

 private:
  // Per-thread state for collecting ready nodes locally during parallel_for
  struct ThreadLocalCollector {
    std::vector<const Node*> readyNodes;
  };

  std::vector<const Node*> nodesToExecute_;
  std::vector<const Node*> nodesToExecuteNext_;
  std::vector<ThreadLocalCollector> threadStates_;
};
/**
 * Class to invoke <code>Graph</code> or <code>BiPropGraph</code> on a <code>ThreadPool</code>,
 * returning once every node has run. Each thread that runs a node continues with one newly ready
 * dependent and leaves the others in its work-stealing deque for idle threads to take, so no task
 * set or central queue is involved. Wide fan-outs (many start nodes, or a node with many
 * dependents) are split in halves so they spread across threads in logarithmically many steals.
 *
 * Usually the fastest executor, especially for large graphs of small nodes. A pool thread that
 *finds no node to run takes unclaimed parts of other open fork-join jobs (such as a node's own
 *blocking <code>parallel_for</code>), and one that finds nothing for a while leaves the region and
 *is brought back when work appears. Every pool thread joins the region when it starts, so for
 *graphs that take well under a millisecond on many threads <code>ConcurrentTaskSetExecutor</code>
 *can be cheaper.
 **/
class JobRegionExecutor : public detail::ExecutorBase {
 public:
  /**
   * Invoke the graph and wait for it to finish. This is not concurrency safe.
   *
   * @param pool The pool whose threads run the graph's nodes.
   * @param graph graph to invoke
   **/
  template <typename G>
  void operator()(ThreadPool& pool, const G& graph);

 private:
  std::vector<const Node*> startNodes_;
};

/**
 * Class to invoke <code>Graph</code> or <code>BiPropGraph</code> using
 * <code>dispenso::ConcurrentTaskSet</code>
 **/
class ConcurrentTaskSetExecutor : public detail::ExecutorBase {
 public:
  /**
   * Invoke the graph. This is not concurrency safe.
   *
   * @param tasks <code>ConcurrentTaskSet</code> to schedule tasks.
   * @param graph graph to invoke
   * @param wait if true run <code>tasks.wait()</code> at the end of the function
   * @param poolRecursiveLoadFactor Controls inline vs distribution tradeoff.
   *   Default 3.0 favors distribution for graph parallelism.  See
   *   <code>kDefaultPoolRecursiveLoadFactor</code> for details.
   **/
  template <typename G>
  void operator()(
      dispenso::ConcurrentTaskSet& tasks,
      const G& graph,
      bool wait = true,
      float poolRecursiveLoadFactor = 3.0f);

 private:
  std::vector<const Node*> startNodes_;
};

/**
 * Class to propagate incomplete state recursively from nodes to dependents
 **/
class ForwardPropagator : public detail::ExecutorBase {
 public:
  /**
   * Propagate incomplete state recursively from nodes to dependents
   * This is not concurrency safe.
   **/
  template <class G>
  void operator()(const G& graph);

 private:
  template <class N>
  void propagateIncompleteStateBidirectionally();

  std::vector<const Node*> nodesToVisit_;
  std::vector<const Node*> nodesToVisitNext_;
  std::unordered_set<const Node*> visited_;
  std::unordered_set<const std::vector<const BiPropNode*>*> groups_;
};
} // namespace dispenso
