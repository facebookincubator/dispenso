/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once
#include <dispenso/detail/job_region.h>
#include <dispenso/detail/per_thread_info.h>
#include <dispenso/graph.h>
#include <dispenso/platform.h>
#include <dispenso/task_set.h>

#include <unordered_set>

namespace dispenso {
namespace detail {

class ExecutorBase {
 protected:
  inline static bool hasNoIncompletePredecessors(const dispenso::Node& node) {
    return node.numIncompletePredecessors_.load(std::memory_order_relaxed) == 0;
  }

  inline static void addIncompletePredecessor(const dispenso::Node& node) {
    if (node.isCompleted()) {
      node.numIncompletePredecessors_.store(1, std::memory_order_relaxed);
    } else {
      node.numIncompletePredecessors_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  inline static void ifIncompleteAddIncompletePredecessor(const dispenso::Node& node) {
    if (!node.isCompleted()) {
      node.numIncompletePredecessors_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  inline static bool decNumIncompletePredecessors(
      const dispenso::Node& node,
      std::memory_order order) {
    return node.numIncompletePredecessors_.fetch_sub(1, order) == 1;
  }

  inline static bool decNumIncompletePredecessors(
      const dispenso::BiPropNode& node,
      std::memory_order order) {
    const std::memory_order loadOrder =
        order == std::memory_order_relaxed ? std::memory_order_relaxed : std::memory_order_acquire;
    if (node.numIncompletePredecessors_.load(loadOrder) == dispenso::Node::kCompleted) {
      return false;
    }

    return node.numIncompletePredecessors_.fetch_sub(1, order) == 1;
  }

  template <class N>
  inline static void evaluateNodeConcurrently(
      dispenso::ConcurrentTaskSet& tasks,
      const N* node,
      float poolRecursiveLoadFactor = 3.0f) {
    InlineDepthGuard dGuard;

    // Process nodes in a loop, continuing inline with first ready dependent
    // to avoid task scheduling overhead on the critical path
    while (node != nullptr) {
      node->run();

      const N* inlineNext = nullptr;
      for (const dispenso::Node* const d : node->dependents_) {
        if (decNumIncompletePredecessors(static_cast<const N&>(*d), std::memory_order_acq_rel)) {
          const N* dep = static_cast<const N*>(d);
          if (inlineNext == nullptr) {
            // First ready dependent: continue with it inline
            inlineNext = dep;
          } else if (PerPoolPerThreadInfo::canInlineSchedule()) {
            // Additional ready dependents: schedule to task queue
            tasks.schedule(
                [&tasks, dep, poolRecursiveLoadFactor]() {
                  evaluateNodeConcurrently(tasks, dep, poolRecursiveLoadFactor);
                },
                false,
                poolRecursiveLoadFactor);
          } else {
            // Depth limit reached: force enqueue to prevent stack overflow
            tasks.schedule(
                [&tasks, dep, poolRecursiveLoadFactor]() {
                  evaluateNodeConcurrently(tasks, dep, poolRecursiveLoadFactor);
                },
                dispenso::ForceQueuingTag());
          }
        }
      }
      node = inlineNext;
    }
  }

  // Start nodes [lo, hi) of nodes: schedules the upper half of the range until at most grain
  // remain, then runs those. From a pool thread the halves go to its work-stealing deque, so a
  // graph with many start nodes spreads out in logarithmically many steals instead of one task
  // per node through the pool's queue. While running the last grain, it splits again whenever its
  // deque is empty (lazy binary splitting, Tzannes et al., PPoPP 2010): with cheap nodes thieves
  // still find work and nothing more is split, and a run of expensive nodes keeps being divided
  // while other threads are idle instead of running serially on one.
  template <class N>
  static void evaluateStartRange(
      dispenso::ConcurrentTaskSet& tasks,
      const Node* const* nodes,
      size_t lo,
      size_t hi,
      size_t grain,
      float poolRecursiveLoadFactor) {
    while (hi - lo > grain) {
      const size_t mid = lo + (hi - lo) / 2;
      tasks.schedule(
          [&tasks, nodes, mid, hi, grain, poolRecursiveLoadFactor]() {
            evaluateStartRange<N>(tasks, nodes, mid, hi, grain, poolRecursiveLoadFactor);
          },
          false,
          poolRecursiveLoadFactor);
      hi = mid;
    }
    for (size_t i = lo; i < hi; ++i) {
      if (hi - i >= 2 && !tasks.hasLocalBacklog()) {
        const size_t mid = i + 1 + (hi - i - 1) / 2;
        tasks.schedule(
            [&tasks, nodes, mid, hi, grain, poolRecursiveLoadFactor]() {
              evaluateStartRange<N>(tasks, nodes, mid, hi, grain, poolRecursiveLoadFactor);
            },
            false,
            poolRecursiveLoadFactor);
        hi = mid;
      }
      evaluateNodeConcurrently(tasks, static_cast<const N*>(nodes[i]), poolRecursiveLoadFactor);
    }
  }

  // Graph evaluation inside a job region. A thread runs a node, then continues with one newly
  // ready dependent and spawns the others onto its deque, where idle participants steal them. Wide
  // fan-outs are split in halves first (the upper half spawned as one task), so a node with many
  // dependents, or a graph with many start nodes, spreads out in logarithmically many steals
  // rather than overflowing one deque.
  static constexpr size_t kRegionFanOutGrain = 8;

  template <class N>
  static void evaluateNodeInRegion(const N* node) {
    while (node != nullptr) {
      node->run();
      node = takeReadyDependents(node, 0, node->dependents_.size());
    }
  }

  // Decrements dependents [lo, hi) of node; spawns every one that became ready except the first,
  // which it returns for the caller to run.
  template <class N>
  static const N* takeReadyDependents(const N* node, size_t lo, size_t hi) {
    while (hi - lo > kRegionFanOutGrain) {
      size_t mid = lo + (hi - lo) / 2;
      jobSpawn([node, mid, hi]() { evaluateNodeInRegion(takeReadyDependents(node, mid, hi)); });
      hi = mid;
    }
    const N* first = nullptr;
    for (size_t i = lo; i < hi; ++i) {
      const N& d = static_cast<const N&>(*node->dependents_[i]);
      if (decNumIncompletePredecessors(d, std::memory_order_acq_rel)) {
        if (first == nullptr) {
          first = &d;
        } else {
          const N* dep = &d;
          jobSpawn([dep]() { evaluateNodeInRegion(dep); });
        }
      }
    }
    return first;
  }

  // Evaluates nodes [lo, hi) of a list of ready nodes, splitting the range in halves.
  template <class N>
  static void evaluateNodesInRegion(const Node* const* nodes, size_t lo, size_t hi) {
    while (hi - lo > 1) {
      size_t mid = lo + (hi - lo) / 2;
      jobSpawn([nodes, mid, hi]() { evaluateNodesInRegion<N>(nodes, mid, hi); });
      hi = mid;
    }
    evaluateNodeInRegion(static_cast<const N*>(nodes[lo]));
  }

  static void appendGroup(
      const dispenso::Node* /* node */,
      std::unordered_set<const std::vector<const dispenso::BiPropNode*>*>& /* groups */) {}

  static void appendGroup(
      const dispenso::BiPropNode* node,
      std::unordered_set<const std::vector<const dispenso::BiPropNode*>*>& groups) {
    const std::vector<const dispenso::BiPropNode*>* group = node->biPropSet_.get();
    if (group != nullptr) {
      groups.insert(group);
    }
  }
};

} // namespace detail
} // namespace dispenso
