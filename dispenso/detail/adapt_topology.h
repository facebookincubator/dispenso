/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <dispenso/cpu_set.h>
#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

// One partition of the CPUs: the sharing groups of one cache level, or the NUMA nodes.
struct AdaptPartition {
  // Cache level (1, 2, 3, 4, ...), or kNumaLevel for NUMA nodes.
  int level;
  std::vector<std::vector<int32_t>> domains;
};
constexpr int kNumaLevel = 0;

// Groups a thief tries per topology level beyond its own leaf, nearest first. Nothing beyond the
// NUMA node: on a 2-socket Xeon, trying remote groups (or more groups per level) before the probes
// moved re-run loops' work away from the threads whose caches held its data (a locality loop of
// 100K items got up to 1.9x slower), with no gain on uneven loops.
constexpr size_t kAdaptTriesPerLevel = 4;

// The machine as kAdaptive's stealing sees it: a chain of nested partitions of the CPUs, finest
// first. Level 0's domains are the leaves; slots register on the leaf of the CPU they run on, and
// a thief tries its own leaf's slots, then, level by level, up to kAdaptTriesPerLevel leaves that
// share the next level's domain (but not the previous one's), nearest first, up to the NUMA node.
//
// The chain is built from every cache level the OS reports and the NUMA nodes: a cache level that
// spans NUMA nodes is dropped (the node is authoritative), levels are taken finest first, and one
// is kept only if it nests in the levels kept so far and is strictly coarser. So identical levels
// collapse: on a 2-socket Xeon, L1 = L2 (a core) and L3 = node, leaving [L2, L3]; on POWER10 it
// could be [L1 (SMT4 half), L2 (core), L3 region, node].
struct AdaptTopology {
  // Leaf of each CPU, -1 for CPUs outside the topology.
  std::vector<int32_t> cpuLeaf;
  int32_t numLeaves = 1;
  // Registration capacity per leaf (at least 4, at least the largest leaf's CPU count).
  int32_t leafCapacity = 4;
  // The level label of each chain level, leaf first (see AdaptPartition::level).
  std::vector<int> levels;
  // tries[triesBegin[leaf], triesBegin[leaf + 1]): the leaves a thief on `leaf` tries, in order.
  std::vector<int32_t> tries;
  std::vector<uint32_t> triesBegin = {0, 0};

  int32_t currentLeaf() const {
    int32_t cpu = CpuSet::currentHardwareThread();
    if (cpu < 0 || static_cast<size_t>(cpu) >= cpuLeaf.size()) {
      return 0;
    }
    int32_t leaf = cpuLeaf[static_cast<size_t>(cpu)];
    return leaf >= 0 ? leaf : 0;
  }
};

// Builds the topology from partitions (any order). Pure; exposed for tests.
DISPENSO_DLL_ACCESS AdaptTopology buildAdaptTopology(std::vector<AdaptPartition> partitions);

// The topology of this machine (cache levels 1-4 and NUMA nodes from CpuSet), built once.
DISPENSO_DLL_ACCESS const AdaptTopology& adaptTopology();

} // namespace detail
} // namespace dispenso
