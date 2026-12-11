/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/adapt_topology.h>

#include <vector>

#include <gtest/gtest.h>

using dispenso::detail::AdaptPartition;
using dispenso::detail::AdaptTopology;
using dispenso::detail::buildAdaptTopology;
using dispenso::detail::kNumaLevel;

namespace {

using Domains = std::vector<std::vector<int32_t>>;

// Domains of `size` consecutive CPUs, covering [0, numCpus).
Domains blocks(int32_t numCpus, int32_t size) {
  Domains d;
  for (int32_t b = 0; b < numCpus; b += size) {
    std::vector<int32_t> g;
    for (int32_t c = b; c < b + size && c < numCpus; ++c) {
      g.push_back(c);
    }
    d.push_back(g);
  }
  return d;
}

std::vector<int32_t> triesOf(const AdaptTopology& t, int32_t leaf) {
  return std::vector<int32_t>(
      t.tries.begin() + t.triesBegin[static_cast<size_t>(leaf)],
      t.tries.begin() + t.triesBegin[static_cast<size_t>(leaf) + 1]);
}

// Two sockets of 28 SMT2 cores, Linux numbering: core k's threads are k and k + 56.
std::vector<AdaptPartition> xeon2S() {
  Domains cores;
  for (int32_t k = 0; k < 56; ++k) {
    cores.push_back({k, k + 56});
  }
  Domains sockets(2);
  for (int32_t k = 0; k < 56; ++k) {
    sockets[static_cast<size_t>(k / 28)].push_back(k);
    sockets[static_cast<size_t>(k / 28)].push_back(k + 56);
  }
  return {{1, cores}, {2, cores}, {3, sockets}, {kNumaLevel, sockets}};
}

} // namespace

TEST(AdaptTopology, EmptyIsOneLeaf) {
  AdaptTopology t = buildAdaptTopology({});
  EXPECT_EQ(t.numLeaves, 1);
  EXPECT_TRUE(t.tries.empty());
  ASSERT_EQ(t.triesBegin.size(), 2u);
  EXPECT_EQ(t.currentLeaf(), 0);
  EXPECT_GE(t.leafCapacity, 4);
}

TEST(AdaptTopology, XeonCollapsesToCoreAndSocket) {
  AdaptTopology t = buildAdaptTopology(xeon2S());
  // L1 == L2 (a core) and L3 == node (a socket) collapse.
  EXPECT_EQ(t.levels, (std::vector<int>{1, 3}));
  EXPECT_EQ(t.numLeaves, 56);
  EXPECT_EQ(t.leafCapacity, 4);
  EXPECT_EQ(t.cpuLeaf[0], t.cpuLeaf[56]);
  EXPECT_EQ(t.cpuLeaf[13], 13);
  // The nearest cores on the same socket, as the two-level version had it, and nothing remote.
  EXPECT_EQ(triesOf(t, 0), (std::vector<int32_t>{1, 2, 3, 4}));
  EXPECT_EQ(triesOf(t, 13), (std::vector<int32_t>{14, 12, 15, 11}));
  EXPECT_EQ(triesOf(t, 27), (std::vector<int32_t>{26, 25, 24, 23}));
  EXPECT_EQ(triesOf(t, 28), (std::vector<int32_t>{29, 30, 31, 32}));
}

TEST(AdaptTopology, Power10FourLevels) {
  // 2 nodes x 2 L3 regions x 4 SMT8 cores; each core's L1 is per SMT4 half.
  const int32_t cpus = 2 * 2 * 4 * 8;
  std::vector<AdaptPartition> parts = {
      {kNumaLevel, blocks(cpus, 64)},
      {3, blocks(cpus, 32)},
      {2, blocks(cpus, 8)},
      {1, blocks(cpus, 4)}};
  AdaptTopology t = buildAdaptTopology(parts);
  EXPECT_EQ(t.levels, (std::vector<int>{1, 2, 3, kNumaLevel}));
  EXPECT_EQ(t.numLeaves, 32);
  EXPECT_EQ(t.leafCapacity, 4);
  // Half B of the same core; then the nearest other cores' halves in the L3 region; then the
  // nearest halves in the other region of the same node. Nothing on the other node.
  EXPECT_EQ(triesOf(t, 0), (std::vector<int32_t>{1, 2, 3, 4, 5, 8, 9, 10, 11}));
  for (int32_t tried : triesOf(t, 9)) {
    EXPECT_LT(tried, 16);
  }
}

TEST(AdaptTopology, ZenTwoCcdsPerNode) {
  // 2 nodes x 2 CCDs x 8 cores, SMT2 numbered core-major (c and c+1 are siblings).
  const int32_t cpus = 2 * 2 * 8 * 2;
  std::vector<AdaptPartition> parts = {
      {1, blocks(cpus, 2)},
      {2, blocks(cpus, 2)},
      {3, blocks(cpus, 16)},
      {kNumaLevel, blocks(cpus, 32)}};
  AdaptTopology t = buildAdaptTopology(parts);
  EXPECT_EQ(t.levels, (std::vector<int>{1, 3, kNumaLevel}));
  EXPECT_EQ(t.numLeaves, 32);
  // 4 nearest cores on the CCD, then 4 nearest on the node's other CCD.
  EXPECT_EQ(triesOf(t, 0), (std::vector<int32_t>{1, 2, 3, 4, 8, 9, 10, 11}));
}

TEST(AdaptTopology, CacheSpanningNodesIsDropped) {
  // An L3 shared by all CPUs while there are two nodes: the node wins.
  std::vector<AdaptPartition> parts = {
      {2, blocks(16, 2)}, {3, blocks(16, 16)}, {kNumaLevel, blocks(16, 8)}};
  AdaptTopology t = buildAdaptTopology(parts);
  EXPECT_EQ(t.levels, (std::vector<int>{2, kNumaLevel}));
}

TEST(AdaptTopology, NonNestingLevelIsDropped) {
  // L3 in blocks of 8; an "L4" in blocks of 12 straddles L3 boundaries, so it cannot be a level.
  std::vector<AdaptPartition> parts = {
      {2, blocks(24, 2)}, {3, blocks(24, 8)}, {4, blocks(24, 12)}, {kNumaLevel, blocks(24, 24)}};
  AdaptTopology t = buildAdaptTopology(parts);
  EXPECT_EQ(t.levels, (std::vector<int>{2, 3, kNumaLevel}));
}

TEST(AdaptTopology, L4WithinNodeIsALevel) {
  std::vector<AdaptPartition> parts = {
      {2, blocks(32, 2)}, {3, blocks(32, 8)}, {4, blocks(32, 16)}, {kNumaLevel, blocks(32, 32)}};
  AdaptTopology t = buildAdaptTopology(parts);
  EXPECT_EQ(t.levels, (std::vector<int>{2, 3, 4, kNumaLevel}));
}

TEST(AdaptTopology, LargeLeavesRaiseCapacity) {
  // An SMT8 core with no L1 information: leaves of 8.
  std::vector<AdaptPartition> parts = {{2, blocks(32, 8)}, {3, blocks(32, 32)}};
  AdaptTopology t = buildAdaptTopology(parts);
  EXPECT_EQ(t.leafCapacity, 8);
}

TEST(AdaptTopology, ThisMachineIsConsistent) {
  const AdaptTopology& t = dispenso::detail::adaptTopology();
  ASSERT_GE(t.numLeaves, 1);
  ASSERT_EQ(t.triesBegin.size(), static_cast<size_t>(t.numLeaves) + 1);
  for (int32_t leaf : t.tries) {
    EXPECT_GE(leaf, 0);
    EXPECT_LT(leaf, t.numLeaves);
  }
  int32_t l = t.currentLeaf();
  EXPECT_GE(l, 0);
  EXPECT_LT(l, t.numLeaves);
}
