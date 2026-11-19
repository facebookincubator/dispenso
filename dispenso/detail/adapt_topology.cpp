/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/adapt_topology.h>

#include <algorithm>
#include <utility>

namespace dispenso {
namespace detail {

namespace {

// A partition as a CPU -> domain map (-1 for CPUs it does not cover).
struct Map {
  int level;
  int32_t numDomains;
  std::vector<int32_t> of;
};

Map toMap(const AdaptPartition& p, size_t numCpus) {
  Map m{p.level, 0, std::vector<int32_t>(numCpus, -1)};
  for (const auto& d : p.domains) {
    bool any = false;
    for (int32_t c : d) {
      if (c >= 0 && static_cast<size_t>(c) < numCpus && m.of[static_cast<size_t>(c)] < 0) {
        m.of[static_cast<size_t>(c)] = m.numDomains;
        any = true;
      }
    }
    if (any) {
      ++m.numDomains;
    }
  }
  return m;
}

// Whether every domain of `fine` lies inside a single domain of `coarse`, and `coarse` covers
// every CPU `fine` covers.
bool nests(const Map& fine, const Map& coarse) {
  std::vector<int32_t> parent(static_cast<size_t>(fine.numDomains), -1);
  for (size_t c = 0; c < fine.of.size(); ++c) {
    int32_t f = fine.of[c];
    if (f < 0) {
      continue;
    }
    int32_t k = coarse.of[c];
    if (k < 0) {
      return false;
    }
    int32_t& p = parent[static_cast<size_t>(f)];
    if (p < 0) {
      p = k;
    } else if (p != k) {
      return false;
    }
  }
  return true;
}

} // namespace

AdaptTopology buildAdaptTopology(std::vector<AdaptPartition> partitions) {
  AdaptTopology t;
  size_t numCpus = 0;
  for (const auto& p : partitions) {
    for (const auto& d : p.domains) {
      for (int32_t c : d) {
        if (c >= 0) {
          numCpus = std::max(numCpus, static_cast<size_t>(c) + 1);
        }
      }
    }
  }
  if (numCpus == 0) {
    return t;
  }

  std::vector<Map> caches;
  Map node{kNumaLevel, 0, {}};
  bool haveNode = false;
  for (const auto& p : partitions) {
    Map m = toMap(p, numCpus);
    if (m.numDomains == 0) {
      continue;
    }
    if (p.level == kNumaLevel) {
      node = std::move(m);
      haveNode = true;
    } else {
      caches.push_back(std::move(m));
    }
  }
  // The node is authoritative: drop caches that span nodes.
  if (haveNode && node.numDomains > 1) {
    caches.erase(
        std::remove_if(
            caches.begin(), caches.end(), [&node](const Map& m) { return !nests(m, node); }),
        caches.end());
  }
  // Finest first; for equal counts, the lower cache level first.
  std::stable_sort(caches.begin(), caches.end(), [](const Map& a, const Map& b) {
    return a.numDomains != b.numDomains ? a.numDomains > b.numDomains : a.level < b.level;
  });
  std::vector<Map> chain;
  auto consider = [&chain](Map& m) {
    if (chain.empty()) {
      chain.push_back(std::move(m));
      return;
    }
    const Map& top = chain.back();
    if (m.numDomains < top.numDomains && nests(top, m)) {
      chain.push_back(std::move(m));
    }
  };
  for (auto& m : caches) {
    consider(m);
  }
  if (haveNode) {
    consider(node);
  }
  if (chain.empty()) {
    return t;
  }

  // Leaves in order of their first CPU (CpuSet's groups are already sorted that way).
  const Map& leafMap = chain.front();
  std::vector<int32_t> firstCpu(static_cast<size_t>(leafMap.numDomains), -1);
  std::vector<int32_t> size(static_cast<size_t>(leafMap.numDomains), 0);
  for (size_t c = 0; c < numCpus; ++c) {
    int32_t l = leafMap.of[c];
    if (l >= 0) {
      if (firstCpu[static_cast<size_t>(l)] < 0) {
        firstCpu[static_cast<size_t>(l)] = static_cast<int32_t>(c);
      }
      ++size[static_cast<size_t>(l)];
    }
  }
  std::vector<int32_t> order(static_cast<size_t>(leafMap.numDomains));
  for (size_t i = 0; i < order.size(); ++i) {
    order[i] = static_cast<int32_t>(i);
  }
  std::sort(order.begin(), order.end(), [&firstCpu](int32_t a, int32_t b) {
    return firstCpu[static_cast<size_t>(a)] < firstCpu[static_cast<size_t>(b)];
  });
  std::vector<int32_t> rank(order.size());
  for (size_t i = 0; i < order.size(); ++i) {
    rank[static_cast<size_t>(order[i])] = static_cast<int32_t>(i);
  }

  const size_t n = order.size();
  t.numLeaves = static_cast<int32_t>(n);
  t.cpuLeaf.assign(numCpus, -1);
  int32_t maxLeaf = 0;
  for (size_t c = 0; c < numCpus; ++c) {
    int32_t l = leafMap.of[c];
    if (l >= 0) {
      t.cpuLeaf[c] = rank[static_cast<size_t>(l)];
    }
  }
  for (int32_t s : size) {
    maxLeaf = std::max(maxLeaf, s);
  }
  t.leafCapacity = std::max<int32_t>(4, maxLeaf);
  for (const auto& m : chain) {
    t.levels.push_back(m.level);
  }

  // domainOf[k][leaf rank]: the leaf's domain at chain level k.
  std::vector<std::vector<int32_t>> domainOf(chain.size(), std::vector<int32_t>(n, -1));
  for (size_t k = 0; k < chain.size(); ++k) {
    for (size_t r = 0; r < n; ++r) {
      domainOf[k][r] = chain[k].of[static_cast<size_t>(firstCpu[static_cast<size_t>(order[r])])];
    }
  }

  t.triesBegin.assign(n + 1, 0);
  for (size_t g = 0; g < n; ++g) {
    t.triesBegin[g] = static_cast<uint32_t>(t.tries.size());
    for (size_t k = 1; k < chain.size(); ++k) {
      size_t taken = 0;
      // Every other leaf once, by increasing index distance (g+1, g-1, g+2, g-2, ...).
      for (size_t d = 1; d <= n / 2 && taken < kAdaptTriesPerLevel; ++d) {
        size_t hs[2] = {(g + d) % n, (g + n - d) % n};
        for (size_t i = 0; i < (2 * d == n ? 1u : 2u) && taken < kAdaptTriesPerLevel; ++i) {
          size_t h = hs[i];
          if (domainOf[k][h] == domainOf[k][g] && domainOf[k - 1][h] != domainOf[k - 1][g]) {
            t.tries.push_back(static_cast<int32_t>(h));
            ++taken;
          }
        }
      }
    }
  }
  t.triesBegin[n] = static_cast<uint32_t>(t.tries.size());
  return t;
}

const AdaptTopology& adaptTopology() {
  // Never destroyed: a pool thread may still be reading it while the process exits (see the
  // topology tables in cpu_set.cpp).
  static const AdaptTopology& topo = *new AdaptTopology([]() {
    std::vector<AdaptPartition> parts;
    for (int level = 1; level <= 4; ++level) {
      AdaptPartition p{level, {}};
      for (const auto& g : CpuSet::cacheGroups(level)) {
        p.domains.push_back(g.cpus);
      }
      if (!p.domains.empty()) {
        parts.push_back(std::move(p));
      }
    }
    int32_t nodes = CpuSet::totalNumaNodes();
    if (nodes > 1) {
      AdaptPartition p{kNumaLevel, std::vector<std::vector<int32_t>>(static_cast<size_t>(nodes))};
      for (const auto& part : parts) {
        for (const auto& d : part.domains) {
          for (int32_t c : d) {
            int32_t nd = CpuSet::numaNodeOf(c);
            if (nd >= 0 && nd < nodes) {
              auto& dom = p.domains[static_cast<size_t>(nd)];
              if (std::find(dom.begin(), dom.end(), c) == dom.end()) {
                dom.push_back(c);
              }
            }
          }
        }
      }
      parts.push_back(std::move(p));
    }
    return buildAdaptTopology(std::move(parts));
  }());
  return topo;
}

} // namespace detail
} // namespace dispenso
