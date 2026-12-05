/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests ForkJoinTree directly, driving the generation word the way ThreadPool::tryForkJoin
// does, so that states a pool would never reach (generations at the 2^56 and 2^64 wrap,
// readers stale by 2^55 generations) can be tested.

#include <dispenso/detail/fork_join_tree.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

using dispenso::detail::ForkJoinTree;
using SlotState = ForkJoinTree::SlotState;

namespace {
// The pool's side of the protocol: a generation word that is odd while a job is open.
struct Jobs {
  ForkJoinTree tree;
  std::atomic<uint64_t> live{0};

  // Opens job `gen` (odd) of numSlots slots.
  ForkJoinTree::View open(uint64_t gen, size_t numSlots) {
    tree.reserve(numSlots, gen - 1);
    live.store(gen, std::memory_order_release);
    return tree.view(gen, numSlots, live);
  }
  void close(const ForkJoinTree::View& job) {
    live.store(job.gen + 1, std::memory_order_release);
  }
  // A reader that loaded job `gen` and has not looked at the generation word since.
  ForkJoinTree::View reader(uint64_t gen, size_t numSlots) const {
    return tree.view(gen, numSlots, live);
  }
};

// A join policy that takes every unclaimed slot and counts the runs.
struct TakeAll {
  std::vector<int>* runs;
  bool shouldHelp() const {
    return true;
  }
  bool mayTake(size_t) const {
    return true;
  }
  void run(size_t slot) {
    ++(*runs)[slot];
  }
  void idle(size_t) {
    std::this_thread::yield();
  }
};

bool jobDone(const ForkJoinTree& tree, const ForkJoinTree::View& job) {
  size_t top = job.shape.levels - 1;
  for (size_t i = 0; i < job.shape.nodes[top]; ++i) {
    if (!tree.done(job, top, i)) {
      return false;
    }
  }
  return true;
}

// Opens, runs (all through one joinAll) and closes job `gen`, checking each slot runs once.
void runJob(Jobs& jobs, uint64_t gen, size_t numSlots) {
  auto job = jobs.open(gen, numSlots);
  EXPECT_FALSE(jobDone(jobs.tree, job));
  std::vector<int> runs(numSlots, 0);
  TakeAll policy{&runs};
  jobs.tree.joinAll(job, policy);
  EXPECT_TRUE(jobDone(jobs.tree, job));
  for (size_t i = 0; i < numSlots; ++i) {
    EXPECT_EQ(runs[i], 1) << "slot " << i;
    EXPECT_EQ(jobs.tree.slot(job, i), SlotState::kDone);
    EXPECT_FALSE(jobs.tree.claim(job, i));
  }
  jobs.close(job);
}
} // namespace

TEST(ForkJoinTree, ShapeLevels) {
  EXPECT_EQ(ForkJoinTree::Shape(1).levels, 1u);
  EXPECT_EQ(ForkJoinTree::Shape(8).levels, 1u);
  EXPECT_EQ(ForkJoinTree::Shape(9).levels, 2u);
  EXPECT_EQ(ForkJoinTree::Shape(64).levels, 2u);
  EXPECT_EQ(ForkJoinTree::Shape(65).levels, 3u);
  EXPECT_EQ(ForkJoinTree::Shape(512).levels, 3u);
  EXPECT_EQ(ForkJoinTree::Shape(513).levels, 4u);
  // Copies, so C++14 builds do not odr-use the static constexpr members.
  EXPECT_LE(
      ForkJoinTree::Shape(size_t{ForkJoinTree::kMaxSlots}).levels,
      size_t{ForkJoinTree::kMaxLevels});
}

TEST(ForkJoinTree, Leadership) {
  ForkJoinTree::Shape shape(100); // 100 slots -> 13 groups -> 2 groups (top).
  ASSERT_EQ(shape.levels, 3u);
  EXPECT_EQ(shape.leads(0), 2u);
  EXPECT_EQ(shape.leads(64), 2u);
  EXPECT_EQ(shape.leads(8), 1u);
  EXPECT_EQ(shape.leads(96), 1u);
  EXPECT_EQ(shape.leads(3), 0u);
  EXPECT_EQ(ForkJoinTree::Shape(8).leads(0), 0u);
}

TEST(ForkJoinTree, SlotLifecycle) {
  Jobs jobs;
  auto job = jobs.open(1, 3);
  EXPECT_EQ(jobs.tree.slot(job, 1), SlotState::kUnclaimed);
  EXPECT_TRUE(jobs.tree.claim(job, 1));
  EXPECT_EQ(jobs.tree.slot(job, 1), SlotState::kClaimed);
  EXPECT_FALSE(jobs.tree.claim(job, 1));
  EXPECT_FALSE(jobs.tree.done(job, 0, 1));
  jobs.tree.finish(job, 1);
  EXPECT_EQ(jobs.tree.slot(job, 1), SlotState::kDone);
  EXPECT_TRUE(jobs.tree.done(job, 0, 1));
  EXPECT_FALSE(jobs.tree.claim(job, 1));
}

TEST(ForkJoinTree, JobsRunEverySlotOnce) {
  Jobs jobs;
  uint64_t gen = 1;
  for (size_t numSlots : {1, 2, 7, 8, 9, 63, 64, 65, 512, 513, 70000}) {
    runJob(jobs, gen, numSlots);
    gen += 2;
  }
}

TEST(ForkJoinTree, LaterJobStartsEmpty) {
  // Shrinking and growing jobs reuse mailboxes in different roles; tags keep them apart.
  Jobs jobs;
  uint64_t gen = 1;
  for (size_t numSlots : {300, 5, 300, 17, 4000, 17, 1}) {
    runJob(jobs, gen, numSlots);
    gen += 2;
  }
}

TEST(ForkJoinTree, JoinRespectsThePolicy) {
  // The join waits for slots its policy will not take (their owners finish them) and takes the
  // ones it may.
  Jobs jobs;
  const size_t numSlots = 20;
  auto job = jobs.open(1, numSlots);
  std::vector<int> runs(numSlots, 0);
  struct OnlyFive {
    std::vector<int>* runs;
    bool shouldHelp() const {
      return true;
    }
    bool mayTake(size_t slot) const {
      return slot == 5;
    }
    void run(size_t slot) {
      ++(*runs)[slot];
    }
    void idle(size_t) {
      std::this_thread::yield();
    }
  } policy{&runs};
  // The "owners" claim and finish every slot but 5 from another thread, a little later.
  std::thread owners([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    for (size_t i = 0; i < numSlots; ++i) {
      if (i != 5 && jobs.tree.claim(job, i)) {
        jobs.tree.finish(job, i);
      }
    }
  });
  jobs.tree.joinAll(job, policy);
  owners.join();
  EXPECT_TRUE(jobDone(jobs.tree, job));
  for (size_t i = 0; i < numSlots; ++i) {
    EXPECT_EQ(runs[i], i == 5 ? 1 : 0) << "slot " << i;
  }
}

TEST(ForkJoinTree, TagsWrapAround) {
  // Mailbox tags hold the low 56 bits of the generation; run jobs straight across that wrap.
  Jobs jobs;
  uint64_t wrap = uint64_t{1} << 56;
  for (uint64_t gen = wrap - 7; gen < wrap + 9; gen += 2) {
    runJob(jobs, gen, 300);
  }
  // And across the wrap of the full 64-bit generation.
  Jobs jobs2;
  for (uint64_t gen = ~uint64_t{0} - 6; gen != 9; gen += 2) {
    runJob(jobs2, gen, 40);
  }
}

TEST(ForkJoinTree, StaleReaderBacksOff) {
  uint64_t wrap = uint64_t{1} << 56;
  for (uint64_t base : {uint64_t{1}, wrap - 1}) {
    Jobs jobs;
    size_t oldSlots = 5000;
    size_t numSlots = 300;
    runJob(jobs, base, oldSlots);
    // A reader still holding the finished job, while the next one (smaller) runs. Its shape
    // covers mailboxes inside the new job's (tagged newer) and outside (tagged with its own
    // finished job); neither lets it claim, and joining returns.
    auto stale = jobs.reader(base, oldSlots);
    auto job = jobs.open(base + 2, numSlots);
    ASSERT_TRUE(jobs.tree.claim(job, 7));
    for (size_t i = 0; i < oldSlots; ++i) {
      EXPECT_FALSE(jobs.tree.claim(stale, i));
    }
    std::vector<int> staleRuns(oldSlots, 0);
    TakeAll stalePolicy{&staleRuns};
    jobs.tree.joinAll(stale, stalePolicy);
    EXPECT_EQ(std::count(staleRuns.begin(), staleRuns.end(), 1), 0);
    // The new job is undisturbed: every other slot is still claimable exactly once.
    jobs.tree.finish(job, 7);
    std::vector<int> runs(numSlots, 0);
    TakeAll policy{&runs};
    jobs.tree.joinAll(job, policy);
    runs[7] += 1;
    EXPECT_TRUE(jobDone(jobs.tree, job));
    for (size_t i = 0; i < numSlots; ++i) {
      EXPECT_EQ(runs[i], 1) << "slot " << i;
    }
  }
}

// A leader of a finished job that checked the job was open, then paused before stamping its
// group, must not overwrite the next job's state when it resumes. Here the next job has a
// different shape, so the old group mailbox (offset 9 for 9 slots) is the new job's slot 9.
TEST(ForkJoinTree, StaleGroupStampLeavesNextJobAlone) {
  Jobs jobs;
  // A large job first, so the later jobs share its storage.
  runJob(jobs, 1, 1000);
  runJob(jobs, 3, 9);
  auto stale = jobs.reader(3, 9);
  auto job = jobs.open(5, 16);
  ASSERT_EQ(stale.boxes, job.boxes);
  ASSERT_TRUE(jobs.tree.claim(job, 9));
  jobs.tree.finish(job, 9);
  // The paused leader resumes past its open check.
  jobs.tree.stamp(stale, 1, 0);
  EXPECT_EQ(jobs.tree.slot(job, 9), SlotState::kDone);
  EXPECT_FALSE(jobs.tree.claim(job, 9));
  jobs.close(job);
  // Landing before the new job reaches slot 9, the stale stamp leaves it unclaimed; it runs once.
  runJob(jobs, 7, 9);
  auto stale2 = jobs.reader(7, 9);
  auto job2 = jobs.open(9, 16);
  jobs.tree.stamp(stale2, 1, 0);
  EXPECT_EQ(jobs.tree.slot(job2, 9), SlotState::kUnclaimed);
  std::vector<int> runs(16, 0);
  TakeAll policy{&runs};
  jobs.tree.joinAll(job2, policy);
  EXPECT_EQ(std::count(runs.begin(), runs.end(), 1), 16);
}

TEST(ForkJoinTree, GrowingKeepsStaleReadersOut) {
  Jobs jobs;
  runJob(jobs, 1, 10);
  auto stale = jobs.reader(1, 10);
  // A larger job replaces the storage, tagged with the closed generation.
  auto job = jobs.open(3, 100000);
  auto staleNew = jobs.reader(1, 100000);
  EXPECT_FALSE(jobs.tree.claim(staleNew, 50000));
  EXPECT_FALSE(jobs.tree.claim(stale, 3));
  std::vector<int> runs(100000, 0);
  TakeAll policy{&runs};
  jobs.tree.joinAll(job, policy);
  EXPECT_TRUE(jobDone(jobs.tree, job));
  EXPECT_EQ(std::count(runs.begin(), runs.end(), 1), 100000);
}

TEST(ForkJoinTree, AncientTagsAndReaders) {
  // Tags 2^55+ generations apart are ambiguous modulo 2^56. Job 1's mailboxes are that old when
  // job `next` runs: job `next` must see them as older (empty), and a reader still holding job
  // 1 must see that its job has closed, rather than reading job `next`'s tags as older and
  // retagging its mailboxes.
  const size_t numSlots = 300;
  const uint64_t next = 1 + (uint64_t{1} << 55) + 2;
  Jobs jobs;
  runJob(jobs, 1, numSlots);
  auto ancient = jobs.reader(1, numSlots);
  auto job = jobs.open(next, numSlots);
  ASSERT_TRUE(jobs.tree.claim(job, 7));
  for (size_t i = 0; i < numSlots; ++i) {
    EXPECT_FALSE(jobs.tree.claim(ancient, i));
  }
  std::vector<int> ancientRuns(numSlots, 0);
  TakeAll ancientPolicy{&ancientRuns};
  jobs.tree.joinAll(ancient, ancientPolicy);
  EXPECT_EQ(std::count(ancientRuns.begin(), ancientRuns.end(), 1), 0);
  jobs.tree.finish(job, 7);
  std::vector<int> runs(numSlots, 0);
  TakeAll policy{&runs};
  jobs.tree.joinAll(job, policy);
  runs[7] += 1;
  EXPECT_TRUE(jobDone(jobs.tree, job));
  for (size_t i = 0; i < numSlots; ++i) {
    EXPECT_EQ(runs[i], 1) << "slot " << i;
  }
}

TEST(ForkJoinTree, ConcurrentOwnersLeadersAndCaller) {
  // Threads run their own slots and lead their groups, as pool threads do, while the "caller"
  // joins everything and takes over whatever is left; every slot runs exactly once.
  Jobs jobs;
  uint64_t gen = 1;
  const size_t numThreads = std::max(2u, std::min(16u, std::thread::hardware_concurrency()));
  for (size_t numSlots : {2, 9, 65, 300, 5000}) {
    for (int rep = 0; rep < 20; ++rep) {
      auto job = jobs.open(gen, numSlots);
      std::vector<std::atomic<int>> runs(numSlots);
      // Takes over a slot only after a few looks at it, so owners usually run their own.
      struct Counting {
        std::vector<std::atomic<int>>* runs;
        size_t looks = 0;
        bool shouldHelp() const {
          return true;
        }
        bool mayTake(size_t) {
          return ++looks >= 16;
        }
        void run(size_t slot) {
          (*runs)[slot].fetch_add(1, std::memory_order_relaxed);
        }
        void idle(size_t) {
          std::this_thread::yield();
        }
      };
      std::vector<std::thread> threads;
      for (size_t t = 0; t < numThreads; ++t) {
        threads.emplace_back([&, t]() {
          Counting policy{&runs};
          jobs.tree.participate(
              job, t * numSlots / numThreads, (t + 1) * numSlots / numThreads, policy);
        });
      }
      Counting callerPolicy{&runs};
      jobs.tree.joinAll(job, callerPolicy);
      EXPECT_TRUE(jobDone(jobs.tree, job));
      jobs.close(job);
      for (auto& th : threads) {
        th.join();
      }
      for (size_t i = 0; i < numSlots; ++i) {
        ASSERT_EQ(runs[i].load(), 1) << "slot " << i << " of " << numSlots;
      }
      gen += 2;
    }
  }
}

// The mailbox count used to size storage matches the shape's layout.
TEST(ForkJoinTree, MailboxesForMatchesShape) {
  using Tree = dispenso::detail::ForkJoinTree;
  for (size_t n = 1; n < 5000; n += (n < 600 ? 1 : 37)) {
    EXPECT_EQ(Tree::Shape::mailboxesFor(n), Tree::Shape(n).numMailboxes()) << n;
  }
}
