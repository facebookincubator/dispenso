/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/epoch_waiter.h>

#include <atomic>
#include <chrono>
#include <thread>

#include <gtest/gtest.h>

namespace {
// Two threads hand a turn back and forth through untimed waits: each bumps the other's waiter after
// the other has read its epoch, often while the other is between its check and its wait. A lost
// wake leaves both waiting; the watchdog then reports it and bumps them free.
template <typename Waiter>
void pingPongNeverLosesAWake() {
  constexpr int kRounds = 100000;
  Waiter toB;
  Waiter toA;
  std::atomic<int> turn(0);
  std::atomic<bool> done(false);
  std::atomic<bool> stalled(false);
  std::thread b([&]() {
    for (int i = 0; i < kRounds; ++i) {
      uint32_t e = toB.current();
      while (turn.load(std::memory_order_acquire) != 2 * i + 1) {
        e = toB.wait(e);
      }
      turn.store(2 * i + 2, std::memory_order_release);
      toA.bumpAndWake();
    }
  });
  std::thread watchdog([&]() {
    int last = -1;
    auto lastMove = std::chrono::steady_clock::now();
    while (!done.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      const int now = turn.load();
      const auto t = std::chrono::steady_clock::now();
      if (now != last) {
        last = now;
        lastMove = t;
      } else if (!done.load() && t - lastMove > std::chrono::seconds(1)) {
        stalled.store(true);
        toA.bumpAndWake();
        toB.bumpAndWake();
        lastMove = t;
      }
    }
  });
  for (int i = 0; i < kRounds; ++i) {
    uint32_t e = toA.current();
    turn.store(2 * i + 1, std::memory_order_release);
    toB.bumpAndWake();
    while (turn.load(std::memory_order_acquire) != 2 * i + 2) {
      e = toA.wait(e);
    }
  }
  done.store(true);
  b.join();
  watchdog.join();
  EXPECT_FALSE(stalled.load());
}
} // namespace

TEST(EpochWaiter, PingPongNeverLosesAWake) {
  pingPongNeverLosesAWake<dispenso::detail::EpochWaiter>();
}

TEST(EpochWaiter, PortablePingPongNeverLosesAWake) {
  pingPongNeverLosesAWake<dispenso::detail::PortableEpochWaiter>();
}
