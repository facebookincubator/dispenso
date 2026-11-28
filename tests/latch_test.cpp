/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <chrono>
#include <deque>
#include <thread>

#include <dispenso/latch.h>

#include <gtest/gtest.h>

using namespace std::chrono_literals;

TEST(Latch, ArriveAndWait) {
  size_t publishData = 0;
  dispenso::Latch latch(3);

  std::deque<std::thread> threads;

  for (size_t i = 0; i < 2; ++i) {
    threads.emplace_back([&latch, &publishData]() {
      latch.arrive_and_wait();
      EXPECT_EQ(publishData, 3);
    });
  }

  // Give plenty of time for hijinx if there were any bug.
  std::this_thread::sleep_for(10ms);

  publishData = 3;

  // Wait cannot succeed until we also throw our hat in the ring, since we have 3 threads in the
  // group, but only two threads waiting to check for a new value of publishData.  We do this
  // after setting the value of publishData, from only one thread (main thread).  After
  // arrive_and_wait, wait succeeds, and waiting threads are woken, and they should see the correct
  // value of publishData.
  latch.arrive_and_wait();

  for (auto& t : threads) {
    t.join();
  }
}

TEST(Latch, CountDown) {
  size_t publishData = 0;
  dispenso::Latch latch(3);

  std::deque<std::thread> threads;

  for (size_t i = 0; i < 2; ++i) {
    threads.emplace_back([&latch, &publishData]() {
      latch.count_down();

      if (latch.try_wait()) {
        EXPECT_EQ(publishData, 3);
      } else {
        latch.wait();
        EXPECT_EQ(publishData, 3);
      }
    });
  }

  publishData = 3;

  // Wait cannot succeed until we also throw our hat in the ring, since we have 3 threads in the
  // group, but only two threads waiting to check for a new value of publishData.  We do this
  // after setting the value of publishData, from only one thread (main thread).  After count_down,
  // wait succeeds, and waiting threads are woken, and they should see the correct value of
  // publishData.
  latch.count_down();

  // Wait isn't required here.

  for (auto& t : threads) {
    t.join();
  }
}

TEST(Latch, ArriveAndWaitWithCountDown) {
  size_t publishData = 0;
  dispenso::Latch latch(3);

  std::deque<std::thread> threads;

  for (size_t i = 0; i < 2; ++i) {
    threads.emplace_back([&latch, &publishData]() {
      latch.arrive_and_wait();
      EXPECT_EQ(publishData, 3);
    });
  }

  publishData = 3;

  // Wait cannot succeed until we also throw our hat in the ring, since we have 3 threads in the
  // group, but only two threads waiting to check for a new value of publishData.  We do this
  // after setting the value of publishData, from only one thread (main thread).  After count_down,
  // wait succeeds, and waiting threads are woken, and they should see the correct value of
  // publishData.
  latch.count_down();

  // Wait isn't required here.

  for (auto& t : threads) {
    t.join();
  }
}

// count_down by more than one reaches zero and releases the waiters.
TEST(Latch, CountDownByMoreThanOneReleases) {
  dispenso::Latch latch(2);
  std::thread waiter([&latch]() { latch.wait(); });
  // Let the waiter block first (it returns either way once the count is zero).
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  latch.count_down(2);
  waiter.join();
  EXPECT_TRUE(latch.try_wait());
}

// A waiter may destroy the latch as soon as it is released, while the last count_down may still be
// running: that call must not touch the latch afterwards (sanitizers report it if it does).
TEST(Latch, DestroyedRightAfterWait) {
  for (int i = 0; i < 2000; ++i) {
    auto* latch = new dispenso::Latch(1);
    std::thread counter([latch]() { latch->count_down(); });
    latch->wait();
    delete latch;
    counter.join();
  }
}

// The count is unsigned: counts above INT_MAX work, at the boundary included.
TEST(Latch, CountsAboveIntMax) {
  dispenso::Latch latch(uint32_t{1} << 31);
  latch.count_down();
  EXPECT_FALSE(latch.try_wait());
  latch.count_down((uint32_t{1} << 31) - 2);
  EXPECT_FALSE(latch.try_wait());
  latch.count_down();
  EXPECT_TRUE(latch.try_wait());
  latch.wait();
}
