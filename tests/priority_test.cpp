/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#if defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <Windows.h>
#endif // _WIN32

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif // __linux__

#include <thread>

#include <dispenso/priority.h>

#include <gtest/gtest.h>

// This tests setCurrentThreadPriority(), which is deprecated. Only the 1.7 fixes are checked here;
// what a priority level buys a thread under load is left to the tests of its replacement (see
// docs/development/proposals/thread_priority.md).
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(disable : 4996)
#endif

#if defined(__linux__)
namespace {
int threadNice() {
  return getpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)));
}
} // namespace

// Each level sets the thread's nice value outright: asking for kLow twice is still nice 10.
TEST(Priority, LinuxNiceIsAbsolute) {
  std::thread([]() {
    ASSERT_TRUE(dispenso::setCurrentThreadPriority(dispenso::ThreadPriority::kLow));
    EXPECT_EQ(threadNice(), 10);
    ASSERT_TRUE(dispenso::setCurrentThreadPriority(dispenso::ThreadPriority::kLow));
    EXPECT_EQ(threadNice(), 10);
    // Back to kNormal needs the permission kHigh needs; without it the call fails and the
    // thread stays where it was.
    if (dispenso::setCurrentThreadPriority(dispenso::ThreadPriority::kNormal)) {
      EXPECT_EQ(threadNice(), 0);
    } else {
      EXPECT_EQ(threadNice(), 10);
    }
  }).join();
}

// Leaving kRealtime leaves SCHED_FIFO.
TEST(Priority, LinuxLeavingRealtimeRestoresNormalScheduling) {
  std::thread([]() {
    if (!dispenso::setCurrentThreadPriority(dispenso::ThreadPriority::kRealtime)) {
      GTEST_SKIP() << "no permission for SCHED_FIFO";
    }
    int policy;
    struct sched_param param;
    ASSERT_EQ(pthread_getschedparam(pthread_self(), &policy, &param), 0);
    EXPECT_EQ(policy, SCHED_FIFO);
    EXPECT_TRUE(dispenso::setCurrentThreadPriority(dispenso::ThreadPriority::kNormal));
    ASSERT_EQ(pthread_getschedparam(pthread_self(), &policy, &param), 0);
    EXPECT_EQ(policy, SCHED_OTHER);
  }).join();
}
#endif // __linux__

#if defined(_WIN32)
// kRealtime reports success only when the process really is in the realtime class; without the
// privilege Windows grants the high class instead, and kRealtime leaves the class as it was.
TEST(Priority, WindowsRealtimeReportsWhatItGot) {
  HANDLE process = GetCurrentProcess();
  const DWORD before = GetPriorityClass(process);
  std::thread([&]() {
    bool ok = dispenso::setCurrentThreadPriority(dispenso::ThreadPriority::kRealtime);
    DWORD after = GetPriorityClass(process);
    if (ok) {
      EXPECT_EQ(after, static_cast<DWORD>(REALTIME_PRIORITY_CLASS));
    } else {
      EXPECT_EQ(after, before);
    }
  }).join();
  SetPriorityClass(process, before);
}
#endif // _WIN32
