/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifdef _WIN32
#include <Windows.h>
#include <timeapi.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

#include <dispenso/detail/quanta.h>

namespace dispenso {
#ifdef _WIN32

namespace {
struct OsQuantaSetter {
  OsQuantaSetter() {
    timeBeginPeriod(1);
  }
  ~OsQuantaSetter() {
    timeEndPeriod(1);
  }
};
} // namespace
#else
namespace {
struct OsQuantaSetter {};
} // namespace

#endif // _WIN32

namespace detail {
void registerFineSchedulerQuanta() {
  static OsQuantaSetter setter;
  (void)setter;
}

void raiseTimerThreadPriority() {
  // Best effort: a thread at normal priority still runs its tasks, only later under load.
#if defined(_WIN32)
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#elif defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif // platform
}
} // namespace detail
} // namespace dispenso
