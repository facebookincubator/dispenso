/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/priority_impl.h>
#include <dispenso/priority.h>

#if (defined(__unix__) || defined(unix)) && !defined(USG)
#include <sys/param.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#elif defined(__APPLE__)
#include <mach/mach_time.h>
#include <mach/thread_act.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#elif defined(_WIN32)
#include <Windows.h>
#elif defined(BSD)
#include <sys/rtprio.h>
#include <sys/types.h>
#endif

namespace dispenso {

namespace {
DISPENSO_THREAD_LOCAL ThreadPriority g_threadPriority = ThreadPriority::kNormal;
} // namespace

ThreadPriority getCurrentThreadPriority() {
  return g_threadPriority;
}

bool setCurrentThreadPriority(ThreadPriority prio) {
  return detail::setThreadPriority(prio);
}

#ifdef __APPLE__
namespace {
// Returns a thread that kRealtime put under the time-constraint policy to the standard policy.
bool leaveTimeConstraintPolicy(mach_port_t threadport) {
  thread_time_constraint_policy_data_t current;
  mach_msg_type_number_t count = THREAD_TIME_CONSTRAINT_POLICY_COUNT;
  boolean_t isDefault = FALSE;
  if (thread_policy_get(
          threadport,
          THREAD_TIME_CONSTRAINT_POLICY,
          (thread_policy_t)&current,
          &count,
          &isDefault) != KERN_SUCCESS ||
      isDefault) {
    // Not under the time-constraint policy (or it cannot tell): nothing to leave.
    return true;
  }
  thread_standard_policy_data_t standard = {};
  return thread_policy_set(
             threadport,
             THREAD_STANDARD_POLICY,
             (thread_policy_t)&standard,
             THREAD_STANDARD_POLICY_COUNT) == KERN_SUCCESS;
}
} // namespace

bool detail::setThreadPriority(ThreadPriority prio) {
  mach_port_t threadport = pthread_mach_thread_np(pthread_self());
  if (prio == ThreadPriority::kRealtime) {
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    double msToAbsTime = ((double)info.denom / (double)info.numer) * 1000000.0;
    thread_time_constraint_policy_data_t time_constraints;
    time_constraints.period = 0;
    time_constraints.computation = static_cast<uint32_t>(1.0 * msToAbsTime);
    time_constraints.constraint = static_cast<uint32_t>(10.0 * msToAbsTime);
    time_constraints.preemptible = 0;

    if (thread_policy_set(
            threadport,
            THREAD_TIME_CONSTRAINT_POLICY,
            (thread_policy_t)&time_constraints,
            THREAD_TIME_CONSTRAINT_POLICY_COUNT) != KERN_SUCCESS) {
      return false;
    }
  } else if (!leaveTimeConstraintPolicy(threadport)) {
    return false;
  }

  // https://fergofrog.com/code/cbowser/xnu/osfmk/kern/sched.h.html#_M/MAXPRI_USER
  struct thread_precedence_policy ttcpolicy;

  switch (prio) {
    case ThreadPriority::kLow:
      ttcpolicy.importance = 20;
      break;
    case ThreadPriority::kNormal:
      ttcpolicy.importance = 37;
      break;
    case ThreadPriority::kHigh: // fallthrough
    case ThreadPriority::kRealtime:
      ttcpolicy.importance = 63;
      break;
  }

  if (thread_policy_set(
          threadport,
          THREAD_PRECEDENCE_POLICY,
          (thread_policy_t)&ttcpolicy,
          THREAD_PRECEDENCE_POLICY_COUNT) != KERN_SUCCESS) {
    return false;
  }

  g_threadPriority = prio;
  return true;
}
#elif defined(_WIN32)
// https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadpriority
bool detail::setThreadPriority(ThreadPriority prio) {
  if (prio == ThreadPriority::kRealtime) {
    HANDLE process = GetCurrentProcess();
    DWORD previous = GetPriorityClass(process);
    if (!SetPriorityClass(process, REALTIME_PRIORITY_CLASS)) {
      return false;
    }
    if (GetPriorityClass(process) != REALTIME_PRIORITY_CLASS) {
      // Without SeIncreaseBasePriorityPrivilege (an elevated process) Windows grants the high
      // class instead and still reports success. Put the class back: kRealtime was not applied.
      if (previous) {
        SetPriorityClass(process, previous);
      }
      return false;
    }
  }

  if (prio == ThreadPriority::kHigh) {
    // Best effort
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
  }

  bool success = false;
  switch (prio) {
    case ThreadPriority::kLow:
      success = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
      break;
    case ThreadPriority::kNormal:
      success = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
      break;
    case ThreadPriority::kHigh: // fallthrough
    case ThreadPriority::kRealtime:
      success = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
      break;
  }

  if (!success) {
    return false;
  }

  g_threadPriority = prio;
  return true;
}
#elif defined(__linux__)
namespace {
// Returns a thread that kRealtime put under SCHED_FIFO (or one under SCHED_RR) to SCHED_OTHER.
// Moving to a non-real-time policy needs no privilege; the thread keeps its nice value.
bool leaveRealtimePolicy() {
  int policy;
  struct sched_param param;
  if (pthread_getschedparam(pthread_self(), &policy, &param)) {
    return false;
  }
  if (policy != SCHED_FIFO && policy != SCHED_RR) {
    return true;
  }
  param.sched_priority = 0;
  return pthread_setschedparam(pthread_self(), SCHED_OTHER, &param) == 0;
}

// Sets the calling thread's nice value. On Linux the nice value is the thread's own (see
// pthreads(7)), and setpriority() on the thread's id sets it outright, where nice() adds to it.
bool setThreadNice(int value) {
  return setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), value) == 0;
}

// kHigh: nice -20 for a thread with CAP_SYS_NICE; otherwise as low as RLIMIT_NICE allows (to 20
// minus its soft limit, which is raised to the hard limit), and nothing where that is not below 0.
bool setHighNice() {
  if (setThreadNice(-20)) {
    return true;
  }
  struct rlimit rlim;
  if (getrlimit(RLIMIT_NICE, &rlim)) {
    return false;
  }
  const rlim_t ceiling = std::min<rlim_t>(rlim.rlim_max, 40);
  if (ceiling <= 20) {
    return false;
  }
  if (rlim.rlim_cur < ceiling) {
    rlim.rlim_cur = rlim.rlim_max;
    (void)setrlimit(RLIMIT_NICE, &rlim);
  }
  return setThreadNice(20 - static_cast<int>(ceiling));
}
} // namespace

bool detail::setThreadPriority(ThreadPriority prio) {
  if (prio == ThreadPriority::kRealtime) {
    struct sched_param param;
    param.sched_priority = 99;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &param)) {
      return false;
    }
    // The nice value does not apply under SCHED_FIFO.
    g_threadPriority = prio;
    return true;
  }

  if (!leaveRealtimePolicy()) {
    return false;
  }

  bool success = false;
  switch (prio) {
    case ThreadPriority::kLow:
      success = setThreadNice(10);
      break;
    case ThreadPriority::kNormal:
      success = setThreadNice(0);
      break;
    case ThreadPriority::kHigh:
      success = setHighNice();
      break;
    case ThreadPriority::kRealtime:
      break;
  }
  if (!success) {
    return false;
  }
  g_threadPriority = prio;
  return true;
}
#elif defined(__FreeBSD__)
// Tested on FreeBSD 15.1. kLow/kNormal/kHigh all use RTP_PRIO_NORMAL (recomputed
// by ULE), so only kRealtime is meaningfully differentiated. IDLE/REALTIME would
// separate them but require privilege and IDLE starves under load, so keep NORMAL.
bool detail::setThreadPriority(ThreadPriority prio) {
  struct rtprio rtp;

  if (prio == ThreadPriority::kRealtime) {
    rtp.type = RTP_PRIO_REALTIME;
    rtp.prio = 10;
    if (rtprio_thread(RTP_SET, 0, &rtp)) {
      return false;
    }
  } else {
    rtp.type = RTP_PRIO_NORMAL;
    switch (prio) {
      case ThreadPriority::kLow:
        rtp.prio = 31;
        break;
      case ThreadPriority::kNormal:
        rtp.prio = 15;
        break;
      case ThreadPriority::kHigh: // fallthrough
      case ThreadPriority::kRealtime:
        rtp.prio = 0;
        break;
    }
    if (rtprio_thread(RTP_SET, 0, &rtp)) {
      return false;
    }
  }
  g_threadPriority = prio;
  return true;
}
#else
bool detail::setThreadPriority(ThreadPriority prio) {
  (void)prio;
  return false;
}

#endif // platform

} // namespace dispenso
