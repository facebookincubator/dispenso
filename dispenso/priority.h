/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file priority.h
 * @ingroup group_util
 *
 * Utilities for getting and setting thread priority.  This is an attempt to unify concepts for
 * thread priority usefully across multiple platforms.  For finer control, use platform specific
 * functionality.
 *
 * @warning Not recommended for new code.  Above kNormal the levels do different, sometimes
 * harmful, things on each platform: on Windows kHigh and kRealtime raise the priority class of the
 * whole process (every thread in it, the thread pool's included) and nothing restores it; on Linux
 * kHigh and kRealtime are refused without privilege, and kRealtime is SCHED_FIFO at the top
 * priority, level with the kernel's own threads; on macOS kRealtime is a fixed 1 ms-per-10 ms time
 * constraint.  Until the replacement ships, set a thread's priority with the platform's own API on
 * threads you create: QoS classes on macOS (pthread_set_qos_class_self_np), SetThreadPriority
 * (never SetPriorityClass) or MMCSS on Windows, setpriority() or sched_setscheduler() on Linux.
 * kLow and kNormal are safe to keep using where they are already used, except that on Linux a
 * thread lowered to kLow cannot return to kNormal without privilege.
 *
 * @note setCurrentThreadPriority() and getCurrentThreadPriority() are deprecated: one four-level
 * scale cannot express what the platforms offer (CPU share, wake-up latency, real-time deadlines),
 * and on Windows kHigh and kRealtime change the whole process.  They keep working through 1.x; a
 * replacement that is per-thread on every platform and reports what it applied is planned (see
 * docs/development/proposals/thread_priority.md).  ThreadPriority itself, as TimedTaskScheduler
 * takes it, is not deprecated.
 *
 * @note When using higher-than-normal priority, use caution!  Too many threads running at too high
 * priority can have a strong negative impact on the responsivity of the machine.  Prefer to use
 * realtime priority only for short running tasks that need to be very responsively run.
 **/

#pragma once

#include <dispenso/platform.h>

namespace dispenso {

/**
 * A thread priority setting.  Enum values in increasing order of priority.
 *
 * What each level does, by platform:
 * - Linux: kLow is nice 10, kNormal nice 0, kHigh nice -20 with CAP_SYS_NICE (otherwise as low as
 *   RLIMIT_NICE allows, and false where it allows nothing below 0, the default), kRealtime
 *   SCHED_FIFO at priority 99 (needs CAP_SYS_NICE or RLIMIT_RTPRIO). The nice value is the
 *   thread's own. Lowering it back needs the same permission as kHigh, so without it a thread set
 *   to kLow cannot return to kNormal.
 * - macOS: Mach thread precedence (importance 20, 37, 63); kRealtime adds a time-constraint policy
 *   of 1 ms of computation per 10 ms, under which a thread that computes longer is demoted.
 * - Windows: kLow and kNormal set the thread's priority (lowest, normal). kHigh and kRealtime set
 *   it to highest and also change the priority class of the whole process, every thread in it
 *   included, to high or to realtime (realtime only in an elevated process).
 * - FreeBSD: kLow, kNormal and kHigh behave alike; kRealtime is an rtprio real-time priority.
 **/
enum class ThreadPriority { kLow, kNormal, kHigh, kRealtime };

/**
 * Access the current thread priority as set by setCurrentThreadPriority.
 *
 * @return The priority of the current thread
 *
 * @note If the current thread priority has been set via a platform-specific mechanism, this may
 * return an incorrect value.
 **/
DISPENSO_DEPRECATED(
    "Thread priority will be redesigned; this keeps working through 1.x. "
    "See docs/development/proposals/thread_priority.md.")
DISPENSO_DLL_ACCESS ThreadPriority getCurrentThreadPriority();

/**
 * Set the current thread's priority
 *
 * @param prio The priority to set to
 *
 * @return true if the priority was applied, false otherwise.  On failure the thread keeps the
 * priority it had, except on Linux, where a thread leaving kRealtime returns to normal scheduling
 * even if its nice value then cannot be set.
 **/
DISPENSO_DEPRECATED(
    "Thread priority will be redesigned; this keeps working through 1.x. "
    "See docs/development/proposals/thread_priority.md.")
DISPENSO_DLL_ACCESS bool setCurrentThreadPriority(ThreadPriority prio);

} // namespace dispenso
