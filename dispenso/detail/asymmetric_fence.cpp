/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/asymmetric_fence.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <thread>

#if defined(__linux__)
#include <linux/membarrier.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__FreeBSD__)
#include <sys/param.h>
// membarrier(2), with Linux's commands, since FreeBSD 14.1.
#if __FreeBSD_version >= 1401000
#include <sys/membarrier.h>
#define DISPENSO_FREEBSD_MEMBARRIER 1
#endif
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// DISPENSO_NO_ASYMMETRIC_FENCE forces the symmetric fallback (both sides full fences), e.g. to
// test that path where the heavy fence is available.
#if ((defined(__linux__) && defined(__NR_membarrier)) || defined(DISPENSO_FREEBSD_MEMBARRIER)) && \
    !DISPENSO_HAS_TSAN && !defined(DISPENSO_NO_ASYMMETRIC_FENCE)
#define DISPENSO_ASYM_MEMBARRIER 1
#else
#define DISPENSO_ASYM_MEMBARRIER 0
#endif
#if defined(_WIN32) && !defined(DISPENSO_NO_ASYMMETRIC_FENCE)
#define DISPENSO_ASYM_FLUSH 1
#else
#define DISPENSO_ASYM_FLUSH 0
#endif

namespace dispenso {
namespace detail {

namespace {
#if DISPENSO_ASYM_MEMBARRIER
int sysMembarrier(int cmd) {
#if defined(__linux__)
  return static_cast<int>(syscall(__NR_membarrier, cmd, 0, 0));
#else
  return ::membarrier(cmd, 0, 0);
#endif
}

bool registerMembarrier() {
  // Query first: a kernel without the private expedited command (Linux before 4.14), or a sandbox
  // that filters the system call, leaves both sides as full fences.
  const int supported = sysMembarrier(MEMBARRIER_CMD_QUERY);
  if (supported < 0 || !(supported & MEMBARRIER_CMD_PRIVATE_EXPEDITED)) {
    return false;
  }
  return sysMembarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED) == 0;
}
#endif
} // namespace

bool asymmetricFenceAvailable() {
#if DISPENSO_ASYM_MEMBARRIER
  static const bool available = registerMembarrier();
  return available;
#elif DISPENSO_ASYM_FLUSH
  return true;
#else
  return false;
#endif
}

#if DISPENSO_ASYM_MEMBARRIER
namespace {
// Register when the library loads, while the process usually has one thread. Registering a process
// that already runs several threads waits for an RCU grace period in the kernel (tens of ms: 30-40
// ms on a two-socket 112-thread Xeon), and the first pool registered in its constructor: a program
// that started a thread (the timed-task scheduler's, say) before its first pool waited that long
// for the pool. A later registration (a library loaded into a running process) still works, at
// that cost.
struct RegisterAtLoad {
  RegisterAtLoad() {
    (void)asymmetricFenceAvailable();
  }
} registerAtLoad;
} // namespace
#endif // DISPENSO_ASYM_MEMBARRIER

#if DISPENSO_ASYM_MEMBARRIER || DISPENSO_ASYM_FLUSH
namespace {
// One process-wide fence: every running thread of the process executes a full barrier.
void processWideFence() {
#if DISPENSO_ASYM_MEMBARRIER
  if (sysMembarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) != 0) {
    // EPERM means this process is not registered, as in a child forked after registration if the
    // kernel does not carry it over: register (idempotent) and retry. Anything else would leave
    // the light side unordered.
    if (errno != EPERM || sysMembarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED) != 0 ||
        sysMembarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) != 0) {
      std::abort();
    }
  }
#else
  FlushProcessWriteBuffers();
#endif
}

// Heavy fences from many threads at once (many small pools going idle together) share fences: a
// process-wide fence that starts after the caller's own operations orders them as well as one the
// caller issues. Linux serializes these system calls across the machine and each one interrupts
// every CPU running a thread of the process, so issuing one per caller queued the callers behind
// each other while the pool they were the last searching thread of woke nobody.
//
// Tickets: started counts fences begun (a ticket is taken before its fence starts) and finished is
// the highest ticket whose fence returned. A caller fences, reads started, and needs any ticket
// above what it read: such a fence began after the read, so after the caller's operations. A new
// fence starts only when none is in flight (the kernel would serialize them anyway), so everyone
// who arrives during one fence shares the next: a caller waits for at most about two fences.
struct alignas(kDestructiveInterferenceSize) FenceTickets {
  std::atomic<uint64_t> started{0};
  std::atomic<uint64_t> finished{0};
};
FenceTickets g_tickets;
// Spins (about 50 us) before yielding: longer than a fence and the queue for it on a 112-thread
// Xeon, so waiting normally spins (yielding sooner doubled the system time of 28-64 pools going
// idle together, for nothing: their CPUs had nothing else to run). Past it the fencing thread was
// probably preempted, and the CPU is better given away.
constexpr int kSpinsBeforeYield = 1024;

void noteFinished(uint64_t ticket) {
  uint64_t f = g_tickets.finished.load(std::memory_order_relaxed);
  while (f < ticket &&
         !g_tickets.finished.compare_exchange_weak(
             f, ticket, std::memory_order_release, std::memory_order_relaxed)) {
  }
}
} // namespace
#endif // DISPENSO_ASYM_MEMBARRIER || DISPENSO_ASYM_FLUSH

void asymmetricFenceHeavyImpl() {
#if DISPENSO_ASYM_MEMBARRIER || DISPENSO_ASYM_FLUSH
  // Orders the caller's earlier operations before its read of started.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const uint64_t target = g_tickets.started.load(std::memory_order_seq_cst) + 1;
  for (int spins = 0;; ++spins) {
    if (g_tickets.finished.load(std::memory_order_acquire) >= target) {
      break;
    }
    uint64_t started = g_tickets.started.load(std::memory_order_relaxed);
    if (started >= target || started > g_tickets.finished.load(std::memory_order_relaxed)) {
      // A fence is in flight: one that began after our read (it orders us), or an earlier one
      // (wait for it, then share the next with everyone else who arrived meanwhile). Waiting does
      // not finish it sooner: after the spin, give the CPU away (to the fencing thread if it was
      // preempted; a waiter off its CPU also takes no interrupt from the fence).
      if (spins < kSpinsBeforeYield) {
        cpuRelax();
      } else {
        std::this_thread::yield();
      }
      continue;
    }
    if (g_tickets.started.compare_exchange_weak(
            started, started + 1, std::memory_order_seq_cst, std::memory_order_relaxed)) {
      processWideFence();
      noteFinished(started + 1);
      break;
    }
  }
  // Orders the caller's later operations after the fence.
  std::atomic_thread_fence(std::memory_order_seq_cst);
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

} // namespace detail
} // namespace dispenso
