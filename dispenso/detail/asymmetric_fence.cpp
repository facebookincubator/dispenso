/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/asymmetric_fence.h>

#include <cerrno>
#include <cstdlib>

#if defined(__linux__)
#include <linux/membarrier.h>
#include <sys/syscall.h>
#include <unistd.h>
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
#if defined(__linux__) && defined(__NR_membarrier) && !DISPENSO_HAS_TSAN && \
    !defined(DISPENSO_NO_ASYMMETRIC_FENCE)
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
int membarrier(int cmd) {
  return static_cast<int>(syscall(__NR_membarrier, cmd, 0, 0));
}

bool registerMembarrier() {
  // Query first: a kernel without the private expedited command (before 4.14), or a sandbox that
  // filters the system call, leaves both sides as full fences.
  const int supported = membarrier(MEMBARRIER_CMD_QUERY);
  if (supported < 0 || !(supported & MEMBARRIER_CMD_PRIVATE_EXPEDITED)) {
    return false;
  }
  return membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED) == 0;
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

void asymmetricFenceHeavyImpl() {
#if DISPENSO_ASYM_MEMBARRIER
  if (membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) != 0) {
    // EPERM means this process is not registered, as in a child forked after registration if the
    // kernel does not carry it over: register (idempotent) and retry. Anything else would leave
    // the light side unordered.
    if (errno != EPERM || membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED) != 0 ||
        membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) != 0) {
      std::abort();
    }
  }
#elif DISPENSO_ASYM_FLUSH
  FlushProcessWriteBuffers();
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

} // namespace detail
} // namespace dispenso
