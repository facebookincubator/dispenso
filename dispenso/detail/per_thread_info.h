/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <dispenso/detail/module_slot.h>
#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

// Shared limit for inline scheduling depth across all subsystems (task sets,
// graph executor, pipeline). Prevents unbounded stack growth when the pool
// inlines recursive work.
constexpr int kMaxInlineDepth = 32;

struct DISPENSO_CACHELINE_ALIGNED PerThreadInfo {
  void* pool = nullptr;
  void* producer = nullptr;
  int parForRecursionLevel = 0;
  int inlineDepth = 0;
  // Index into ThreadPool's per-thread ring array, or -1 if not a pool thread.
  int32_t ringIndex = -1;
  // Futures whose functions are running on this thread (nested when one waits inside another);
  // when_any's wait reads it (see WhenAnyWaiter).
  int32_t runningFutures = 0;
  // ThreadPool::shouldRunInline's view of inlinePool's queued work: the count this thread last
  // read or got back from its own enqueue, reused for inlineAge more checks before reading the
  // pool's shared count again.
  int64_t inlineSeen = 0;
  uint32_t inlineAge = 0;
  const void* inlinePool = nullptr;
  // The concurrent task set whose own deque this thread is draining (see
  // ConcurrentTaskSet::drainOwn).
  const void* drainingSet = nullptr;
};
static_assert(sizeof(PerThreadInfo) <= kCacheLineSize, "one line");

class ParForRecursion {
 public:
  ~ParForRecursion() {
    --parForRecursionLevel_;
  }

 private:
  ParForRecursion(int& parForRecursionLevel) : parForRecursionLevel_(parForRecursionLevel) {
    ++parForRecursionLevel_;
  }

  int& parForRecursionLevel_;
  friend class PerPoolPerThreadInfo;
};

// Clears the calling thread's parallel_for recursion level for its lifetime, so a parallel_for
// started inside it fans out instead of running inline; restores the level afterwards.
class ParForRecursionSuspend {
 public:
  explicit ParForRecursionSuspend(int& level) : level_(level), saved_(level) {
    level_ = 0;
  }
  ~ParForRecursionSuspend() {
    level_ = saved_;
  }
  ParForRecursionSuspend(const ParForRecursionSuspend&) = delete;
  ParForRecursionSuspend& operator=(const ParForRecursionSuspend&) = delete;

 private:
  int& level_;
  int saved_;
};

class PerPoolPerThreadInfo {
 public:
  static void registerPool(void* pool, void* producer, int32_t ringIndex = -1) {
    auto& i = info();
    i.pool = pool;
    i.producer = producer;
    i.ringIndex = ringIndex;
  }

  DISPENSO_INLINE static void* producer(void* pool) {
    auto& i = info();
    return i.pool == pool ? i.producer : nullptr;
  }

  DISPENSO_INLINE static int32_t ringIndex(void* pool) {
    auto& i = info();
    return i.pool == pool ? i.ringIndex : -1;
  }

  DISPENSO_INLINE static bool isParForRecursive(void* pool) {
    auto& i = info();
    return (!i.pool || i.pool == pool) && i.parForRecursionLevel > 0;
  }

  DISPENSO_INLINE static bool isPoolRecursive(void* pool) {
    return info().pool == pool;
  }

  // The calling thread's record, for callers that read several of its fields at once.
  DISPENSO_INLINE static PerThreadInfo& current() {
    return info();
  }

  static ParForRecursion parForRecurse() {
    return ParForRecursion(info().parForRecursionLevel);
  }

  DISPENSO_INLINE static int& parForRecursionLevel() {
    return info().parForRecursionLevel;
  }

  DISPENSO_INLINE static int& inlineDepth() {
    return info().inlineDepth;
  }

  DISPENSO_INLINE static bool canInlineSchedule() {
    return inlineDepth() < kMaxInlineDepth;
  }

 private:
  // Through this module's slot (see ModuleSlot): the scheduler reads the record on every schedule
  // and around every inline task.
  DISPENSO_INLINE static PerThreadInfo& info() {
    PerThreadInfo* i = ModuleSlot<PerThreadInfo>::get();
    if (DISPENSO_EXPECT(i == nullptr, false)) {
      i = &infoImpl();
      ModuleSlot<PerThreadInfo>::get() = i;
    }
    return *i;
  }
  // The calling thread's record, which the library owns (one per thread across all modules).
  DISPENSO_DLL_ACCESS static PerThreadInfo& infoImpl();
};

struct InlineDepthGuard {
  InlineDepthGuard() : depth_(PerPoolPerThreadInfo::inlineDepth()) {
    ++depth_;
  }
  // For a caller holding the calling thread's record.
  explicit InlineDepthGuard(PerThreadInfo& t) : depth_(t.inlineDepth) {
    ++depth_;
  }
  ~InlineDepthGuard() noexcept {
    --depth_;
  }
  InlineDepthGuard(const InlineDepthGuard&) = delete;
  InlineDepthGuard& operator=(const InlineDepthGuard&) = delete;

 private:
  int& depth_;
};

} // namespace detail
} // namespace dispenso
