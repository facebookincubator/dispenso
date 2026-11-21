/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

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
  // ThreadPool::shouldRunInline's view of inlinePool's queued work: the count this thread last
  // read or got back from its own enqueue, reused for inlineAge more checks before reading the
  // pool's shared count again.
  int64_t inlineSeen = 0;
  uint32_t inlineAge = 0;
  const void* inlinePool = nullptr;
};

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

// This module's pointer to the calling thread's PerThreadInfo (see DISPENSO_MODULE_TLS): the
// scheduler reads the record on every schedule and around every inline task.
template <int kUnused = 0>
struct DISPENSO_MODULE_LOCAL PerThreadInfoSlot {
#if defined(_WIN32)
  // MSVC checks the module's __tls_guard before every access to a thread-local static data member
  // of a class template (it may need dynamic initialization); a function-local thread-local with
  // a constant initializer needs no check.
  DISPENSO_INLINE static PerThreadInfo*& get() {
    static DISPENSO_MODULE_TLS PerThreadInfo* info = nullptr;
    return info;
  }
#else
  static DISPENSO_MODULE_TLS PerThreadInfo* info;
  DISPENSO_INLINE static PerThreadInfo*& get() {
    return info;
  }
#endif // _WIN32
};
#if !defined(_WIN32)
template <int kUnused>
DISPENSO_MODULE_TLS PerThreadInfo* PerThreadInfoSlot<kUnused>::info = nullptr;
#endif // !_WIN32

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
  DISPENSO_INLINE static PerThreadInfo& info() {
    PerThreadInfo* i = PerThreadInfoSlot<>::get();
    if (DISPENSO_EXPECT(i == nullptr, false)) {
      i = &infoImpl();
      PerThreadInfoSlot<>::get() = i;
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
