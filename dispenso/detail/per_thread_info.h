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
  uint32_t stealTarget = 0; // Round-robin target for steal ring distribution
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

class PerPoolPerThreadInfo {
 public:
  static void registerPool(void* pool, void* producer, int32_t ringIndex = -1) {
    auto& i = info();
    i.pool = pool;
    i.producer = producer;
    i.ringIndex = ringIndex;
    i.stealTarget = ringIndex >= 0 ? static_cast<uint32_t>(ringIndex + 1) : 0;
  }

  static void* producer(void* pool) {
    auto& i = info();
    return i.pool == pool ? i.producer : nullptr;
  }

  static int32_t ringIndex(void* pool) {
    auto& i = info();
    return i.pool == pool ? i.ringIndex : -1;
  }

  static bool isParForRecursive(void* pool) {
    auto& i = info();
    return (!i.pool || i.pool == pool) && i.parForRecursionLevel > 0;
  }

  static bool isPoolRecursive(void* pool) {
    return info().pool == pool;
  }

  static uint32_t& stealTarget() {
    return info().stealTarget;
  }

  static ParForRecursion parForRecurse() {
    return ParForRecursion(info().parForRecursionLevel);
  }

  static int& parForRecursionLevel() {
    return info().parForRecursionLevel;
  }

  DISPENSO_DLL_ACCESS static int& inlineDepth();

  static bool canInlineSchedule() {
    return inlineDepth() < kMaxInlineDepth;
  }

 private:
  DISPENSO_DLL_ACCESS static PerThreadInfo& info();
};

struct InlineDepthGuard {
  InlineDepthGuard() : depth_(PerPoolPerThreadInfo::inlineDepth()) {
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
