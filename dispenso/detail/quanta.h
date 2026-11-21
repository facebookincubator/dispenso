/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

namespace dispenso {
namespace detail {
void registerFineSchedulerQuanta();
// Raises the calling thread above normal priority where that needs no privilege (Windows: highest
// thread priority; macOS: user-interactive QoS, which also shortens timer coalescing), and only
// that thread: the process's priority class and getCurrentThreadPriority() stay as they are.
// For the timed-task scheduler's thread at ThreadPriority::kNormal, so that its deadlines hold
// while the process's normal-priority threads keep every core busy.
void raiseTimerThreadPriority();
} // namespace detail
} // namespace dispenso
