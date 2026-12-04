/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/thread_state.h>

namespace dispenso {
namespace detail {

DISPENSO_THREAD_LOCAL ThreadState g_threadState;

PerThreadInfo& PerPoolPerThreadInfo::infoImpl() {
  return threadState().info;
}

RegionContext& regionContextImpl() {
  return threadState().region;
}

} // namespace detail
} // namespace dispenso
