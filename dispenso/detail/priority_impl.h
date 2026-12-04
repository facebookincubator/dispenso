/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <dispenso/priority.h>

namespace dispenso {
namespace detail {
// What setCurrentThreadPriority() does, for the library's own use: the public function is
// deprecated, and calling it would warn (and fail -Werror builds).
bool setThreadPriority(ThreadPriority prio);
} // namespace detail
} // namespace dispenso
