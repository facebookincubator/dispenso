/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>

#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

// The physical memory available to this process, in bytes: the machine's RAM, or on Linux the
// process's cgroup memory limit when that is lower (a container sees its host's RAM through
// sysconf). 0 when it cannot be determined. Computed once.
DISPENSO_DLL_ACCESS size_t availablePhysicalMemory();

} // namespace detail
} // namespace dispenso
