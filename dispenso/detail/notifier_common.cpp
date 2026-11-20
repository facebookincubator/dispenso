/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/notifier_common.h>

#if defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>

namespace dispenso {
namespace detail {

bool waitOnAddressWin(volatile void* address, void* compare, size_t size, unsigned long ms) {
  return WaitOnAddress(address, compare, size, ms) || GetLastError() != ERROR_TIMEOUT;
}

void wakeByAddressAllWin(void* address) {
  WakeByAddressAll(address);
}

void wakeByAddressSingleWin(void* address) {
  WakeByAddressSingle(address);
}

} // namespace detail
} // namespace dispenso
#endif // _WIN32
