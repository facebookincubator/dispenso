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

// This module's pointer to the calling thread's T, a per-thread record the library owns (see
// DISPENSO_MODULE_TLS): header code fetches the pointer from the library once per thread, then
// reads the slot. The record stays one per thread across all modules (executables and shared
// libraries using dispenso); only the pointer is per module. Header code keeps no state of its own
// (no static or thread-local variables): it reaches state through records like these.
template <typename T>
struct DISPENSO_MODULE_LOCAL ModuleSlot {
#if defined(_WIN32)
  // MSVC checks the module's __tls_guard before every access to a thread-local static data member
  // of a class template (it may need dynamic initialization); a function-local thread-local with
  // a constant initializer needs no check.
  DISPENSO_INLINE static T*& get() {
    static DISPENSO_MODULE_TLS T* ptr = nullptr;
    return ptr;
  }
#else
  static DISPENSO_MODULE_TLS T* ptr;
  DISPENSO_INLINE static T*& get() {
    return ptr;
  }
#endif // _WIN32
};
#if !defined(_WIN32)
template <typename T>
DISPENSO_MODULE_TLS T* ModuleSlot<T>::ptr = nullptr;
#endif // !_WIN32

} // namespace detail
} // namespace dispenso
