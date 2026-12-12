/*
 * Copyright (c) The dispenso Authors.
 *
 * SPDX-License-Identifier: MIT
 */

// Fault points for tests of failure paths that only an allocation failure reaches.
//
// DISPENSO_FAULT_POINT(site, index) expands to nothing unless the translation unit defines
// DISPENSO_FAULT_INJECTION before including dispenso, so it costs nothing in normal builds. With it
// defined, it calls dispenso::detail::faultPoint(site, index), which that translation unit must
// define (typically to throw std::bad_alloc at a chosen site and index).
//
// Place fault points only in templates instantiated with the caller's own types (a pipeline's
// stages, a then() functor), so a test's instantiations never collide with the library's.

#pragma once

#include <cstddef>

#if defined(DISPENSO_FAULT_INJECTION)
namespace dispenso {
namespace detail {
void faultPoint(const char* site, size_t index);
} // namespace detail
} // namespace dispenso
#define DISPENSO_FAULT_POINT(site, index) ::dispenso::detail::faultPoint((site), (index))
#else
#define DISPENSO_FAULT_POINT(site, index) static_cast<void>(index)
#endif // DISPENSO_FAULT_INJECTION
