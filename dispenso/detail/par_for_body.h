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

// Runs a parallel_for body on one chunk. Every parallel_for path (static, kAdaptive, dynamic; as
// a fork-join job, as tasks, or on the calling thread) calls bodies through this one function, so
// each body has a single call site in the program however many paths are instantiated for it
// (the chunking is chosen at run time, so a call instantiates them all). The compiler then
// inlines the body, and whatever it calls per element, here. With a call site per path, adding a
// path could tip the compiler into calling the body, or its per-element function, out of line
// everywhere. A chunk is many iterations, so the call itself costs nothing measurable.
template <typename Fn, typename State, typename IntegerT>
DISPENSO_NOINLINE void runBody(const Fn& fn, State& state, IntegerT begin, IntegerT end) {
  fn(state, begin, end);
}

} // namespace detail
} // namespace dispenso
