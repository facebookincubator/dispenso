/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Victim selection for work stealing. Not a public header.
//
// A Weyl sequence: each step adds the 32-bit golden ratio (an odd constant), so the state visits
// every 32-bit value once per period and its high bits are spread evenly, one add per step. The
// state maps onto [0, n) with Lemire's multiply-shift (D. Lemire, "Fast Random Integer Generation
// in an Interval", ACM TOMACS 2019): the high 32 bits of state * n, one multiply and no division,
// using exactly the high bits the sequence spreads well.

#pragma once

#include <cstddef>
#include <cstdint>

namespace dispenso {
namespace detail {

// x scaled onto [0, n): floor(x * n / 2^32).
inline size_t mapToRange(uint32_t x, size_t n) {
  return static_cast<size_t>((static_cast<uint64_t>(x) * static_cast<uint64_t>(n)) >> 32);
}

struct WeylProbe {
  static constexpr uint32_t kStep = 0x9E3779B9u; // 2^32 / golden ratio, odd

  uint32_t state = 0;

  WeylProbe() = default;
  // Distinct seeds (thread or slot indices) start at well separated points of the sequence.
  explicit WeylProbe(uint32_t seed) : state(seed * kStep) {}

  // The next index in [0, n).
  size_t next(size_t n) {
    state += kStep;
    return mapToRange(state, n);
  }
};

} // namespace detail
} // namespace dispenso
