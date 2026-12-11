/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/timing.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>

#include <dispenso/detail/timestamp.h>

#if defined(_WIN32)
#include <Windows.h>
#endif // _WIN32

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#endif // __APPLE__

namespace dispenso {

#if defined(DISPENSO_HAS_TIMESTAMP)

#if !defined(__aarch64__)

static bool snapFreq(double& firstApprox) {
  switch (static_cast<int>(firstApprox)) {
    case 0:
      if (std::abs(int(firstApprox * 10.0)) <= 1) {
        firstApprox = 0.0;
        return true;
      }
      break;
    case 9:
      if (std::abs(int(firstApprox * 10.0) - 99) <= 1) {
        firstApprox = 10.0;

        return true;
      }
      break;
    case 3:
      if (std::abs(int(firstApprox * 10.0) - 33) <= 1) {
        firstApprox = 3.0 + 1.0 / 3.0;
        return true;
      }
      break;
    case 6:
      if (std::abs(int(firstApprox * 10.0) - 66) <= 1) {
        firstApprox = 6.0 + 2.0 / 3.0;
        return true;
      }
      break;
  }
  return false;
}

static double fallbackTicksPerSecond() {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;

  // A counter reading and the clock time it was taken at: the middle of the tightest of a few
  // clock-counter-clock brackets, so a preemption inside one bracket does not skew the pair.
  struct Pair {
    double seconds;
    uint64_t ticks;
  };
  auto pair = []() {
    Pair best{0.0, 0};
    double bestWidth = 1e9;
    for (int i = 0; i < 5; ++i) {
      auto before = Clock::now();
      uint64_t ticks = detail::timestamp();
      auto after = Clock::now();
      double b = std::chrono::duration<double>(before.time_since_epoch()).count();
      double a = std::chrono::duration<double>(after.time_since_epoch()).count();
      if (a - b < bestWidth) {
        bestWidth = a - b;
        best = {0.5 * (a + b), ticks};
      }
    }
    return best;
  };

  // Every process that uses the timer pays for this wait at startup (getTime() is initialized
  // before main), so it is short: with brackets tens of nanoseconds wide, 5 ms gives the rate to a
  // few parts in 10^5, and the snapping below rounds it to the nominal frequency. (50 ms used to
  // make every process 50 ms slower to start.)
  Pair start = pair();
  std::this_thread::sleep_for(5ms);
  Pair end = pair();

  double firstApprox = static_cast<double>(end.ticks - start.ticks) / (end.seconds - start.seconds);

  // Try to refine the approximation.  In some circumstances we can "snap" the frequency to a very
  // good guess that is off by less than one part in thousands.  Accuracy should already be quite
  // good in any case, but this allows us to improve in some cases.

  // Get first 3 digits
  firstApprox *= 1e-7;

  int firstInt = static_cast<int>(firstApprox);
  firstApprox -= firstInt;

  firstApprox *= 10.0;

  if (!snapFreq(firstApprox)) {
    int secondInt = static_cast<int>(firstApprox);
    firstApprox -= secondInt;
    firstApprox *= 10.0;
    snapFreq(firstApprox);
    firstApprox *= 0.1;
    firstApprox += secondInt;
  }

  firstApprox *= 0.1;

  firstApprox += firstInt;
  firstApprox *= 1e7;
  return firstApprox;
}
#endif // !__aarch64__

#if defined(__aarch64__)
static double ticksPerSecond() {
  uint64_t val;
  __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(val));
  return static_cast<double>(val);
}
#elif defined(__APPLE__)
static double ticksPerSecond() {
  mach_timebase_info_data_t info;
  if (mach_timebase_info(&info) != KERN_SUCCESS) {
    return fallbackTicksPerSecond();
  }
  return 1e9 * static_cast<double>(info.denom) / static_cast<double>(info.numer);
}
#else
double ticksPerSecond() {
  return fallbackTicksPerSecond();
}
#endif

namespace {

// A rate outside this range did not come from real hardware: the calibration
// window was disturbed, or the counter is synthesized. Falling back to the
// kernel's clock is far better than reporting confidently wrong durations.
//
// The lower bound is deliberately permissive. It is tempting to anchor it near
// x86 TSC rates, which are GHz-scale, but the aarch64 counter is the ARM
// generic timer, whose frequency is implementation-defined: this is 1 GHz on
// the Apple silicon tested here and only tens of MHz on common mobile SoCs.
// Too high a floor would reject those and silently downgrade them to the
// chrono path. The job here is catching nonsense -- zero, NaN, a rate off by
// orders of magnitude -- not validating the number closely.
constexpr double kMinPlausibleTicksPerSecond = 1e6; // 1 MHz
constexpr double kMaxPlausibleTicksPerSecond = 1e11; // 100 GHz

struct TimestampClock {
  bool usable = false;
  double secondsPerTick = 0.0;
  double startTime = 0.0;
};

TimestampClock calibrate() {
  TimestampClock clock;
  if (!detail::hasInvariantTimestamp()) {
    return clock;
  }
  const double tps = ticksPerSecond();
  // Written as a negated range check so that a NaN rate is also rejected.
  if (!(tps >= kMinPlausibleTicksPerSecond && tps <= kMaxPlausibleTicksPerSecond)) {
    return clock;
  }
  clock.usable = true;
  clock.secondsPerTick = 1.0 / tps;
  clock.startTime = static_cast<double>(detail::timestamp()) * clock.secondsPerTick;
  return clock;
}

double chronoTime() {
  static const auto startTime = std::chrono::high_resolution_clock::now();
  return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - startTime)
      .count();
}

const TimestampClock& timestampClock() {
  static const TimestampClock clock = calibrate();
  return clock;
}

} // namespace

namespace detail {
double timestampTicksPerNs() {
  const TimestampClock& clock = timestampClock();
  return clock.usable ? 1e-9 / clock.secondsPerTick : 0.0;
}
} // namespace detail

double getTime() {
  const TimestampClock& clock = timestampClock();
  if (!clock.usable) {
    return chronoTime();
  }
  const double t = static_cast<double>(detail::timestamp()) * clock.secondsPerTick;
  return t - clock.startTime;
}
#else
namespace detail {
double timestampTicksPerNs() {
  return 0.0;
}
} // namespace detail

double getTime() {
  static auto startTime = std::chrono::high_resolution_clock::now();
  auto cur = std::chrono::high_resolution_clock::now();

  return std::chrono::duration<double>(cur - startTime).count();
}
#endif // DISPENSO_HAS_TIMESTAMP

namespace {
// This should ensure that we initialize the time before main.
double g_dummyTime = getTime();
} // namespace

} // namespace dispenso
