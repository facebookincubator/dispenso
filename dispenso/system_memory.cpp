/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/system_memory.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <unistd.h>
#endif

namespace dispenso {
namespace detail {

namespace {

size_t machineMemory() {
#if defined(_WIN32)
  MEMORYSTATUSEX s;
  s.dwLength = sizeof(s);
  if (GlobalMemoryStatusEx(&s)) {
    return static_cast<size_t>(s.ullTotalPhys);
  }
  return 0;
#elif defined(__APPLE__)
  uint64_t m = 0;
  size_t len = sizeof(m);
  if (sysctlbyname("hw.memsize", &m, &len, nullptr, 0) == 0 && len == sizeof(m)) {
    return static_cast<size_t>(m);
  }
  return 0;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long pageSize = sysconf(_SC_PAGESIZE);
  if (pages > 0 && pageSize > 0) {
    return static_cast<size_t>(pages) * static_cast<size_t>(pageSize);
  }
  return 0;
#else
  return 0;
#endif
}

#if defined(__linux__)
// The first line of a small file, or "" if it cannot be read.
std::string firstLine(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (!f) {
    return {};
  }
  char buf[256];
  std::string line;
  if (std::fgets(buf, sizeof(buf), f)) {
    line = buf;
  }
  std::fclose(f);
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
    line.pop_back();
  }
  return line;
}

// A limit file's value; 0 for "max", unreadable or non-numeric (no limit).
size_t limitValue(const std::string& path) {
  const std::string v = firstLine(path);
  if (v.empty() || v[0] < '0' || v[0] > '9') {
    return 0;
  }
  return static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
}

// The lowest memory limit on this process's cgroup or any ancestor (cgroup v2), else the v1
// memory controller's limit; 0 if none. v1 reports "no limit" as a huge number, which the
// machine's memory then undercuts.
size_t cgroupLimit() {
  size_t lowest = 0;
  auto take = [&lowest](size_t v) {
    if (v > 0 && (lowest == 0 || v < lowest)) {
      lowest = v;
    }
  };
  // cgroup v2: /proc/self/cgroup has a line "0::<path>".
  std::FILE* f = std::fopen("/proc/self/cgroup", "r");
  if (f) {
    char buf[1024];
    while (std::fgets(buf, sizeof(buf), f)) {
      std::string line(buf);
      if (line.compare(0, 3, "0::") != 0) {
        continue;
      }
      std::string path = line.substr(3);
      while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) {
        path.pop_back();
      }
      // The limit may be set on any ancestor (a systemd slice, a container's parent).
      for (;;) {
        take(limitValue("/sys/fs/cgroup" + path + "/memory.max"));
        const size_t slash = path.find_last_of('/');
        if (slash == std::string::npos || path.empty() || path == "/") {
          break;
        }
        path = path.substr(0, slash);
      }
      break;
    }
    std::fclose(f);
  }
  take(limitValue("/sys/fs/cgroup/memory.max"));
  // cgroup v1.
  take(limitValue("/sys/fs/cgroup/memory/memory.limit_in_bytes"));
  return lowest;
}
#endif // __linux__

} // namespace

size_t availablePhysicalMemory() {
  static const size_t bytes = []() {
    size_t m = machineMemory();
#if defined(__linux__)
    const size_t limit = cgroupLimit();
    if (limit > 0 && (m == 0 || limit < m)) {
      m = limit;
    }
#endif // __linux__
    return m;
  }();
  return bytes;
}

} // namespace detail
} // namespace dispenso
