/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/cpu_set.h>

#include <dispenso/detail/math.h>

#if defined(DISPENSO_CPUSET_WINDOWS)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif // DISPENSO_CPUSET_WINDOWS

#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#endif // __linux__

#if defined(__FreeBSD__)
#include <sys/sysctl.h>
#endif

#if defined(__linux__) && defined(__GLIBC__) && defined(__has_include)
#if __has_include(<sys/rseq.h>)
#include <sys/rseq.h>
#if defined(RSEQ_SIG)
#define DISPENSO_HAS_GLIBC_RSEQ 1
#endif
#endif
#endif

namespace {
#if defined(DISPENSO_HAS_GLIBC_RSEQ)
// The calling thread's rseq area as registered by the C library, or null if it registered none.
// The kernel keeps the thread's current CPU (and, from Linux 6.3, NUMA node) in it, so reading
// them is a plain load.
inline const volatile uint32_t* rseqWords() {
  if (__rseq_size == 0) {
    return nullptr;
  }
  return reinterpret_cast<const volatile uint32_t*>(
      static_cast<const char*>(__builtin_thread_pointer()) + __rseq_offset);
}
// Word indices in struct rseq: cpu_id_start, cpu_id, rseq_cs (2 words), flags, node_id, mm_cid.
constexpr int kRseqCpuIdWord = 1;
constexpr int kRseqNodeIdWord = 5;
// __rseq_size is the size of the registered feature set; node_id is present when it covers it.
constexpr unsigned kRseqNodeIdEnd = 24;
#endif // DISPENSO_HAS_GLIBC_RSEQ
} // namespace

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/sysctl.h>
#if !defined(__clang__)
// pthread_cpu_number_np exists from macOS 11 / iOS 14.2. Clang checks that at run time with
// __builtin_available; GCC has no such check, so it imports the function weakly instead: on an
// older system the address is null rather than the program failing to load (a GCC build whose
// deployment target is below macOS 11, e.g. for Intel Macs on 10.15).
extern "C" int pthread_cpu_number_np(size_t* cpu_number_out) __attribute__((weak_import));
#endif // !__clang__
#endif // __APPLE__

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

// The topology tables below are built once and never destroyed (heap objects held by reference):
// pool threads read them, and a pool's first thread may still be reading the topology while the
// process exits and runs static destructors (a short-lived program that creates the global pool).
namespace dispenso {

namespace detail {

namespace {
constexpr long kMaxReasonableCpuId = 1 << 20;

int32_t parseIntClamped(const char* s) {
  char* end = nullptr;
  long v = std::strtol(s, &end, 10);
  if (end == s || v < 0 || v > kMaxReasonableCpuId) {
    return -1;
  }
  return static_cast<int32_t>(v);
}

void parseAndAddRange(char* buf, CpuSet& set) {
  if (*buf == '\0') {
    return;
  }
  char* sep = strchr(buf, '-');
  if (sep) {
    *sep = '\0';
    int32_t lo = parseIntClamped(buf);
    int32_t hi = parseIntClamped(sep + 1);
    if (lo >= 0 && hi >= 0) {
      set.addRange(lo, hi + 1);
    }
  } else {
    int32_t v = parseIntClamped(buf);
    if (v >= 0) {
      set.add(v);
    }
  }
}
} // namespace

CpuSet parseLinuxCpuList(const char* input) {
  // Copy because parsing mutates the buffer (NUL-terminates at commas).
  std::string copy(input);
  char* buf = &copy[0];
  CpuSet set;
  while (char* commaSep = strchr(buf, ',')) {
    *commaSep = '\0';
    parseAndAddRange(buf, set);
    buf = commaSep + 1;
  }
  parseAndAddRange(buf, set);
  return set;
}

namespace {

constexpr char kCacheLevelAttr[] = "cache-level=\"";
constexpr size_t kCacheLevelAttrLen = sizeof(kCacheLevelAttr) - 1;
constexpr char kCpuCloseTag[] = "</cpu>";
constexpr size_t kCpuCloseTagLen = sizeof(kCpuCloseTag) - 1;

// Parse the cache-level attribute within a group's opening tag [tagStart,
// tagEnd), returning -1 if absent or malformed.
int32_t parseGroupCacheLevel(const std::string& xml, size_t tagStart, size_t tagEnd) {
  size_t attrPos = xml.find(kCacheLevelAttr, tagStart);
  if (attrPos == std::string::npos || attrPos >= tagEnd) {
    return -1;
  }
  attrPos += kCacheLevelAttrLen;
  size_t attrEnd = xml.find('"', attrPos);
  if (attrEnd == std::string::npos || attrEnd >= tagEnd) {
    return -1;
  }
  // strtol stops at the first non-digit, so this cannot read past the closing quote.
  return parseIntClamped(xml.c_str() + attrPos);
}

// Finds the next real "<group" element tag at or after `pos`, returning its
// position or npos. "<group" is a prefix of the root "<groups>" element, so we
// require the following character to be a tag terminator (whitespace or '>') to
// avoid mistaking "<groups" for a group.
size_t findGroupTag(const std::string& xml, size_t pos) {
  constexpr size_t kGroupLen = 6; // strlen("<group")
  while ((pos = xml.find("<group", pos)) != std::string::npos) {
    // For a const std::string, operator[](size()) is well-defined and yields '\0'.
    const char after = xml[pos + kGroupLen];
    if (after == '>' || after == ' ' || after == '\t' || after == '\n' || after == '\r') {
      return pos;
    }
    pos += kGroupLen;
  }
  return pos;
}

// Parse the group's own <cpu>...</cpu> id list, with `pos` just past the
// group's opening tag; a nested child group's <cpu> is not consumed.
// Advances `pos` past </cpu> only when ids were parsed.
std::vector<int32_t> parseGroupOwnCpuList(const std::string& xml, size_t& pos) {
  std::vector<int32_t> cpus;
  size_t cpuPos = xml.find("<cpu", pos);
  if (cpuPos == std::string::npos) {
    return cpus;
  }
  // Take only this group's own <cpu>, not one from a nested child group.
  if (findGroupTag(xml, pos) < cpuPos || xml.find("</group>", pos) < cpuPos) {
    return cpus;
  }
  size_t cpuTagEnd = xml.find('>', cpuPos);
  if (cpuTagEnd == std::string::npos) {
    return cpus;
  }
  size_t cpuClose = xml.find(kCpuCloseTag, cpuTagEnd);
  if (cpuClose == std::string::npos) {
    return cpus;
  }

  const char* p = xml.c_str() + cpuTagEnd + 1;
  const char* endPtr = xml.c_str() + cpuClose;
  while (p < endPtr) {
    while (p < endPtr && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n')) {
      p++;
    }
    if (p >= endPtr) {
      break;
    }
    char* parsedEnd = nullptr;
    long val = std::strtol(p, &parsedEnd, 10);
    if (parsedEnd == p) {
      break;
    }
    if (val >= 0 && val <= kMaxReasonableCpuId) {
      cpus.push_back(static_cast<int32_t>(val));
    }
    p = parsedEnd;
  }

  if (!cpus.empty()) {
    pos = cpuClose + kCpuCloseTagLen;
  }
  return cpus;
}

} // namespace

std::vector<CacheGroup> parseCacheGroupsFromTopologySpec(const std::string& xml, int cacheIndex) {
  std::vector<CacheGroup> groups;
  size_t pos = 0;
  int nextCacheId = 0;
  while ((pos = findGroupTag(xml, pos)) != std::string::npos) {
    size_t tagStart = pos;
    size_t tagEnd = xml.find('>', pos);
    if (tagEnd == std::string::npos) {
      break;
    }
    pos = tagEnd + 1;

    if (parseGroupCacheLevel(xml, tagStart, tagEnd) != cacheIndex) {
      continue;
    }
    std::vector<int32_t> cpus = parseGroupOwnCpuList(xml, pos);
    if (cpus.empty()) {
      continue;
    }
    CacheGroup g;
    g.cpus = std::move(cpus);
    g.cacheId = nextCacheId++;
    groups.push_back(std::move(g));
  }
  std::sort(groups.begin(), groups.end(), [](const CacheGroup& a, const CacheGroup& b) {
    return a.cpus.front() < b.cpus.front();
  });
  return groups;
}

} // namespace detail

// =============================================================================
// CpuSet core methods
// =============================================================================

CpuSet::CpuSet() {
  clear();
}

#if defined(DISPENSO_CPUSET_LINUXY)

void CpuSet::clear() {
  CPU_ZERO(&set_);
}

// cpu_set_t holds exactly CPU_SETSIZE (typically 1024) bits; CPU_SET/CPU_CLR/
// CPU_ISSET with an index outside [0, CPU_SETSIZE) is undefined behavior (it
// reads/writes past the fixed-size set member). CPU IDs can legitimately reach
// or exceed CPU_SETSIZE on very large machines (>=1024 logical CPUs) or with
// sparse/hot-plugged numbering, and sysfs parsing can surface such IDs. Rather
// than corrupt memory, we silently ignore out-of-range IDs: such CPUs are simply
// not representable in this set (graceful degradation — they won't be bound or
// grouped, but nothing is corrupted).
void CpuSet::add(int32_t hardwareThread) {
  if (hardwareThread < 0 || hardwareThread >= CPU_SETSIZE) {
    return;
  }
  CPU_SET(hardwareThread, &set_);
}

void CpuSet::addRange(int32_t start, int32_t end) {
  start = std::max(start, 0);
  end = std::min(end, static_cast<int32_t>(CPU_SETSIZE));
  for (int32_t i = start; i < end; ++i) {
    CPU_SET(i, &set_);
  }
}

void CpuSet::remove(int32_t hardwareThread) {
  if (hardwareThread < 0 || hardwareThread >= CPU_SETSIZE) {
    return;
  }
  CPU_CLR(hardwareThread, &set_);
}

void CpuSet::removeRange(int32_t start, int32_t end) {
  start = std::max(start, 0);
  end = std::min(end, static_cast<int32_t>(CPU_SETSIZE));
  for (int32_t i = start; i < end; ++i) {
    CPU_CLR(i, &set_);
  }
}

bool CpuSet::contains(int32_t hardwareThread) const {
  if (hardwareThread < 0 || hardwareThread >= CPU_SETSIZE) {
    return false;
  }
  return CPU_ISSET(hardwareThread, &set_);
}

int32_t CpuSet::count() const {
  return static_cast<int32_t>(CPU_COUNT(&set_));
}

bool CpuSet::bindCurrentThread() const {
#if defined(__ANDROID__)
  // Android NDK lacks pthread_setaffinity_np; sched_setaffinity with pid=0 binds the caller.
  return sched_setaffinity(0, sizeof(set_), &set_) == 0;
#else
  return pthread_setaffinity_np(pthread_self(), sizeof(set_), &set_) == 0;
#endif
}

int32_t CpuSet::currentHardwareThread() {
#if defined(DISPENSO_HAS_GLIBC_RSEQ)
  // Linux with the C library's rseq registration: a plain load (~2 ns).
  if (const volatile uint32_t* r = rseqWords()) {
    int32_t cpu = static_cast<int32_t>(r[kRseqCpuIdWord]);
    if (cpu >= 0) {
      return cpu;
    }
  }
#endif // DISPENSO_HAS_GLIBC_RSEQ
#if defined(__linux__) || (defined(__FreeBSD__) && __FreeBSD_version >= 1301000)
  // Linux: sched_getcpu() uses the vDSO on modern kernels (~15 ns, no syscall).
  // FreeBSD (13.1+): sched_getcpu() is a syscall.
  int cpu = sched_getcpu();
  return (cpu >= 0) ? static_cast<int32_t>(cpu) : -1;
#else
  return -1;
#endif
}

// =============================================================================
// NUMA topology detection (Linux, FreeBSD)
// =============================================================================

namespace {

#if defined(__linux__)
// Read a small file into a NUL-terminated buffer. Returns empty string on failure.
//
// A sysfs attribute is at most a page and comes back whole from the first read, so the buffer is a
// page and a short read ends the loop: reading on to the zero-byte read at the end doubled the
// reads (topology detection reads ~600 files, and sysfs syscalls cost 5-10 us each).
std::vector<char> readSmallFile(int dirFd, const char* path) {
  int fd = ::openat(dirFd, path, O_RDONLY);
  if (fd < 0) {
    return {};
  }

  constexpr ssize_t kChunkSize = 4096;
  std::vector<char> buf(kChunkSize + 1);
  ssize_t totalRead = 0;

  while (true) {
    ssize_t n = ::read(fd, buf.data() + totalRead, kChunkSize);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      break;
    }
    totalRead += n;
    if (n < kChunkSize) {
      break;
    }
    buf.resize(static_cast<size_t>(totalRead) + kChunkSize + 1);
  }
  ::close(fd);

  if (totalRead == 0) {
    return {};
  }

  // Trim trailing whitespace/newline
  while (totalRead > 0 &&
         (buf[static_cast<size_t>(totalRead) - 1] == '\n' ||
          buf[static_cast<size_t>(totalRead) - 1] == ' ')) {
    --totalRead;
  }
  buf[static_cast<size_t>(totalRead)] = '\0';
  buf.resize(static_cast<size_t>(totalRead) + 1);
  return buf;
}
#endif

#if defined(__linux__)
// Parse a "nodeN" sysfs directory name, returning the node index, or -1.
int32_t parseNodeDirName(const char* name) {
  if (name[0] != 'n' || name[1] != 'o' || name[2] != 'd' || name[3] != 'e' || name[4] == '\0') {
    return -1;
  }
  return detail::parseIntClamped(name + 4);
}
#endif

const std::vector<CpuSet>& getNumaSets() {
  static const std::vector<CpuSet>& numaSets = *new std::vector<CpuSet>([]() {
    std::vector<CpuSet> sets;
#if defined(__linux__)
    DIR* nodeDir = ::opendir("/sys/devices/system/node");
    if (nodeDir != nullptr) {
      int dirFd = ::dirfd(nodeDir);
      // Collect node indices via readdir to handle sparse NUMA IDs (e.g., after
      // hot-unplug or in virtualized environments).
      std::vector<int32_t> nodeIndices;
      struct dirent* entry;
      while ((entry = ::readdir(nodeDir)) != nullptr) {
        int32_t idx = parseNodeDirName(entry->d_name);
        if (idx >= 0) {
          nodeIndices.push_back(idx);
        }
      }
      std::sort(nodeIndices.begin(), nodeIndices.end());
      for (int32_t nodeIdx : nodeIndices) {
        char path[32];
        snprintf(path, sizeof(path), "node%d/cpulist", nodeIdx);
        auto buf = readSmallFile(dirFd, path);
        if (!buf.empty()) {
          sets.emplace_back(detail::parseLinuxCpuList(buf.data()));
        }
      }
      ::closedir(nodeDir);
    }
#elif defined(__FreeBSD__)
    int ndomains = 0;
    size_t len = sizeof(ndomains);
    if (sysctlbyname("vm.ndomains", &ndomains, &len, nullptr, 0) == 0 && ndomains > 0) {
      for (int i = 0; i < ndomains; ++i) {
        cpuset_t mask;
        CPU_ZERO(&mask);
        if (cpuset_getaffinity(CPU_LEVEL_WHICH, CPU_WHICH_DOMAIN, i, sizeof(mask), &mask) == 0) {
          CpuSet s;
          for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &mask)) {
              s.add(cpu);
            }
          }
          if (s.count() > 0) {
            sets.push_back(std::move(s));
          }
        }
      }
    }
#endif // __linux__ || __FreeBSD__
    // Fallback: if no NUMA nodes were found (missing sysfs, container, etc.),
    // return a single node containing all CPUs so that node(0) and all() work.
    // If hardware_concurrency() is 0 (rare — uncomputable on the platform),
    // node(0) returns an empty set; affinity binding becomes a no-op but
    // ThreadPool still functions normally since it does not derive its
    // thread count from CpuSet.
    if (sets.empty()) {
      CpuSet s;
      s.addRange(0, static_cast<int32_t>(std::thread::hardware_concurrency()));
      sets.push_back(std::move(s));
    }
    return sets;
  }());
  return numaSets;
}

#if defined(__linux__)

// Parse a "cpuN" sysfs entry name, returning the CPU index, or -1 if `name` is
// not of the form cpu<digits>.
int32_t parseCpuDirName(const char* name) {
  if (name[0] != 'c' || name[1] != 'p' || name[2] != 'u' || name[3] == '\0') {
    return -1;
  }
  int32_t cpu = 0;
  for (const char* p = name + 3; *p; ++p) {
    if (*p < '0' || *p > '9') {
      return -1;
    }
    cpu = cpu * 10 + (*p - '0');
  }
  return cpu;
}

// Enumerate the cpuN directory indices under /sys/devices/system/cpu, sorted
// ascending. Iterating the directory rather than a range bounded on
// hardware_concurrency() correctly handles sparse CPU IDs (gaps, or numbering
// beyond the count).
//
// These are not necessarily online: a cpuN directory persists while the CPU is
// offline. Callers get that filtering for free, because the kernel removes
// cpuN/cache when a CPU goes down, so an offline CPU contributes no cache
// group.
std::vector<int32_t> enumerateCpuDirs(DIR* cpuDir) {
  std::vector<int32_t> cpuIndices;
  struct dirent* entry;
  while ((entry = ::readdir(cpuDir)) != nullptr) {
    int32_t cpu = parseCpuDirName(entry->d_name);
    if (cpu >= 0) {
      cpuIndices.push_back(cpu);
    }
  }
  // Stable ascending order so byId's first-seen cacheId is the lowest CPU's.
  std::sort(cpuIndices.begin(), cpuIndices.end());
  return cpuIndices;
}

// A directory entry name can be NAME_MAX bytes, and the compiler assumes
// exactly that when proving a format cannot truncate, so these are sized for
// the worst case rather than for the "indexN" that actually turns up:
// "cpu<int>/cache/<name>/shared_cpu_list" plus a terminator.
constexpr size_t kCacheIndexNameMax = 256;
constexpr size_t kCachePathMax = 320;

// Read the cache ID for a CPU at the given cache index, or -1 if unavailable.
// Optional in sysfs: x86 firmware supplies it, ARM frequently does not.
int32_t readCacheId(int cpuDirFd, int32_t cpu, const char* indexStr) {
  char idPath[kCachePathMax];
  snprintf(idPath, sizeof(idPath), "cpu%d/cache/%s/id", cpu, indexStr);
  auto idBuf = readSmallFile(cpuDirFd, idPath);
  if (idBuf.empty()) {
    return -1;
  }
  return detail::parseIntClamped(idBuf.data());
}

// Read the `level` of cpu's `indexStr` cache entry, or 0 if it has no readable level.
//
// The directory number is not the cache level. index2 is L2 on a conventional
// x86 layout only because the kernel happened to enumerate L1d, L1i, L2, L3 in
// that order; nothing guarantees it, and it does not hold generally. The level
// has to come from the `level` file.
int cacheIndexLevel(int cpuDirFd, int32_t cpu, const char* indexStr) {
  char path[kCachePathMax];
  snprintf(path, sizeof(path), "cpu%d/cache/%s/level", cpu, indexStr);
  auto levelBuf = readSmallFile(cpuDirFd, path);
  return levelBuf.empty() ? 0 : detail::parseIntClamped(levelBuf.data());
}

// Whether cpu's `indexStr` cache entry is an instruction cache. Those are rejected because only
// unified and data caches describe the sharing that scheduling cares about. An absent `type` is
// treated as usable; only an explicit "Instruction" is rejected.
bool cacheIndexIsInstruction(int cpuDirFd, int32_t cpu, const char* indexStr) {
  char path[kCachePathMax];
  snprintf(path, sizeof(path), "cpu%d/cache/%s/type", cpu, indexStr);
  auto typeBuf = readSmallFile(cpuDirFd, path);
  return !typeBuf.empty() && typeBuf[0] == 'I';
}

// Read the shared_cpu_list for a CPU/cache into `outCpus` (CPU IDs in [0, maxCpu]).
// Returns false if the sysfs entry is missing/empty.
bool readCacheCpuList(
    int cpuDirFd,
    int32_t cpu,
    const char* indexStr,
    int32_t maxCpu,
    std::vector<int32_t>& outCpus) {
  char listPath[kCachePathMax];
  snprintf(listPath, sizeof(listPath), "cpu%d/cache/%s/shared_cpu_list", cpu, indexStr);
  auto listBuf = readSmallFile(cpuDirFd, listPath);
  if (listBuf.empty()) {
    return false;
  }
  CpuSet cpuSet = detail::parseLinuxCpuList(listBuf.data());
  for (int32_t i = 0; i <= maxCpu; ++i) {
    if (cpuSet.contains(i)) {
      outCpus.push_back(i);
    }
  }
  return true;
}

constexpr int kMaxCacheLevel = 4;

// Cache sharing groups for levels 1 to kMaxCacheLevel (index level - 1), in one pass over the
// CPUs: each CPU's cache directory is listed once and each entry's files read at most once. A CPU
// that shares an earlier CPU's L1 data cache (an SMT sibling) shares its whole hierarchy, so it is
// skipped: on a two-way SMT machine this reads half the CPUs. An entry's `type` is read only for a
// level not yet found on this CPU, and its sharing list and ID only for a CPU in no group found so
// far at that level (each L3 is read once, not once per core). Reading sysfs is slow (850 files and
// 18 ms on a two-socket 112-thread Xeon before these skips, ~600 files after), so this runs once
// per process.
std::vector<std::vector<CacheGroup>> parseAllCacheGroups() {
  std::vector<std::vector<CacheGroup>> out(kMaxCacheLevel);
  DIR* cpuDir = ::opendir("/sys/devices/system/cpu");
  if (!cpuDir) {
    return out;
  }
  int cpuDirFd = ::dirfd(cpuDir);

  const std::vector<int32_t> cpuIndices = enumerateCpuDirs(cpuDir);
  const int32_t maxCpuSeen = cpuIndices.empty() ? 0 : cpuIndices.back(); // sorted ascending

  // Keyed by the lowest CPU sharing the cache rather than by the kernel's cache
  // ID, because that ID is optional and is absent on much ARM hardware. Two
  // distinct caches at one level cannot share a lowest CPU, so the key is
  // unique, and every CPU in a group reads the same shared_cpu_list, so they
  // all derive the same one.
  std::vector<std::map<int32_t, CacheGroup>> byFirstCpu(kMaxCacheLevel);
  std::vector<char> sibling(static_cast<size_t>(maxCpuSeen) + 1, 0);
  // inGroup[level - 1][cpu]: cpu is in a group already found at that level.
  std::vector<std::vector<char>> inGroup(
      kMaxCacheLevel, std::vector<char>(static_cast<size_t>(maxCpuSeen) + 1, 0));
  for (int32_t cpu : cpuIndices) {
    if (sibling[static_cast<size_t>(cpu)]) {
      continue;
    }
    char dirPath[64];
    snprintf(dirPath, sizeof(dirPath), "/sys/devices/system/cpu/cpu%d/cache", cpu);
    DIR* dir = ::opendir(dirPath);
    if (!dir) {
      continue;
    }
    // The first data or unified entry found at each level, as reading one level at a time did.
    bool levelDone[kMaxCacheLevel] = {};
    while (struct dirent* entry = ::readdir(dir)) {
      if (strncmp(entry->d_name, "index", 5) != 0) {
        continue;
      }
      // Copied with a checked length rather than snprintf: d_name's capacity is
      // platform-dependent (1024 on some systems), so a formatted copy cannot be
      // proven non-truncating without assuming a size. A name that does not fit
      // is not one of the "indexN" entries being looked for anyway.
      char indexStr[kCacheIndexNameMax];
      const size_t nameLen = strlen(entry->d_name);
      if (nameLen >= sizeof(indexStr)) {
        continue;
      }
      memcpy(indexStr, entry->d_name, nameLen + 1);
      const int level = cacheIndexLevel(cpuDirFd, cpu, indexStr);
      if (level < 1 || level > kMaxCacheLevel || levelDone[level - 1] ||
          cacheIndexIsInstruction(cpuDirFd, cpu, indexStr)) {
        continue;
      }
      levelDone[level - 1] = true;
      std::vector<char>& known = inGroup[static_cast<size_t>(level - 1)];
      if (known[static_cast<size_t>(cpu)]) {
        // An earlier CPU's list at this level included this one: the same group, already found.
        continue;
      }
      CacheGroup group;
      if (!readCacheCpuList(cpuDirFd, cpu, indexStr, maxCpuSeen, group.cpus) ||
          group.cpus.empty()) {
        continue;
      }
      const int32_t cacheId = readCacheId(cpuDirFd, cpu, indexStr);
      group.cacheId = (cacheId >= 0) ? cacheId : group.cpus.front();
      for (int32_t c : group.cpus) {
        known[static_cast<size_t>(c)] = 1;
      }
      if (level == 1) {
        for (int32_t c : group.cpus) {
          if (c != cpu) {
            sibling[static_cast<size_t>(c)] = 1;
          }
        }
      }
      // emplace keeps the first CPU's view and ignores later members of the same
      // group, which is the deduplication this needs.
      const int32_t key = group.cpus.front();
      byFirstCpu[static_cast<size_t>(level - 1)].emplace(key, std::move(group));
    }
    ::closedir(dir);
  }
  ::closedir(cpuDir);

  // The maps are ordered by first CPU ID, the order groups are returned in.
  for (size_t l = 0; l < byFirstCpu.size(); ++l) {
    out[l].reserve(byFirstCpu[l].size());
    for (auto& kv : byFirstCpu[l]) {
      out[l].push_back(std::move(kv.second));
    }
  }
  return out;
}

#endif // __linux__

#if defined(__FreeBSD__)
// Parses cache sharing groups at one level from kern.sched.topology_spec.
std::vector<CacheGroup> parseCacheGroups(int cacheIndex) {
  std::vector<CacheGroup> groups;
  size_t len = 0;
  if (sysctlbyname("kern.sched.topology_spec", nullptr, &len, nullptr, 0) == 0 && len > 0) {
    // Over-allocate by one so we can NUL-terminate at buf[len] without ever
    // overwriting a content byte, even if the second call fills the buffer.
    std::vector<char> buf(len + 1);
    if (sysctlbyname("kern.sched.topology_spec", buf.data(), &len, nullptr, 0) == 0 && len > 0) {
      buf[len] = '\0';
      groups = detail::parseCacheGroupsFromTopologySpec(std::string(buf.data()), cacheIndex);
    }
  }
  return groups;
}
#endif // __FreeBSD__

using CacheGroupsByLevel = std::vector<std::vector<CacheGroup>>;

// Groups for cache level 1 to 4 (data or unified), parsed on first use; empty otherwise.
const std::vector<CacheGroup>& getCacheGroups(int level) {
  static const std::vector<CacheGroup>& none = *new std::vector<CacheGroup>();
  if (level < 1 || level > 4) {
    return none;
  }
#if defined(__linux__)
  static const CacheGroupsByLevel& all = *new CacheGroupsByLevel(parseAllCacheGroups());
  return all[static_cast<size_t>(level - 1)];
#elif defined(__FreeBSD__)
  static const CacheGroupsByLevel& all = *new CacheGroupsByLevel([] {
    CacheGroupsByLevel byLevel;
    for (int l = 1; l <= 4; ++l) {
      byLevel.push_back(parseCacheGroups(l));
    }
    return byLevel;
  }());
  return all[static_cast<size_t>(level - 1)];
#else
  return none;
#endif
}

const std::vector<CacheGroup>& getL2Groups() {
  return getCacheGroups(2);
}

const std::vector<CacheGroup>& getL3Groups() {
  return getCacheGroups(3);
}

int32_t getNumNumaNodes() {
  static const int32_t n = []() {
    auto sz = static_cast<int32_t>(getNumaSets().size());
    return sz > 0 ? sz : 1;
  }();
  return n;
}

} // namespace

#elif defined(DISPENSO_CPUSET_WINDOWS)

// =============================================================================
// CpuSet core methods (Windows)
// =============================================================================

void CpuSet::clear() {
  memset(words_, 0, sizeof(words_));
}

void CpuSet::add(int32_t hardwareThread) {
  // Real runtime bounds check (not just a debug assert): out-of-range IDs are
  // silently ignored rather than writing past words_, which would be undefined
  // behavior in release builds. CPU IDs can exceed kMaxCpus on very large
  // machines (e.g. Windows hosts with >16 processor groups); such CPUs are
  // simply not representable here (graceful degradation, no corruption).
  if (hardwareThread < 0 || hardwareThread >= kMaxCpus) {
    return;
  }
  words_[hardwareThread / kBitsPerWord] |= uint64_t{1} << (hardwareThread % kBitsPerWord);
}

void CpuSet::addRange(int32_t start, int32_t end) {
  for (int32_t i = start; i < end; ++i) {
    add(i);
  }
}

void CpuSet::remove(int32_t hardwareThread) {
  if (hardwareThread < 0 || hardwareThread >= kMaxCpus) {
    return;
  }
  words_[hardwareThread / kBitsPerWord] &= ~(uint64_t{1} << (hardwareThread % kBitsPerWord));
}

void CpuSet::removeRange(int32_t start, int32_t end) {
  for (int32_t i = start; i < end; ++i) {
    remove(i);
  }
}

bool CpuSet::contains(int32_t hardwareThread) const {
  if (hardwareThread < 0 || hardwareThread >= kMaxCpus) {
    return false;
  }
  return (words_[hardwareThread / kBitsPerWord] >> (hardwareThread % kBitsPerWord)) & 1;
}

namespace {
inline int32_t popcount64(uint64_t v) {
#if defined(_M_X64) || defined(_M_AMD64)
  return static_cast<int32_t>(__popcnt64(v));
#else
  return static_cast<int32_t>(__popcnt(static_cast<uint32_t>(v))) +
      static_cast<int32_t>(__popcnt(static_cast<uint32_t>(v >> 32)));
#endif
}
} // namespace

int32_t CpuSet::count() const {
  int32_t n = 0;
  for (int32_t i = 0; i < kNumWords; ++i) {
    n += popcount64(words_[i]);
  }
  return n;
}

bool CpuSet::bindCurrentThread() const {
  // Find which processor group(s) this set covers.
  // SetThreadGroupAffinity only supports one group at a time, so we bind
  // to the group with the most bits set (the "primary" group).
  // For thread groups built by buildThreadGroups(), all CPUs will typically
  // be in the same group since groups are ≤16 CPUs and L3-coherent.

  int32_t bestGroup = -1;
  int32_t bestCount = 0;
  KAFFINITY bestMask = 0;

  int32_t numGroups = static_cast<int32_t>(GetActiveProcessorGroupCount());
  for (int32_t g = 0; g < numGroups; ++g) {
    KAFFINITY mask = 0;
    int32_t groupBase = g * 64;
    int32_t groupSize = static_cast<int32_t>(GetActiveProcessorCount(static_cast<WORD>(g)));
    for (int32_t i = 0; i < groupSize && i < 64; ++i) {
      if (contains(groupBase + i)) {
        mask |= KAFFINITY{1} << i;
      }
    }
    int32_t c = popcount64(mask);
    if (c > bestCount) {
      bestCount = c;
      bestGroup = g;
      bestMask = mask;
    }
  }

  if (bestGroup < 0 || bestMask == 0) {
    return false;
  }

  GROUP_AFFINITY affinity = {};
  affinity.Group = static_cast<WORD>(bestGroup);
  affinity.Mask = bestMask;
  return SetThreadGroupAffinity(GetCurrentThread(), &affinity, nullptr) != 0;
}

int32_t CpuSet::currentHardwareThread() {
  PROCESSOR_NUMBER pn;
  GetCurrentProcessorNumberEx(&pn);
  return static_cast<int32_t>(pn.Group) * 64 + static_cast<int32_t>(pn.Number);
}

// =============================================================================
// Topology detection (Windows)
// =============================================================================

namespace {

// Retrieve SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX for a given relationship type.
std::vector<char> getLogicalProcessorInfo(LOGICAL_PROCESSOR_RELATIONSHIP relationship) {
  DWORD length = 0;
  GetLogicalProcessorInformationEx(relationship, nullptr, &length);
  if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || length == 0) {
    return {};
  }
  std::vector<char> buf(length);
  if (!GetLogicalProcessorInformationEx(
          relationship,
          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
          &length)) {
    return {};
  }
  buf.resize(length);
  return buf;
}

// Convert a GROUP_AFFINITY array to a flat list of CPU IDs.
std::vector<int32_t> groupAffinityToCpuList(const GROUP_AFFINITY* masks, WORD groupCount) {
  std::vector<int32_t> cpus;
  for (WORD g = 0; g < groupCount; ++g) {
    int32_t groupBase = static_cast<int32_t>(masks[g].Group) * 64;
    KAFFINITY mask = masks[g].Mask;
    while (mask) {
      // Portable bit-scan: _BitScanForward64 is x64-only, so use the shared
      // helper (it has an x86 fallback) to keep 32-bit Windows building.
      int32_t bit = detail::countTrailingZeros(mask);
      cpus.push_back(groupBase + bit);
      mask &= mask - 1; // Clear lowest set bit
    }
  }
  std::sort(cpus.begin(), cpus.end());
  return cpus;
}

const std::vector<CpuSet>& getNumaSets() {
  static const std::vector<CpuSet>& numaSets = *new std::vector<CpuSet>([]() {
    std::vector<CpuSet> sets;
    auto buf = getLogicalProcessorInfo(RelationNumaNode);
    if (buf.empty()) {
      // API failure or unsupported — fall back to a single node with all CPUs.
      // GetActiveProcessorCount gives only a count, not a mask, so we assume
      // dense [0, count) numbering per group. This is correct on virtually all
      // systems where GetLogicalProcessorInformationEx is unavailable (legacy
      // Windows versions with single processor groups). The primary path above
      // handles sparse CPU IDs correctly via GROUP_AFFINITY masks.
      CpuSet fallback;
      WORD numGroups = GetActiveProcessorGroupCount();
      for (WORD g = 0; g < numGroups; ++g) {
        int32_t groupBase = static_cast<int32_t>(g) * 64;
        DWORD count = GetActiveProcessorCount(g);
        for (DWORD i = 0; i < count; ++i) {
          fallback.add(groupBase + static_cast<int32_t>(i));
        }
      }
      sets.push_back(std::move(fallback));
      return sets;
    }

    // Collect NUMA nodes, indexed by node number (may be sparse).
    std::map<int32_t, CpuSet> byNode;

    // Entries are variable-length; each reports its own Size.  Only require
    // enough bytes to read Relationship + Size (8 bytes), then validate
    // offset + Size before touching union members.
    constexpr DWORD kEntryHeader = sizeof(DWORD) + sizeof(DWORD);
    DWORD offset = 0;
    while (offset + kEntryHeader <= buf.size()) {
      auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
      if (info->Size == 0 || offset + info->Size > buf.size()) {
        break;
      }
      if (info->Relationship == RelationNumaNode) {
        int32_t nodeNum = static_cast<int32_t>(info->NumaNode.NodeNumber);
        CpuSet& nodeSet = byNode[nodeNum];
        // Windows 10 20H2+ (NTDDI_WIN10_FE) added GroupCount/GroupMasks for
        // multi-group NUMA nodes. Older SDKs only have the single-group GroupMask.
#if defined(NTDDI_WIN10_FE) && NTDDI_VERSION >= NTDDI_WIN10_FE
        WORD groupCount = info->NumaNode.GroupCount;
        if (groupCount > 0) {
          auto nodeCpus = groupAffinityToCpuList(info->NumaNode.GroupMasks, groupCount);
          for (int32_t cpu : nodeCpus) {
            nodeSet.add(cpu);
          }
        } else
#endif
        {
          auto cpus = groupAffinityToCpuList(&info->NumaNode.GroupMask, 1);
          for (int32_t cpu : cpus) {
            nodeSet.add(cpu);
          }
        }
      }
      offset += info->Size;
    }

    // Flatten to a contiguous vector indexed by node order.
    sets.reserve(byNode.size());
    for (auto& kv : byNode) {
      sets.push_back(std::move(kv.second));
    }
    return sets;
  }());
  return numaSets;
}

std::vector<CacheGroup> parseCacheGroupsWin(int cacheLevel) {
  std::vector<CacheGroup> groups;
  auto buf = getLogicalProcessorInfo(RelationCache);
  if (buf.empty()) {
    return groups;
  }

  int32_t nextCacheId = 0;
  constexpr DWORD kEntryHeader = sizeof(DWORD) + sizeof(DWORD);
  DWORD offset = 0;
  while (offset + kEntryHeader <= buf.size()) {
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
    if (info->Size == 0 || offset + info->Size > buf.size()) {
      break;
    }
    if (info->Relationship == RelationCache && static_cast<int>(info->Cache.Level) == cacheLevel &&
        (info->Cache.Type == CacheData || info->Cache.Type == CacheUnified)) {
      CacheGroup group;
      group.cacheId = nextCacheId++;
      // Windows 10 20H2+ (NTDDI_WIN10_FE) added GroupCount/GroupMasks for
      // multi-group caches. Older SDKs only have the single-group GroupMask.
#if defined(NTDDI_WIN10_FE) && NTDDI_VERSION >= NTDDI_WIN10_FE
      WORD groupCount = info->Cache.GroupCount;
      if (groupCount > 0) {
        group.cpus = groupAffinityToCpuList(info->Cache.GroupMasks, groupCount);
      } else
#endif
      {
        group.cpus = groupAffinityToCpuList(&info->Cache.GroupMask, 1);
      }
      if (!group.cpus.empty()) {
        groups.push_back(std::move(group));
      }
    }
    offset += info->Size;
  }

  std::sort(groups.begin(), groups.end(), [](const CacheGroup& a, const CacheGroup& b) {
    return a.cpus.front() < b.cpus.front();
  });
  return groups;
}

// Groups for cache level 1 to 4 (data or unified), each parsed on first use; empty otherwise.
const std::vector<CacheGroup>& getCacheGroups(int level) {
  switch (level) {
    case 1: {
      static const std::vector<CacheGroup>& groups =
          *new std::vector<CacheGroup>(parseCacheGroupsWin(1));
      return groups;
    }
    case 2: {
      static const std::vector<CacheGroup>& groups =
          *new std::vector<CacheGroup>(parseCacheGroupsWin(2));
      return groups;
    }
    case 3: {
      static const std::vector<CacheGroup>& groups =
          *new std::vector<CacheGroup>(parseCacheGroupsWin(3));
      return groups;
    }
    case 4: {
      static const std::vector<CacheGroup>& groups =
          *new std::vector<CacheGroup>(parseCacheGroupsWin(4));
      return groups;
    }
    default: {
      static const std::vector<CacheGroup>& none = *new std::vector<CacheGroup>();
      return none;
    }
  }
}

const std::vector<CacheGroup>& getL2Groups() {
  return getCacheGroups(2);
}

const std::vector<CacheGroup>& getL3Groups() {
  return getCacheGroups(3);
}

int32_t getNumNumaNodes() {
  static const int32_t n = []() {
    auto sz = static_cast<int32_t>(getNumaSets().size());
    return sz > 0 ? sz : 1;
  }();
  return n;
}

} // namespace

#else // !DISPENSO_CPUSET_LINUXY && !DISPENSO_CPUSET_WINDOWS

// Platforms without native affinity support (macOS, etc.)
// Set manipulation uses the portable bitset so that buildThreadGroups()
// produces correct groups via the contiguous fallback path. Only
// binding and topology detection are no-ops.

void CpuSet::clear() {
  memset(words_, 0, sizeof(words_));
}

void CpuSet::add(int32_t hardwareThread) {
  // Real runtime bounds check (not just a debug assert): out-of-range IDs are
  // silently ignored rather than writing past words_, which would be undefined
  // behavior in release builds. CPU IDs can exceed kMaxCpus on very large
  // machines (e.g. Windows hosts with >16 processor groups); such CPUs are
  // simply not representable here (graceful degradation, no corruption).
  if (hardwareThread < 0 || hardwareThread >= kMaxCpus) {
    return;
  }
  words_[hardwareThread / kBitsPerWord] |= uint64_t{1} << (hardwareThread % kBitsPerWord);
}

void CpuSet::addRange(int32_t start, int32_t end) {
  for (int32_t i = start; i < end; ++i) {
    add(i);
  }
}

void CpuSet::remove(int32_t hardwareThread) {
  if (hardwareThread < 0 || hardwareThread >= kMaxCpus) {
    return;
  }
  words_[hardwareThread / kBitsPerWord] &= ~(uint64_t{1} << (hardwareThread % kBitsPerWord));
}

void CpuSet::removeRange(int32_t start, int32_t end) {
  for (int32_t i = start; i < end; ++i) {
    remove(i);
  }
}

bool CpuSet::contains(int32_t hardwareThread) const {
  if (hardwareThread < 0 || hardwareThread >= kMaxCpus) {
    return false;
  }
  return (words_[hardwareThread / kBitsPerWord] >> (hardwareThread % kBitsPerWord)) & 1;
}

int32_t CpuSet::count() const {
  int32_t n = 0;
  for (int32_t i = 0; i < kNumWords; ++i) {
    // Portable popcount: __builtin_popcountll on GCC/Clang, loop fallback otherwise
#if defined(__GNUC__) || defined(__clang__)
    n += __builtin_popcountll(words_[i]);
#else
    uint64_t w = words_[i];
    while (w) {
      ++n;
      w &= w - 1;
    }
#endif
  }
  return n;
}

bool CpuSet::bindCurrentThread() const {
  return false; // Not supported on this platform
}

int32_t CpuSet::currentHardwareThread() {
#if defined(__APPLE__)
  // pthread_cpu_number_np is public from macOS 11 / iOS 14.2 and reads the CPU number without a
  // syscall (~0.9 ns on Apple Silicon). The private _os_cpu_number is not an exported symbol.
#if defined(__clang__)
  if (__builtin_available(macOS 11.0, iOS 14.2, tvOS 14.2, watchOS 7.1, *)) {
#else
  // GCC: weakly imported (see the declaration above), so null where the system lacks it.
  if (&pthread_cpu_number_np != nullptr) {
#endif
    size_t cpu = 0;
    if (pthread_cpu_number_np(&cpu) == 0) {
      return static_cast<int32_t>(cpu);
    }
  }
  return -1;
#else
  return -1;
#endif
}

namespace {
const std::vector<CpuSet>& getNumaSets() {
  // Return a single-node fallback containing all CPUs so that node(0)
  // and all() work correctly on platforms without NUMA detection.
  static const std::vector<CpuSet>& fallback = *new std::vector<CpuSet>([]() {
    std::vector<CpuSet> sets;
    CpuSet s;
    s.addRange(0, static_cast<int32_t>(std::thread::hardware_concurrency()));
    sets.push_back(std::move(s));
    return sets;
  }());
  return fallback;
}
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
// Apple Silicon: the hw.perflevelN sysctls give each performance level's CPU count and how many of
// its CPUs share an L2 (a cluster). CPU numbers (pthread_cpu_number_np) run from the last level to
// level 0, each level's clusters contiguous: on a 4P + 6E part, E = 0-5 and P = 6-9 (measured).
// Level 1 groups are single CPUs (no SMT). Empty if anything does not add up.
int32_t sysctlInt(const char* name) {
  int32_t v = 0;
  size_t len = sizeof(v);
  return sysctlbyname(name, &v, &len, nullptr, 0) == 0 && len == sizeof(v) ? v : -1;
}

std::vector<CacheGroup> appleCacheGroups(int level) {
  std::vector<CacheGroup> groups;
  if (level != 1 && level != 2) {
    return groups;
  }
  const int32_t levels = sysctlInt("hw.nperflevels");
  const int32_t total = sysctlInt("hw.logicalcpu");
  if (levels <= 0 || total <= 0) {
    return groups;
  }
  std::vector<int32_t> count(static_cast<size_t>(levels)), perL2(static_cast<size_t>(levels));
  int32_t sum = 0;
  for (int32_t k = 0; k < levels; ++k) {
    char name[64];
    snprintf(name, sizeof(name), "hw.perflevel%d.logicalcpu", k);
    count[static_cast<size_t>(k)] = sysctlInt(name);
    snprintf(name, sizeof(name), "hw.perflevel%d.cpusperl2", k);
    perL2[static_cast<size_t>(k)] = sysctlInt(name);
    if (count[static_cast<size_t>(k)] <= 0 || perL2[static_cast<size_t>(k)] <= 0) {
      return groups;
    }
    sum += count[static_cast<size_t>(k)];
  }
  if (sum != total) {
    return groups;
  }
  int32_t cpu = 0;
  int32_t nextId = 0;
  for (int32_t k = levels - 1; k >= 0; --k) {
    const int32_t n = count[static_cast<size_t>(k)];
    const int32_t size = level == 1 ? 1 : perL2[static_cast<size_t>(k)];
    for (int32_t b = 0; b < n; b += size) {
      CacheGroup g;
      g.cacheId = nextId++;
      for (int32_t c = b; c < b + size && c < n; ++c) {
        g.cpus.push_back(cpu + c);
      }
      groups.push_back(std::move(g));
    }
    cpu += n;
  }
  return groups;
}
#endif // Apple Silicon

const std::vector<CacheGroup>& getCacheGroups(int level) {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
  switch (level) {
    case 1: {
      static const std::vector<CacheGroup>& groups =
          *new std::vector<CacheGroup>(appleCacheGroups(1));
      return groups;
    }
    case 2: {
      static const std::vector<CacheGroup>& groups =
          *new std::vector<CacheGroup>(appleCacheGroups(2));
      return groups;
    }
    default:
      break;
  }
#else
  (void)level;
#endif
  static const std::vector<CacheGroup>& empty = *new std::vector<CacheGroup>();
  return empty;
}
const std::vector<CacheGroup>& getL2Groups() {
  return getCacheGroups(2);
}
const std::vector<CacheGroup>& getL3Groups() {
  return getCacheGroups(3);
}
int32_t getNumNumaNodes() {
  return 1;
}
} // namespace

#endif // platform selection

// =============================================================================
// Static query methods (platform-independent)
// =============================================================================

int32_t CpuSet::totalNumaNodes() {
  return getNumNumaNodes();
}

const CpuSet& CpuSet::node(int32_t numaNode) {
  assert(numaNode >= 0 && numaNode < getNumNumaNodes());
  return getNumaSets()[static_cast<size_t>(numaNode)];
}

const CpuSet& CpuSet::all() {
  static const CpuSet& set = *new CpuSet([]() {
    // Build from union of all NUMA nodes (handles non-contiguous CPU IDs)
    const auto& nodes = getNumaSets();
    if (!nodes.empty()) {
      CpuSet s;
      // Scan the full range supported by the underlying set representation
      // (1024 on both Linux cpu_set_t and the portable bitset). Using
      // hardware_concurrency() would miss sparse CPU IDs above that count.
      constexpr int32_t kScanLimit = 1024;
      for (const auto& nodeSet : nodes) {
        for (int32_t i = 0; i < kScanLimit; ++i) {
          if (nodeSet.contains(i)) {
            s.add(i);
          }
        }
      }
      return s;
    }
    // Fallback: assume contiguous [0, hardware_concurrency)
    CpuSet s;
    s.addRange(0, static_cast<int32_t>(std::thread::hardware_concurrency()));
    return s;
  }());
  return set;
}

int32_t CpuSet::availableCount() {
#if defined(__linux__)
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
    return static_cast<int32_t>(CPU_COUNT(&mask));
  }
#elif defined(__FreeBSD__)
  cpuset_t mask;
  CPU_ZERO(&mask);
  if (cpuset_getaffinity(CPU_LEVEL_WHICH, CPU_WHICH_TID, -1, sizeof(mask), &mask) == 0) {
    return static_cast<int32_t>(CPU_COUNT(&mask));
  }
#elif defined(_WIN32)
  {
    WORD numGroups = GetActiveProcessorGroupCount();
    if (numGroups <= 1) {
      // Single processor group: GetProcessAffinityMask correctly reflects
      // process-level restrictions (job objects, start /affinity, etc.).
      DWORD_PTR processAffinity, systemAffinity;
      if (GetProcessAffinityMask(GetCurrentProcess(), &processAffinity, &systemAffinity)) {
        int32_t count = 0;
        for (auto m = processAffinity; m != 0; m &= m - 1) {
          ++count;
        }
        return count;
      }
    }
    // Multi-group: no single Win32 API gives per-group process affinity.
    // Sum active processors per group as the best available approximation.
    int32_t count = 0;
    for (WORD g = 0; g < numGroups; ++g) {
      count += static_cast<int32_t>(GetActiveProcessorCount(g));
    }
    if (count > 0) {
      return count;
    }
  }
#endif
  auto hc = std::thread::hardware_concurrency();
  return hc > 0 ? static_cast<int32_t>(hc) : 1;
}

const std::vector<CacheGroup>& CpuSet::l2CacheGroups() {
  return getL2Groups();
}

const std::vector<CacheGroup>& CpuSet::l3CacheGroups() {
  return getL3Groups();
}

const std::vector<CacheGroup>& CpuSet::cacheGroups(int level) {
  return getCacheGroups(level);
}

// =============================================================================
// Thread group building
// =============================================================================

namespace {

// Build a CpuSet from a vector of CPU IDs.
CpuSet cpuSetFromIds(const std::vector<int32_t>& cpus) {
  CpuSet s;
  for (int32_t cpu : cpus) {
    s.add(cpu);
  }
  return s;
}

// Flush accumulated CPUs into a ThreadGroup and push it to the output.
void flushGroup(std::vector<int32_t>& pending, std::vector<ThreadGroup>& out) {
  if (pending.empty()) {
    return;
  }
  std::sort(pending.begin(), pending.end());
  ThreadGroup group;
  group.cpus = std::move(pending);
  group.affinityMask = cpuSetFromIds(group.cpus);
  out.push_back(std::move(group));
  pending.clear();
}

// Largest CPU count across the given cache groups.
int32_t largestGroupSize(const std::vector<CacheGroup>& groups) {
  int32_t maxSize = 0;
  for (const auto& g : groups) {
    maxSize = std::max(maxSize, static_cast<int32_t>(g.cpus.size()));
  }
  return maxSize;
}

// Build a lookup mapping each CPU ID to its L3 group index (-1 if none). Sized by
// the max CPU ID seen in the L3 groups (may exceed hardware_concurrency() when the
// process is pinned to a subset of cores).
std::vector<int32_t> buildCpuToL3Map(const std::vector<CacheGroup>& l3Groups) {
  int32_t maxCpu = static_cast<int32_t>(std::thread::hardware_concurrency());
  for (const auto& g : l3Groups) {
    for (int32_t cpu : g.cpus) {
      maxCpu = std::max(maxCpu, cpu + 1);
    }
  }
  std::vector<int32_t> cpuToL3(static_cast<size_t>(maxCpu), -1);
  for (size_t g = 0; g < l3Groups.size(); ++g) {
    for (int32_t cpu : l3Groups[g].cpus) {
      cpuToL3[static_cast<size_t>(cpu)] = static_cast<int32_t>(g);
    }
  }
  return cpuToL3;
}

// Look up a CPU's L3 group index, returning -1 when out of range / unmapped.
int32_t l3IndexForCpu(const std::vector<int32_t>& cpuToL3, int32_t cpu) {
  if (cpu >= 0 && static_cast<size_t>(cpu) < cpuToL3.size()) {
    return cpuToL3[static_cast<size_t>(cpu)];
  }
  return -1;
}

} // namespace

namespace detail {

// Pack L2 atoms into contiguous groups, flushing whenever the next atom would
// cross an L3 boundary or exceed maxGroupSize. L2 groups are already sorted by
// first CPU ID, so iterating in order yields contiguous, cache-coherent groups.
// Pure algorithm over the given cache groups; exposed for testing.
std::vector<ThreadGroup> buildGroupsFromCacheTopology(
    const std::vector<CacheGroup>& l2Groups,
    const std::vector<CacheGroup>& l3Groups,
    int32_t maxGroupSize) {
  // Clamp maxGroupSize to at least the largest L2 atom, so we never split siblings.
  maxGroupSize = std::max(maxGroupSize, largestGroupSize(l2Groups));

  const std::vector<int32_t> cpuToL3 = buildCpuToL3Map(l3Groups);

  std::vector<ThreadGroup> result;
  std::vector<int32_t> pending;
  int32_t currentL3 = -1;
  for (const auto& l2 : l2Groups) {
    if (l2.cpus.empty()) {
      continue;
    }
    const int32_t l2L3 = l3IndexForCpu(cpuToL3, l2.cpus[0]);
    const int32_t l2Size = static_cast<int32_t>(l2.cpus.size());

    const bool crossesL3 = (l2L3 != currentL3 && currentL3 >= 0);
    const bool exceedsMax = (static_cast<int32_t>(pending.size()) + l2Size > maxGroupSize);
    if (crossesL3 || exceedsMax) {
      flushGroup(pending, result);
    }

    currentL3 = l2L3;
    pending.insert(pending.end(), l2.cpus.begin(), l2.cpus.end());
  }
  flushGroup(pending, result);
  return result;
}

} // namespace detail

namespace {

// Fallback when no cache topology is available: chunk all online CPUs into
// contiguous groups of up to maxGroupSize.
std::vector<ThreadGroup> buildGroupsContiguous(int32_t maxGroupSize) {
  std::vector<ThreadGroup> result;
  const CpuSet& allSet = CpuSet::all();
  constexpr int32_t kScanLimit = 1024;

  std::vector<int32_t> pending;
  for (int32_t i = 0; i < kScanLimit; ++i) {
    if (!allSet.contains(i)) {
      continue;
    }
    pending.push_back(i);
    if (static_cast<int32_t>(pending.size()) >= maxGroupSize) {
      flushGroup(pending, result);
    }
  }
  flushGroup(pending, result);
  return result;
}

} // namespace

std::vector<ThreadGroup> CpuSet::buildThreadGroups(int32_t maxGroupSize) {
  const auto& l2Groups = getL2Groups();
  const auto& l3Groups = getL3Groups();

  // With cache topology, build groups bottom-up from L2 atoms respecting L3
  // boundaries; otherwise fall back to contiguous chunking of all online CPUs.
  std::vector<ThreadGroup> groups;
  if (!l2Groups.empty()) {
    groups = detail::buildGroupsFromCacheTopology(l2Groups, l3Groups, maxGroupSize);
  } else {
    groups = buildGroupsContiguous(maxGroupSize);
  }

  // Safety net: on some platforms (e.g. virtualized Windows), cache topology
  // enumeration may not cover every online CPU. Append any uncovered CPUs to
  // the last group so that buildThreadGroups always covers all of allSet.
  const CpuSet& allSet = CpuSet::all();
  constexpr int32_t kScanLimit = 1024;
  std::vector<bool> covered(kScanLimit, false);
  for (const auto& g : groups) {
    for (int32_t cpu : g.cpus) {
      if (cpu >= 0 && cpu < kScanLimit) {
        covered[static_cast<size_t>(cpu)] = true;
      }
    }
  }
  std::vector<int32_t> uncovered;
  for (int32_t i = 0; i < kScanLimit; ++i) {
    if (allSet.contains(i) && !covered[static_cast<size_t>(i)]) {
      uncovered.push_back(i);
    }
  }
  if (!uncovered.empty()) {
    std::vector<int32_t> pending;
    for (int32_t cpu : uncovered) {
      pending.push_back(cpu);
      if (static_cast<int32_t>(pending.size()) >= maxGroupSize) {
        flushGroup(pending, groups);
      }
    }
    flushGroup(pending, groups);
  }

  return groups;
}

} // namespace dispenso

namespace dispenso {
namespace {
// cpu -> group index tables, built once. -1 for CPUs in no group.
template <typename Groups, typename CpusOf>
std::vector<int32_t> buildCpuIndex(const Groups& groups, CpusOf cpusOf) {
  int32_t maxCpu = -1;
  for (const auto& g : groups) {
    for (int32_t c : cpusOf(g)) {
      maxCpu = std::max(maxCpu, c);
    }
  }
  std::vector<int32_t> table(static_cast<size_t>(maxCpu + 1), -1);
  for (size_t i = 0; i < groups.size(); ++i) {
    for (int32_t c : cpusOf(groups[i])) {
      if (c >= 0) {
        table[static_cast<size_t>(c)] = static_cast<int32_t>(i);
      }
    }
  }
  return table;
}

std::vector<int32_t> cpusOfSet(const CpuSet& set) {
  std::vector<int32_t> cpus;
  const size_t n = static_cast<size_t>(set.count());
  for (int32_t c = 0; cpus.size() < n && c < (1 << 16); ++c) {
    if (set.contains(c)) {
      cpus.push_back(c);
    }
  }
  return cpus;
}

int32_t lookup(const std::vector<int32_t>& table, int32_t cpu) {
  return cpu >= 0 && static_cast<size_t>(cpu) < table.size() ? table[static_cast<size_t>(cpu)] : -1;
}
} // namespace

int32_t CpuSet::numaNodeOf(int32_t cpu) {
  static const std::vector<int32_t>& table = *new std::vector<int32_t>([]() {
    std::vector<std::vector<int32_t>> nodes;
    for (int32_t n = 0; n < totalNumaNodes(); ++n) {
      nodes.push_back(cpusOfSet(node(n)));
    }
    return buildCpuIndex(
        nodes, [](const std::vector<int32_t>& v) -> const std::vector<int32_t>& { return v; });
  }());
  return lookup(table, cpu);
}

int32_t CpuSet::l2GroupOf(int32_t cpu) {
  static const std::vector<int32_t>& table = *new std::vector<int32_t>(buildCpuIndex(
      l2CacheGroups(), [](const CacheGroup& g) -> const std::vector<int32_t>& { return g.cpus; }));
  return lookup(table, cpu);
}

int32_t CpuSet::l3GroupOf(int32_t cpu) {
  static const std::vector<int32_t>& table = *new std::vector<int32_t>(buildCpuIndex(
      l3CacheGroups(), [](const CacheGroup& g) -> const std::vector<int32_t>& { return g.cpus; }));
  return lookup(table, cpu);
}

bool CpuSet::cpuQueryIsCheap() {
#if defined(DISPENSO_HAS_GLIBC_RSEQ)
  static const bool cheap = rseqWords() != nullptr;
  return cheap;
#elif defined(__APPLE__)
  return currentHardwareThread() >= 0;
#else
  return false;
#endif
}

int32_t CpuSet::currentNumaNode() {
#if defined(DISPENSO_HAS_GLIBC_RSEQ)
  if (__rseq_size >= kRseqNodeIdEnd) {
    if (const volatile uint32_t* r = rseqWords()) {
      if (static_cast<int32_t>(r[kRseqCpuIdWord]) >= 0) {
        return static_cast<int32_t>(r[kRseqNodeIdWord]);
      }
    }
  }
#endif // DISPENSO_HAS_GLIBC_RSEQ
  int32_t n = numaNodeOf(currentHardwareThreadApprox());
  return n >= 0 ? n : 0;
}
} // namespace dispenso
