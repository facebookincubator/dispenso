/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file platform.h
 * @ingroup group_util
 * Platform constants and common utilities.
 **/

#pragma once
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>

#if defined(_MSC_VER) && \
    (defined(_M_AMD64) || defined(_M_IX86) || defined(_M_ARM64) || defined(_M_ARM))
#include <intrin.h>
#endif

#define DISPENSO_MAJOR_VERSION 1
#define DISPENSO_MINOR_VERSION 6
#define DISPENSO_PATCH_VERSION 2

/**
 * @def DISPENSO_CPLUSPLUS
 * @brief The C++ language standard in effect, with the same values as <code>__cplusplus</code>.
 *
 * MSVC reports <code>__cplusplus</code> as 199711L regardless of <code>/std:</code> unless
 * <code>/Zc:__cplusplus</code> is passed; <code>_MSVC_LANG</code> always carries the real value.
 * Use this macro, not <code>__cplusplus</code>, for language-version checks.
 **/
#if defined(_MSVC_LANG) && _MSVC_LANG > __cplusplus
#define DISPENSO_CPLUSPLUS _MSVC_LANG
#else
#define DISPENSO_CPLUSPLUS __cplusplus
#endif

// C++20 concepts support detection
#if DISPENSO_CPLUSPLUS >= 202002L && defined(__cpp_concepts) && __cpp_concepts >= 201907L
#define DISPENSO_HAS_CONCEPTS 1
#include <concepts>
#else
#define DISPENSO_HAS_CONCEPTS 0
#endif

namespace dispenso {

/**
 * @def DISPENSO_REQUIRES
 * @brief Macro for conditionally applying C++20 concept constraints.
 *
 * On C++20 with concepts support, this expands to a requires clause.
 * On C++14/17, this expands to nothing, maintaining backward compatibility.
 *
 * Example usage:
 * @code
 * template <typename F>
 * DISPENSO_REQUIRES(std::invocable<F>)
 * void schedule(F&& f);
 * @endcode
 **/
#if DISPENSO_HAS_CONCEPTS
#define DISPENSO_REQUIRES(...) requires(__VA_ARGS__)
#else
#define DISPENSO_REQUIRES(...)
#endif

/**
 * @def DISPENSO_DEPRECATED
 * @brief Marks a function, type or variable as deprecated, with a message. It is the standard
 * <code>[[deprecated]]</code>, which every supported standard (C++14 on) has.
 *
 * @def DISPENSO_DEPRECATED_ENUMERATOR
 * @brief Marks an enumerator as deprecated. Standard attributes on enumerators arrived in C++17;
 * under C++14, GCC and Clang get their own attribute instead, and other compilers no warning.
 *
 * Define DISPENSO_NO_DEPRECATION_WARNINGS before including dispenso (or on the command line) to
 * turn both off, e.g. for a build that treats warnings as errors and cannot migrate yet.
 *
 * Example: <code>kAuto DISPENSO_DEPRECATED_ENUMERATOR("Use kAdaptive") = kAdaptive,</code>
 **/
#if defined(DISPENSO_NO_DEPRECATION_WARNINGS)
#define DISPENSO_DEPRECATED(msg)
#define DISPENSO_DEPRECATED_ENUMERATOR(msg)
#else
#define DISPENSO_DEPRECATED(msg) [[deprecated(msg)]]
#if DISPENSO_CPLUSPLUS >= 201703L
#define DISPENSO_DEPRECATED_ENUMERATOR(msg) [[deprecated(msg)]]
#elif defined(__GNUC__) || defined(__clang__)
#define DISPENSO_DEPRECATED_ENUMERATOR(msg) __attribute__((deprecated(msg)))
#else
#define DISPENSO_DEPRECATED_ENUMERATOR(msg)
#endif
#endif // DISPENSO_NO_DEPRECATION_WARNINGS

#if defined(DISPENSO_SHARED_LIB)
#if defined _WIN32

#if defined(DISPENSO_LIB_EXPORT)
#define DISPENSO_DLL_ACCESS __declspec(dllexport)
#else
#define DISPENSO_DLL_ACCESS __declspec(dllimport)
#endif // DISPENSO_LIB_EXPORT

#elif defined(__clang__) || defined(__GNUC__)
#define DISPENSO_DLL_ACCESS __attribute__((visibility("default")))
#endif // PLATFORM
#endif // DISPENSO_SHARED_LIB

#if !defined(DISPENSO_DLL_ACCESS)
#define DISPENSO_DLL_ACCESS
#endif // DISPENSO_DLL_ACCESS

// Suppresses Clang thread-safety-analysis warnings for a single function.
// Expands to the attribute on Clang; a no-op on all other compilers (MSVC, GCC, etc.)
// that do not support thread-safety analysis.
#if defined(__clang__)
#define DISPENSO_NO_THREAD_SAFETY_ANALYSIS __attribute__((no_thread_safety_analysis))
#else
#define DISPENSO_NO_THREAD_SAFETY_ANALYSIS
#endif

using ssize_t = std::make_signed<std::size_t>::type;

#if defined(__CUDACC__)
#define DISPENSO_INLINE __host__ __device__ __forceinline__
#elif defined(__clang__) || defined(__GNUC__)
#define DISPENSO_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER) || defined(__INTEL_COMPILER)
#define DISPENSO_INLINE __forceinline
#else
#define DISPENSO_INLINE inline
#endif // PLATFORM

/**
 * @def DISPENSO_NOINLINE
 * @brief Keeps a function out of line (for internal use: e.g. to compile a loop body apart from
 * the scheduling code that calls it).
 **/
#if defined(__CUDACC__)
#define DISPENSO_NOINLINE __noinline__
#elif defined(__clang__) || defined(__GNUC__)
#define DISPENSO_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define DISPENSO_NOINLINE __declspec(noinline)
#else
#define DISPENSO_NOINLINE
#endif

/**
 * @def DISPENSO_EMPTY_BASES
 * @brief Lets MSVC give every empty base class no space, as other compilers do (for internal use:
 * MSVC otherwise does so only for the first, which grows a class with several).
 **/
#if defined(_MSC_VER)
#define DISPENSO_EMPTY_BASES __declspec(empty_bases)
#else
#define DISPENSO_EMPTY_BASES
#endif

/**
 * @var constexpr size_t kCacheLineSize
 * @brief The cache line size: the unit to size and align data that should fit in one line.
 *
 * To keep data that one thread writes away from data other threads use, prefer
 * kDestructiveInterferenceSize, which also covers prefetchers that fetch lines in pairs.
 **/
#if defined(__APPLE__) && defined(__arm64__)
constexpr size_t kCacheLineSize = 128;
#else
constexpr size_t kCacheLineSize = 64;
#endif

/**
 * @var constexpr size_t kDestructiveInterferenceSize
 * @brief The minimum distance (and alignment) between data written by different threads that
 * keeps them from slowing each other down.
 *
 * At least kCacheLineSize. On x86 it is 128: the adjacent-line prefetcher fetches 64-byte lines
 * in 128-byte pairs, so a line written by one thread and its pair partner written by another
 * still bounce between cores together. (std::hardware_destructive_interference_size is not used:
 * compilers report 64 for x86 and warn that the value is not stable across their versions.)
 **/
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
constexpr size_t kDestructiveInterferenceSize = kCacheLineSize > 128 ? kCacheLineSize : 128;
#else
constexpr size_t kDestructiveInterferenceSize = kCacheLineSize;
#endif

/**
 * @def DISPENSO_CACHELINE_ALIGNED
 * @brief Cache-line alignment specifier for use on class/struct definitions.
 *
 * Expands to `alignas(::dispenso::kCacheLineSize)`. dispenso's rule: type definitions use this
 * macro (or DISPENSO_INTERFERENCE_ALIGNED), never a bare `class alignas(...) Foo`, and members
 * use a bare `alignas(...)`. Cyclomatic-complexity analyzers (lizard/abacus) misparse
 * `class alignas(...) Foo` as a function named `alignas` and fold the entire class body into one
 * bogus high-CCN "function"; routing through a macro hides the `alignas(...)` token so the type
 * parses normally. The misparse only happens on type definitions, so members need no macro.
 **/
#define DISPENSO_CACHELINE_ALIGNED alignas(::dispenso::kCacheLineSize)

/**
 * @def DISPENSO_INTERFERENCE_ALIGNED
 * @brief Destructive-interference alignment for class/struct definitions: expands to
 * `alignas(kDestructiveInterferenceSize)` (see DISPENSO_CACHELINE_ALIGNED for why a macro).
 **/
#define DISPENSO_INTERFERENCE_ALIGNED alignas(::dispenso::kDestructiveInterferenceSize)

/**
 * @def DISPENSO_HAS_INITIAL_EXEC_TLS
 * @brief 1 where a thread-local in a shared library may use the initial-exec TLS model: an offset
 * from the thread pointer instead of a call per access, also when the library is loaded with
 * dlopen() (the C library reserves static TLS for that), and the attribute compiles without
 * warnings. 0 elsewhere, where the default model is used.
 *
 * Verified so far: glibc on every architecture CI builds (x86-64, x86, aarch64, armv7, riscv64,
 * riscv32) and FreeBSD. Add a platform once its CI shows it builds without warnings and passes
 * the tests; until then, the default model (correct everywhere) applies.
 **/
#if !defined(DISPENSO_HAS_INITIAL_EXEC_TLS)
#if defined(__ELF__) && (defined(__GLIBC__) || defined(__FreeBSD__)) && !defined(__ANDROID__) && \
    (defined(__GNUC__) || defined(__clang__))
#define DISPENSO_HAS_INITIAL_EXEC_TLS 1
#else
#define DISPENSO_HAS_INITIAL_EXEC_TLS 0
#endif
#endif // DISPENSO_HAS_INITIAL_EXEC_TLS

/**
 * @def DISPENSO_THREAD_LOCAL
 * @brief A macro that can be used when declaring a lightweight thread-local variable.
 **/

// TODO(bbudge): Non-gcc/clang/msvc platforms.
#if defined(_MSC_VER)
#define DISPENSO_THREAD_LOCAL __declspec(thread)
#elif defined(__GNUC__) || defined(__clang__)
#define DISPENSO_THREAD_LOCAL __thread
#else
#error Supply lightweight thread-locals for this compiler.  Can define to thread_local if lightweight not available
#endif

/**
 * @def DISPENSO_MODULE_LOCAL
 * @brief Gives a type one instance per module (executable or shared library) rather than one
 * merged across modules at load time: hidden visibility on ELF and Mach-O; nothing on Windows,
 * where each DLL has its own anyway.
 *
 * @def DISPENSO_MODULE_TLS
 * @brief Declares a thread-local slot of the calling module (see DISPENSO_MODULE_LOCAL), for
 * header code that keeps a pointer to a per-thread record the library owns: it fetches the
 * pointer from the library once per thread and then reads the slot, so a hot path does not call
 * into the library (each call is an indirect branch from a shared library, which mispredicts under
 * indirect-branch mitigations) nor through __tls_get_addr. Where safe (see
 * DISPENSO_HAS_INITIAL_EXEC_TLS) it uses the initial-exec model, an offset from the thread pointer;
 * a slot is one pointer, well within the static TLS reserved for dlopen()ed libraries.
 **/
#if defined(_WIN32)
// Thread-locals are never shared between DLLs, so each module has its own slot.
#define DISPENSO_MODULE_LOCAL
#define DISPENSO_MODULE_TLS DISPENSO_THREAD_LOCAL
#else
// Hidden: one slot per module (not merged across shared objects at load time), so every access is
// to the module's own variable. Where it is known to be safe (see DISPENSO_HAS_INITIAL_EXEC_TLS),
// initial-exec makes each access an offset from the thread pointer rather than a call; the slot
// is one pointer, well within the static TLS reserved for dlopen()ed libraries.
#define DISPENSO_MODULE_LOCAL __attribute__((visibility("hidden")))
#if DISPENSO_HAS_INITIAL_EXEC_TLS
#define DISPENSO_MODULE_TLS __thread __attribute__((tls_model("initial-exec")))
#else
#define DISPENSO_MODULE_TLS DISPENSO_THREAD_LOCAL
#endif
#endif

#if (defined(__GNUC__) || defined(__clang__))
#define DISPENSO_EXPECT(a, b) __builtin_expect(a, b)
#else
#define DISPENSO_EXPECT(a, b) a
#endif

// clang-format off
#if (defined(__GNUC__) || defined(__clang__))
#define DISPENSO_DO_PRAGMA(X) _Pragma(#X)
#define DISPENSO_DISABLE_WARNING_PUSH DISPENSO_DO_PRAGMA(GCC diagnostic push)
#define DISPENSO_DISABLE_WARNING_POP DISPENSO_DO_PRAGMA(GCC diagnostic pop)
#define DISPENSO_DISABLE_WARNING(warningName) DISPENSO_DO_PRAGMA(GCC diagnostic ignored #warningName)
#if !defined(__clang__)
#define DISPENSO_DISABLE_WARNING_ZERO_VARIADIC_MACRO_ARGUMENTS
#define DISPENSO_DISABLE_WARNING_GLOBAL_CONSTRUCTORS
#define DISPENSO_DISABLE_WARNING_FREE_NONHEAP_OBJECT \
  DISPENSO_DISABLE_WARNING(-Wfree-nonheap-object)
#else
#define DISPENSO_DISABLE_WARNING_ZERO_VARIADIC_MACRO_ARGUMENTS \
  DISPENSO_DISABLE_WARNING(-Wgnu-zero-variadic-macro-arguments)
#define DISPENSO_DISABLE_WARNING_GLOBAL_CONSTRUCTORS \
  DISPENSO_DISABLE_WARNING(-Wglobal-constructors)
#define DISPENSO_DISABLE_WARNING_FREE_NONHEAP_OBJECT
#endif
#elif defined(_MSC_VER)
#define DISPENSO_DISABLE_WARNING_PUSH __pragma(warning(push))
#define DISPENSO_DISABLE_WARNING_POP __pragma(warning(pop))
#define DISPENSO_DISABLE_WARNING(warningNumber) __pragma(warning(disable : warningNumber))
#define DISPENSO_DISABLE_WARNING_ZERO_VARIADIC_MACRO_ARGUMENTS
#define DISPENSO_DISABLE_WARNING_GLOBAL_CONSTRUCTORS
#define DISPENSO_DISABLE_WARNING_FREE_NONHEAP_OBJECT
#else
#define DISPENSO_DISABLE_WARNING_PUSH
#define DISPENSO_DISABLE_WARNING_POP
#define DISPENSO_DISABLE_WARNING_ZERO_VARIADIC_MACRO_ARGUMENTS
#define DISPENSO_DISABLE_WARNING_GLOBAL_CONSTRUCTORS
#define DISPENSO_DISABLE_WARNING_FREE_NONHEAP_OBJECT
#endif
// clang-format on

/**
 * A wrapper that aligns the contained value to cache line boundaries.
 *
 * Useful for avoiding false sharing in concurrent data structures.
 *
 * @note Before C++17, std::allocator does not honour over-alignment, so elements of e.g. a
 * <code>std::vector<CacheAligned<T>></code> are not guaranteed to be cache-line aligned (and
 * accessing them is undefined behaviour) unless the container uses an allocator that respects
 * <code>alignof(CacheAligned<T>)</code>.
 *
 * @tparam T The type to wrap with cache line alignment.
 */
template <typename T>
class CacheAligned {
 public:
  CacheAligned() = default;
  /** Construct from a value. @param t The value to wrap. */
  CacheAligned(T t) : t_(t) {}
  operator T&() {
    return t_;
  }

  operator const T&() const {
    return t_;
  }

 private:
  alignas(kCacheLineSize) T t_;
};

namespace detail {

template <typename T>
struct AlignedBuffer {
  alignas(alignof(T)) char b[sizeof(T)];
};

template <typename T>
struct DISPENSO_CACHELINE_ALIGNED AlignedAtomic : public std::atomic<T*> {};

// Returns nullptr if the allocation fails (or bytes + alignment overflows), like malloc.
inline void* alignedMalloc(size_t bytes, size_t alignment) {
  alignment = std::max(alignment, sizeof(uintptr_t));
  if (bytes > ~size_t{0} - alignment) {
    return nullptr;
  }
  char* ptr = reinterpret_cast<char*>(::malloc(bytes + alignment));
  if (!ptr) {
    return nullptr;
  }
  uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  uintptr_t oldBase = base;
  uintptr_t mask = alignment - 1;
  base += alignment;
  base &= ~mask;

  uintptr_t* recovery = reinterpret_cast<uintptr_t*>(base - sizeof(uintptr_t));
  *recovery = oldBase;
  return reinterpret_cast<void*>(base);
}

inline void* alignedMalloc(size_t bytes) {
  return alignedMalloc(bytes, kCacheLineSize);
}

// alignedMalloc with operator new semantics, for callers that do not check for nullptr: throws
// std::bad_alloc on failure (aborts when built without exceptions) and never returns nullptr.
inline void* alignedMallocOrThrow(size_t bytes, size_t alignment) {
  void* ptr = alignedMalloc(bytes, alignment);
  if (DISPENSO_EXPECT(ptr == nullptr, false)) {
#if defined(__cpp_exceptions)
    throw std::bad_alloc();
#else
    std::abort();
#endif // __cpp_exceptions
  }
  return ptr;
}

inline void* alignedMallocOrThrow(size_t bytes) {
  return alignedMallocOrThrow(bytes, kCacheLineSize);
}

inline void alignedFree(void* ptr) {
  if (!ptr) {
    return;
  }
  char* p = reinterpret_cast<char*>(ptr);
  uintptr_t recovered = *reinterpret_cast<uintptr_t*>(p - sizeof(uintptr_t));
  ::free(reinterpret_cast<void*>(recovered));
}

// Minimal standard allocator that honours alignof(T). Before C++17 std::allocator ignores
// over-alignment, so standard containers of over-aligned types (e.g. CacheAligned<T>, or structs
// with alignas(kCacheLineSize) members) would place elements at misaligned addresses. Deliberately
// not an alias for std::allocator at C++17, so the container type (and which allocator frees its
// memory) is the same whichever standard a translation unit is compiled with.
// TODO: Once C++17 is the minimum, std::allocator honours over-alignment and replaces this.
template <typename T>
struct AlignedAllocator {
  using value_type = T;
  AlignedAllocator() noexcept = default;
  template <typename U>
  AlignedAllocator(const AlignedAllocator<U>&) noexcept {}
  T* allocate(size_t n) {
    if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
#if defined(__cpp_exceptions)
      throw std::bad_alloc();
#else
      std::abort();
#endif // __cpp_exceptions
    }
    return static_cast<T*>(detail::alignedMallocOrThrow(n * sizeof(T), alignof(T)));
  }
  void deallocate(T* p, size_t) noexcept {
    detail::alignedFree(p);
  }
};
template <typename T, typename U>
bool operator==(const AlignedAllocator<T>&, const AlignedAllocator<U>&) noexcept {
  return true;
}
template <typename T, typename U>
bool operator!=(const AlignedAllocator<T>&, const AlignedAllocator<U>&) noexcept {
  return false;
}

template <typename T>
struct AlignedFreeDeleter {
  void operator()(T* ptr) {
    ptr->~T();
    detail::alignedFree(ptr);
  }
};
template <>
struct AlignedFreeDeleter<void> {
  void operator()(void* ptr) {
    detail::alignedFree(ptr);
  }
};

// Array deleter for aligned allocations. Destructor loop is elided by
// the compiler for trivially destructible types.
template <typename T>
struct AlignedArrayFreeDeleter {
  size_t count;
  void operator()(T* ptr) {
    for (size_t i = 0; i < count; ++i) {
      ptr[i].~T();
    }
    detail::alignedFree(ptr);
  }
};

// Allocate a value-initialized array of T with alignof(T) alignment.
// Constructor/destructor loops are elided for trivial types.
template <typename T>
std::unique_ptr<T[], AlignedArrayFreeDeleter<T>> makeAlignedArray(size_t n) {
  void* raw = detail::alignedMallocOrThrow(sizeof(T) * n, alignof(T));
  T* arr = static_cast<T*>(raw);
  for (size_t i = 0; i < n; ++i) {
    new (&arr[i]) T();
  }
  return std::unique_ptr<T[], AlignedArrayFreeDeleter<T>>(arr, AlignedArrayFreeDeleter<T>{n});
}

// Allocate a single object of T with alignof(T) alignment.
template <typename T, class... Args>
std::unique_ptr<T, AlignedFreeDeleter<T>> makeAligned(Args&&... args) {
  void* raw = detail::alignedMallocOrThrow(sizeof(T), alignof(T));
  T* obj = new (raw) T(std::forward<Args>(args)...);
  return std::unique_ptr<T, AlignedFreeDeleter<T>>(obj);
}

template <typename T, class... Args>
std::shared_ptr<T> make_shared(Args&&... args) {
  void* tv = alignedMallocOrThrow(sizeof(T), alignof(T));
  T* t = new (tv) T(std::forward<Args>(args)...);
  return std::shared_ptr<T>(t, AlignedFreeDeleter<T>());
}

inline constexpr uintptr_t alignToCacheLine(uintptr_t val) {
  constexpr uintptr_t kMask = kCacheLineSize - 1;
  val += kMask;
  val &= ~kMask;
  return val;
}

#if defined __x86_64__ || defined __i386__
inline void cpuRelax() {
  asm volatile("pause" ::: "memory");
}
#elif defined _MSC_VER && (defined _M_AMD64 || defined _M_IX86)
inline void cpuRelax() {
  _mm_pause();
}
#elif defined __arm64__ || defined __aarch64__
inline void cpuRelax() {
  asm volatile("yield" ::: "memory");
}
#elif defined _MSC_VER && (defined _M_ARM64 || defined _M_ARM)
inline void cpuRelax() {
  __yield();
}
#elif defined __powerpc__ || defined __POWERPC__
#if defined __APPLE__
inline void cpuRelax() {
  asm volatile("or r27,r27,r27" ::: "memory");
}
#else
inline void cpuRelax() {
  asm volatile("or 27,27,27" ::: "memory");
}
#endif // APPLE
#else
// TODO: provide reasonable relax on other archs.
inline void cpuRelax() {}
#endif // ARCH

// When statically chunking a range, it is generally not possible to use a single chunk size plus
// remainder and get a good load distribution.  By estimating too high, we can have idle threads. By
// estimating too low, the remainder can be several times as large as the chunk for other threads.
// Instead, we compute the chunk size that is the ceil of the fractional chunk size.  That can be
// used for the first transitionIndex values, while the remaining (chunks - transitionTaskIndex)
// values will be ceilChunkSize - 1.
struct StaticChunking {
  ssize_t transitionTaskIndex;
  ssize_t ceilChunkSize;
};

inline StaticChunking staticChunkSize(ssize_t items, ssize_t chunks) {
  assert(chunks > 0);
  StaticChunking chunking;
  chunking.ceilChunkSize = (items + chunks - 1) / chunks;
  ssize_t numLeft = chunking.ceilChunkSize * chunks - items;
  chunking.transitionTaskIndex = chunks - numLeft;
  return chunking;
}

// Granularity-aware variant: ceilChunkSize is rounded UP to a multiple of
// `granularity`, so each "ceil" chunk is granularity-aligned. The "floor"
// chunks (those at index >= transitionTaskIndex) are ceilChunkSize - granularity,
// also granularity-aligned. Caller must have already trimmed `items` to a
// multiple of `granularity` so that all chunks (not just intermediate ones)
// are granularity-multiples.
inline StaticChunking staticChunkSizeGranular(ssize_t items, ssize_t chunks, uint32_t granularity) {
  assert(chunks > 0);
  assert(granularity >= 1);
  if (granularity <= 1) {
    return staticChunkSize(items, chunks);
  }
  assert(items % static_cast<ssize_t>(granularity) == 0);
  StaticChunking chunking;
  // Items measured in "granularity units".
  ssize_t gUnits = items / static_cast<ssize_t>(granularity);
  ssize_t ceilG = (gUnits + chunks - 1) / chunks;
  ssize_t numLeft = ceilG * chunks - gUnits;
  chunking.ceilChunkSize = ceilG * static_cast<ssize_t>(granularity);
  chunking.transitionTaskIndex = chunks - numLeft;
  return chunking;
}

} // namespace detail
} // namespace dispenso
