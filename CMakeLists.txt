# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


cmake_minimum_required(VERSION 3.12)

# Use /Z7 (embedded debug info) instead of /Zi (PDB server) on MSVC+Ninja.
# /Zi requires mspdbsrv.exe which can fail with C1902 "Program database manager
# mismatch" when Ninja launches cl.exe as a subprocess.
if(POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
endif()

# CMake 4.x enables C++20 module scanning by default with Ninja, which breaks
# try_compile() checks. Dispenso doesn't use C++20 modules.
if(POLICY CMP0155)
  cmake_policy(SET CMP0155 OLD)
endif()
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Let a project that adds dispenso with add_subdirectory() or FetchContent set
# dispenso's options as normal variables, e.g. set(DISPENSO_WERROR ON). Under
# the OLD behaviour, option() (CMP0077) and set(... CACHE ...) (CMP0126) drop
# such a variable when they first create the cache entry, so the parent's value
# is ignored on the first configure and used on every later one. Policies are
# scoped to this directory and below; the parent's own behaviour is unchanged.
if(POLICY CMP0077)
  cmake_policy(SET CMP0077 NEW)
endif()
if(POLICY CMP0126)
  cmake_policy(SET CMP0126 NEW)
endif()

project(
  Dispenso
  VERSION 1.7.0
  DESCRIPTION "Dispenso is a library for working with sets of parallel tasks"
  LANGUAGES CXX)

if ("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}")
  set(DISPENSO_STANDALONE TRUE)
else()
  set(DISPENSO_STANDALONE FALSE)
endif()

if (DISPENSO_STANDALONE)
  include(GNUInstallDirs)
endif()

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/modules)

# Main project setup
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

  # Default to BUILD_SHARED_LIBS when set (e.g. by vcpkg), otherwise ON.
  if(DEFINED BUILD_SHARED_LIBS)
    option(DISPENSO_SHARED_LIB "Build Dispenso shared library" ${BUILD_SHARED_LIBS})
  else()
    option(DISPENSO_SHARED_LIB "Build Dispenso shared library" ON)
  endif()

endif()

option(ADDRESS_SANITIZER "Use Address Sanitizer, incompatible with THREAD_SANITIZER" OFF)
option(THREAD_SANITIZER "Use Thread Sanitizer, incompatible with ADDRESS_SANITIZER" OFF)

if (ADDRESS_SANITIZER)
  add_compile_options(-fsanitize=address -fsanitize=undefined)
  add_link_options(-fsanitize=address -fsanitize=undefined)
elseif (THREAD_SANITIZER)
  add_compile_options(-fsanitize=thread)
  add_link_options(-fsanitize=thread)
endif()

# Only a default for our own builds. As a subproject, setting the cache entry
# would leak into the parent: every parent target created afterwards without
# its own CMAKE_CXX_STANDARD would be built as C++14 (a downgrade on compilers
# that default to C++17). Vendored builds
# follow the parent's standard; the dispenso target itself requires at least
# C++14 (see dispenso/CMakeLists.txt).
if(DISPENSO_STANDALONE)
  set(CMAKE_CXX_STANDARD 14 CACHE STRING "the C++ standard to use for this project")
endif()

set(DISPENSO_USE_SYSTEM_CONCURRENTQUEUE OFF CACHE BOOL
    "Use system-installed moodycamel::concurrentqueue instead of bundled copy")

# Warnings stay on regardless; this only controls whether they are fatal.
# Distributors build against compilers we never see, where a new warning is not
# a reason to fail the build. Note this cannot be worked around downstream:
# the flags are set via target_compile_options, so they land after
# CMAKE_CXX_FLAGS and -Wno-error passed there would be overridden.
# Defaults to ON only for our own builds. A project that vendors dispenso via
# add_subdirectory() or FetchContent is in the same position as a distributor:
# its compiler may be newer than anything we test with, and a new warning in
# our code should not fail its build. Such a project can still opt in with
# -DDISPENSO_WERROR=ON.
option(DISPENSO_WERROR "Treat compiler warnings as errors when building dispenso"
       ${DISPENSO_STANDALONE})
# The pool's sleep/wake handshake uses the kernel's process-wide fence (Linux and FreeBSD
# membarrier, Windows FlushProcessWriteBuffers) where available. A process running many small pools
# that go idle often may prefer plain fences on both sides (see docs/building.md).
option(DISPENSO_ASYMMETRIC_FENCE "Use process-wide (asymmetric) fences where available" ON)
# The portable (mutex and condition variable) waits and wakes on every platform, so they are tested
# where each platform's own (futex, ulock, WaitOnAddress) would otherwise be used.
option(DISPENSO_PORTABLE_NOTIFIERS "Use the portable mutex-based notifiers instead of the platform's" OFF)
# Scheduler state that every pool thread polls (task set state and counts, job descriptors, job
# scratch) gets 4 KB isolation blocks of its own, so a hot neighbour in the caller's memory cannot
# slow the pool down; ON trades that for memory (see docs/building.md). It changes the layout of
# types in the headers, so it is a public definition.
option(DISPENSO_NO_REGION_ISOLATION "Keep scheduler state in ordinary memory instead of 4 KB isolation blocks" OFF)
# Bytes of free isolation blocks the library keeps per run length (empty: the default, 1 MiB; 0:
# no cache).
set(DISPENSO_ISOLATION_CACHE_BYTES "" CACHE STRING "Bytes of free isolation blocks cached per run length")
# Intel's JCC erratum microcode (Skylake through Comet Lake and Cascade Lake) stops a jump that
# crosses or ends on a 32-byte boundary from running out of the decoded-uop cache, so where the
# linker happens to place a tight loop decides whether it runs from that cache or the legacy
# decoders: on a Skylake-SP Xeon, 1-thread bulk scheduling swung 1.3-1.4x between builds that
# differed only in code placement. Padding branches away from those boundaries costs a few percent
# of code size and nothing measurable on other x86 cores. It applies to targets in dispenso's own
# directories only (the library, tests, benchmarks, examples), never to a parent project's.
option(DISPENSO_JCC_MITIGATION "Align x86 branches away from 32-byte boundaries (Intel JCC erratum)" ON)

if(DISPENSO_JCC_MITIGATION)
  set(_dispenso_x86 OFF)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|i[3-6]86|x86)$")
    set(_dispenso_x86 ON)
  endif()
  # A macOS build for several architectures passes the same flags to every slice, and arm64 has
  # no such flag.
  list(LENGTH CMAKE_OSX_ARCHITECTURES _dispenso_osx_archs)
  if(_dispenso_osx_archs GREATER 1)
    set(_dispenso_x86 OFF)
  elseif(_dispenso_osx_archs EQUAL 1 AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
    set(_dispenso_x86 OFF)
  endif()
  if(_dispenso_x86)
    include(CheckCXXCompilerFlag)
    if(MSVC)
      set(_dispenso_jcc_flag "/QIntel-jcc-erratum")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      set(_dispenso_jcc_flag "-mbranches-within-32B-boundaries")
    else()
      # GCC has no driver flag for it; the assembler (binutils 2.34 or later) does the padding.
      set(_dispenso_jcc_flag "-Wa,-mbranches-within-32B-boundaries")
    endif()
    check_cxx_compiler_flag("${_dispenso_jcc_flag}" DISPENSO_HAS_JCC_MITIGATION_FLAG)
    if(DISPENSO_HAS_JCC_MITIGATION_FLAG)
      add_compile_options("${_dispenso_jcc_flag}")
    endif()
  endif()
endif()

###########################################################
# Targets
add_subdirectory(dispenso)

set(DISPENSO_BUILD_TESTS OFF CACHE BOOL "Should tests be built?")
set(DISPENSO_BUILD_BENCHMARKS OFF CACHE BOOL "Should benchmarks be built?")
set(DISPENSO_BUILD_EXAMPLES OFF CACHE BOOL "Should examples be built?")
set(DISPENSO_BUILD_FAST_MATH OFF CACHE BOOL "Build experimental fast_math sublibrary (API unstable)")
set(DISPENSO_FAST_MATH_SIMD "none" CACHE STRING "SIMD ISA for fast_math targets: none, native, sse4.1, avx2, avx512, neon")
set(DISPENSO_FAST_MATH_HIGHWAY OFF CACHE BOOL "Enable Highway SIMD backend for fast_math (fetches Highway if not found)")
set(DISPENSO_FAST_MATH_CUDA OFF CACHE BOOL "Build CUDA tests for fast_math (requires CUDA toolkit)")

if(DISPENSO_BUILD_FAST_MATH)
  # Set compiler flags for the chosen SIMD backend.
  # Each level is cumulative: avx2 implies sse4.1, avx512 implies avx2+sse4.1.
  # "native" auto-detects all ISA extensions supported by the build machine.
  set(DISPENSO_FAST_MATH_SIMD_FLAGS "")
  if(DISPENSO_FAST_MATH_SIMD STREQUAL "native")
    if(MSVC)
      # MSVC doesn't have -march=native; AVX2 is the best portable flag.
      set(DISPENSO_FAST_MATH_SIMD_FLAGS /arch:AVX2)
    else()
      set(DISPENSO_FAST_MATH_SIMD_FLAGS -march=native)
    endif()
  elseif(DISPENSO_FAST_MATH_SIMD STREQUAL "sse4.1")
    if(NOT MSVC)
      # MSVC enables SSE4.1 by default on x64.
      set(DISPENSO_FAST_MATH_SIMD_FLAGS -msse4.1)
    endif()
  elseif(DISPENSO_FAST_MATH_SIMD STREQUAL "avx2")
    if(MSVC)
      set(DISPENSO_FAST_MATH_SIMD_FLAGS /arch:AVX2)
    else()
      set(DISPENSO_FAST_MATH_SIMD_FLAGS -msse4.1 -mavx2 -mfma)
    endif()
  elseif(DISPENSO_FAST_MATH_SIMD STREQUAL "avx512")
    if(MSVC)
      set(DISPENSO_FAST_MATH_SIMD_FLAGS /arch:AVX512)
    else()
      set(DISPENSO_FAST_MATH_SIMD_FLAGS -msse4.1 -mavx2 -mfma -mavx512f -mavx512bw -mavx512dq)
    endif()
  elseif(DISPENSO_FAST_MATH_SIMD STREQUAL "neon")
    # NEON is implicit on aarch64; no extra flags needed.
  elseif(NOT DISPENSO_FAST_MATH_SIMD STREQUAL "none")
    message(FATAL_ERROR "Unknown DISPENSO_FAST_MATH_SIMD value: ${DISPENSO_FAST_MATH_SIMD}. "
      "Valid options: none, native, sse4.1, avx2, avx512, neon")
  endif()

  # Find or fetch Highway if requested.
  if(DISPENSO_FAST_MATH_HIGHWAY)
    find_package(hwy QUIET)
    if(NOT hwy_FOUND)
      include(FetchContent)
      FetchContent_Declare(
        highway
        GIT_REPOSITORY https://github.com/google/highway.git
        GIT_TAG        1.2.0
      )
      set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
      set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
      set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
      FetchContent_MakeAvailable(highway)
    endif()
  endif()

  # Enable CUDA language and find toolkit if requested.
  if(DISPENSO_FAST_MATH_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES "native")
    endif()
  endif()
endif()

if(DISPENSO_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(DISPENSO_BUILD_BENCHMARKS)
  # Sadly any given release of folly seems to have some problem or another.  Leave disabled by default.
  set(BENCHMARK_WITHOUT_FOLLY ON CACHE BOOL "Should folly benchmarks be disabled?")
  add_subdirectory(benchmarks)
endif()

if(DISPENSO_BUILD_EXAMPLES)
  # The examples register smoke tests, so ctest must be enabled even when the
  # unit tests are not built.
  enable_testing()
  add_subdirectory(examples)
endif()
