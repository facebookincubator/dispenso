# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.12)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS *.cpp)
file(GLOB_RECURSE HEADERS CONFIGURE_DEPENDS *.h)

if(NOT DISPENSO_BUILD_FAST_MATH)
  list(FILTER SOURCES EXCLUDE REGEX "fast_math/")
  list(FILTER HEADERS EXCLUDE REGEX "fast_math/")
endif()

message("SOURCES:  ${SOURCES}")

if(DISPENSO_SHARED_LIB)
  add_library(dispenso SHARED ${SOURCES} ${HEADERS})
  # DISPENSO_SHARED_LIB is PUBLIC: consumers need it too, so that on Windows
  # DISPENSO_DLL_ACCESS expands to dllimport for them (dllexport only while
  # building dispenso itself, via the PRIVATE DISPENSO_LIB_EXPORT). It is also
  # recorded on the exported target, so find_package(Dispenso) users get it.
  target_compile_definitions(dispenso
    PUBLIC DISPENSO_SHARED_LIB
    PRIVATE DISPENSO_LIB_EXPORT
  )

  target_compile_options(dispenso PRIVATE
  $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fvisibility=hidden>
  )
else()
  add_library(dispenso STATIC ${SOURCES} ${HEADERS})
endif()

if(DISPENSO_PORTABLE_NOTIFIERS)
  # Inline in the headers too: consumers must agree.
  target_compile_definitions(dispenso PUBLIC DISPENSO_PORTABLE_NOTIFIERS)
endif()

if(DISPENSO_NO_REGION_ISOLATION)
  # Changes the layout of types in the headers: consumers must agree.
  target_compile_definitions(dispenso PUBLIC DISPENSO_NO_REGION_ISOLATION)
endif()

if(NOT DISPENSO_ISOLATION_CACHE_BYTES STREQUAL "")
  # Only the library's own allocator reads it.
  target_compile_definitions(dispenso PRIVATE
    DISPENSO_ISOLATION_CACHE_BYTES=${DISPENSO_ISOLATION_CACHE_BYTES})
endif()

if(NOT DISPENSO_ASYMMETRIC_FENCE)
  # Only the library's own sources test it (asymmetric_fence.cpp); headers ask the library.
  target_compile_definitions(dispenso PRIVATE DISPENSO_NO_ASYMMETRIC_FENCE)
endif()

# Same name the installed package exports, so consumers that vendor dispenso via
# add_subdirectory() or FetchContent can link Dispenso::dispenso too, and switch
# between vendored and installed copies without touching their CMake.
add_library(Dispenso::dispenso ALIAS dispenso)

target_compile_options(dispenso PRIVATE
  # /wd4316: OnceFunction is intentionally cache-line (64B) aligned (see
  # once_function.h); MSVC's make_shared/make_unique control-block allocator does
  # not propagate that over-alignment. Benign here (the alignment is a
  # false-sharing optimization, not a correctness requirement), so silence the
  # warning rather than under-align or drop the optimization.
  $<$<CXX_COMPILER_ID:MSVC>:/W3 /wd4316>
  # GCC false positive: stringop-overflow through deeply inlined atomics.
  # Seen with GCC 13 on Linux and GCC 14 on macOS ARM64.
  $<$<CXX_COMPILER_ID:GNU>:-Wno-stringop-overflow>
  $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -pedantic -Wconversion -Wno-sign-conversion>
  # Fatal only when DISPENSO_WERROR is on; see the option in the top-level
  # CMakeLists for why distributors need to be able to turn this off.
  $<$<AND:$<BOOL:${DISPENSO_WERROR}>,$<CXX_COMPILER_ID:MSVC>>:/WX>
  $<$<AND:$<BOOL:${DISPENSO_WERROR}>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
)

if(WIN32)
  target_compile_definitions(dispenso PUBLIC NOMINMAX)
endif()

target_include_directories(dispenso
PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/..>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(DISPENSO_USE_SYSTEM_CONCURRENTQUEUE)
  # Deliberately unversioned. A floor belongs here in principle --
  # moodycamel::ConcurrentQueue is a by-value member of ThreadPool, so its
  # layout is part of dispenso's ABI, and a system copy that disagrees with
  # third-party/moodycamel is an ODR problem. It cannot be expressed: upstream
  # has said project(concurrentqueue VERSION 1.0.0) at every release including
  # v1.0.5, so the config version file always reports 1.0.0 -- a number matching
  # no tag -- and any version argument here rejects a correct installation. The
  # header carries no version macro either. 1.6.1 shipped such a floor and could
  # not configure against vcpkg's concurrentqueue at all.
  find_package(concurrentqueue CONFIG REQUIRED)
  target_link_libraries(dispenso PUBLIC concurrentqueue::concurrentqueue)
else()
  # SYSTEM so the compiler does not diagnose third-party code we do not
  # maintain. Without it, any warning dispenso enables is also applied to the
  # bundled headers, and the only way to keep the build clean is to patch them
  # -- which then has to be re-applied on every update, forever, for warnings
  # that say nothing about dispenso.
  #
  # Only the build tree needs the extra directory: the bundled headers install
  # to <prefix>/include/moodycamel, which the
  # $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}> above already covers.
  # Consumers therefore see them as ordinary headers; if that ever matters,
  # they can add -isystem themselves.
  target_include_directories(dispenso SYSTEM
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/third-party>
  )
endif()

# Export the C++ standard requirement so downstream consumers compile with at
# least the same standard dispenso was built with, and never below C++14, which
# dispenso requires. As a subproject CMAKE_CXX_STANDARD is whatever the parent
# set, possibly nothing or something older than 14.
set(_dispenso_cxx_std 14)
if(CMAKE_CXX_STANDARD AND NOT CMAKE_CXX_STANDARD MATCHES "^(98|11)$"
   AND CMAKE_CXX_STANDARD GREATER 14)
  set(_dispenso_cxx_std ${CMAKE_CXX_STANDARD})
endif()
target_compile_features(dispenso PUBLIC cxx_std_${_dispenso_cxx_std})

set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)
target_link_libraries(dispenso PUBLIC Threads::Threads)

check_cxx_source_compiles("
#include <atomic>
#include <stdint.h>
std::atomic<int8_t> a(0);
std::atomic<int16_t> b(0);
std::atomic<int32_t> c(0);
std::atomic<int64_t> d(0);
int main() {
  ++a;
  ++b;
  ++c;
  return ++d;
}
" DISPENSO_HAS_ATOMIC_WITHOUT_LIB)

if (NOT DISPENSO_HAS_ATOMIC_WITHOUT_LIB)
  target_link_libraries(dispenso PUBLIC atomic)
endif()

if(WIN32)
  target_link_libraries(dispenso PUBLIC Synchronization Winmm)
endif()

if (NOT DISPENSO_STANDALONE)
  return()
endif()

## Install library ##

set_target_properties(dispenso
    # The ABI may change in a minor release (public types' layouts, inline code in the headers), so
    # the shared library's soname carries the minor version too: libdispenso.so.1.7, not .so.1. A
    # binary built against another minor release then fails to load instead of misbehaving.
    PROPERTIES VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})

install(TARGETS dispenso
  EXPORT ${PROJECT_NAME}_Exports
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    NAMELINK_SKIP
  # on Windows put the dlls into bin
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  # ... and the import lib into the devel package
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(EXPORT ${PROJECT_NAME}_Exports
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}-${PROJECT_VERSION}
  NAMESPACE Dispenso::
)

install(TARGETS dispenso
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    NAMELINK_ONLY
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

## Install headers ##

# Build list of directory patterns to exclude from header installation.
set(_dispenso_install_excludes "")
if(NOT DISPENSO_BUILD_FAST_MATH)
  list(APPEND _dispenso_install_excludes PATTERN "fast_math" EXCLUDE)
endif()
# The vendored headers are never installed under include/dispenso/; see the
# separate install below.
list(APPEND _dispenso_install_excludes PATTERN "third-party" EXCLUDE)

install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING
    PATTERN *.h
    ${_dispenso_install_excludes}
)

if(NOT DISPENSO_USE_SYSTEM_CONCURRENTQUEUE)
  # Install the bundled copy at <prefix>/include/moodycamel. Public dispenso
  # headers include <moodycamel/concurrentqueue.h>, so this is what lets a
  # single -I<prefix>/include resolve them: an installed dispenso stays usable
  # from build systems that do not consume the exported CMake target.
  #
  # This is not the standalone package's layout -- vcpkg installs it under
  # <prefix>/include/concurrentqueue/moodycamel, and consumers reach it through
  # the include directory on concurrentqueue::concurrentqueue rather than the
  # prefix root. Only the bundled path needs to work without a CMake target.
  install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/third-party/moodycamel
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING
      PATTERN *.h
      PATTERN LICENSE.md
  )
endif()

## Generate and install CMake target exports ##

include(CMakePackageConfigHelpers)

configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/${PROJECT_NAME}Config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake"
INSTALL_DESTINATION
  ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}-${PROJECT_VERSION}
)

write_basic_package_version_file(
  "${PROJECT_NAME}ConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
DESTINATION
  ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}-${PROJECT_VERSION}
)
