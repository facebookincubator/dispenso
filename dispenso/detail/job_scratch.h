/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Per-thread scratch for fork-join jobs' shared state. Not a public header.
//
// Every participant in a fork-join job reads its descriptor, and some jobs keep state that every
// participant writes (kAdaptive's stripes). Kept on the caller's stack, those lines would share a
// page with whatever else the caller keeps there, and a hot neighbour (a counter every thread
// bumps, say) drags them between cores with it. So jobs keep that state here instead: pages of
// the calling thread's own (allocPages), handed out in LIFO order. A caller waiting on its job may
// run pool work that starts another job on the same thread; that nested job takes the next region
// instead of the caller's. A thread that runs jobs of a steady size allocates nothing after its
// first one.
//
// Each region is a whole number of pages of its own, not just a run of separate cache lines. The
// L2 streaming prefetcher fetches ahead within a 4 KB page, so threads scanning hot written lines
// (kAdaptive's steal probes over its stripes) keep pulling in the lines after them; a descriptor
// that every thread reads, placed 128-byte aligned right behind the stripes, was dragged between
// cores with them: kAdaptive over 100K elements ran 1.7x slower at 128 threads across two sockets
// and 1.2x slower at 16 on one, until the descriptor moved to a page of its own. So keep a job's
// read-mostly descriptor and its written state in separate regions.
//
// Define DISPENSO_NO_JOB_PAGE_ISOLATION (the same way in every translation unit) to size regions
// in kDestructiveInterferenceSize units instead: less memory where pages are large (64 KB on many
// Arm servers), at the risk above: descriptors still get lines of their own, but may share a page
// with written state.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include <dispenso/detail/mapped_pages.h>
#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

class JobScratch {
 public:
  // A region of the calling thread's scratch, returned when this goes out of scope. Regions start
  // on a granule boundary and are a whole number of granules long (see granule()).
  class Region {
   public:
    explicit Region(size_t bytes)
        : scratch_(instance()), savedBlock_(scratch_.block_), savedOff_(scratch_.off_) {
      data_ = scratch_.take(bytes);
    }
    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;
    ~Region() {
      scratch_.block_ = savedBlock_;
      scratch_.off_ = savedOff_;
    }
    char* data() const {
      return data_;
    }

   private:
    JobScratch& scratch_;
    size_t savedBlock_;
    size_t savedOff_;
    char* data_;
  };

  ~JobScratch() {
    for (PageSpan& b : blocks_) {
      freePages(b);
    }
  }

 private:
  static JobScratch& instance() {
    static thread_local JobScratch scratch;
    return scratch;
  }

  // A page, or kDestructiveInterferenceSize under DISPENSO_NO_JOB_PAGE_ISOLATION.
  static size_t granule() {
#if defined(DISPENSO_NO_JOB_PAGE_ISOLATION)
    return kDestructiveInterferenceSize;
#else
    return MappedPages::pageSize();
#endif // DISPENSO_NO_JOB_PAGE_ISOLATION
  }

  char* take(size_t bytes) {
    const size_t g = granule();
    bytes = std::max<size_t>(1, (bytes + g - 1) / g) * g;
    while (block_ < blocks_.size() && off_ + bytes > blockBytes(blocks_[block_])) {
      ++block_;
      off_ = 0;
    }
    if (block_ == blocks_.size()) {
      size_t pages = pagesFor(bytes);
      if (!blocks_.empty()) {
        pages = std::max(pages, 2 * blocks_.back().numPages);
      }
      blocks_.reserve(blocks_.size() + 1);
      blocks_.push_back(allocPages(pages));
      off_ = 0;
    }
    char* p = static_cast<char*>(blocks_[block_].data) + off_;
    off_ += bytes;
    return p;
  }

  static size_t blockBytes(const PageSpan& b) {
    return b.numPages * MappedPages::pageSize();
  }

  std::vector<PageSpan> blocks_;
  size_t block_ = 0;
  size_t off_ = 0;
};

// The lock a fork-join job's body copies take (see JobBodyCopy): one per job, so a copy
// constructor that runs another loop, on any pool and with any body, never waits on a lock its
// own copy holds. Empty for trivially copyable bodies, which copy without one.
template <typename Fn, bool kTrivial = std::is_trivially_copyable<Fn>::value>
struct JobBodyLock {};

template <typename Fn>
struct JobBodyLock<Fn, false> {
  std::atomic<bool> held{false};
};

// A fork-join job's copy of a loop body, made by the worker that runs a chunk from the caller's
// body. Copies made before fork-join jobs were all made on the submitting thread, one at a time; a
// copy constructor that updates state in its source (a count of copies, say) relies on that. So a
// body that is not trivially copyable is copied under its job's lock, held only for the copy.
// Trivially copyable bodies (most lambdas) are copied without one.
template <typename Fn, bool kTrivial = std::is_trivially_copyable<Fn>::value>
class JobBodyCopy {
 public:
  JobBodyCopy(const Fn& src, JobBodyLock<Fn>& /*lock*/) : fn_(src) {}
  const Fn& get() const {
    return fn_;
  }

 private:
  Fn fn_;
};

template <typename Fn>
class JobBodyCopy<Fn, false> {
 public:
  JobBodyCopy(const Fn& src, JobBodyLock<Fn>& lock) : guard_(lock.held), fn_(src) {
    guard_.release();
  }
  const Fn& get() const {
    return fn_;
  }

 private:
  // Released right after the copy, or by its destructor if the copy throws.
  class Guard {
   public:
    explicit Guard(std::atomic<bool>& f) : f_(f) {
      while (f_.exchange(true, std::memory_order_acquire)) {
        while (f_.load(std::memory_order_relaxed)) {
          cpuRelax();
        }
      }
    }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
      release();
    }
    void release() {
      if (held_) {
        held_ = false;
        f_.store(false, std::memory_order_release);
      }
    }

   private:
    std::atomic<bool>& f_;
    bool held_ = true;
  };
  Guard guard_;
  Fn fn_;
};

// A T constructed in a region of the calling thread's job scratch, destroyed with it.
template <typename T>
class ScratchObject {
  static_assert(alignof(T) <= kDestructiveInterferenceSize, "over-aligned for job scratch");

 public:
  template <typename... Args>
  explicit ScratchObject(Args&&... args) : region_(sizeof(T)) {
    obj_ = new (region_.data()) T(std::forward<Args>(args)...);
  }
  ScratchObject(const ScratchObject&) = delete;
  ScratchObject& operator=(const ScratchObject&) = delete;
  ~ScratchObject() {
    obj_->~T();
  }
  T& operator*() const {
    return *obj_;
  }
  T* operator->() const {
    return obj_;
  }

 private:
  JobScratch::Region region_;
  T* obj_;
};

} // namespace detail
} // namespace dispenso
