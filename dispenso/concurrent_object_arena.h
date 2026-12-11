/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file concurrent_object_arena.h
 * @ingroup group_containers
 * A file providing concurrent object arena container.
 **/

#pragma once

#include <dispenso/platform.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace detail {

template <class T>
constexpr T log2i(const T v) {
  T log2 = 0, val = v;
  while (val >>= 1)
    ++log2;
  return log2;
}

} // namespace detail

namespace dispenso {
/**
 * <code>ConcurrentObjectArena</code> is an indexed sequence container that
 * allows concurrent insertion to its end. Insertion never invalidates pointers
 * or references to the rest of the elements. As opposet to std::vector, the
 * elements of a <code>ConcurrentObjectArena</code> are not stored
 * contiguously. In memory it is sequence of individually allocated fixed-size
 * arrays, with additional bookkeeping. The size of arrays is always power of
 * two (to optimize indexed access)
 * <pre>
 *  buffers  |&lt;────     bufferSize      ────&gt;|
 *    ┌─┐    ┌──────────────────────────────┐
 *    │*├───>│                              │
 *    ├─┤    ├──────────────────────────────┤
 *    │*├───>│                              │
 *    ├─┤    ├──────────────────────────────┤
 *    │*├───>│                              │
 *    └─┘    └──────────────────────────────┘
 *</pre>
 *
 * Elements are default-constructed by grow_by() and destroyed when the arena is
 * destroyed or assigned over. Copying an arena requires <code>T</code> to be
 * trivially copyable.
 *
 * If an element's constructor throws, grow_by() destroys the elements it had
 * already built and rethrows. The slots it reserved stay inside size() (which
 * never decreases) as a gap that holds no objects: the caller must not access
 * them, and the arena skips them when destroying its elements.
 **/
template <class T, class Index = size_t, size_t alignment = dispenso::kCacheLineSize>
struct ConcurrentObjectArena {
  ConcurrentObjectArena() = delete;
  /**
   * Construct a <code>ConcurrentObjectArena</code> with given or bigger contiguous array size
   *
   * @param minBuffSize The minimum size of the internal buffer. If given
   * size is not power of 2 the closest bigger power of two would be chosen.
   * @param initialSize The number of elements to construct initially (default 0).
   **/
  explicit ConcurrentObjectArena(const Index minBuffSize, const Index initialSize = 0)
      : kLog2BuffSize(
            ::detail::log2i(minBuffSize) +
            ((Index{1} << ::detail::log2i(minBuffSize)) == minBuffSize ? 0 : 1)),
        kBufferSize(Index{1} << kLog2BuffSize),
        kMask((Index{1} << kLog2BuffSize) - 1),
        pos_(0),
        allocatedSize_(0),
        buffers_(nullptr),
        buffersSize_(0),
        buffersPos_(0) {
#if defined(__cpp_exceptions)
    // The destructor does not run for a constructor that throws: free what was built here.
    try {
#endif // __cpp_exceptions
      allocateBuffer();
      allocatedSize_.store(kBufferSize, std::memory_order_relaxed);
      if (initialSize > 0) {
        grow_by(initialSize);
      }
#if defined(__cpp_exceptions)
    } catch (...) {
      release();
      throw;
    }
#endif // __cpp_exceptions
  }

  /**
   * Copy constructor
   **/
  ConcurrentObjectArena(const ConcurrentObjectArena<T, Index, alignment>& other)
      : kLog2BuffSize(other.kLog2BuffSize),
        kBufferSize(other.kBufferSize),
        kMask(other.kMask),
        pos_(other.pos_.load(std::memory_order_relaxed)),
        allocatedSize_(other.allocatedSize_.load(std::memory_order_relaxed)),
        buffersSize_(other.buffersSize_),
        buffersPos_(other.buffersPos_),
        gaps_(other.gaps_) {
    static_assert(
        std::is_trivially_copyable<T>::value,
        "ConcurrentObjectArena copy constructor uses memcpy; T must be trivially copyable.");
    T** otherBuffers = other.buffers_.load(std::memory_order_acquire);
    T** newBuffers = new T*[buffersSize_];
    // Only the first buffersPos_ slots of the pointer table hold buffers; the rest are
    // uninitialized spare capacity, filled in by allocateBuffer() as the arena grows.
    for (Index i = 0; i < buffersPos_; ++i) {
      void* ptr = detail::alignedMallocOrThrow(kBufferSize * sizeof(T), alignment);
      std::memcpy(ptr, otherBuffers[i], kBufferSize * sizeof(T));
      newBuffers[i] = static_cast<T*>(ptr);
    }
    buffers_.store(newBuffers, std::memory_order_release);
  }

  /**
   * Move constructor
   **/
  ConcurrentObjectArena(ConcurrentObjectArena<T, Index, alignment>&& other) noexcept
      : kLog2BuffSize(0),
        kBufferSize(0),
        kMask(0),
        pos_(0),
        allocatedSize_(0),
        buffers_(nullptr),
        buffersSize_(0),
        buffersPos_(0) {
    swap(*this, other);
  }

  ~ConcurrentObjectArena() {
    release();
  }

  /**
   * Copy assignment operator.  This is not concurrency safe.
   **/
  ConcurrentObjectArena<T, Index, alignment>& operator=(
      ConcurrentObjectArena<T, Index, alignment> const& other) {
    ConcurrentObjectArena<T, Index, alignment> copy(other);
    swap(*this, copy);
    return *this;
  }

  /**
   * Move assignment operator.  This is not concurrency safe.
   **/
  ConcurrentObjectArena<T, Index, alignment>& operator=(
      ConcurrentObjectArena<T, Index, alignment>&& other) noexcept {
    swap(*this, other);
    return *this;
  }
  /**
   * Grow a container
   *
   * This function is thread safe and never invalidates pointers or
   * references to the rest of the elements. It is lock-free if new elements
   * can be placed in current buffer. It locks if it allocates a new buffer.
   * The new elements are default-constructed. If a constructor throws, the
   * elements already built by this call are destroyed and the exception is
   * rethrown; the reserved slots are left as a gap (see the class documentation).
   * @param delta New size of the container will be <code>delta</code> elements bigger.
   * @return index of the first element of the allocated group.
   **/
  Index grow_by(const Index delta) {
    Index newPos;
    Index oldPos = pos_.load(std::memory_order_relaxed);

    do {
      Index curSize = allocatedSize_.load(std::memory_order_acquire);

      if (oldPos + delta >= curSize) {
        const std::lock_guard<std::mutex> guard(resizeMutex_);
        curSize = allocatedSize_.load(std::memory_order_relaxed);
        while (oldPos + delta >= curSize) {
          allocateBuffer();
          allocatedSize_.store(curSize + kBufferSize, std::memory_order_release);
          curSize = curSize + kBufferSize;
        }
      }

      newPos = oldPos + delta;
    } while (!std::atomic_compare_exchange_weak_explicit(
        &pos_, &oldPos, newPos, std::memory_order_release, std::memory_order_relaxed));

    Index built = oldPos;
#if defined(__cpp_exceptions)
    try {
      constructObjects(oldPos, newPos, built);
    } catch (...) {
      destroyRange(buffers_.load(std::memory_order_acquire), oldPos, built);
      recordGap(oldPos, newPos);
      throw;
    }
#else
    constructObjects(oldPos, newPos, built);
#endif // __cpp_exceptions

    return oldPos;
  }

  /**
   * Access an element of the object arena.  Concurrency safe.
   * @param index The index of the element to access.
   * @return A reference to the element at index.
   *
   * @note references are stable even if other threads are inserting, but it is
   * still the users responsibility to avoid racing on the element itself.
   **/
  inline const T& operator[](const Index index) const {
    const Index bufIndex = index >> kLog2BuffSize;
    const Index i = index & kMask;

    return buffers_.load(std::memory_order_acquire)[bufIndex][i];
  }

  /**
   * Access an element of the object arena.  Concurrency safe.
   * @param index The index of the element to access.
   * @return A reference to the element at index.
   *
   * @note references are stable even if other threads are inserting, but it is
   * still the users responsibility to avoid racing on the element itself.
   **/
  inline T& operator[](const Index index) {
    return const_cast<T&>(
        const_cast<const ConcurrentObjectArena<T, Index, alignment>&>(*this)[index]);
  }

  /**
   * Get the size of the object arena.  Concurrency safe.
   * @return The number of elements in the object arena.  Note that elements can be appended
   *concurrently with this call.
   **/
  Index size() const {
    return pos_.load(std::memory_order_relaxed);
  }

  /**
   * The current capacity of the object arena. Concurrency safe.
   * @return The current capacity. Note that elements can be appended concurrently
   **/
  Index capacity() const {
    return allocatedSize_.load(std::memory_order_relaxed);
  }

  /**
   * Number of the internal buffers. Concurrency  safe.
   * @return The current number of buffers. Note that buffers can be appended concurrently
   **/
  Index numBuffers() const {
    // allocateBuffer() writes buffersPos_ under the resize mutex.
    const std::lock_guard<std::mutex> guard(resizeMutex_);
    return buffersPos_;
  }

  /**
   * Get the pointer to the buffer. Concurrency safe.
   * @param index index of the buffer
   * @return The pointer to the buffer.
   **/
  const T* getBuffer(const Index index) const {
    return buffers_.load(std::memory_order_acquire)[index];
  }

  /**
   * Get the pointer to the buffer. Concurrency safe.
   * @param index index of the buffer
   * @return The pointer to the buffer.
   **/
  T* getBuffer(const Index index) {
    return buffers_.load(std::memory_order_acquire)[index];
  }

  /**
   * Get the used buffer size. not concurrency safe.
   * @param index index of the buffer.
   * @return The used buffer size.
   **/
  Index getBufferSize(const Index index) const {
    const Index numBuffs = numBuffers();
    assert(index < numBuffs);

    if (index < numBuffs - 1)
      return kBufferSize;
    else
      return pos_.load(std::memory_order_relaxed) - (kBufferSize * (numBuffs - 1));
  }

  /**
   * Swap the contents of containers lhs, and rhs.  This is not concurrency safe.
   * @param lhs object arena to swap
   * @param rhs object arena to swap
   **/
  friend void swap(
      ConcurrentObjectArena<T, Index, alignment>& lhs,
      ConcurrentObjectArena<T, Index, alignment>& rhs) noexcept {
    using std::swap;

    swap(lhs.kLog2BuffSize, rhs.kLog2BuffSize);
    swap(lhs.kBufferSize, rhs.kBufferSize);
    swap(lhs.kMask, rhs.kMask);

    const Index rhs_pos = rhs.pos_.load(std::memory_order_relaxed);
    rhs.pos_.store(lhs.pos_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    lhs.pos_.store(rhs_pos, std::memory_order_relaxed);

    const Index rhs_allocatedSize = rhs.allocatedSize_.load(std::memory_order_relaxed);
    rhs.allocatedSize_.store(
        lhs.allocatedSize_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    lhs.allocatedSize_.store(rhs_allocatedSize, std::memory_order_relaxed);

    T** const rhs_buffers = rhs.buffers_.load(std::memory_order_acquire);
    rhs.buffers_.store(lhs.buffers_.load(std::memory_order_acquire), std::memory_order_release);
    lhs.buffers_.store(rhs_buffers, std::memory_order_release);

    swap(lhs.buffersSize_, rhs.buffersSize_);
    swap(lhs.buffersPos_, rhs.buffersPos_);
    swap(lhs.deleteLater_, rhs.deleteLater_);
    swap(lhs.gaps_, rhs.gaps_);
  }

 private:
  void allocateBuffer() {
    void* ptr = detail::alignedMallocOrThrow(kBufferSize * sizeof(T), alignment);

    if (buffersPos_ < buffersSize_) {
      buffers_.load(std::memory_order_acquire)[buffersPos_++] = static_cast<T*>(ptr);
    } else {
      const Index oldBuffersSize = buffersSize_;
      T** oldBuffers = buffers_.load(std::memory_order_acquire);

      buffersSize_ = oldBuffersSize == 0 ? 2 : oldBuffersSize * 2;
      T** newBuffers = new T*[buffersSize_];

      if (oldBuffers != nullptr) {
        std::memcpy(newBuffers, oldBuffers, sizeof(T*) * oldBuffersSize);
        deleteLater_.push_back(oldBuffers);
      }

      newBuffers[buffersPos_++] = static_cast<T*>(ptr);
      buffers_.store(newBuffers, std::memory_order_release);
    }
  }

  // Constructs [beginIndex, endIndex). built tracks one past the last constructed element, so a
  // caller can destroy exactly those if a constructor throws.
  void constructObjects(const Index beginIndex, const Index endIndex, Index& built) {
    const Index startBuffer = beginIndex >> kLog2BuffSize;
    const Index endBuffer = endIndex >> kLog2BuffSize;

    Index bufStart = beginIndex & kMask;
    for (Index b = startBuffer; b <= endBuffer; ++b) {
      T* buf = buffers_.load(std::memory_order_acquire)[b];
      const Index bufEnd = b == endBuffer ? (endIndex & kMask) : kBufferSize;
      for (Index i = bufStart; i < bufEnd; ++i) {
        new (buf + i) T();
        built = (b << kLog2BuffSize) + i + 1;
      }

      bufStart = 0;
    }
  }

  void destroyRange(T** buffers, Index beginIndex, const Index endIndex) {
    for (; beginIndex < endIndex; ++beginIndex) {
      buffers[beginIndex >> kLog2BuffSize][beginIndex & kMask].~T();
    }
  }

  // Destroys every element, skipping gaps left by constructors that threw. Not concurrency safe.
  // Destroys the objects and frees every buffer and pointer table: the destructor's work, also run
  // by a constructor that throws.
  void release() {
    T** buffers = buffers_.load(std::memory_order_acquire);

    destroyObjects(buffers);

    for (Index i = 0; i < buffersPos_; i++)
      detail::alignedFree(buffers[i]);

    delete[] buffers;

    for (T** p : deleteLater_)
      delete[] p;
  }

  void destroyObjects(T** buffers) {
    if (std::is_trivially_destructible<T>::value || buffers == nullptr) {
      return;
    }
    std::sort(gaps_.begin(), gaps_.end());
    const Index end = pos_.load(std::memory_order_relaxed);
    Index next = 0;
    for (const std::pair<Index, Index>& gap : gaps_) {
      destroyRange(buffers, next, gap.first);
      next = gap.second;
    }
    destroyRange(buffers, next, end);
  }

  // Records [beginIndex, endIndex), reserved by a grow_by() whose constructor threw, as holding no
  // objects.
  void recordGap(const Index beginIndex, const Index endIndex) {
    const std::lock_guard<std::mutex> guard(resizeMutex_);
    gaps_.emplace_back(beginIndex, endIndex);
  }
  //
  //    kBufferSize = 2^kLog2BuffSize
  //    mask = 0b00011111
  //                ──┬──
  //                  └─number of 1s is log2BuffSize
  //
  mutable std::mutex resizeMutex_;

  Index kLog2BuffSize;
  Index kBufferSize;
  Index kMask;

  std::atomic<Index> pos_;
  std::atomic<Index> allocatedSize_;

  std::atomic<T**> buffers_;
  Index buffersSize_;
  Index buffersPos_;
  std::vector<T**> deleteLater_;
  // Index ranges reserved by a grow_by() whose constructor threw. They hold no objects.
  std::vector<std::pair<Index, Index>> gaps_;
};

} // namespace dispenso
