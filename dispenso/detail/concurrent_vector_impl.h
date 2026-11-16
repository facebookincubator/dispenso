/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// This file intended for textual inclusion into concurrent_vector.h only

namespace cv {

template <typename...>
struct VoidT {
  using type = void;
};

// True when It is (at least) an input iterator. Used to keep the iterator-range constructors from
// matching integral arguments, e.g. ConcurrentVector<int>(5, 3), the way std::vector does.
template <typename It, typename = void>
struct IsInputIterator : std::false_type {};

template <typename It>
struct IsInputIterator<
    It,
    typename VoidT<typename std::iterator_traits<It>::iterator_category>::type>
    : std::is_convertible<
          typename std::iterator_traits<It>::iterator_category,
          std::input_iterator_tag> {};

template <typename It>
using EnableIfInputIterator = typename std::enable_if<IsInputIterator<It>::value>::type;

template <typename It>
using IteratorCategory = typename std::iterator_traits<It>::iterator_category;

// Debug check that a range has the stated length. Single-pass input ranges cannot be measured
// without consuming them, so they are not checked.
template <typename It>
bool rangeLengthIs(It start, It end, size_t len, std::forward_iterator_tag) {
  return std::distance(start, end) ==
      static_cast<typename std::iterator_traits<It>::difference_type>(len);
}

template <typename It>
bool rangeLengthIs(It, It, size_t, std::input_iterator_tag) {
  return true;
}

struct BucketInfo {
  size_t bucket;
  size_t bucketIndex;
  size_t bucketCapacity;
};

template <typename VecT, typename T>
class ConVecIterBase {
 public:
  using iterator_category = std::random_access_iterator_tag;
  using difference_type = ssize_t;
  using value_type = T;

  ConVecIterBase() = default;
  ConVecIterBase(const VecT* vec, BucketInfo info);

 protected:
  ConVecIterBase(uintptr_t vb, T* bucketStart, T* bucketPtr, T* bucketEnd)
      : vb_(vb), bucketStart_(bucketStart), bucketPtr_(bucketPtr), bucketEnd_(bucketEnd) {}

  struct VecAndBucket {
    const VecT* vec;
    const size_t bucket;
  };
  VecAndBucket getVecAndBucket() const {
    static_assert(
        alignof(VecT) >= 64,
        "This code relies on the ConcurrentVector pointer to be 64-byte aligned");
    if (sizeof(uintptr_t) == 8) {
      return {reinterpret_cast<const VecT*>(vb_ & 0xffffffffffffffc0UL), vb_ & 0x3f};
    } else {
      return {reinterpret_cast<const VecT*>(vb_ & 0xffffffc0), vb_ & 0x3f};
    }
  }

  // Note: Could have a size-optimized iterator via traits.  It is easy to reduce this to 24 bytes
  // on 64-bit platform, but this will result in a large enough performance hit that storing an
  // index is preferable (see CompactCVecIterator).  16 bytes on 32-bit platform.
  alignas(4 * sizeof(uintptr_t)) uintptr_t vb_;
  T* bucketStart_;
  T* bucketPtr_;
  T* bucketEnd_;

 private:
  friend bool operator!=(const ConVecIterBase& a, const ConVecIterBase& b) {
    return a.bucketPtr_ != b.bucketPtr_;
  }
  friend bool operator==(const ConVecIterBase& a, const ConVecIterBase& b) {
    return a.bucketPtr_ == b.bucketPtr_;
  }
  friend bool operator<(const ConVecIterBase& a, const ConVecIterBase& b) {
    return a.vb_ < b.vb_ || (a.vb_ == b.vb_ && a.bucketPtr_ < b.bucketPtr_);
  }
  friend bool operator<=(const ConVecIterBase& a, const ConVecIterBase& b) {
    return a.vb_ < b.vb_ || (a.vb_ == b.vb_ && a.bucketPtr_ <= b.bucketPtr_);
  }
  friend bool operator>(const ConVecIterBase& a, const ConVecIterBase& b) {
    return a.vb_ > b.vb_ || (a.vb_ == b.vb_ && a.bucketPtr_ > b.bucketPtr_);
  }
  friend bool operator>=(const ConVecIterBase& a, const ConVecIterBase& b) {
    return a.vb_ > b.vb_ || (a.vb_ == b.vb_ && a.bucketPtr_ >= b.bucketPtr_);
  }

  friend difference_type operator-(const ConVecIterBase& a, const ConVecIterBase& b) {
    size_t abucket = a.vb_ & 0x3f;
    size_t bbucket = b.vb_ & 0x3f;

    if (abucket == bbucket) {
      return a.bucketPtr_ - b.bucketPtr_;
    }

    ssize_t aLeft = a.bucketPtr_ - a.bucketStart_;
    ssize_t bLeft = b.bucketPtr_ - b.bucketStart_;

    aLeft += (bool)abucket * (a.bucketEnd_ - a.bucketStart_);
    bLeft += (bool)bbucket * (b.bucketEnd_ - b.bucketStart_);

    return aLeft - bLeft;
  }
};

template <typename VecT, typename T, bool kIsConst>
class ConcurrentVectorIterator : public ConVecIterBase<VecT, T> {
 public:
  using iterator_category = typename ConVecIterBase<VecT, T>::iterator_category;
  using difference_type = typename ConVecIterBase<VecT, T>::difference_type;
  using value_type = typename ConVecIterBase<VecT, T>::value_type;
  using pointer = std::conditional_t<kIsConst, std::add_const_t<T*>, T*>;
  using reference = std::conditional_t<kIsConst, std::add_const_t<T&>, T&>;

  ConcurrentVectorIterator() = default;

  ConcurrentVectorIterator(const VecT* vec, BucketInfo info) : ConVecIterBase<VecT, T>(vec, info) {}
  ConcurrentVectorIterator(const VecT* vec, size_t /*index*/, BucketInfo info)
      : ConcurrentVectorIterator(vec, info) {}

  template <bool kWasConst, typename = std::enable_if_t<kIsConst && !kWasConst>>
  ConcurrentVectorIterator(const ConcurrentVectorIterator<VecT, T, kWasConst>& other)
      : ConVecIterBase<VecT, T>(other) {}

  reference operator*() const;
  pointer operator->() const;

  reference operator[](difference_type n) const;

  ConcurrentVectorIterator& operator++();

  ConcurrentVectorIterator operator++(int) {
    auto result = *this;
    operator++();
    return result;
  }

  ConcurrentVectorIterator& operator--();

  ConcurrentVectorIterator operator--(int) {
    auto result = *this;
    operator--();
    return result;
  }

  ConcurrentVectorIterator& operator+=(difference_type n);
  ConcurrentVectorIterator& operator-=(difference_type n) {
    return operator+=(-n);
  }

  ConcurrentVectorIterator operator+(difference_type n) const;
  ConcurrentVectorIterator operator-(difference_type n) const {
    return operator+(-n);
  }

 private:
  ConcurrentVectorIterator(uintptr_t vb, T* bucketStart, T* bucketPtr, T* bucketEnd)
      : ConVecIterBase<VecT, T>(vb, bucketStart, bucketPtr, bucketEnd) {}

  using ConVecIterBase<VecT, T>::getVecAndBucket;

  using ConVecIterBase<VecT, T>::vb_;
  using ConVecIterBase<VecT, T>::bucketStart_;
  using ConVecIterBase<VecT, T>::bucketPtr_;
  using ConVecIterBase<VecT, T>::bucketEnd_;
};

template <typename VecT, typename T>
class CompactCVecIterBase {
 public:
  using iterator_category = std::random_access_iterator_tag;
  using difference_type = ssize_t;
  using value_type = T;

  CompactCVecIterBase() = default;

  CompactCVecIterBase(const VecT* vec, size_t index) : vec_(vec), index_(index) {}

 protected:
  // 16 bytes on 64-bit platform, 8 bytes on 32-bit platform.
  const VecT* vec_;
  size_t index_;

 private:
  friend bool operator!=(const CompactCVecIterBase& a, const CompactCVecIterBase& b) {
    return a.index_ != b.index_;
  }
  friend bool operator==(const CompactCVecIterBase& a, const CompactCVecIterBase& b) {
    return a.index_ == b.index_;
  }
  friend bool operator<(const CompactCVecIterBase& a, const CompactCVecIterBase& b) {
    return a.index_ < b.index_;
  }
  friend bool operator<=(const CompactCVecIterBase& a, const CompactCVecIterBase& b) {
    return a.index_ <= b.index_;
  }
  friend bool operator>(const CompactCVecIterBase& a, const CompactCVecIterBase& b) {
    return a.index_ > b.index_;
  }
  friend bool operator>=(const CompactCVecIterBase& a, const CompactCVecIterBase& b) {
    return a.index_ >= b.index_;
  }

  friend difference_type operator-(const CompactCVecIterBase& a, const CompactCVecIterBase& b) {
    return a.index_ - b.index_;
  }
};

template <typename VecT, typename T, bool kIsConst>
class CompactCVecIterator : public CompactCVecIterBase<VecT, T> {
 public:
  using difference_type = ssize_t;
  using value_type = T;
  using pointer = std::conditional_t<kIsConst, std::add_const_t<T*>, T*>;
  using reference = std::conditional_t<kIsConst, std::add_const_t<T&>, T&>;
  using iterator_category = std::random_access_iterator_tag;

  CompactCVecIterator() = default;

  CompactCVecIterator(const VecT* vec, size_t index, BucketInfo)
      : CompactCVecIterator(vec, index) {}
  CompactCVecIterator(const VecT* vec, size_t index) : CompactCVecIterBase<VecT, T>(vec, index) {}
  template <bool kWasConst, typename = std::enable_if_t<kIsConst && !kWasConst>>
  CompactCVecIterator(const CompactCVecIterator<VecT, T, kWasConst>& other)
      : CompactCVecIterBase<VecT, T>(other) {}
  reference operator*() const;
  pointer operator->() const;

  reference operator[](difference_type n) const;

  CompactCVecIterator& operator++() {
    ++index_;
    return *this;
  }

  CompactCVecIterator operator++(int) {
    auto result = *this;
    operator++();
    return result;
  }

  CompactCVecIterator& operator--() {
    --index_;
    return *this;
  }

  CompactCVecIterator operator--(int) {
    auto result = *this;
    operator--();
    return result;
  }

  CompactCVecIterator& operator+=(difference_type n) {
    index_ += n;
    return *this;
  }
  CompactCVecIterator& operator-=(difference_type n) {
    return operator+=(-n);
  }

  CompactCVecIterator operator+(difference_type n) const {
    return {vec_, index_ + n};
  }
  CompactCVecIterator operator-(difference_type n) const {
    return operator+(-n);
  }

 private:
  using CompactCVecIterBase<VecT, T>::vec_;
  using CompactCVecIterBase<VecT, T>::index_;
};

template <typename T>
inline T* alloc(size_t elts) {
  return reinterpret_cast<T*>(detail::bufferAlloc(elts * sizeof(T), alignof(T)));
}

template <typename T>
inline void dealloc(T* p) {
  detail::bufferFree(p);
}

template <typename T, size_t kMinBufferSize, size_t kMaxVectorSize, bool kMakeInline>
class ConVecBufferBase {};

template <typename T, size_t kMinBufferSize, size_t kMaxVectorSize>
class ConVecBufferBase<T, kMinBufferSize, kMaxVectorSize, false> {
 public:
  static constexpr size_t kMaxBuffers = detail::log2const(kMaxVectorSize / kMinBufferSize) + 1;

  ConVecBufferBase() : buffers_(alloc<detail::AlignedAtomic<T>>(kMaxBuffers)) {
    for (size_t i = 0; i < kMaxBuffers; ++i) {
      buffers_[i].store(nullptr, std::memory_order_relaxed);
    }
  }

  ~ConVecBufferBase() {
    dealloc<detail::AlignedAtomic<T>>(buffers_);
  }

  ConVecBufferBase(ConVecBufferBase&& other)
      : buffers_(std::exchange(other.buffers_, alloc<detail::AlignedAtomic<T>>(kMaxBuffers))) {
    for (size_t i = 0; i < kMaxBuffers; ++i) {
      other.buffers_[i].store(nullptr, std::memory_order_relaxed);
    }
  }

  ConVecBufferBase& operator=(ConVecBufferBase&& other) {
    using std::swap;
    swap(other.buffers_, buffers_);
    return *this;
  }

 protected:
  detail::AlignedAtomic<T>* buffers_;
};

template <typename T, size_t kMinBufferSize, size_t kMaxVectorSize>
class ConVecBufferBase<T, kMinBufferSize, kMaxVectorSize, true> {
 public:
  static constexpr size_t kMaxBuffers = detail::log2const(kMaxVectorSize / kMinBufferSize) + 1;

  ConVecBufferBase() {
    for (size_t i = 0; i < kMaxBuffers; ++i) {
      buffers_[i].store(nullptr, std::memory_order_relaxed);
    }
  }
  ConVecBufferBase(ConVecBufferBase&& other) {
    for (size_t i = 0; i < kMaxBuffers; ++i) {
      buffers_[i].store(
          other.buffers_[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
      other.buffers_[i].store(nullptr, std::memory_order_relaxed);
    }
  }

  ConVecBufferBase& operator=(ConVecBufferBase&& other) {
    for (size_t i = 0; i < kMaxBuffers; ++i) {
      T* cur = buffers_[i].load(std::memory_order_relaxed);
      T* oth = other.buffers_[i].load(std::memory_order_relaxed);

      buffers_[i].store(oth, std::memory_order_relaxed);
      other.buffers_[i].store(cur, std::memory_order_relaxed);
    }
    return *this;
  }

 protected:
  detail::AlignedAtomic<T> buffers_[kMaxBuffers];
};

template <
    typename T,
    size_t kMinBufferSize,
    size_t kMaxVectorSize,
    bool kMakeInline,
    ConcurrentVectorReallocStrategy kStrategy>
class ConVecBuffer : public ConVecBufferBase<T, kMinBufferSize, kMaxVectorSize, kMakeInline> {
 public:
  ConVecBuffer() {
    std::memset(shouldDealloc_, 0, BaseType::kMaxBuffers * sizeof(bool));
  }

  ConVecBuffer(ConVecBuffer&& other) : BaseType(std::move(other)) {
    std::memcpy(shouldDealloc_, other.shouldDealloc_, BaseType::kMaxBuffers * sizeof(bool));
    std::memset(other.shouldDealloc_, 0, BaseType::kMaxBuffers * sizeof(bool));
  }

  ConVecBuffer& operator=(ConVecBuffer&& other) {
    if (&other != this) {
      BaseType::operator=(std::move(other));
      std::swap_ranges(
          other.shouldDealloc_, other.shouldDealloc_ + BaseType::kMaxBuffers, shouldDealloc_);
    }
    return *this;
  }

  detail::AlignedAtomic<T>& operator[](size_t bucket) {
    return this->buffers_[bucket];
  }

  const detail::AlignedAtomic<T>& operator[](size_t bucket) const {
    return this->buffers_[bucket];
  }

  void allocAsNecessary(const BucketInfo& binfo) {
    allocAsNecessaryImpl(binfo, [](size_t, T*) {});
  }

  void allocAsNecessary(const BucketInfo& binfo, T** cachedPtrs) {
    allocAsNecessaryImpl(binfo, [cachedPtrs](size_t b, T* p) { cachedPtrs[b] = p; });
  }

  void allocAsNecessary(const BucketInfo& binfo, ssize_t rangeLen, const BucketInfo& bend) {
    allocAsNecessaryImpl(binfo, rangeLen, bend, [](size_t, T*) {});
  }

  void allocAsNecessary(
      const BucketInfo& binfo,
      ssize_t rangeLen,
      const BucketInfo& bend,
      T** cachedPtrs) {
    allocAsNecessaryImpl(
        binfo, rangeLen, bend, [cachedPtrs](size_t b, T* p) { cachedPtrs[b] = p; });
  }

  template <typename CacheUpdate>
  void allocAsNecessaryWith(const BucketInfo& binfo, CacheUpdate&& cacheUpdate) {
    allocAsNecessaryImpl(binfo, std::forward<CacheUpdate>(cacheUpdate));
  }

  template <typename CacheUpdate>
  void allocAsNecessaryWith(
      const BucketInfo& binfo,
      ssize_t rangeLen,
      const BucketInfo& bend,
      CacheUpdate&& cacheUpdate) {
    allocAsNecessaryImpl(binfo, rangeLen, bend, std::forward<CacheUpdate>(cacheUpdate));
  }

  bool shouldDealloc(size_t bucket) const {
    return shouldDealloc_[bucket];
  }

 private:
  using BaseType = ConVecBufferBase<T, kMinBufferSize, kMaxVectorSize, kMakeInline>;

  // Threads waiting for another thread to publish a bucket spin on its pointer. Under TSAN every
  // atomic access goes through the sanitizer's own synchronization, and enough spinning loaders
  // can starve the publishing store indefinitely, so back off there. Elsewhere, spin.
  DISPENSO_INLINE static void backOffUnderTsan() {
#if DISPENSO_HAS_TSAN
    std::this_thread::sleep_for(std::chrono::microseconds(1));
#endif // DISPENSO_HAS_TSAN
  }

  DISPENSO_INLINE static size_t allocCheckIndex(size_t bucketCapacity) {
    return (kStrategy == ConcurrentVectorReallocStrategy::kFullBufferAhead)
        ? 0
        : (kStrategy == ConcurrentVectorReallocStrategy::kHalfBufferAhead ? bucketCapacity / 2
                                                                          : bucketCapacity - 1);
  }

  template <typename CacheUpdate>
  void allocAsNecessaryImpl(const BucketInfo& binfo, CacheUpdate&& cacheUpdate) {
    if (DISPENSO_EXPECT(binfo.bucketIndex == allocCheckIndex(binfo.bucketCapacity), 0)) {
      if (!this->buffers_[binfo.bucket + 1].load(std::memory_order_acquire)) {
        T* newBuf = cv::alloc<T>(binfo.bucketCapacity << 1);
        cacheUpdate(binfo.bucket + 1, newBuf);
        this->buffers_[binfo.bucket + 1].store(newBuf, std::memory_order_release);
        shouldDealloc_[binfo.bucket + 1] = true;
      }
    }
    while (DISPENSO_EXPECT(!this->buffers_[binfo.bucket].load(std::memory_order_acquire), 0)) {
      backOffUnderTsan();
    }
  }

  template <typename CacheUpdate>
  DISPENSO_INLINE bool tryAssignBuffer(
      size_t bucket,
      T*& allocBufs,
      size_t cap,
      bool firstAccounted,
      CacheUpdate&& cacheUpdate) {
    if (!this->buffers_[bucket].load(std::memory_order_acquire)) {
      cacheUpdate(bucket, allocBufs);
      this->buffers_[bucket].store(allocBufs, std::memory_order_release);
      allocBufs += cap;
      shouldDealloc_[bucket] = !firstAccounted;
      return true;
    }
    return false;
  }

  template <typename CacheUpdate>
  void allocAsNecessaryImpl(
      const BucketInfo& binfo,
      ssize_t rangeLen,
      const BucketInfo& bend,
      CacheUpdate&& cacheUpdate) {
    const size_t indexToCheck = allocCheckIndex(binfo.bucketCapacity);

    bool allocCurrentBucket =
        binfo.bucketIndex <= indexToCheck && binfo.bucketIndex + rangeLen > indexToCheck;
    if (DISPENSO_EXPECT(allocCurrentBucket || binfo.bucket < bend.bucket, 0)) {
      size_t sizeToAlloc = 0;

      size_t cap = binfo.bucketCapacity << ((bool)binfo.bucket + !allocCurrentBucket);
      size_t bucket = binfo.bucket + 1 + !allocCurrentBucket;
      for (; bucket <= bend.bucket; ++bucket, cap <<= 1) {
        if (!this->buffers_[bucket].load(std::memory_order_acquire)) {
          sizeToAlloc += cap;
        }
      }

      assert(bucket == bend.bucket + 1);
      assert((bucket == 1 && cap == bend.bucketCapacity) || cap == bend.bucketCapacity * 2);

      const size_t endToCheck = allocCheckIndex(bend.bucketCapacity);

      if (DISPENSO_EXPECT(bend.bucketIndex > endToCheck, 0)) {
        if (!this->buffers_[bucket].load(std::memory_order_acquire)) {
          sizeToAlloc += cap;
        }
      }

      T* allocBufs = nullptr;
      if (sizeToAlloc) {
        allocBufs = cv::alloc<T>(sizeToAlloc);
      }
      bool firstAccounted = false;

      cap = binfo.bucketCapacity << ((bool)binfo.bucket + !allocCurrentBucket);
      bucket = binfo.bucket + 1 + !allocCurrentBucket;
      for (; bucket <= bend.bucket; ++bucket, cap <<= 1) {
        firstAccounted |= tryAssignBuffer(bucket, allocBufs, cap, firstAccounted, cacheUpdate);
      }

      assert(bucket == bend.bucket + 1);
      assert((bucket == 1 && cap == bend.bucketCapacity) || cap == bend.bucketCapacity * 2);

      if (DISPENSO_EXPECT(bend.bucketIndex > endToCheck, 0)) {
        tryAssignBuffer(bucket, allocBufs, cap, firstAccounted, cacheUpdate);
      }
    }
    for (size_t bucket = binfo.bucket; bucket <= bend.bucket; ++bucket) {
      while (DISPENSO_EXPECT(!this->buffers_[bucket].load(std::memory_order_acquire), 0)) {
        backOffUnderTsan();
      }
    }
  }

  bool shouldDealloc_[BaseType::kMaxBuffers];
};

} // namespace cv
