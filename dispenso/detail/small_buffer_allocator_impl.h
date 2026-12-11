/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <vector>

#include <dispenso/detail/math.h>
#include <dispenso/platform.h>
#include <dispenso/small_buffer_allocator.h>
#include <dispenso/tsan_annotations.h>

#include <moodycamel/concurrentqueue.h>

namespace dispenso {
namespace detail {

struct SmallBufferGlobals {
  moodycamel::ConcurrentQueue<char*> centralStore;
  std::vector<char*> backingStore;
  std::atomic<uint32_t> backingStoreLock{0};

  ~SmallBufferGlobals() {
    for (char* b : backingStore) {
      alignedFree(b);
    }
  }
};

template <size_t kChunkSize>
DISPENSO_DLL_ACCESS SmallBufferGlobals& getSmallBufferGlobals();

// The calling thread's header-visible cache entry for a block size (see smallBufferThreadCaches).
SmallBufferThreadCache& smallBufferThreadCacheEntry(size_t ordinal);

/**
 * A class for allocating small chunks of memory quickly.  The class is built on concepts of
 * thread-local pools of buffers of specific sizes.  It is best to limit the distinct number of
 * sizes of chunk sizes used in one program or there is a good chance that there may be a lot of
 * unused memory allocated in the system.
 *
 * <code>SmallBufferAllocator</code> is completely thread-safe.
 **/
template <size_t kChunkSize>
class SmallBufferAllocator {
 private:
  static constexpr size_t kLogFactor = log2const(kChunkSize | 1);

  static constexpr size_t kMallocBytes = (1 << 12) * kLogFactor;
  static constexpr size_t kIdealTLCacheBytes = kMallocBytes / 4;
  static constexpr size_t kIdealNumTLBuffers = kIdealTLCacheBytes / kChunkSize;
  static constexpr size_t kMaxNumTLBuffers = 2 * kIdealNumTLBuffers;
  static constexpr size_t kBuffersPerMalloc = kMallocBytes / kChunkSize;

  static_assert(kIdealNumTLBuffers > 0, "Must have a positive number of buffers to work with");

 public:
  /**
   * Allocate a buffer of <code>kChunkSize</code> bytes.
   *
   * @return a pointer to the buffer.
   **/
  static char* alloc() {
    auto bnc = buffersAndCount();
    char** tlBuffers = std::get<0>(bnc);
    size_t& tlCount = std::get<1>(bnc);
    if (!tlCount) {
      // We only need to register (at least) once when we grab from the central store; without going
      // to the central store at least once (or calling dealloc first), we cannot have buffers to
      // return.
      registerCleanup();
      tlCount = grabFromCentralStore(tlBuffers);
    }
    return tlBuffers[--tlCount];
  }

  /**
   * Deallocate a buffer previously allocated via <code>alloc</code>
   *
   * @param buffer The buffer to deallocate.
   **/
  static void dealloc(char* buffer) {
    // We need to register at least once for any call to dealloc, because we may dealloc on this
    // thread without having allocated on the same thread, and if we don't register, any memory in
    // the thread-local buffers will not be returned to the central store on thread destruction.
    auto bnc = buffersAndCount();
    char** tlBuffers = std::get<0>(bnc);
    size_t& tlCount = std::get<1>(bnc);
    registerCleanup();
    tlBuffers[tlCount++] = buffer;
    if (tlCount == kMaxNumTLBuffers) {
      recycleToCentralStore(tlBuffers + kIdealNumTLBuffers, kIdealNumTLBuffers);
      tlCount -= kIdealNumTLBuffers;
    }
  }

  /**
   * Get the approximate number of underlying bytes allocated by the allocator.  This is mostly for
   * testing and debugging.
   *
   * @return The approximate number of bytes currently allocated.
   **/
  static size_t bytesAllocated() {
    uint32_t allocId = 0;
    auto& globals = getSmallBufferGlobals<kChunkSize>();
    auto& lock = globals.backingStoreLock;
    while (!lock.compare_exchange_weak(allocId, 1, std::memory_order_acquire)) {
    }
    size_t bytes = kMallocBytes * globals.backingStore.size();
    lock.store(0, std::memory_order_release);
    return bytes;
  }

 private:
  struct PerThreadQueuingData {
    PerThreadQueuingData(
        moodycamel::ConcurrentQueue<char*>& cstore,
        std::tuple<char**, size_t&> buffersAndCount)
        : cstore_(cstore),
          buffers_(std::get<0>(buffersAndCount)),
          count_(std::get<1>(buffersAndCount)) {
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
      new (ptokenBuf_) moodycamel::ProducerToken(cstore);
      new (ctokenBuf_) moodycamel::ConsumerToken(cstore);
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
    }

    ~PerThreadQueuingData();

    void enqueue_bulk(char** buffers, size_t count) {
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
      cstore_.enqueue_bulk(ptoken(), buffers, count);
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
    }

    size_t try_dequeue_bulk(char** buffers, size_t count) {
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_BEGIN();
      size_t actual = cstore_.try_dequeue_bulk(ctoken(), buffers, count);
      DISPENSO_TSAN_ANNOTATE_IGNORE_WRITES_END();
      return actual;
    }

   private:
    moodycamel::ProducerToken& ptoken() {
      return *reinterpret_cast<moodycamel::ProducerToken*>(ptokenBuf_);
    }
    moodycamel::ConsumerToken& ctoken() {
      return *reinterpret_cast<moodycamel::ConsumerToken*>(ctokenBuf_);
    }

    moodycamel::ConcurrentQueue<char*>& cstore_;
    alignas(moodycamel::ProducerToken) char ptokenBuf_[sizeof(moodycamel::ProducerToken)];
    alignas(moodycamel::ConsumerToken) char ctokenBuf_[sizeof(moodycamel::ConsumerToken)];
    char** buffers_;
    size_t& count_;
  };

  static void registerCleanup() {
    // Note that this would be better/cheaper as a static thread_local member; however, there are
    // currently bugs in multiple compilers that prevent the destructor from being called properly
    // in that context.  A workaround that appears to work more portably is to put this here, and
    // ensure registerCleanup is called for any alloc or dealloc, even though this may have a small
    // runtime cost.
    (void)getThreadQueuingData();
    // Cleanup is registered, so header code may now push to this thread's cache as well.
    smallBufferThreadCacheEntry(getOrdinal(kChunkSize)).limit = kMaxNumTLBuffers;
  }

  static size_t grabFromCentralStore(char** buffers) {
    auto& queue = getThreadQueuingData();
    auto& globals = getSmallBufferGlobals<kChunkSize>();
    auto& lock = globals.backingStoreLock;
    auto& backingStore = globals.backingStore;
    while (true) {
      size_t grabbed = queue.try_dequeue_bulk(buffers, kIdealNumTLBuffers);
      if (grabbed) {
        return grabbed;
      }
      uint32_t allocId = lock.fetch_add(1, std::memory_order_acquire);
      if (allocId == 0) {
        char* buffer;
#if defined(__cpp_exceptions)
        // If an allocation below throws, release the lock before propagating: threads waiting
        // for it (the else branch) and every later refill would otherwise spin for ever.
        try {
#endif // __cpp_exceptions
       // Room first, so that recording the block cannot throw once it is allocated.
          if (backingStore.size() == backingStore.capacity()) {
            backingStore.reserve(2 * backingStore.size() + 1);
          }
          buffer = reinterpret_cast<char*>(detail::alignedMallocOrThrow(kMallocBytes, kChunkSize));
          backingStore.push_back(buffer);

          constexpr size_t kNumToPush = kBuffersPerMalloc - kIdealNumTLBuffers;
          char* topush[kNumToPush];
          char* next = buffer;
          for (size_t i = 0; i < kNumToPush; ++i, next += kChunkSize) {
            topush[i] = next;
          }
          queue.enqueue_bulk(topush, kNumToPush);
#if defined(__cpp_exceptions)
        } catch (...) {
          lock.store(0, std::memory_order_release);
          throw;
        }
#endif // __cpp_exceptions
        buffer += (kBuffersPerMalloc - kIdealNumTLBuffers) * kChunkSize;
        lock.store(0, std::memory_order_release);
        for (size_t i = 0; i < kIdealNumTLBuffers; ++i, buffer += kChunkSize) {
          buffers[i] = buffer;
        }
        return kIdealNumTLBuffers;
      } else {
        while (lock.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }
      }
    }
  }

  static void recycleToCentralStore(char** buffers, size_t numToRecycle) {
    getThreadQueuingData().enqueue_bulk(buffers, numToRecycle);
    // TODO(bbudge): consider whether we need to do any garbage collection and return memory to
    // the system.
  }

 public:
  // Points a header-visible cache entry at this thread's buffers and count.
  static void bindThreadCache(SmallBufferThreadCache& cache) {
    auto bnc = buffersAndCount();
    cache.buffers = std::get<0>(bnc);
    cache.count = &std::get<1>(bnc);
    cache.limit = 0;
  }

 private:
  DISPENSO_DLL_ACCESS static std::tuple<char**, size_t&> buffersAndCount() {
    static DISPENSO_THREAD_LOCAL char* tlBuffers[kMaxNumTLBuffers];
    static DISPENSO_THREAD_LOCAL size_t tlCount = 0;
    return {tlBuffers, tlCount};
  };
  DISPENSO_DLL_ACCESS static PerThreadQueuingData& getThreadQueuingData() {
    static thread_local PerThreadQueuingData data(
        getSmallBufferGlobals<kChunkSize>().centralStore, buffersAndCount());
    return data;
  }
};

} // namespace detail
} // namespace dispenso
