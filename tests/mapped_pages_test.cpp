/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/mapped_pages.h>

#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using dispenso::detail::MappedPages;

TEST(MappedPages, PageSizeIsAtLeast4K) {
  size_t page = MappedPages::pageSize();
  EXPECT_GE(page, size_t{4096});
  EXPECT_EQ(page & (page - 1), size_t{0});
}

TEST(MappedPages, RoundsToWholeAlignedZeroedPages) {
  size_t page = MappedPages::pageSize();
  for (size_t want : {size_t{0}, size_t{1}, page - 1, page, page + 1, 3 * page}) {
    MappedPages p(want);
    ASSERT_NE(p.data(), nullptr);
    EXPECT_GE(p.size(), want);
    EXPECT_GE(p.size(), page);
    EXPECT_EQ(p.size() % page, size_t{0});
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p.data()) % page, uintptr_t{0});
    auto* bytes = static_cast<unsigned char*>(p.data());
    for (size_t i = 0; i < p.size(); ++i) {
      ASSERT_EQ(bytes[i], 0);
    }
    bytes[0] = 1;
    bytes[p.size() - 1] = 2;
  }
}

TEST(MappedPages, Move) {
  MappedPages empty;
  EXPECT_EQ(empty.data(), nullptr);
  EXPECT_EQ(empty.size(), size_t{0});

  MappedPages a(100);
  void* data = a.data();
  size_t size = a.size();
  MappedPages b(std::move(a));
  EXPECT_EQ(b.data(), data);
  EXPECT_EQ(b.size(), size);
  EXPECT_EQ(a.data(), nullptr); // NOLINT(bugprone-use-after-move)

  MappedPages c(1);
  c = std::move(b);
  EXPECT_EQ(c.data(), data);
  EXPECT_EQ(b.data(), nullptr); // NOLINT(bugprone-use-after-move)
  static_cast<unsigned char*>(c.data())[0] = 3;
}

using dispenso::detail::allocPages;
using dispenso::detail::freePages;
using dispenso::detail::pagesFor;
using dispenso::detail::PageSpan;

TEST(PageCache, PagesForRoundsUpToWholePages) {
  const size_t page = MappedPages::pageSize();
  EXPECT_EQ(pagesFor(0), 1u);
  EXPECT_EQ(pagesFor(1), 1u);
  EXPECT_EQ(pagesFor(page), 1u);
  EXPECT_EQ(pagesFor(page + 1), 2u);
}

TEST(PageCache, BlocksArePageAlignedAndWritable) {
  const size_t page = MappedPages::pageSize();
  // Cached sizes (1..16 pages) and one past them (mapped and unmapped each time).
  for (size_t n : {size_t{1}, size_t{3}, size_t{16}, size_t{17}, size_t{64}}) {
    PageSpan span = allocPages(n);
    ASSERT_NE(span.data, nullptr);
    EXPECT_EQ(span.numPages, n);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(span.data) % page, 0u);
    unsigned char* bytes = static_cast<unsigned char*>(span.data);
    bytes[0] = 1;
    bytes[n * page - 1] = 2;
    freePages(span);
  }
  freePages(PageSpan{}); // null is ignored
}

TEST(PageCache, FreedBlocksAreReused) {
#if defined(DISPENSO_PAGE_CACHE_BYTES) && (DISPENSO_PAGE_CACHE_BYTES == 0)
  GTEST_SKIP() << "built with the page cache off";
#endif
  PageSpan a = allocPages(2);
  void* first = a.data;
  freePages(a);
  PageSpan b = allocPages(2);
  // With the cache on (the default), the block just freed comes back.
  EXPECT_EQ(b.data, first);
  freePages(b);
}

TEST(PageCache, ManyThreadsAllocateAndFree) {
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([t]() {
      for (int i = 0; i < 1000; ++i) {
        const size_t n = static_cast<size_t>((t + i) % 4 + 1);
        PageSpan span = allocPages(n);
        static_cast<unsigned char*>(span.data)[0] = static_cast<unsigned char>(i);
        freePages(span);
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
}
