/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/mapped_pages.h>

#include <cstdint>
#include <utility>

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
