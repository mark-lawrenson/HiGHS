#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>

#include "HCheckConfig.h"
#include "catch.hpp"
#include "util/HighsHash.h"
#include "util/HighsHashTree.h"

TEST_CASE("Highs_log2i", "[util]") {
  // test 32 bit and 64 bit values whoes log2 value should be floored
  uint32_t x = 12345;
  uint64_t y = 1234567891011;
  REQUIRE(HighsHashHelpers::log2i(x) == 13);
  REQUIRE(HighsHashHelpers::log2i(y) == 40);

  // test 2^13 and 2^40 which should yield the same result
  x = 8192;
  y = 1099511627776;
  REQUIRE(HighsHashHelpers::log2i(x) == 13);
  REQUIRE(HighsHashHelpers::log2i(y) == 40);
}

TEST_CASE("Highs_double_hash_code", "[util]") {
  // the upper 16 bits are the exponent, the lower ones the leading 15 bits of
  // the mantissa with the sign, of the value divided by the golden ratio
  REQUIRE(HighsHashHelpers::double_hash_code(1.0) == 0x00004f1b);
  REQUIRE(HighsHashHelpers::double_hash_code(0.5) == 0xffff4f1b);
  REQUIRE(HighsHashHelpers::double_hash_code(-2.0) == 0x0001b0e5);
  REQUIRE(HighsHashHelpers::double_hash_code(0.0) == 0);
  REQUIRE(HighsHashHelpers::double_hash_code(-0.0) == 0);
  // the smallest subnormal number
  REQUIRE(HighsHashHelpers::double_hash_code(std::ldexp(1.0, -1074)) ==
          0xfbcf4000);

  // the exponent changes where the value is the golden ratio times a power of
  // two
  const double ratio = 1.6180339887498949;
  HighsInt numDifferent = 0;
  for (int exponent = -1074; exponent <= 1023; ++exponent) {
    for (double mantissa :
         {1.0, 1.25, ratio - 1e-15, ratio, ratio + 1e-15, 2.0 - 1e-15}) {
      for (double sign : {-1.0, 1.0}) {
        const double val = sign * std::ldexp(mantissa, exponent);
        int e;
        const double m = std::frexp(val * 0.61803398874989484, &e);
        const uint32_t expected =
            (static_cast<uint32_t>(static_cast<uint16_t>(e)) << 16) |
            static_cast<uint16_t>(static_cast<int16_t>(std::ldexp(m, 15)));
        if (HighsHashHelpers::double_hash_code(val) != expected) ++numDifferent;
      }
    }
  }
  REQUIRE(numDifferent == 0);
}

TEST_CASE("Highs_HashTree", "[util]") {
  // test 32 bit and 64 bit values whoes log2 value should be floored
  HighsHashTree<int> htree;

  htree.insert(1);
  htree.insert(2);
  htree.insert(3);

  REQUIRE(!htree.contains(4));
  REQUIRE(htree.contains(1));
  REQUIRE(htree.contains(2));
  REQUIRE(htree.contains(3));

  htree.erase(2);
  REQUIRE(htree.contains(1));
  REQUIRE(!htree.contains(2));
  REQUIRE(htree.contains(3));

  REQUIRE(!htree.insert(1));
  REQUIRE(!htree.insert(3));

  constexpr int NUM_CHECK = 10000;
  for (int i = 0; i < NUM_CHECK; ++i) {
    htree.insert(i);
  }

  std::vector<int> test;
  std::vector<int> testReference;
  testReference.resize(NUM_CHECK);
  std::iota(testReference.begin(), testReference.end(), 0);

  htree.for_each([&](const HighsHashTableEntry<int>& entry) {
    test.push_back(entry.key());
    return false;
  });

  REQUIRE(test.size() == NUM_CHECK);
  std::sort(test.begin(), test.end());
  REQUIRE(std::equal(test.begin(), test.end(), testReference.begin()));

  for (int i = 0; i < NUM_CHECK; ++i) {
    REQUIRE(htree.contains(i));
  }

  testReference.clear();

  for (int i = 0; i < NUM_CHECK; ++i) {
    if ((i % 7) == 0) {
      REQUIRE(htree.contains(i));
      htree.erase(i);
      REQUIRE(!htree.contains(i));
    } else {
      testReference.push_back(i);
    }
  }

  test.clear();
  htree.for_each([&](const HighsHashTableEntry<int>& entry) {
    test.push_back(entry.key());
    return false;
  });

  REQUIRE(test.size() == testReference.size());
  std::sort(test.begin(), test.end());
  REQUIRE(std::equal(test.begin(), test.end(), testReference.begin()));

  HighsHashTree<int> htree2;
  for (int i = 0; i < NUM_CHECK; ++i) {
    if (htree.contains(i)) {
      REQUIRE((i % 7) != 0);
    } else {
      REQUIRE((i % 7) == 0);
      htree2.insert(i);
    }
  }

  const auto* commonElement = htree.find_common(htree2);
  REQUIRE(commonElement == nullptr);

  for (int i = 0; i < NUM_CHECK; ++i) {
    if (i % 7 != 0) {
      htree2.insert(i);
      commonElement = htree.find_common(htree2);
      REQUIRE(commonElement != nullptr);
      REQUIRE(commonElement->key() == i);
      htree.erase(i);

      commonElement = htree.find_common(htree2);
      REQUIRE(commonElement == nullptr);
    }
  }

  HighsHashTree<int> htree3 = htree2;

  for (int i = 0; i < NUM_CHECK; ++i) {
    const int* a = htree2.find(i);
    const int* b = htree3.find(i);

    if (a == b) {
      REQUIRE(a == nullptr);
    } else {
      REQUIRE(*a == *b);
    }
  }
}

namespace {
// A value that is counted while it exists, and whose construction can fail as
// an allocation does
struct FailingValue {
  static int num_live;
  static int constructions_until_failure;
  FailingValue() { construct(); }
  FailingValue(const FailingValue&) { construct(); }
  FailingValue& operator=(const FailingValue&) = default;
  ~FailingValue() { --num_live; }
  static void construct() {
    if (constructions_until_failure-- == 0) throw std::bad_alloc();
    ++num_live;
  }
};
int FailingValue::num_live = 0;
int FailingValue::constructions_until_failure = -1;
}  // namespace

// A tree whose growth or copy fails can still be destroyed, and loses no node
TEST_CASE("Highs_HashTree_failed_allocation", "[util]") {
  const int num_key = 200;
  using Tree = HighsHashTree<int, FailingValue>;
  auto fill = [&](Tree& tree) {
    for (int i = 0; i < num_key; ++i) tree.insert(i, FailingValue());
  };
  for (const bool copy : {false, true}) {
    int num_failure = 0;
    for (bool failed = true; failed; ++num_failure) {
      FailingValue::constructions_until_failure = -1;
      {
        Tree tree, other;
        if (copy) {
          fill(tree);
          fill(other);
        }
        FailingValue::constructions_until_failure = num_failure;
        failed = false;
        try {
          if (copy)
            tree = other;
          else
            fill(tree);
        } catch (const std::bad_alloc&) {
          failed = true;
        }
        FailingValue::constructions_until_failure = -1;
      }
      if (FailingValue::num_live != 0) break;
    }
    INFO("copy " << copy << " failure " << num_failure);
    REQUIRE(FailingValue::num_live == 0);
    REQUIRE(num_failure > num_key);
  }
}

TEST_CASE("Highs_HashTree_findCommon_hash_collision", "[util]") {
  // findCommonInLeaf may not work when 16-bit hashes
  // match but keys differ.

  // These three keys all share the same top-16 bits of their 64-bit hash
  const int keyA = 57501;
  const int keyB = 91344;
  const int keyC = 159347;

  REQUIRE((HighsHashHelpers::hash(keyA) >> 48) ==
          (HighsHashHelpers::hash(keyB) >> 48));
  REQUIRE((HighsHashHelpers::hash(keyA) >> 48) ==
          (HighsHashHelpers::hash(keyC) >> 48));

  HighsHashTree<int> tree1;
  HighsHashTree<int> tree2;

  tree1.insert(keyA);
  tree1.insert(keyB);
  tree2.insert(keyB);
  tree2.insert(keyC);

  REQUIRE(tree1.contains(keyB));
  REQUIRE(tree2.contains(keyB));

  // Confirm that a common element exists
  bool hasCommon = false;
  tree1.for_each([&](const int& k) {
    if (tree2.contains(k)) hasCommon = true;
  });
  REQUIRE(hasCommon);

  // find_common should find the common element in both orders
  const auto* common = tree1.find_common(tree2);
  REQUIRE(common != nullptr);
  common = tree2.find_common(tree1);
  REQUIRE(common != nullptr);
}
