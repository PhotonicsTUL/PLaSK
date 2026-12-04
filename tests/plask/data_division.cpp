#include <boost/test/unit_test.hpp>
#include <plask/data.hpp>

BOOST_AUTO_TEST_SUITE(data_division)

BOOST_AUTO_TEST_CASE(integral_quotients) {
    plask::DataVector<int> values = {49, -49, 50, -50, 0};
    values /= 49;
    const int expected[] = {1, -1, 1, -1, 0};
    BOOST_CHECK_EQUAL_COLLECTIONS(values.begin(), values.end(), std::begin(expected), std::end(expected));

    plask::DataVector<long long> large = {9007199254740993LL};
    large /= 1;
    BOOST_CHECK_EQUAL(large[0], 9007199254740993LL);
}

BOOST_AUTO_TEST_SUITE_END()
