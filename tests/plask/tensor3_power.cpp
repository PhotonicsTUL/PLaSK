#include <boost/test/unit_test.hpp>
#include <plask/vector/tensor3.hpp>

BOOST_AUTO_TEST_SUITE(tensor3_power)

BOOST_AUTO_TEST_CASE(minimum_int_exponent) {
    const plask::Tensor3<double> tensor(-1., 1., -1.);
    const int minimum = (std::numeric_limits<int>::min)();
    const double sign = minimum % 2 == 0 ? 1. : -1.;
    BOOST_CHECK(std::pow(tensor, minimum) == plask::Tensor3<double>(sign, 1., sign));
    BOOST_CHECK(tensor.pow(-3) == tensor);
    BOOST_CHECK(tensor.pow(2) == plask::Tensor3<double>(1.));
}

BOOST_AUTO_TEST_SUITE_END()
