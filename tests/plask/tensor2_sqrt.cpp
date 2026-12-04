#include <boost/test/unit_test.hpp>
#include <plask/vector/tensor2.hpp>

BOOST_AUTO_TEST_SUITE(tensor2_sqrt)

BOOST_AUTO_TEST_CASE(real_and_complex_diagonals) {
    const auto real = std::sqrt(plask::Tensor2<double>(4., 9.));
    BOOST_CHECK_EQUAL(real.c00, 2.);
    BOOST_CHECK_EQUAL(real.c11, 3.);

    using C = plask::dcomplex;
    const auto complex = std::sqrt(plask::Tensor2<C>(C(-4., 0.), C(0., 2.)));
    BOOST_CHECK_EQUAL(complex.c00, C(0., 2.));
    BOOST_CHECK_EQUAL(complex.c11, C(1., 1.));
}

BOOST_AUTO_TEST_SUITE_END()
