#include <boost/test/unit_test.hpp>
#include <plask/mesh/regular1d.hpp>

BOOST_AUTO_TEST_SUITE(regular_axis)

BOOST_AUTO_TEST_CASE(bounds_at_rounded_coordinates) {
    const plask::RegularAxis axis(0.1, 0.4, 4);
    const double infinity = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < axis.size(); ++i) {
        const double node = axis[i];
        BOOST_CHECK_EQUAL(axis.findIndex(node), i);
        BOOST_CHECK_EQUAL(axis.findUpIndex(node), i + 1);
        BOOST_CHECK_EQUAL(axis.findIndex(std::nextafter(node, -infinity)), i);
        BOOST_CHECK_EQUAL(axis.findUpIndex(std::nextafter(node, infinity)), i + 1);
    }
    const plask::RegularAxis rounded(1.e16, 1.e16 + 4., 5);
    BOOST_CHECK_EQUAL(rounded.findIndex(1.e16 + 4.), 3u);
    BOOST_CHECK_EQUAL(rounded.findUpIndex(1.e16), 2u);
}

BOOST_AUTO_TEST_CASE(degenerate_axes_and_exterior_points) {
    const plask::RegularAxis empty;
    BOOST_CHECK_EQUAL(empty.findIndex(0.), 0u);
    BOOST_CHECK_EQUAL(empty.findUpIndex(0.), 0u);

    for (std::size_t count : {1u, 3u}) {
        const plask::RegularAxis flat(2., 2., count);
        BOOST_CHECK_EQUAL(flat.findIndex(2.), 0u);
        BOOST_CHECK_EQUAL(flat.findUpIndex(2.), count);
        BOOST_CHECK_EQUAL(flat.findIndex(3.), count);
        BOOST_CHECK_EQUAL(flat.findUpIndex(1.), 0u);
    }

    const plask::RegularAxis axis(0., 1., 3);
    const double far = (std::numeric_limits<double>::max)();
    BOOST_CHECK_EQUAL(axis.findIndex(far), axis.size());
    BOOST_CHECK_EQUAL(axis.findUpIndex(far), axis.size());
    BOOST_CHECK_EQUAL(axis.findIndex(-far), 0u);
    BOOST_CHECK_EQUAL(axis.findUpIndex(-far), 0u);
}

BOOST_AUTO_TEST_CASE(descending_axis) {
    const plask::RegularAxis axis(2., 0., 3);
    BOOST_CHECK_EQUAL(axis.findIndex(1.), 1u);
    BOOST_CHECK_EQUAL(axis.findUpIndex(1.), 2u);
}

BOOST_AUTO_TEST_SUITE_END()
