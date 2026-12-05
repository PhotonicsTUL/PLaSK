#include <boost/test/unit_test.hpp>
#include <plask/mesh/regular1d.hpp>

BOOST_AUTO_TEST_SUITE(regular_axis_nearest)

BOOST_AUTO_TEST_CASE(descending_coordinates) {
    const plask::RegularAxis axis(2., 0., 3);
    BOOST_CHECK_EQUAL(axis.findNearestIndex(1.25), 1u);
    BOOST_CHECK_EQUAL(axis.findNearestIndex(1.75), 0u);
    BOOST_CHECK_EQUAL(axis.findNearestIndex(1.5), 0u);
    BOOST_CHECK_EQUAL(axis.findNearestIndex(3.), 0u);
    BOOST_CHECK_EQUAL(axis.findNearestIndex(-1.), 2u);
}

BOOST_AUTO_TEST_SUITE_END()
