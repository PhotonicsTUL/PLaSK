#include <boost/test/unit_test.hpp>

#include <plask/mesh/rectangular_masked.hpp>

BOOST_AUTO_TEST_SUITE(masked_interpolation)

BOOST_AUTO_TEST_CASE(upper_vertical_neighbor) {
    using namespace plask;
    RectangularMaskedMesh3D mesh(
        RectangularMesh3D(make_shared<RegularAxis>(0., 1., 2),
                          make_shared<RegularAxis>(0., 1., 2),
                          make_shared<RegularAxis>(10., 12., 3)),
        [](const RectangularMesh3D::Element& element) { return element.getIndex2() == 1; });

    const InterpolationFlags flags;
    const std::vector<double> data(mesh.size(), 7.);
    const auto near_face = vec(0.5, 0.5, 11. - 5.e-10);
    BOOST_CHECK_EQUAL(mesh.interpolateLinear(data, near_face, flags), 7.);
    BOOST_CHECK_EQUAL(mesh.interpolateNearestNeighbor(data, near_face, flags), 7.);

    const auto in_hole = vec(0.5, 0.5, 10.5);
    BOOST_CHECK(std::isnan(mesh.interpolateLinear(data, in_hole, flags)));
}

BOOST_AUTO_TEST_SUITE_END()
