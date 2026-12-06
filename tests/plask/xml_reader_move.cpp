#include <boost/test/unit_test.hpp>
#include <plask/utils/xml/reader.hpp>
#include <sstream>

BOOST_AUTO_TEST_SUITE(xml_reader_move)

BOOST_AUTO_TEST_CASE(move_before_first_read) {
    plask::XMLReader original(std::make_unique<std::istringstream>("<moved/>"));
    plask::XMLReader destination(std::move(original));
    BOOST_REQUIRE(destination.next());
    BOOST_CHECK_EQUAL(destination.getTagName(), "moved");
}

BOOST_AUTO_TEST_CASE(move_assignment_rebinds_both_readers) {
    plask::XMLReader first(std::make_unique<std::istringstream>("<first/>"));
    plask::XMLReader second(std::make_unique<std::istringstream>("<second/>"));
    first = std::move(second);
    BOOST_REQUIRE(first.next());
    BOOST_CHECK_EQUAL(first.getTagName(), "second");
    BOOST_REQUIRE(second.next());
    BOOST_CHECK_EQUAL(second.getTagName(), "first");
}

BOOST_AUTO_TEST_SUITE_END()
