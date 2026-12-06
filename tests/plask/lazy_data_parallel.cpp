#include <boost/test/unit_test.hpp>
#include <plask/lazydata.hpp>

BOOST_AUTO_TEST_SUITE(lazy_data_parallel)

BOOST_AUTO_TEST_CASE(get_all_rethrows_worker_exception) {
    struct SampleError {};
    struct Samples : plask::LazyDataImpl<int> {
        bool fail = true;
        std::size_t size() const override { return 64; }
        int at(std::size_t i) const override {
            if (fail && i % 4 == 0) throw SampleError{};
            return static_cast<int>(i);
        }
    } samples;

    BOOST_CHECK_THROW(samples.getAll(), SampleError);
    samples.fail = false;
    const auto data = samples.getAll();
    for (std::size_t i = 0; i != data.size(); ++i)
        BOOST_CHECK_EQUAL(data[i], static_cast<int>(i));
}

BOOST_AUTO_TEST_SUITE_END()
