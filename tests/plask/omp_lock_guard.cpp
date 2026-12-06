#include <boost/test/unit_test.hpp>
#include <plask/parallel.hpp>
#include <utility>

BOOST_AUTO_TEST_SUITE(omp_lock_guard)

BOOST_AUTO_TEST_CASE(move_transfers_state) {
#ifdef OPENMP_FOUND
    struct Lock : plask::OmpLock {
        plask::OmpLockState token;
        int releases = 0;
        plask::OmpLockState* lock() override { return &token; }
        void unlock(plask::OmpLockState* state) override {
            BOOST_CHECK(state == &token);
            ++releases;
        }
    } lock;

    {
        plask::OmpLockGuard guard(lock);
        plask::OmpLockGuard moved(std::move(guard));
        BOOST_CHECK_EQUAL(lock.releases, 0);
        auto& same = moved;
        moved = std::move(same);
        BOOST_CHECK_EQUAL(lock.releases, 0);
    }
    BOOST_CHECK_EQUAL(lock.releases, 1);
#else
    BOOST_CHECK_NO_THROW(plask::OmpLockGuard(plask::OmpLockGuard{}));
#endif
}

BOOST_AUTO_TEST_SUITE_END()
