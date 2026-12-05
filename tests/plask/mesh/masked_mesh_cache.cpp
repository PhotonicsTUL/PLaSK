#include <boost/test/unit_test.hpp>
#include <plask/mesh/rectangular_masked.hpp>
#include <array>
#include <thread>

BOOST_AUTO_TEST_SUITE(masked_mesh_cache)

BOOST_AUTO_TEST_CASE(concurrent_first_queries) {
    using namespace plask;
    RectangularMesh3D full(make_shared<RegularAxis>(0., 2., 3),
                           make_shared<RegularAxis>(0., 2., 3),
                           make_shared<RegularAxis>(0., 2., 3));
    CompressedSetOfNumbers<std::size_t> nodes;
    for (std::size_t i = 0; i != full.size(); ++i) nodes.push_back(i);
    const RectangularMaskedMesh3D mesh(full, std::move(nodes));

    std::array<std::thread, 8> workers;
    std::array<std::size_t, 8> elements{}, top{};
    std::atomic<bool> start{false};
    for (std::size_t i = 0; i != workers.size(); ++i) {
        workers[i] = std::thread([&, i] {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            elements[i] = mesh.getElementsCount();
            top[i] = mesh.createTopBoundary().size();
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& worker : workers) worker.join();
    for (std::size_t i = 0; i != workers.size(); ++i) {
        BOOST_CHECK_EQUAL(elements[i], 8u);
        BOOST_CHECK_EQUAL(top[i], 9u);
    }

    auto copy = mesh;
    BOOST_CHECK_EQUAL(copy.getElementsCount(), 8u);
    BOOST_CHECK_EQUAL(copy.createTopBoundary().size(), 9u);
}

BOOST_AUTO_TEST_SUITE_END()
