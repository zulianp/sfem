// Hyperelasticity with the elements' nodes interleaved (SFEM_HYPERELAStICITY_USE_AOS): every output is that of the
// default layout.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_test.hpp"

int test_interleaved_elements() {
    auto                space = sfem::FunctionSpace::create(sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 5, 4, 3), 3);
    const ptrdiff_t     n     = space->n_dofs();
    const real_t        steps[3] = {0, 0.5, 1};
    std::vector<real_t> x(n), h(n), gradient[2], product[2];
    real_t              value[2] = {0, 0}, along[2][3] = {};
    for (ptrdiff_t i = 0; i < n; ++i) {
        x[i] = 0.02 * std::sin(real_t(0.7) * i);
        h[i] = 0.02 * std::cos(real_t(1.3) * i);
    }
    for (int k = 0; k < 2; ++k) {
        setenv("SFEM_HYPERELAStICITY_USE_AOS", k ? "1" : "0", 1);
        auto op = sfem::create_op(space, "Hyperelasticity", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        gradient[k].assign(n, 0);
        product[k].assign(n, 0);
        SFEM_TEST_ASSERT(op->update(x.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->value(x.data(), &value[k]) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->value_steps(x.data(), h.data(), 3, steps, along[k]) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->gradient(x.data(), gradient[k].data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->apply(x.data(), h.data(), product[k].data()) == SFEM_SUCCESS);
    }
    unsetenv("SFEM_HYPERELAStICITY_USE_AOS");

    const double tolerance  = sizeof(real_t) == 4 ? 1e-4 : 1e-12;
    const auto   difference = [n](const std::vector<real_t> &a, const std::vector<real_t> &b) {
        double worst = 0, scale = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
            scale = std::max(scale, std::abs(double(a[i])));
        }
        return worst / scale;
    };
    printf("  energy %g, interleaved %g\n", double(value[0]), double(value[1]));
    SFEM_TEST_ASSERT(difference(gradient[0], gradient[1]) < tolerance);
    SFEM_TEST_ASSERT(difference(product[0], product[1]) < tolerance);
    SFEM_TEST_ASSERT(value[0] > 0 && std::abs(value[1] - value[0]) < tolerance * value[0]);
    for (int s = 0; s < 3; ++s) SFEM_TEST_ASSERT(std::abs(along[1][s] - along[0][s]) < tolerance * value[0]);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_interleaved_elements);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
