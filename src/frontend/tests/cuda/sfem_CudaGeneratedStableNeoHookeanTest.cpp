// The stable Neo-Hookean operator on the device, against the host: energy, gradient and Hessian action,
// near the rest state and on a field that inverts elements.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_BLAS_cuda.hpp"

using namespace sfem;

namespace {

    void fill_pseudo_random(const ptrdiff_t n, const real_t scale, real_t *const x, uint64_t state) {
        for (ptrdiff_t i = 0; i < n; ++i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            x[i] = scale * (real_t)((double)(state >> 11) / (double)(1ull << 53) - 0.5);
        }
    }

    real_t relative_difference(const std::shared_ptr<Buffer<real_t>> &host, const std::shared_ptr<Buffer<real_t>> &device) {
        auto   hd   = smesh::to_host(device);
        real_t diff = 0, norm = 0;
        for (ptrdiff_t i = 0; i < (ptrdiff_t)host->size(); i++) {
            if (!std::isfinite(hd->data()[i]) || !std::isfinite(host->data()[i])) return 1e30;
            diff = std::max(diff, std::abs(host->data()[i] - hd->data()[i]));
            norm = std::max(norm, std::abs(host->data()[i]));
        }
        return norm > 0 ? diff / norm : diff;
    }

    int host_vs_device(const smesh::ElemType element) {
        const int n    = 4;
        auto      mesh = element == smesh::HEX8 ? Mesh::create_hex8_cube(Communicator::self(), n, n, n, 0, 0, 0, 1, 1, 1)
                                                : Mesh::create_tet4_cube(Communicator::self(), n, n, n, 0, 0, 0, 1, 1, 1);
        if (element == smesh::TET10) mesh = smesh::promote_to(smesh::TET10, mesh);
        auto fs     = FunctionSpace::create(mesh, 3);
        auto host   = create_op(fs, "GeneratedStableNeoHookean", EXECUTION_SPACE_HOST);
        auto device = create_op(fs, "GeneratedStableNeoHookean", EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(host != nullptr && device != nullptr);
        for (auto &op : {host, device}) {
            SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
            for (const auto &block : mesh->blocks()) {
                op->set_value_in_block(block->name(), "mu", real_t(0.7));
                op->set_value_in_block(block->name(), "lmbda", real_t(2.3));
            }
        }

        const ptrdiff_t ndofs = fs->n_dofs();
        auto            d_h   = create_host_buffer<real_t>(ndofs);
        fill_pseudo_random(ndofs, real_t(1), d_h->data(), 777);
        auto d_d = smesh::to_device(d_h);
        for (const real_t noise : {real_t(0.01), real_t(0.6)}) {
            auto u_h = create_host_buffer<real_t>(ndofs);
            auto g_h = create_host_buffer<real_t>(ndofs);
            auto a_h = create_host_buffer<real_t>(ndofs);
            auto g_d = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
            auto a_d = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
            fill_pseudo_random(ndofs, noise, u_h->data(), 12345);
            auto u_d = smesh::to_device(u_h);
            d_memset(g_d->data(), 0, ndofs * sizeof(real_t));
            d_memset(a_d->data(), 0, ndofs * sizeof(real_t));

            real_t v_h = 0, v_d = 0;
            SFEM_TEST_ASSERT(host->value(u_h->data(), &v_h) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(device->value(u_d->data(), &v_d) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(host->gradient(u_h->data(), g_h->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(device->gradient(u_d->data(), g_d->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(host->apply(u_h->data(), d_h->data(), a_h->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(device->apply(u_d->data(), d_d->data(), a_d->data()) == SFEM_SUCCESS);

            const real_t value_error    = std::abs(v_h - v_d) / std::abs(v_h);
            const real_t gradient_error = relative_difference(g_h, g_d);
            const real_t apply_error    = relative_difference(a_h, a_d);
            printf("  %-6s noise %.2f ndof=%td: value %.3e (host %.6g) gradient %.3e apply %.3e\n", smesh::type_to_string(element),
                   (double)noise, ndofs, (double)value_error, (double)v_h, (double)gradient_error, (double)apply_error);
            SFEM_TEST_ASSERT(std::isfinite(v_h));
            SFEM_TEST_ASSERT(std::max({value_error, gradient_error, apply_error}) < sfem::test::tol(1e-10, 3e-6));
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int test_device_matches_host_tet4() { return host_vs_device(smesh::TET4); }
int test_device_matches_host_tet10() { return host_vs_device(smesh::TET10); }
int test_device_matches_host_hex8() { return host_vs_device(smesh::HEX8); }

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_device_matches_host_tet4);
    SFEM_RUN_TEST(test_device_matches_host_tet10);
    SFEM_RUN_TEST(test_device_matches_host_hex8);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
