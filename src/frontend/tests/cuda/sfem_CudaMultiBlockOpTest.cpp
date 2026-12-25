#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_Function.hpp"
#include "sfem_Function_incore_cuda.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_Merit.hpp"

#include "smesh_semistructured.hpp"

#include <cuda_runtime.h>

using namespace sfem;

namespace {

    void device_zeros(const std::shared_ptr<Buffer<real_t>> &v) { d_memset(v->data(), 0, v->size() * sizeof(real_t)); }

    std::shared_ptr<Buffer<real_t>> host_zeros(const ptrdiff_t n) {
        auto h = create_host_buffer<real_t>(n);
        std::fill(h->data(), h->data() + h->size(), real_t(0));
        return h;
    }

    std::shared_ptr<Buffer<real_t>> fill_scalar_host(const FunctionSpace &fs) {
        auto            h      = create_host_buffer<real_t>(fs.n_dofs());
        geom_t **const  points = fs.mesh()->points()->data();
        const ptrdiff_t n      = fs.mesh()->n_nodes();
        for (ptrdiff_t i = 0; i < n; ++i) {
            const real_t px = points[0][i];
            const real_t py = points[1][i];
            const real_t pz = points[2][i];
            h->data()[i]    = px * px + real_t(0.5) * py - real_t(0.25) * pz * pz + real_t(0.125) * px * py;
        }
        return h;
    }

    std::shared_ptr<Buffer<real_t>> fill_vector_host(const FunctionSpace &fs) {
        auto            h      = create_host_buffer<real_t>(fs.n_dofs());
        geom_t **const  points = fs.mesh()->points()->data();
        const ptrdiff_t n      = fs.mesh()->n_nodes();
        for (ptrdiff_t i = 0; i < n; ++i) {
            const real_t px      = points[0][i];
            const real_t py      = points[1][i];
            const real_t pz      = points[2][i];
            h->data()[3 * i + 0] = px + real_t(0.25) * py * py;
            h->data()[3 * i + 1] = py - real_t(0.125) * px * pz;
            h->data()[3 * i + 2] = pz + real_t(0.5) * px * px;
        }
        return h;
    }

    int compare_host_device(const char                            *label,
                            const std::shared_ptr<Buffer<real_t>> &host,
                            const std::shared_ptr<Buffer<real_t>> &device,
                            const real_t                           tol) {
        auto hd = smesh::to_host(device);
        SFEM_TEST_ASSERT(host->size() == hd->size());

        real_t    max_abs = 0;
        ptrdiff_t n_fail  = 0;
        for (ptrdiff_t i = 0; i < (ptrdiff_t)host->size(); ++i) {
            const real_t a = host->data()[i];
            const real_t b = hd->data()[i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                fprintf(stderr, "[Error] %s: non-finite at i=%ld a=%g b=%g\n", label, (long)i, (double)a, (double)b);
                return SFEM_TEST_FAILURE;
            }
            const real_t abs = std::fabs(a - b);
            const real_t den = std::max(std::fabs(a), std::fabs(b));
            const real_t rel = (den > (real_t)1e-14) ? abs / den : abs;
            max_abs          = std::max(max_abs, abs);
            if (abs > tol && rel > tol) {
                ++n_fail;
            }
        }

        if (n_fail > 0) {
            fprintf(stderr,
                    "[Error] %s: %ld entries fail (tol=%g, max_abs=%g)\n",
                    label,
                    (long)n_fail,
                    (double)tol,
                    (double)max_abs);
            return SFEM_TEST_FAILURE;
        }
        return SFEM_TEST_SUCCESS;
    }

    std::shared_ptr<FunctionSpace> checkerboard_ss_space(const int block_size) {
        auto hex = Mesh::create_hex8_checkerboard_cube(Communicator::self(), 2, 2, 2);
        auto ss  = smesh::to_semistructured(2, hex, true, false);
        return FunctionSpace::create(ss, block_size);
    }

    // GPU EM kernels are HEX8 / SSHEX8 only. Checkerboard SS is hex+tet.
    std::shared_ptr<FunctionSpace> hex_ss_space(const int block_size) {
        auto hex = Mesh::create_hex8_cube(Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
        auto ss  = smesh::to_semistructured(2, hex, true, false);
        return FunctionSpace::create(ss, block_size);
    }

    int apply_host_device(const std::shared_ptr<FunctionSpace>  &fs,
                          const char                            *op_name,
                          const std::shared_ptr<Buffer<real_t>> &x_host,
                          const real_t                           tol) {
        auto op_h = create_op(fs, op_name, EXECUTION_SPACE_HOST);
        auto op_d = create_op(fs, op_name, EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(op_h != nullptr);
        SFEM_TEST_ASSERT(op_d != nullptr);
        SFEM_TEST_ASSERT(op_h->initialize() == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op_d->initialize() == SFEM_SUCCESS);

        auto y_h = host_zeros(fs->n_dofs());
        auto y_d = create_buffer<real_t>(fs->n_dofs(), EXECUTION_SPACE_DEVICE);
        device_zeros(y_d);

        auto x_d = smesh::to_device(x_host);
        SFEM_TEST_ASSERT(op_h->apply(nullptr, x_host->data(), y_h->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op_d->apply(nullptr, x_d->data(), y_d->data()) == SFEM_SUCCESS);
        return compare_host_device(op_name, y_h, y_d, tol);
    }

}  // namespace

int test_checkerboard_ss_gpu_laplacian_vs_host() {
    auto fs = checkerboard_ss_space(1);
    SFEM_TEST_ASSERT(fs->has_semi_structured_mesh());
    SFEM_TEST_EQ(fs->mesh()->n_blocks(), static_cast<size_t>(2));
    const real_t tol = sizeof(real_t) == sizeof(double) ? real_t(1e-10) : real_t(1e-5);
    return apply_host_device(fs, "Laplacian", fill_scalar_host(*fs), tol);
}

int test_ss_gpu_em_laplacian_vs_host() {
    auto fs = hex_ss_space(1);
    SFEM_TEST_ASSERT(fs->has_semi_structured_mesh());
    SFEM_TEST_EQ(fs->mesh()->n_blocks(), static_cast<size_t>(1));
    const real_t tol = sizeof(real_t) == sizeof(double) ? real_t(1e-10) : real_t(1e-5);
    return apply_host_device(fs, "em:Laplacian", fill_scalar_host(*fs), tol);
}

int test_ss_gpu_em_linear_elasticity_vs_linear_elasticity() {
    auto fs = hex_ss_space(3);
    SFEM_TEST_ASSERT(fs->has_semi_structured_mesh());
    SFEM_TEST_EQ(fs->mesh()->n_blocks(), static_cast<size_t>(1));
    const real_t tol = sizeof(real_t) == sizeof(double) ? real_t(1e-8) : real_t(1e-4);

    auto x_host = fill_vector_host(*fs);
    auto op_em  = create_op(fs, "em:LinearElasticity", EXECUTION_SPACE_DEVICE);
    auto op_le  = create_op(fs, "LinearElasticity", EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(op_em != nullptr);
    SFEM_TEST_ASSERT(op_le != nullptr);
    SFEM_TEST_ASSERT(op_em->initialize() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op_le->initialize() == SFEM_SUCCESS);

    auto y_em = create_buffer<real_t>(fs->n_dofs(), EXECUTION_SPACE_DEVICE);
    auto y_le = create_buffer<real_t>(fs->n_dofs(), EXECUTION_SPACE_DEVICE);
    device_zeros(y_em);
    device_zeros(y_le);
    auto x_d = smesh::to_device(x_host);
    SFEM_TEST_ASSERT(op_em->apply(nullptr, x_d->data(), y_em->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op_le->apply(nullptr, x_d->data(), y_le->data()) == SFEM_SUCCESS);
    return compare_host_device("em:LinearElasticity vs LinearElasticity", smesh::to_host(y_le), y_em, tol);
}

// The affine LinearElasticity apply at each level the device's hand-written kernels specialise, by
// the build's default kernel there (level 2: a thread per macro element; 4: the warp kernel, AMD's
// FP64 matrix cores under HIP; 8: the tensor-core kernel under CUDA, the matrix cores under HIP; 16:
// the warp kernel a z-layer at a time), against the host's.
int test_ss_gpu_linear_elasticity_levels_vs_host() {
    const real_t tol = sizeof(real_t) == sizeof(double) ? real_t(1e-9) : real_t(1e-4);
    for (const int level : {2, 4, 8, 16}) {
        auto hex = Mesh::create_hex8_cube(Communicator::self(), 3, 2, 2, 0, 0, 0, 1, 0.8, 0.7);
        auto fs  = FunctionSpace::create(smesh::to_semistructured(level, hex, true, false), 3);
        printf("LinearElasticity level %d\n", level);
        if (apply_host_device(fs, "LinearElasticity", fill_vector_host(*fs), tol) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
    }
    return SFEM_TEST_SUCCESS;
}

// LinearElasticity without the affine approximation on a distorted mesh, HEX8 or semi-structured, where it
// differs from it by about 1%: the device's isoparametric kernels against the host's (which
// sfem_BSRTangentTest holds to the HEX8 operator) -- the action, the diagonal and the diagonal blocks.
static int isoparametric_vs_host(const int level) {
    auto hex = Mesh::create_hex8_cube(Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
    {
        geom_t *const *const xyz = hex->points()->data();
        for (ptrdiff_t i = 0; i < hex->n_nodes(); ++i) {
            const geom_t x = xyz[0][i], y = xyz[1][i], z = xyz[2][i];
            xyz[0][i] += geom_t(0.15) * y * z;
            xyz[1][i] += geom_t(0.1) * x * x;
            xyz[2][i] -= geom_t(0.12) * x * y;
        }
    }
    auto            fs  = FunctionSpace::create(level > 1 ? smesh::to_semistructured(level, hex, true, false) : hex, 3);
    const ptrdiff_t n   = fs->n_dofs();
    const real_t    tol = sizeof(real_t) == sizeof(double) ? real_t(1e-10) : real_t(1e-4);

    auto op_h = create_op(fs, "LinearElasticity", EXECUTION_SPACE_HOST);
    auto op_d = create_op(fs, "LinearElasticity", EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(op_h != nullptr && op_d != nullptr);
    // Before initialize, which builds what the chosen route reads.
    op_h->set_option("ASSUME_AFFINE", false);
    op_d->set_option("ASSUME_AFFINE", false);
    SFEM_TEST_ASSERT(op_h->initialize() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op_d->initialize() == SFEM_SUCCESS);

    auto x_h = fill_vector_host(*fs);
    auto x_d = smesh::to_device(x_h);
    auto y_h = host_zeros(n);
    auto y_d = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
    device_zeros(y_d);
    SFEM_TEST_ASSERT(op_h->apply(nullptr, x_h->data(), y_h->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op_d->apply(nullptr, x_d->data(), y_d->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(compare_host_device("isoparametric apply", y_h, y_d, tol) == SFEM_TEST_SUCCESS);

    auto diag_h = host_zeros(n);
    auto diag_d = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
    device_zeros(diag_d);
    SFEM_TEST_ASSERT(op_h->hessian_diag(nullptr, diag_h->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op_d->hessian_diag(nullptr, diag_d->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(compare_host_device("isoparametric diagonal", diag_h, diag_d, tol) == SFEM_TEST_SUCCESS);

    auto blocks_h = host_zeros(n / 3 * 6);
    auto blocks_d = create_buffer<real_t>(n / 3 * 6, EXECUTION_SPACE_DEVICE);
    device_zeros(blocks_d);
    SFEM_TEST_ASSERT(op_h->hessian_block_diag_sym(nullptr, blocks_h->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op_d->hessian_block_diag_sym(nullptr, blocks_d->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(compare_host_device("isoparametric diagonal blocks", blocks_h, blocks_d, tol) == SFEM_TEST_SUCCESS);

    // The energy is the products'; the device's BSR assembly is the affine one and refuses.
    const real_t steps[3] = {0, 0.5, 2};
    real_t       e_h[3] = {0, 0, 0}, e_d[3] = {0, 0, 0};
    SFEM_TEST_ASSERT(op_d->value_steps(x_d->data(), y_d->data(), 3, steps, e_d) == SFEM_SUCCESS);
    for (int k = 0; k < 3; ++k) {
        auto z_h = host_zeros(n), kz_h = host_zeros(n);
        for (ptrdiff_t i = 0; i < n; ++i) z_h->data()[i] = x_h->data()[i] + steps[k] * y_h->data()[i];
        SFEM_TEST_ASSERT(op_h->apply(nullptr, z_h->data(), kz_h->data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < n; ++i) e_h[k] += z_h->data()[i] * kz_h->data()[i] / 2;
        SFEM_TEST_ASSERT(std::abs(e_h[k] - e_d[k]) <= 10 * tol * std::abs(e_h[k]));
    }
    if (level == 1) SFEM_TEST_ASSERT(op_d->hessian_bsr(nullptr, nullptr, nullptr, nullptr) == SFEM_FAILURE);
    return SFEM_TEST_SUCCESS;
}

int test_gpu_linear_elasticity_isoparametric_vs_host() { return isoparametric_vs_host(1); }
int test_ss_gpu_linear_elasticity_isoparametric_vs_host() { return isoparametric_vs_host(2); }

// The linear operators have an energy: a line search that picks its merit takes it, and it is the host's.
int test_linear_operators_have_an_energy() {
    auto hex = Mesh::create_hex8_cube(Communicator::self(), 3, 2, 2);
    for (const int level : {1, 2}) {
        for (const char *const name : {"Laplacian", "LinearElasticity"}) {
            const int block_size = std::string(name) == "Laplacian" ? 1 : 3;
            auto      fs = FunctionSpace::create(level > 1 ? smesh::to_semistructured(level, hex, true, false) : hex, block_size);
            const ptrdiff_t n = fs->n_dofs();
            auto            x = block_size == 1 ? fill_scalar_host(*fs) : fill_vector_host(*fs);
            auto            h = host_zeros(n);
            for (ptrdiff_t i = 0; i < n; ++i) h->data()[i] = std::sin(real_t(i));

            const real_t steps[2] = {0, 0.7};
            real_t       merit[2] = {0, 0}, expected[2] = {0, 0};
            auto         op_h = create_op(fs, name, EXECUTION_SPACE_HOST);
            SFEM_TEST_ASSERT(op_h->initialize() == SFEM_SUCCESS);
            for (int k = 0; k < 2; ++k) {
                auto z = host_zeros(n), kz = host_zeros(n);
                for (ptrdiff_t i = 0; i < n; ++i) z->data()[i] = x->data()[i] + steps[k] * h->data()[i];
                SFEM_TEST_ASSERT(op_h->apply(nullptr, z->data(), kz->data()) == SFEM_SUCCESS);
                for (ptrdiff_t i = 0; i < n; ++i) expected[k] += z->data()[i] * kz->data()[i] / 2;
            }

            auto f    = Function::create(fs);
            auto op_d = create_op(fs, name, EXECUTION_SPACE_DEVICE);
            SFEM_TEST_ASSERT(op_d->initialize() == SFEM_SUCCESS);
            f->add_operator(op_d);
            auto energy = create_merit(f, "auto");
            SFEM_TEST_ASSERT(energy && std::string(energy->name()) == "energy");
            auto x_d = smesh::to_device(x), h_d = smesh::to_device(h);
            SFEM_TEST_ASSERT(energy->evaluate(x_d->data(), h_d->data(), 2, steps, merit) == SFEM_SUCCESS);
            const real_t tol = sizeof(real_t) == sizeof(double) ? real_t(1e-10) : real_t(1e-4);
            for (int k = 0; k < 2; ++k) SFEM_TEST_ASSERT(std::abs(merit[k] - expected[k]) <= tol * std::abs(expected[k]));
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The macro tetrahedra: a TET10 mesh taken as eight linear tetrahedra an element, product and diagonal.
int test_macro_tet4_vs_host() {
    auto mesh = smesh::promote_to(smesh::TET10, Mesh::create_tet4_cube(Communicator::self(), 3, 3, 2, 0, 0, 0, 1, 1, 1));
    for (const char *const name : {"Laplacian", "LinearElasticity"}) {
        auto                            fs = FunctionSpace::create(mesh, name[1] == 'a' ? 1 : 3);
        auto                            x  = name[1] == 'a' ? fill_scalar_host(*fs) : fill_vector_host(*fs);
        std::shared_ptr<Buffer<real_t>> y[2], d[2];
        for (const auto es : {EXECUTION_SPACE_HOST, EXECUTION_SPACE_DEVICE}) {
            const bool device = es == EXECUTION_SPACE_DEVICE;
            auto       op     = create_op(fs, name, es);
            SFEM_TEST_ASSERT(op && op->initialize() == SFEM_SUCCESS);
            op->override_element_types({smesh::MACRO_TET4});
            y[device] = create_buffer<real_t>(fs->n_dofs(), es);
            d[device] = create_buffer<real_t>(fs->n_dofs(), es);
            auto in   = device ? smesh::to_device(x) : x;
            SFEM_TEST_ASSERT(op->apply(nullptr, in->data(), y[device]->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(op->hessian_diag(nullptr, d[device]->data()) == SFEM_SUCCESS);
        }
        SFEM_TEST_ASSERT(compare_host_device("macro tet4 product", y[0], y[1], 1e-5) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(compare_host_device("macro tet4 diagonal", d[0], d[1], 1e-5) == SFEM_TEST_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

// A linear problem is assembled without a state, on the device as on the host (whose geometry is not in float32).
int test_crs_without_a_state() {
#ifdef SFEM_ENABLE_CUSPARSE
    auto                            fs = FunctionSpace::create(Mesh::create_hex8_cube(Communicator::self(), 3, 2, 2), 1);
    auto                            x  = fill_scalar_host(*fs);
    std::shared_ptr<Buffer<real_t>> y[2];
    for (const auto es : {EXECUTION_SPACE_HOST, EXECUTION_SPACE_DEVICE}) {
        const bool device = es == EXECUTION_SPACE_DEVICE;
        auto       f      = Function::create(fs);
        auto       op     = create_op(fs, "Laplacian", es);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        f->add_operator(op);
        auto A = create_linear_operator(op_type::CRS, f, nullptr, es);
        SFEM_TEST_ASSERT(A != nullptr);
        y[device] = create_buffer<real_t>(fs->n_dofs(), es);
        SFEM_TEST_ASSERT(A->apply(device ? smesh::to_device(x)->data() : x->data(), y[device]->data()) == SFEM_SUCCESS);
    }
    SFEM_TEST_ASSERT(compare_host_device("CRS without a state", y[0], y[1], 1e-6) == SFEM_TEST_SUCCESS);
#endif
    return SFEM_TEST_SUCCESS;
}

// A kernel that did not start leaves an error behind: the product that launched it fails, and only that one.  (A debug
// build ends the job instead.)
int test_failed_launch_fails_the_product() {
#ifdef NDEBUG
    auto                               hex    = Mesh::create_hex8_cube(Communicator::self(), 2, 2, 2);
    auto                               tet    = Mesh::create_tet4_cube(Communicator::self(), 2, 2, 2);
    std::vector<std::shared_ptr<Mesh>> meshes = {hex, tet, smesh::promote_to(smesh::TET10, tet)};
    // The levels have kernels of their own: 2, 4 and 16, and the Laplacian at 3 the general one.
    for (const int level : {2, 3, 4, 16}) meshes.push_back(smesh::to_semistructured(level, hex, true, false));
    for (const auto &mesh : meshes) {
        for (const char *const name : {"Laplacian", "LinearElasticity"}) {
            if (mesh == meshes[4] && name[1] == 'i') continue;
            auto fs = FunctionSpace::create(mesh, name[1] == 'a' ? 1 : 3);
            auto op = create_op(fs, name, EXECUTION_SPACE_DEVICE);
            SFEM_TEST_ASSERT(op && op->initialize() == SFEM_SUCCESS);
            auto x = create_buffer<real_t>(fs->n_dofs(), EXECUTION_SPACE_DEVICE);
            auto y = create_buffer<real_t>(fs->n_dofs(), EXECUTION_SPACE_DEVICE);
            SFEM_TEST_ASSERT(op->apply(nullptr, x->data(), y->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(cudaSetDevice(1 << 20) != cudaSuccess);
            printf("%s, %s: a failure is expected\n", name, type_to_string(mesh->element_type(0)));
            SFEM_TEST_ASSERT(op->apply(nullptr, x->data(), y->data()) != SFEM_SUCCESS);
            SFEM_TEST_ASSERT(op->apply(nullptr, x->data(), y->data()) == SFEM_SUCCESS);
        }
    }
#endif
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_checkerboard_ss_gpu_laplacian_vs_host);
    SFEM_RUN_TEST(test_ss_gpu_em_laplacian_vs_host);
    SFEM_RUN_TEST(test_ss_gpu_em_linear_elasticity_vs_linear_elasticity);
    SFEM_RUN_TEST(test_gpu_linear_elasticity_isoparametric_vs_host);
    SFEM_RUN_TEST(test_ss_gpu_linear_elasticity_isoparametric_vs_host);
    SFEM_RUN_TEST(test_ss_gpu_linear_elasticity_levels_vs_host);
    SFEM_RUN_TEST(test_linear_operators_have_an_energy);
    SFEM_RUN_TEST(test_macro_tet4_vs_host);
    SFEM_RUN_TEST(test_crs_without_a_state);
    SFEM_RUN_TEST(test_failed_launch_fails_the_product);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
