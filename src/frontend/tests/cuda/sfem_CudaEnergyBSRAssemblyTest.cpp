// The generated device BSR assembly of energy materials against the host one: the same material
// from the same YAML on both, the same deformed state, the tangent assembled on the node graph.

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "sfem_API.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_Function.hpp"
#include "sfem_HistoryDependent.hpp"
#include "sfem_PointFields.hpp"
#include "sfem_test.hpp"

#include <ryml.hpp>
#include <ryml_std.hpp>

using namespace sfem;

namespace {
    std::shared_ptr<Mesh> cube() { return Mesh::create_hex8_cube(Communicator::world(), 4, 3, 3, 0, 0, 0, 1, 1, 1); }
    // TET4 takes the affine kernels, with the geometry the op caches on the device.
    std::shared_ptr<Mesh> tet_cube() { return Mesh::create_tet4_cube(Communicator::world(), 4, 3, 3, 0, 0, 0, 1, 1, 1); }

    // The deformed state both sides evaluate.
    SharedBuffer<real_t> deformed(const std::shared_ptr<Mesh> &mesh, const ptrdiff_t ndofs) {
        auto                 x   = create_host_buffer<real_t>(ndofs);
        const geom_t *const *xyz = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            x->data()[i * 3 + 0] = real_t(0.05) * xyz[0][i] * xyz[1][i];
            x->data()[i * 3 + 1] = real_t(-0.03) * xyz[0][i] + real_t(0.02) * xyz[2][i];
            x->data()[i * 3 + 2] = real_t(0.04) * xyz[1][i] * xyz[2][i];
        }
        return x;
    }

    // The state at the integration points that a material reads: a step from rest committed at half the
    // deformed state and the next one open, and a strain-rate history that is different at every point.
    void give_history(Op &op, const Mesh &mesh, const bool device) {
        const ExecutionSpace es  = device ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST;
        const int            dim = mesh.spatial_dimension();
        if (auto *history = dynamic_cast<HistoryDependent *>(&op)) {
            auto                 rest = create_buffer<real_t>(mesh.n_nodes() * dim, es);
            auto                 x    = create_host_buffer<real_t>(mesh.n_nodes() * dim);
            const geom_t *const *xyz  = mesh.points()->data();
            for (ptrdiff_t i = 0; i < mesh.n_nodes(); ++i) {
                for (int d = 0; d < dim; ++d) x->data()[i * dim + d] = real_t(0.03) * xyz[(d + 1) % dim][i] * xyz[d][i];
            }
            if (device) x = smesh::to_device(x);
            history->begin_step(real_t(0.1), real_t(0.1), rest->data());
            history->advance(rest->data(), x->data());
            history->begin_step(real_t(0.2), real_t(0.1), x->data());
        }
        if (auto *fields = dynamic_cast<PointFields *>(&op)) {
            for (const auto &block : mesh.blocks()) {
                PointFields::View view;
                if (fields->point_field("kv_rate_offset", block->name(), view) != SFEM_SUCCESS) continue;
                auto values = create_host_buffer<real_t>(view.n_components * view.n_qp * view.n_micro_elements * view.n_elements);
                for (size_t i = 0; i < values->size(); ++i) values->data()[i] = real_t(0.02) * std::sin(real_t(0.7) * i);
                if (device) {
                    cudaMemcpy(view.data, values->data(), values->size() * sizeof(real_t), cudaMemcpyHostToDevice);
                } else {
                    std::copy(values->data(), values->data() + values->size(), view.data);
                }
            }
        }
    }

    // max |device - host| / max |host| over the gradient at the deformed state.
    real_t gradient_and_compare(const std::shared_ptr<Mesh> &mesh, const char *const yaml) {
        auto       fs   = FunctionSpace::create(mesh, 3);
        ryml::Tree tree = ryml::parse_in_arena(ryml::to_csubstr(yaml));
        auto       host = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_HOST);
        auto       dev  = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_DEVICE);
        if (!host || !dev) return 1;

        const ptrdiff_t ndofs = fs->n_dofs();
        auto            x     = deformed(mesh, ndofs);
        auto            g     = create_host_buffer<real_t>(ndofs);
        if (host->gradient(x->data(), g->data()) != SFEM_SUCCESS) return 1;
        auto d_x = smesh::to_device(x);
        auto d_g = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
        if (dev->gradient(d_x->data(), d_g->data()) != SFEM_SUCCESS) return 1;
        auto from_device = smesh::to_host(d_g);

        real_t worst = 0, scale = 0;
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            worst = std::max(worst, std::abs(from_device->data()[i] - g->data()[i]));
            scale = std::max(scale, std::abs(g->data()[i]));
        }
        printf("  %s gradient: max |g| %g, worst relative difference %.3g\n", dev->name(), (double)scale, (double)(worst / scale));
        return scale > 0 ? worst / scale : 1;
    }

    // max |device - host| / max |host| over the BSR values, on `mesh` (a semi-structured one through
    // its micro elements, or with `high_order` one Lagrange element per macro element). With `projected`, on the
    // projected tangent, at a squeezed state where it differs from the exact one. With `affine`, one Jacobian an element.
    real_t assemble_and_compare(const std::shared_ptr<Mesh> &mesh,
                                const char *const            yaml,
                                const bool                   high_order = false,
                                const bool                   projected  = false,
                                const bool                   affine     = false) {
        auto fs = FunctionSpace::create(mesh, 3);
        if (high_order) fs->set_semi_structured_basis(FunctionSpace::SemiStructuredBasis::HIGH_ORDER);

        ryml::Tree tree = ryml::parse_in_arena(ryml::to_csubstr(yaml));
        auto       host = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_HOST);
        auto       dev  = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_DEVICE);
        if (!host || !dev) return 1;

        for (auto &op : {host, dev}) {
            if (projected) {
                if (!op->tangent_projection_supported()) return 1;
                op->set_tangent_projection(true);
            }
            if (affine) op->set_option("ASSUME_AFFINE", true);
            give_history(*op, *mesh, op == dev);
        }

        const ptrdiff_t ndofs = fs->n_dofs();
        auto            x     = deformed(mesh, ndofs);
        if (projected) {
            for (ptrdiff_t i = 0; i < ndofs; ++i) x->data()[i] -= real_t(0.25) * mesh->points()->data()[i % 3][i / 3];
        }

        auto       graph  = fs->element_node_graph();
        const auto nvals  = graph->nnz() * 9;
        auto       values = create_host_buffer<real_t>(nvals);
        if (host->hessian_bsr(x->data(), graph->rowptr()->data(), graph->colidx()->data(), values->data()) != SFEM_SUCCESS) return 1;

        auto d_x      = smesh::to_device(x);
        auto d_rowptr = smesh::to_device(graph->rowptr());
        auto d_colidx = smesh::to_device(graph->colidx());
        auto d_values = create_buffer<real_t>(nvals, EXECUTION_SPACE_DEVICE);
        if (dev->hessian_bsr(d_x->data(), d_rowptr->data(), d_colidx->data(), d_values->data()) != SFEM_SUCCESS) return 1;
        auto from_device = smesh::to_host(d_values);

        real_t worst = 0, scale = 0;
        for (ptrdiff_t i = 0; i < nvals; ++i) {
            worst = std::max(worst, std::abs(from_device->data()[i] - values->data()[i]));
            scale = std::max(scale, std::abs(values->data()[i]));
        }
        printf("  %s: max |K| %g, worst relative difference %.3g\n", dev->name(), (double)scale, (double)(worst / scale));
        return scale > 0 ? worst / scale : 1;
    }

    // The symmetric block diagonal (hessian_block_diag_sym), what a block-Jacobi preconditioner of a
    // matrix-free tangent and the smoothers of SSMGC read, at the deformed state on `mesh` (as for
    // assemble_and_compare): the larger of max |device - host| and max |device - B| over max |B|, B the
    // diagonal blocks of the host's BSR. With `projected`, on the projected tangent, and its diagonal alone
    // (hessian_diag) too.
    real_t block_diag_and_compare(const std::shared_ptr<Mesh> &mesh,
                                  const char *const            yaml,
                                  const bool                   high_order = false,
                                  const bool                   projected  = false) {
        const int dim = mesh->spatial_dimension(), n_sym = dim * (dim + 1) / 2;
        auto      fs = FunctionSpace::create(mesh, dim);
        if (high_order) fs->set_semi_structured_basis(FunctionSpace::SemiStructuredBasis::HIGH_ORDER);

        ryml::Tree tree = ryml::parse_in_arena(ryml::to_csubstr(yaml));
        auto       host = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_HOST);
        auto       dev  = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_DEVICE);
        if (!host || !dev) return 1;
        for (auto &op : {host, dev}) {
            if (projected) {
                if (!op->tangent_projection_supported()) return 1;
                op->set_tangent_projection(true);
            }
            give_history(*op, *mesh, op == dev);
        }

        const ptrdiff_t      n_nodes = fs->n_dofs() / dim, nvals = n_nodes * n_sym;
        auto                 x   = create_host_buffer<real_t>(fs->n_dofs());
        const geom_t *const *xyz = mesh->points()->data();
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            for (int d = 0; d < dim; ++d) {
                // A bend and a squeeze: the projected tangent differs from the exact one.
                x->data()[i * dim + d] =
                        real_t(0.05) * xyz[(d + 1) % dim][i] * xyz[d][i] - real_t(projected ? 0.25 : 0.03) * xyz[d][i];
            }
        }
        auto d_x    = smesh::to_device(x);
        auto values = create_host_buffer<real_t>(nvals);
        if (host->hessian_block_diag_sym(x->data(), values->data()) != SFEM_SUCCESS) return 1;
        auto d_values = create_buffer<real_t>(nvals, EXECUTION_SPACE_DEVICE);
        if (dev->hessian_block_diag_sym(d_x->data(), d_values->data()) != SFEM_SUCCESS) return 1;
        auto from_device = smesh::to_host(d_values);

        auto graph = fs->element_node_graph();
        auto bsr   = create_host_buffer<real_t>(graph->nnz() * dim * dim);
        if (host->hessian_bsr(x->data(), graph->rowptr()->data(), graph->colidx()->data(), bsr->data()) != SFEM_SUCCESS) return 1;
        const count_t *const rowptr = graph->rowptr()->data();
        const idx_t *const   colidx = graph->colidx()->data();

        real_t worst = 0, scale = 0;
        if (projected) {
            auto d_diag = create_buffer<real_t>(fs->n_dofs(), EXECUTION_SPACE_DEVICE);
            if (dev->hessian_diag(d_x->data(), d_diag->data()) != SFEM_SUCCESS) return 1;
            auto diag = smesh::to_host(d_diag);
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                for (int a = 0, c = 0; a < dim; c += dim - a, ++a) {
                    worst = std::max(worst, std::abs(diag->data()[i * dim + a] - from_device->data()[i * n_sym + c]));
                }
            }
        }
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                if (colidx[k] != i) continue;
                const real_t *const h = &values->data()[i * n_sym], *const g = &from_device->data()[i * n_sym];
                for (int a = 0, c = 0; a < dim; ++a) {
                    for (int b = a; b < dim; ++b, ++c) {
                        const real_t entry = bsr->data()[k * dim * dim + a * dim + b];
                        worst              = std::max({worst, std::abs(g[c] - h[c]), std::abs(g[c] - entry)});
                        scale              = std::max(scale, std::abs(entry));
                    }
                }
            }
        }
        printf("  %s block_diag_sym%s, %td dofs: max |D| %g, worst relative difference %.3g\n",
               dev->name(),
               projected ? " projected" : "",
               (ptrdiff_t)fs->n_dofs(),
               (double)scale,
               (double)(worst / scale));
        return scale > 0 ? worst / scale : 1;
    }

    // HEX8 with its interior nodes moved, so that no element is a parallelepiped.
    std::shared_ptr<Mesh> distorted_cube(const int nx = 4) {
        auto           mesh = Mesh::create_hex8_cube(Communicator::world(), nx, 3, 3, 0, 0, 0, 1, 1, 1);
        geom_t *const *xyz  = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            const real_t p[3] = {xyz[0][i], xyz[1][i], xyz[2][i]};
            const real_t bump = p[0] * (1 - p[0]) * p[1] * (1 - p[1]) * p[2] * (1 - p[2]);
            for (int d = 0; d < 3; ++d) xyz[d][i] += geom_t(real_t(1.5 + d) * bump);
        }
        return mesh;
    }

    // The hyperelastic materials with an exact and a projected tangent on the device.
    const char *const materials[] = {
            "{type: NeoHookeanOgden, mu: 1, lmbda: 2}",
            "{type: StableNeoHookean, mu: 1, lmbda: 2}",
            "{type: SaintVenantKirchhoff, mu: 1, lmbda: 2}",
            "{type: ModifiedMooneyRivlin, c1: 0.3, c2: 0.05, kappa: 50}",
            "{type: MooneyRivlinProny, C10: 0.3, C01: 0.05, K: 50, "
            "relaxation: {iso: {prony: [{g: 0.4, tau: 1}, {g: 0.3, tau: 10}]}}}",
            "{type: ContinuedMooneyRivlinProny, C10: 0.3, C01: 0.05, K: 50, "
            "relaxation: {iso: {prony: [{g: 0.4, tau: 1}, {g: 0.3, tau: 10}]}}}",
    };
}  // namespace

int test_linear_elasticity_block_diag_on_device() {
    const char *const yaml = "{type: LinearElasticity, mu: 1, lmbda: 2}";
    auto              hex  = Mesh::create_hex8_cube(Communicator::world(), 4, 3, 3, 0, 0, 0, 1, 1, 1);
    SFEM_TEST_ASSERT(block_diag_and_compare(hex, yaml) < sfem::test::tol(1e-12, 2e-6));
    SFEM_TEST_ASSERT(block_diag_and_compare(smesh::to_semistructured(3, hex, true, false), yaml) < sfem::test::tol(1e-12, 2e-6));
    return SFEM_TEST_SUCCESS;
}

// The energy materials' blocks on every element they have on the device: TET4 through its closed form,
// TET10 and TRI6 a thread per element and point, the hexahedra by sum factorisation.
int test_material_block_diag_on_device() {
    for (const char *const yaml : materials) {
        SFEM_TEST_ASSERT(block_diag_and_compare(distorted_cube(), yaml) < sfem::test::tol(1e-12, 2e-6));
        SFEM_TEST_ASSERT(block_diag_and_compare(tet_cube(), yaml) < sfem::test::tol(1e-12, 3e-6));
        SFEM_TEST_ASSERT(block_diag_and_compare(smesh::promote_to(smesh::TET10, tet_cube()), yaml) < sfem::test::tol(1e-12, 4e-6));
    }
    for (int m : {0, 2, 3, 4}) {
        SFEM_TEST_ASSERT(block_diag_and_compare(smesh::promote_to(smesh::HEX27, distorted_cube()), materials[m]) < sfem::test::tol(1e-12, 3e-6));
    }
    auto coarse = Mesh::create_hex8_cube(Communicator::world(), 2, 2, 1, 0, 0, 0, 1, 1, 1);
    SFEM_TEST_ASSERT(block_diag_and_compare(smesh::to_semistructured(2, coarse, true, false), materials[0], true) < sfem::test::tol(1e-12, 2e-6));
    SFEM_TEST_ASSERT(block_diag_and_compare(smesh::to_semistructured(3, coarse, true, false), materials[2], true) < sfem::test::tol(1e-12, 3e-6));
    SFEM_TEST_ASSERT(block_diag_and_compare(smesh::to_semistructured(2, coarse, true, false), materials[0]) < sfem::test::tol(1e-12, 1e-6));
    return SFEM_TEST_SUCCESS;
}

int test_plane_block_diag_on_device() {
    const char *const yaml = "{type: NeoHookeanOgden, mu: 1, lmbda: 2}";
    auto              tri  = Mesh::create_tri3_square(Communicator::world(), 5, 4, 0, 0, 1, 1);
    SFEM_TEST_ASSERT(block_diag_and_compare(tri, yaml) < sfem::test::tol(1e-12, 8e-7));
    SFEM_TEST_ASSERT(block_diag_and_compare(smesh::promote_to(smesh::TRI6, tri), yaml) < sfem::test::tol(1e-12, 6e-7));
    SFEM_TEST_ASSERT(block_diag_and_compare(Mesh::create_quad4_square(Communicator::world(), 5, 4, 0, 0, 1, 1), yaml) < sfem::test::tol(1e-12, 2e-6));
    return SFEM_TEST_SUCCESS;
}

int test_projected_block_diag_on_device() {
    for (const char *const yaml : {"{type: MooneyRivlinProny, C10: 0.3, C01: 0.05, K: 50, "
                                   "relaxation: {iso: {prony: [{g: 0.4, tau: 1}, {g: 0.3, tau: 10}]}}}",
                                   "{type: NeoHookeanKelvinVoigt, mu: 1, lmbda: 2, eta_s: 0.1, eta_b: 0.1}",
                                   "{type: NeoHookeanOgden, mu: 1, lmbda: 2}",
                                   "{type: StableNeoHookean, mu: 1, lmbda: 2}",
                                   "{type: SaintVenantKirchhoff, mu: 1, lmbda: 2}",
                                   "{type: ModifiedMooneyRivlin, c1: 0.3, c2: 0.05, kappa: 50}"}) {
        for (const auto &mesh : {distorted_cube(), tet_cube(), smesh::promote_to(smesh::TET10, tet_cube())}) {
            SFEM_TEST_ASSERT(assemble_and_compare(mesh, yaml, false, true) < sfem::test::tol(1e-10, 7e-6));
        }
        SFEM_TEST_ASSERT(block_diag_and_compare(distorted_cube(), yaml, false, true) < sfem::test::tol(1e-10, 5e-6));
        SFEM_TEST_ASSERT(block_diag_and_compare(tet_cube(), yaml, false, true) < sfem::test::tol(1e-10, 6e-6));
        SFEM_TEST_ASSERT(block_diag_and_compare(smesh::promote_to(smesh::TET10, tet_cube()), yaml, false, true) < sfem::test::tol(1e-10, 7e-6));
    }
    return SFEM_TEST_SUCCESS;
}

// One value per node: the device assembles CRS by the kernels of the BSR format, the host by its own.
int test_laplace_crs_on_device() {
    ryml::Tree tree = ryml::parse_in_arena("{type: Laplace, kappa: 3}");
    for (const auto &mesh :
         {cube(), tet_cube(), smesh::promote_to(smesh::TET10, tet_cube()), smesh::to_semistructured(3, cube(), true, false)}) {
        auto fs   = FunctionSpace::create(mesh, 1);
        auto host = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_HOST);
        auto dev  = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(host && dev);
        auto graph    = fs->element_node_graph();
        auto values   = create_host_buffer<real_t>(graph->nnz());
        auto d_values = create_buffer<real_t>(graph->nnz(), EXECUTION_SPACE_DEVICE);
        auto d_rowptr = smesh::to_device(graph->rowptr());
        auto d_colidx = smesh::to_device(graph->colidx());
        SFEM_TEST_ASSERT(host->hessian_crs(nullptr, graph->rowptr()->data(), graph->colidx()->data(), values->data()) ==
                         SFEM_SUCCESS);
        SFEM_TEST_ASSERT(dev->hessian_crs(nullptr, d_rowptr->data(), d_colidx->data(), d_values->data()) == SFEM_SUCCESS);
        auto   from_device = smesh::to_host(d_values);
        real_t worst = 0, scale = 0;
        for (ptrdiff_t i = 0; i < graph->nnz(); ++i) {
            worst = std::max(worst, std::abs(from_device->data()[i] - values->data()[i]));
            scale = std::max(scale, std::abs(values->data()[i]));
        }
        printf("  %s CRS, %td dofs: max |A| %g, worst relative difference %.3g\n",
               dev->name(),
               fs->n_dofs(),
               (double)scale,
               (double)(worst / scale));
        SFEM_TEST_ASSERT(scale > 0 && worst <= sfem::test::tol(1e-12, 3e-6) * scale);
    }
    return SFEM_TEST_SUCCESS;
}

// The node_sdf obstacle assembles this tangent on the device every Newton iteration.
int test_linear_elasticity_bsr_on_device() {
    const char *const yaml = "{type: LinearElasticity, mu: 1, lmbda: 2}";
    SFEM_TEST_ASSERT(assemble_and_compare(cube(), yaml) < sfem::test::tol(1e-12, 2e-6));
    SFEM_TEST_ASSERT(assemble_and_compare(smesh::to_semistructured(3, cube(), true, false), yaml) < sfem::test::tol(1e-12, 1e-6));
    return SFEM_TEST_SUCCESS;
}

// The affine kernels of HEX8: by the rows of the nodes on a plain mesh, eight elements to a block (45 elements,
// so that the last block is not full), an element to a thread on the lattice of a semi-structured one.
int test_affine_linear_elasticity_bsr_on_device() {
    const char *const yaml = "{type: LinearElasticity, mu: 1, lmbda: 2}";
    for (const auto &mesh : {Mesh::create_hex8_cube(Communicator::world(), 5, 3, 3, 0, 0, 0, 1, 2, 1),
                             smesh::to_semistructured(3, cube(), true, false)}) {
        SFEM_TEST_ASSERT(assemble_and_compare(mesh, yaml, false, false, true) < sfem::test::tol(1e-12, 2e-6));
    }
    return SFEM_TEST_SUCCESS;
}

// HEX8 through the isoparametric kernels, TET4 through the affine ones and their cached geometry,
// whose components the launch reads on the host.
int test_neohookean_bsr_on_device() {
    const char *const yaml = "{type: NeoHookeanOgden, mu: 1, lmbda: 2}";
    SFEM_TEST_ASSERT(assemble_and_compare(cube(), yaml) < sfem::test::tol(1e-12, 1e-6));
    SFEM_TEST_ASSERT(assemble_and_compare(tet_cube(), yaml) < sfem::test::tol(1e-12, 2e-6));
    SFEM_TEST_ASSERT(gradient_and_compare(tet_cube(), yaml) < sfem::test::tol(1e-12, 7e-7));
    return SFEM_TEST_SUCCESS;
}

// PROTEUS_HEX64, a cubic Lagrange element per macro element of a level-3 mesh: its element matrix,
// 192 x 192, is beyond a thread's stack on AMD GPUs, and the device assembles it a trial node at a time
// (sfem_cuda_TensorProductBSRHessian.cuh).
int test_proteus_hex64_bsr_on_device() {
    auto hex64 = smesh::to_semistructured(3, Mesh::create_hex8_cube(Communicator::world(), 2, 2, 1, 0, 0, 0, 1, 1, 1), true, false);
    for (int m : {2, 3}) {
        SFEM_TEST_ASSERT(assemble_and_compare(hex64, materials[m], true) < sfem::test::tol(1e-12, 3e-6));
        SFEM_TEST_ASSERT(assemble_and_compare(hex64, materials[m], true, true) < sfem::test::tol(1e-10, 7e-6));
    }
    return SFEM_TEST_SUCCESS;
}

// The hexahedra of up to 27 nodes, all pairs of an element's nodes at once (`node_pairs_kernel`), HEX8 four
// elements to a block: 45 elements, so that the last block is not full.
int test_hexahedra_bsr_on_device() {
    for (const char *const yaml : materials) {
        SFEM_TEST_ASSERT(assemble_and_compare(distorted_cube(5), yaml) < sfem::test::tol(1e-12, 2e-6));
        SFEM_TEST_ASSERT(assemble_and_compare(distorted_cube(5), yaml, false, true) < sfem::test::tol(1e-10, 7e-6));
    }
    auto quadratic = smesh::promote_to(smesh::HEX27, distorted_cube(5));
    for (int m : {0, 2, 3, 4, 5}) {
        SFEM_TEST_ASSERT(assemble_and_compare(quadratic, materials[m]) < sfem::test::tol(1e-12, 3e-6));
        SFEM_TEST_ASSERT(assemble_and_compare(quadratic, materials[m], false, true) < sfem::test::tol(1e-10, 7e-6));
    }
    SFEM_TEST_ASSERT(assemble_and_compare(quadratic, "{type: LinearElasticity, mu: 1, lmbda: 2}") < sfem::test::tol(1e-12, 3e-6));
    auto coarse = Mesh::create_hex8_cube(Communicator::world(), 2, 2, 1, 0, 0, 0, 1, 1, 1);
    SFEM_TEST_ASSERT(assemble_and_compare(smesh::to_semistructured(2, coarse, true, false), materials[0], true) <
                     sfem::test::tol(1e-12, 3e-6));

    // A wedge is a hexahedron with an edge collapsed: two nodes of it twice.
    auto wedges = cube();
    auto nodes  = wedges->elements(0)->data();
    nodes[3][0] = nodes[2][0];
    nodes[7][0] = nodes[6][0];
    SFEM_TEST_ASSERT(assemble_and_compare(wedges, materials[0]) < sfem::test::tol(1e-12, 2e-6));
    return SFEM_TEST_SUCCESS;
}

// The middle third of the rows only, the others empty: the same blocks as of the whole matrix.
int test_window_of_rows_on_device() {
    ryml::Tree tree = ryml::parse_in_arena(ryml::to_csubstr(materials[0]));
    for (const auto &mesh :
         {distorted_cube(5), smesh::promote_to(smesh::HEX27, distorted_cube(5)), smesh::promote_to(smesh::TET10, tet_cube())}) {
        auto fs = FunctionSpace::create(mesh, 3);
        auto op = create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(op != nullptr);
        auto            graph = fs->element_node_graph();
        const ptrdiff_t n     = mesh->n_nodes();
        const count_t  *full  = graph->rowptr()->data();
        const count_t   first = full[n / 3], last = full[2 * n / 3];
        auto            rows = create_host_buffer<count_t>(n + 1);
        auto            cols = create_host_buffer<idx_t>(last - first);
        for (ptrdiff_t i = 0; i <= n; ++i) rows->data()[i] = std::min(std::max(full[i], first), last) - first;
        for (count_t k = first; k < last; ++k) cols->data()[k - first] = graph->colidx()->data()[k];

        auto x        = smesh::to_device(deformed(mesh, fs->n_dofs()));
        auto d_rowptr = smesh::to_device(graph->rowptr()), d_rows = smesh::to_device(rows);
        auto d_colidx = smesh::to_device(graph->colidx()), d_cols = smesh::to_device(cols);
        auto all    = create_buffer<real_t>(graph->nnz() * 9, EXECUTION_SPACE_DEVICE);
        auto window = create_buffer<real_t>((last - first) * 9, EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(op->hessian_bsr(x->data(), d_rowptr->data(), d_colidx->data(), all->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->hessian_bsr(x->data(), d_rows->data(), d_cols->data(), window->data()) == SFEM_SUCCESS);
        auto   a = smesh::to_host(all), w = smesh::to_host(window);
        real_t worst = 0, scale = 0;
        for (ptrdiff_t k = 0; k < (last - first) * 9; ++k) {
            worst = std::max(worst, std::abs(w->data()[k] - a->data()[first * 9 + k]));
            scale = std::max(scale, std::abs(a->data()[first * 9 + k]));
        }
        printf("  rows %td to %td of %td: worst relative difference %.3g\n", n / 3, 2 * n / 3, n, (double)(worst / scale));
        SFEM_TEST_ASSERT(scale > 0 && worst <= sfem::test::tol(1e-13, 1e-6) * scale);
    }
    return SFEM_TEST_SUCCESS;
}

int test_prony_bsr_on_device() {
    const char *const prony =
            "{type: MooneyRivlinProny, C10: 0.3, C01: 0.05, K: 50, "
            "relaxation: {iso: {prony: [{g: 0.4, tau: 1}, {g: 0.3, tau: 10}]}}}";
    SFEM_TEST_ASSERT(assemble_and_compare(cube(), prony) < sfem::test::tol(1e-12, 2e-6));
    SFEM_TEST_ASSERT(assemble_and_compare(smesh::to_semistructured(2, cube(), true, false), prony) < sfem::test::tol(1e-12, 9e-7));
    SFEM_TEST_ASSERT(assemble_and_compare(smesh::promote_to(smesh::HEX27, cube()), prony) < sfem::test::tol(1e-12, 2e-6));
    SFEM_TEST_ASSERT(assemble_and_compare(
                             cube(), "{type: NeoHookeanKelvinVoigt, mu: 1, lmbda: 2, eta_s: 0.1, eta_b: 0.1}") < sfem::test::tol(1e-12, 1e-6));
    return SFEM_TEST_SUCCESS;
}

// A tangent stored in single precision (BSRTangent, storage_bytes 4), assembled on the device from
// element matrices in double: its values, product, diagonal, bound and shift against the host's
// double tangent, to float's rounding.
[[maybe_unused]] static int single_precision_tangent(const std::shared_ptr<Mesh> &mesh, const char *const yaml, const bool high_order) {
    auto fs = FunctionSpace::create(mesh, 3);
    if (high_order) fs->set_semi_structured_basis(FunctionSpace::SemiStructuredBasis::HIGH_ORDER);
    ryml::Tree tree = ryml::parse_in_arena(ryml::to_csubstr(yaml));
    auto              fh   = Function::create(fs);
    auto              fd   = Function::create(fs);
    fh->add_operator(create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_HOST));
    fd->add_operator(create_op_from_yaml(fs, tree.crootref(), EXECUTION_SPACE_DEVICE));

    auto full   = BSRTangent::create(fh, EXECUTION_SPACE_HOST);
    auto single = BSRTangent::create(fd, EXECUTION_SPACE_DEVICE, 4);
    SFEM_TEST_ASSERT(single->values_type() == smesh::SMESH_FLOAT32);
    const ptrdiff_t n = fs->n_dofs();
    auto            x = deformed(mesh, n);
    SFEM_TEST_ASSERT(full->assemble(x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(single->assemble(smesh::to_device(x)->data()) == SFEM_SUCCESS);

    const real_t        eps     = std::numeric_limits<float>::epsilon();
    const ptrdiff_t     nvalues = full->rowptr()[full->block_rows()] * 9;
    const real_t *const v64     = static_cast<const real_t *>(full->values());
    std::vector<float>  v32(nvalues);
    SFEM_TEST_ASSERT(cudaMemcpy(v32.data(), single->values(), nvalues * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    real_t vmax = 0, verr = 0;
    for (ptrdiff_t k = 0; k < nvalues; ++k) {
        vmax = std::max(vmax, std::abs(v64[k]));
        verr = std::max(verr, std::abs(real_t(v32[k]) - v64[k]));
    }
    printf("  single-precision values: |K32 - K64| / |K64| = %.3g\n", (double)(verr / vmax));
    SFEM_TEST_ASSERT(verr > 0 && verr <= 32 * eps * vmax);

    auto h = create_host_buffer<real_t>(n), y64 = create_host_buffer<real_t>(n);
    for (ptrdiff_t i = 0; i < n; ++i) h->data()[i] = std::sin(real_t(0.37) * (i + 1));
    SFEM_TEST_ASSERT(full->op()->apply(h->data(), y64->data()) == SFEM_SUCCESS);
    auto d_y = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
    blas<real_t>(EXECUTION_SPACE_DEVICE)->zeros(n, d_y->data());
    SFEM_TEST_ASSERT(single->op()->apply(smesh::to_device(h)->data(), d_y->data()) == SFEM_SUCCESS);
    auto   y32  = smesh::to_host(d_y);
    real_t ymax = 0, yerr = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        ymax = std::max(ymax, std::abs(y64->data()[i]));
        yerr = std::max(yerr, std::abs(y32->data()[i] - y64->data()[i]));
    }
    printf("  single-precision product: %.3g\n", (double)(yerr / ymax));
    SFEM_TEST_ASSERT(yerr <= 32 * eps * ymax);

    auto d64 = create_host_buffer<real_t>(n);
    auto d_d = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(full->diagonal(d64->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(single->diagonal(d_d->data()) == SFEM_SUCCESS);
    auto   d32  = smesh::to_host(d_d);
    real_t dmax = 0;
    for (ptrdiff_t i = 0; i < n; ++i) dmax = std::max(dmax, std::abs(d64->data()[i]));
    for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT(std::abs(d32->data()[i] - d64->data()[i]) <= 32 * eps * dmax);
    SFEM_TEST_ASSERT(std::abs(single->max_abs_row_sum() - full->max_abs_row_sum()) <= 32 * eps * full->max_abs_row_sum());

    SFEM_TEST_ASSERT(single->shift_diagonal(real_t(0.5), smesh::to_device(d64)->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(single->diagonal(d_d->data()) == SFEM_SUCCESS);
    auto shifted = smesh::to_host(d_d);
    for (ptrdiff_t i = 0; i < n; ++i) {
        SFEM_TEST_ASSERT(std::abs(shifted->data()[i] - (d32->data()[i] + real_t(0.5) * std::abs(d64->data()[i]))) <= 2 * eps * dmax);
    }
    return SFEM_TEST_SUCCESS;
}

// TET4 through the thread-per-element assembly, HEX8 and PROTEUS_HEX64 through the two of
// sfem_cuda_TensorProductBSRHessian.cuh, each into float values.
int test_single_precision_tangent_on_device() {
#if SFEM_REAL_T_IS_FLOAT32
    return SFEM_TEST_SUCCESS;
#else
    SFEM_TEST_ASSERT(single_precision_tangent(tet_cube(), "{type: NeoHookeanOgden, mu: 1, lmbda: 2}", false) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(single_precision_tangent(distorted_cube(5), materials[0], false) == SFEM_TEST_SUCCESS);
    auto hex64 = smesh::to_semistructured(3, Mesh::create_hex8_cube(Communicator::world(), 2, 2, 1, 0, 0, 0, 1, 1, 1), true, false);
    SFEM_TEST_ASSERT(single_precision_tangent(hex64, "{type: SaintVenantKirchhoff, mu: 1, lmbda: 2}", true) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
#endif
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_laplace_crs_on_device);
    SFEM_RUN_TEST(test_linear_elasticity_bsr_on_device);
    SFEM_RUN_TEST(test_affine_linear_elasticity_bsr_on_device);
    SFEM_RUN_TEST(test_neohookean_bsr_on_device);
    SFEM_RUN_TEST(test_prony_bsr_on_device);
    SFEM_RUN_TEST(test_proteus_hex64_bsr_on_device);
    SFEM_RUN_TEST(test_hexahedra_bsr_on_device);
    SFEM_RUN_TEST(test_window_of_rows_on_device);
    SFEM_RUN_TEST(test_linear_elasticity_block_diag_on_device);
    SFEM_RUN_TEST(test_material_block_diag_on_device);
    SFEM_RUN_TEST(test_plane_block_diag_on_device);
    SFEM_RUN_TEST(test_projected_block_diag_on_device);
    SFEM_RUN_TEST(test_single_precision_tangent_on_device);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
