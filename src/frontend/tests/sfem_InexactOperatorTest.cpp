// The stored-tangent (INEXACT) operator against the exact apply, element by element.
//
// The tangent is stored at the points of the rule the exact apply integrates with, so with f64
// codes the stored apply is the exact one to rounding; every other encoding is the exact one up to
// its own rounding, which bounds the difference here.  The packed and the atomic traversals, and
// the folded and the unfolded point store, compute the same operator.  With the tangent projection
// on, every store holds the projected tangent: the f64 ones apply the projected BSR assembly.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_test.hpp"
#include "smesh_mesh.hpp"
#include "smesh_semistructured.hpp"

namespace {
    struct Case {
        const char *store;
        const char *encoding;
        double      tolerance;
    };

    // f64 is the exact operator; the others carry their encoding's rounding: f32 about 1e-7 per
    // number, f16 about 1e-3, int8 mean-plus-deviation about 1e-2 of the deviations.
    const Case CASES[] = {
            {"points", "f64", sfem::test::tol(1e-12, 2e-6)},
            {"points", "f32", 1e-5},
            {"points", "f16", 5e-3},
            {"points", "i8md", 5e-2},
            {"element_matrix", "f64", sfem::test::tol(1e-12, 2e-6)},
            {"element_matrix", "f32", 1e-5},
            {"element_matrix", "f16", 5e-3},
            {"element_matrix", "i8pair", 5e-2},
            {"bsr", "f16", 5e-3},
            {"bsr", "i8", 5e-2},
    };

    std::vector<real_t> pseudo_random(const ptrdiff_t n, const real_t amplitude, unsigned seed) {
        std::vector<real_t> v(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            v[i] = amplitude * ((real_t)(seed >> 8) / (real_t)(1u << 24) - real_t(0.5));
        }
        return v;
    }

    real_t relative_difference(const std::vector<real_t> &a, const std::vector<real_t> &b) {
        real_t num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            num += (a[i] - b[i]) * (a[i] - b[i]);
            den += b[i] * b[i];
        }
        return std::sqrt(num / den);
    }

    std::vector<real_t> stored_apply(const std::shared_ptr<sfem::Op> &op,
                                     const sfem::InexactOptions     &options,
                                     const std::vector<real_t>       &u,
                                     const std::vector<real_t>       &h) {
        std::vector<real_t> out(h.size(), 0);
        op->set_inexact_options(options);
        if (op->inexact_update(u.data()) != SFEM_SUCCESS) return {};
        if (op->inexact_apply(h.data(), out.data()) != SFEM_SUCCESS) return {};
        return out;
    }

    /// The blocks that the operator gives of its stored tangent (Op::inexact_bsr), applied to h; empty where it gives none.
    std::vector<real_t> given_blocks(const std::shared_ptr<sfem::Op>            &op,
                                     const std::shared_ptr<sfem::FunctionSpace> &fs,
                                     const std::vector<real_t>                  &h) {
        const auto           graph  = fs->element_node_graph();
        const count_t *const rowptr = graph->rowptr()->data();
        const idx_t *const   colidx = graph->colidx()->data();
        std::vector<float>   values((size_t)graph->nnz() * 9, 0);
        if (!op->inexact_bsr(rowptr, colidx, smesh::SMESH_FLOAT32, values.data())) return {};
        std::vector<real_t> out(h.size(), 0);
        for (ptrdiff_t i = 0; i < graph->n_nodes(); ++i)
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k)
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) out[i * 3 + a] += values[(size_t)k * 9 + a * 3 + b] * h[colidx[k] * 3 + b];
        return out;
    }

    /// `rounding`: of the geometry, where the exact product and the stores do not read the same.
    int check(const std::shared_ptr<sfem::FunctionSpace> &fs,
              const char *const                           material,
              const char *const                           label,
              const double                                rounding = 0) {
        auto op = sfem::create_op(fs, material, sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->inexact_supported());

        const ptrdiff_t           ndofs = fs->n_dofs();
        const std::vector<real_t> u     = pseudo_random(ndofs, 0.05, 7);
        const std::vector<real_t> h     = pseudo_random(ndofs, 1, 11);
        std::vector<real_t>       exact(ndofs, 0);
        SFEM_TEST_ASSERT(op->apply(u.data(), h.data(), exact.data()) == SFEM_SUCCESS);

        for (const Case &c : CASES) {
            const auto options = sfem::InexactOptions::from_strings(c.store, c.encoding);
            const auto stored  = stored_apply(op, options, u, h);
            SFEM_TEST_ASSERT(!stored.empty());
            const real_t error = relative_difference(stored, exact);
            printf("%-14s %-15s %-7s rel diff %.3e (bound %.0e), %zu bytes\n",
                   label,
                   c.store,
                   c.encoding,
                   (double)error,
                   c.tolerance,
                   op->inexact_bytes());
            SFEM_TEST_ASSERT(error < std::max(c.tolerance, rounding));
            // Its blocks on the node graph, where they are of 16 bits.
            const auto blocks = given_blocks(op, fs, h);
            SFEM_TEST_ASSERT(blocks.empty() == (std::string(c.store) != "bsr" || std::string(c.encoding) == "i8"));
            if (!blocks.empty()) {
                const real_t apart = relative_difference(blocks, stored);
                printf("%-14s %-15s %-7s its blocks against the product %.3e\n", label, c.store, c.encoding, (double)apart);
                SFEM_TEST_ASSERT(apart < 1e-5);
            }
        }

        // The stored diagonal against the assembled one: the diagonal of the operator applied.
        {
            auto              graph  = fs->element_node_graph();
            const count_t    *rowptr = graph->rowptr()->data();
            const idx_t      *colidx = graph->colidx()->data();
            const ptrdiff_t   rows   = graph->n_nodes();
            std::vector<real_t> values((size_t)graph->nnz() * 9, 0);
            SFEM_TEST_ASSERT(op->hessian_bsr(u.data(), rowptr, colidx, values.data()) == SFEM_SUCCESS);
            std::vector<real_t> assembled(ndofs, 0);
            for (ptrdiff_t i = 0; i < rows; ++i)
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k)
                    if (colidx[k] == i)
                        for (int d = 0; d < 3; ++d) assembled[i * 3 + d] = values[(size_t)k * 9 + d * 3 + d];
            for (const Case &c : CASES) {
                op->set_inexact_options(sfem::InexactOptions::from_strings(c.store, c.encoding));
                SFEM_TEST_ASSERT(op->inexact_update(u.data()) == SFEM_SUCCESS);
                std::vector<real_t> diag(ndofs, 0);
                SFEM_TEST_ASSERT(op->inexact_diag(diag.data()) == SFEM_SUCCESS);
                const real_t error = relative_difference(diag, assembled);
                printf("%-14s %-15s %-7s diagonal rel diff %.3e\n", label, c.store, c.encoding, (double)error);
                SFEM_TEST_ASSERT(error < c.tolerance);
            }
        }

        // The same operator by both traversals, and with and without the fold.
        const auto packed = stored_apply(op, sfem::InexactOptions::from_strings("points", "f32", "auto", "auto"), u, h);
        const auto atomic = stored_apply(op, sfem::InexactOptions::from_strings("points", "f32", "auto", "atomic"), u, h);
        SFEM_TEST_ASSERT(relative_difference(atomic, packed) < sfem::test::tol(1e-12, 3e-7));
        const auto unfolded = stored_apply(op, sfem::InexactOptions::from_strings("points", "f64", "off"), u, h);
        const auto folded   = stored_apply(op, sfem::InexactOptions::from_strings("points", "f64", "auto"), u, h);
        SFEM_TEST_ASSERT(relative_difference(folded, unfolded) < sfem::test::tol(1e-12, 4e-7));
        return SFEM_TEST_SUCCESS;
    }

    // The stores of the projected tangent against the projected BSR assembly: f64 to the rounding
    // of the set-up's pull-back, the others to their encoding's.
    const Case PROJECTED_CASES[] = {
            {"points", "f64", sfem::test::tol(1e-10, 2e-6)},
            {"element_matrix", "f64", sfem::test::tol(1e-10, 2e-6)},
            {"points", "f32", 1e-5},
            {"bsr", "f16", 5e-3},
    };

    /// The products and the diagonals of the stores against the exact operator's, without a packed mesh: the traversal
    /// by elements, and on a semi-structured mesh by its macro elements.
    template <size_t N>
    int check_by_elements(const std::shared_ptr<sfem::Mesh> &mesh,
                          const bool                         affine,
                          const std::vector<real_t>         &u,
                          const Case (&cases)[N],
                          const char *const label) {
        auto fs = sfem::FunctionSpace::create(mesh, 3);
        auto op = sfem::create_op(fs, "NeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        if (affine) op->set_option("ASSUME_AFFINE", true);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->inexact_supported());

        const ptrdiff_t           ndofs = fs->n_dofs();
        const std::vector<real_t> h     = pseudo_random(ndofs, 1, 11);
        std::vector<real_t>       exact(ndofs, 0), exact_diag(ndofs, 0);
        SFEM_TEST_ASSERT(op->apply(u.data(), h.data(), exact.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->hessian_diag(u.data(), exact_diag.data()) == SFEM_SUCCESS);
        for (const Case &c : cases) {
            const auto stored = stored_apply(op, sfem::InexactOptions::from_strings(c.store, c.encoding), u, h);
            SFEM_TEST_ASSERT(!stored.empty());
            std::vector<real_t> diag(ndofs, 0);
            SFEM_TEST_ASSERT(op->inexact_diag(diag.data()) == SFEM_SUCCESS);
            const real_t error = relative_difference(stored, exact), diag_error = relative_difference(diag, exact_diag);
            printf("%-22s %-15s %-7s product %.3e, diagonal %.3e (bound %.0e), %zu bytes\n",
                   label,
                   c.store,
                   c.encoding,
                   (double)error,
                   (double)diag_error,
                   c.tolerance,
                   op->inexact_bytes());
            SFEM_TEST_ASSERT(error < c.tolerance && diag_error < c.tolerance);
        }
        return SFEM_TEST_SUCCESS;
    }

    /// u = (F - I) X, a sheared compression (det F = 0.6) under which the Prony material's tangent
    /// is indefinite, plus a little noise.
    std::vector<real_t> compressed(const std::shared_ptr<sfem::FunctionSpace> &fs) {
        const real_t         F[3][3] = {{0.5, 0.3, 0}, {0, 1.1, 0}, {0, 0, 1.1}};
        auto                 mesh    = fs->mesh();
        const geom_t *const *x       = mesh->points()->data();
        std::vector<real_t>  u       = pseudo_random(fs->n_dofs(), 0.002, 5);
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) u[i * 3 + a] += (F[a][b] - (a == b)) * x[b][i];
        return u;
    }

    /// The assembled tangent at u applied to h.
    std::vector<real_t> bsr_apply(const std::shared_ptr<sfem::Op>           &op,
                                  const std::shared_ptr<sfem::FunctionSpace> &fs,
                                  const std::vector<real_t>                  &u,
                                  const std::vector<real_t>                  &h) {
        auto                graph  = fs->element_node_graph();
        const count_t      *rowptr = graph->rowptr()->data();
        const idx_t        *colidx = graph->colidx()->data();
        std::vector<real_t> values((size_t)graph->nnz() * 9, 0), out(h.size(), 0);
        if (op->hessian_bsr(u.data(), rowptr, colidx, values.data()) != SFEM_SUCCESS) return {};
        for (ptrdiff_t i = 0; i < graph->n_nodes(); ++i)
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k)
                for (int d = 0; d < 3; ++d)
                    for (int e = 0; e < 3; ++e) out[i * 3 + d] += values[(size_t)k * 9 + d * 3 + e] * h[colidx[k] * 3 + e];
        return out;
    }

    int check_projected(const std::shared_ptr<sfem::FunctionSpace> &fs, const char *const label) {
        auto op = sfem::create_op(fs, "MooneyRivlinProny", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->tangent_projection_supported());

        const std::vector<real_t> u     = compressed(fs);
        const std::vector<real_t> h     = pseudo_random(fs->n_dofs(), 1, 11);
        const auto                plain = bsr_apply(op, fs, u, h);
        op->set_tangent_projection(true);
        const auto projected = bsr_apply(op, fs, u, h);
        SFEM_TEST_ASSERT(!plain.empty() && !projected.empty());
        const real_t change = relative_difference(projected, plain);
        printf("%-14s the projection changes the BSR apply by %.3e\n", label, (double)change);
        SFEM_TEST_ASSERT(change > 1e-3);

        for (const Case &c : PROJECTED_CASES) {
            for (const char *fold : {"auto", "off"}) {
                const auto stored = stored_apply(op, sfem::InexactOptions::from_strings(c.store, c.encoding, fold), u, h);
                SFEM_TEST_ASSERT(!stored.empty());
                const real_t error = relative_difference(stored, projected);
                printf("%-14s %-15s %-7s fold %-4s projected rel diff %.3e (bound %.0e)\n",
                       label, c.store, c.encoding, fold, (double)error, c.tolerance);
                SFEM_TEST_ASSERT(error < c.tolerance);
            }
        }

        // Off again, the stores follow.
        op->set_tangent_projection(false);
        const auto back = stored_apply(op, sfem::InexactOptions::from_strings("points", "f64"), u, h);
        SFEM_TEST_ASSERT(!back.empty() && relative_difference(back, plain) < sfem::test::tol(1e-12, 2e-6));
        return SFEM_TEST_SUCCESS;
    }

    // Parallelepipeds, and tetrahedra of them: affine, and of no symmetry.
    std::shared_ptr<sfem::Mesh> sheared(const std::shared_ptr<sfem::Mesh> &mesh) {
        geom_t **const p = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            const geom_t x = p[0][i], y = p[1][i], z = p[2][i];
            p[0][i] = geom_t(1.25) * x + geom_t(0.25) * y;
            p[1][i] = y - geom_t(0.125) * z;
            p[2][i] = geom_t(0.75) * z + geom_t(0.125) * x;
        }
        return mesh;
    }

    std::shared_ptr<sfem::FunctionSpace> space(const std::shared_ptr<sfem::Mesh> &mesh) {
        auto fs = sfem::FunctionSpace::create(mesh, 3);
        if (fs->initialize_packed_mesh() != SFEM_SUCCESS) return nullptr;
        return fs;
    }
}  // namespace

int test_hex8() {
    auto mesh = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 4, 3, 3, 0, 0, 0, 1, 0.8, 0.7);
    return check(space(mesh), "NeoHookeanOgden", "HEX8");
}

int test_tet4() {
    auto mesh = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    // The packed product reads the vertices, the set-up the adjugates, which are in single precision.
    return check(space(mesh), "NeoHookeanOgden", "TET4", 2e-7);
}

int test_tet10() {
    auto mesh = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
    return check(space(smesh::promote_to(smesh::TET10, mesh)), "NeoHookeanOgden", "TET10");
}

int test_proteus_hex27() {
    auto mesh = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
    auto fs   = space(smesh::to_semistructured(2, mesh, true, false));
    SFEM_TEST_ASSERT(fs != nullptr);
    fs->set_semi_structured_basis(sfem::FunctionSpace::SemiStructuredBasis::HIGH_ORDER);
    return check(fs, "NeoHookeanOgden", "PROTEUS_HEX27");
}

// Curved cells: every node moved by a smooth field, so the Jacobian varies within each element.
// The tangent is pulled back per point, so the stored apply stays the exact one.
void warp(const std::shared_ptr<sfem::Mesh> &mesh) {
    geom_t **const  x = mesh->points()->data();
    const ptrdiff_t n = mesh->n_nodes();
    for (ptrdiff_t i = 0; i < n; ++i) {
        const geom_t a = x[0][i], b = x[1][i], c = x[2][i];
        x[0][i] += geom_t(0.04) * std::sin(geom_t(3) * b + c);
        x[1][i] += geom_t(0.04) * std::sin(geom_t(2) * c + a);
        x[2][i] += geom_t(0.04) * std::sin(geom_t(3) * a + b);
    }
}

int test_curved_hex8() {
    auto mesh = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    warp(mesh);
    return check(space(mesh), "NeoHookeanOgden", "curved HEX8");
}

int test_curved_tet10() {
    auto mesh = smesh::promote_to(smesh::TET10, sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1));
    warp(mesh);
    return check(space(mesh), "NeoHookeanOgden", "curved TET10");
}

int test_linear_elasticity() {
    auto mesh = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    return check(space(mesh), "LinearElasticity", "HEX8 linear");
}

// The Prony material's stored tangent on TET10, its history at the 11 points of its rule.
int test_tet10_prony() {
    auto mesh = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
    return check(space(smesh::promote_to(smesh::TET10, mesh)), "MooneyRivlinProny", "TET10 Prony");
}

// The projected tangent (tangent_projection) in every store, on the affine, isoparametric and folded
// point stores.
int test_projected_prony() {
    auto tet4 = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
    SFEM_TEST_ASSERT(check_projected(space(tet4), "TET4 projected") == SFEM_TEST_SUCCESS);
    auto tet10 = smesh::promote_to(smesh::TET10, sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1));
    SFEM_TEST_ASSERT(check_projected(space(tet10), "TET10 projected") == SFEM_TEST_SUCCESS);
    auto hex8 = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    return check_projected(space(hex8), "HEX8 projected");
}

// The stores of every point on semi-structured meshes, affine and curved: one per micro element.
int test_semi_structured() {
    const auto self = sfem::Communicator::self();
    for (const int level : {2, 3}) {
        for (const bool hex : {true, false}) {
            const auto coarse = hex ? sfem::Mesh::create_hex8_cube(self, 3, 2, 2, 0, 0, 0, 1, 1, 1)
                                    : sfem::Mesh::create_tet4_cube(self, 2, 2, 2, 0, 0, 0, 1, 1, 1);
            for (const bool curved : {false, true}) {
                const auto mesh = smesh::to_semistructured(level, sheared(coarse), true, false);
                if (curved) warp(mesh);
                const std::string label = std::string(hex ? "HEX8" : "TET4") + " level " + std::to_string(level) + (curved ? " curved" : "");
                SFEM_TEST_ASSERT(check_by_elements(mesh, !curved, pseudo_random(mesh->n_nodes() * 3, 0.02, 7), CASES, label.c_str()) ==
                                 SFEM_TEST_SUCCESS);
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// `auto` takes the format tabled for the element and the execution space; anything else is kept.
int test_auto() {
    using O        = sfem::InexactOptions;
    const auto a   = O::from_strings("auto", "auto");
    const auto has = [](const O &o, const char *const store, const char *const encoding) {
        const auto expected = O::from_strings(store, encoding);
        return o.store == expected.store && o.encoding == expected.encoding;
    };
    const auto host   = smesh::EXECUTION_SPACE_HOST;
    const auto device = smesh::EXECUTION_SPACE_DEVICE;
    SFEM_TEST_ASSERT(has(a.resolve(smesh::TET4, host), "bsr", "f16"));
    SFEM_TEST_ASSERT(has(a.resolve(smesh::TET4, device), "bsr", "f16"));
    SFEM_TEST_ASSERT(has(a.resolve(smesh::TET10, host), "bsr", "f16"));
    SFEM_TEST_ASSERT(has(a.resolve(smesh::TET10, device), "bsr", "i8"));
    SFEM_TEST_ASSERT(has(a.resolve(smesh::HEX8, host), "bsr", "i8"));
    SFEM_TEST_ASSERT(has(a.resolve(smesh::HEX8, device), "bsr", "i8"));
    SFEM_TEST_ASSERT(has(a.resolve(smesh::PROTEUS_HEX27, host), "element_matrix", "f16"));
    SFEM_TEST_ASSERT(has(a.resolve(smesh::HEX27, device), "points", "f16"));
    SFEM_TEST_ASSERT(has(O::from_strings("points", "f64").resolve(smesh::TET4, host), "points", "f64"));
    auto few         = a;
    few.few_products = true;
    SFEM_TEST_ASSERT(has(few.resolve(smesh::TET10, device), "points", "f16"));
    SFEM_TEST_ASSERT(has(few.resolve(smesh::TET10, host), "points", "i8md"));
    SFEM_TEST_ASSERT(has(few.resolve(smesh::HEX8, device), "points", "f16"));
    SFEM_TEST_ASSERT(has(few.resolve(smesh::HEX8, host), "points", "i8md"));
    SFEM_TEST_ASSERT(has(few.resolve(smesh::TET4, device), "bsr", "f16"));
    SFEM_TEST_ASSERT(has(few.resolve(smesh::TET4, host), "bsr", "f16"));

    // Through the function, on a TET10 space: the bsr store, f16.
    auto mesh = smesh::promote_to(smesh::TET10, sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1));
    auto fs   = space(mesh);
    auto f    = sfem::Function::create(fs);
    auto op   = sfem::create_op(fs, "NeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
    f->add_operator(op);
    f->set_inexact_options(a);
    const ptrdiff_t           ndofs = fs->n_dofs();
    const std::vector<real_t> u     = pseudo_random(ndofs, 0.05, 7);
    const std::vector<real_t> h     = pseudo_random(ndofs, 1, 11);
    std::vector<real_t>       exact(ndofs, 0), stored(ndofs, 0);
    SFEM_TEST_ASSERT(op->apply(u.data(), h.data(), exact.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(f->inexact_update(u.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(f->inexact_apply(h.data(), stored.data()) == SFEM_SUCCESS);
    const real_t error = relative_difference(stored, exact);
    printf("auto on TET10 (host): rel diff %.3e\n", (double)error);
    SFEM_TEST_ASSERT(error < 5e-3);
    return SFEM_TEST_SUCCESS;
}

// A follower pressure stores no tangent: the product with the others' stored ones takes its exact
// tangent, at the state of the last inexact_update, and leaves the constrained rows the identity.
int test_follower_pressure() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    auto fs    = space(mesh);
    auto plane = [&](const geom_t at) {
        return sfem::Sideset::create_from_selector(
                mesh, [=](const geom_t x, const geom_t, const geom_t) { return std::fabs(x - at) < 1e-5; });
    };

    for (const char *format : {"INEXACT", "SELL"}) {
        auto f  = sfem::Function::create(fs);
        auto op = sfem::create_op(fs, "NeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        f->add_operator(op);

        sfem::NeumannConditions::Condition pressure;
        pressure.sidesets          = plane(1);
        pressure.value             = 0.1;
        pressure.follower_pressure = true;
        f->add_operator(sfem::NeumannConditions::create(fs, {pressure}));

        sfem::DirichletConditions::Condition fixed;
        fixed.sidesets  = plane(0);
        fixed.component = 1;
        fixed.value     = 0;
        f->add_constraint(sfem::DirichletConditions::create(fs, {fixed}));

        const ptrdiff_t           ndofs = fs->n_dofs();
        const std::vector<real_t> h     = pseudo_random(ndofs, 1, 11);
        auto                      state = sfem::create_host_buffer<real_t>(ndofs);
        // The product goes on from the state it was updated at, whatever becomes of the caller's.
        for (const unsigned seed : {3u, 7u}) {
            const std::vector<real_t> u = pseudo_random(ndofs, 0.05, seed);
            std::copy(u.begin(), u.end(), state->data());
            f->update(state->data());
            auto A = sfem::create_linear_operator(format, f, state, sfem::EXECUTION_SPACE_HOST);
            SFEM_TEST_ASSERT(A != nullptr);
            SFEM_TEST_ASSERT(f->inexact_update(state->data()) == SFEM_SUCCESS);
            std::fill(state->data(), state->data() + ndofs, real_t(0));

            std::vector<real_t> exact(ndofs, 0), stored(ndofs, 0);
            SFEM_TEST_ASSERT(f->apply(u.data(), h.data(), exact.data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(A->apply(h.data(), stored.data()) == SFEM_SUCCESS);
            const real_t error = relative_difference(stored, exact);
            printf("%s with a follower pressure: rel diff %.3e\n", format, (double)error);
            SFEM_TEST_ASSERT(error < 1e-5);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_hex8);
    SFEM_RUN_TEST(test_tet4);
    SFEM_RUN_TEST(test_tet10);
    SFEM_RUN_TEST(test_proteus_hex27);
    SFEM_RUN_TEST(test_curved_hex8);
    SFEM_RUN_TEST(test_curved_tet10);
    SFEM_RUN_TEST(test_linear_elasticity);
    SFEM_RUN_TEST(test_tet10_prony);
    SFEM_RUN_TEST(test_projected_prony);
    SFEM_RUN_TEST(test_semi_structured);
    SFEM_RUN_TEST(test_auto);
    SFEM_RUN_TEST(test_follower_pressure);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
