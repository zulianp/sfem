// BSRTangent against the arrays it assembles: its diagonal, its row-sum bound, its diagonal shift,
// and the operator `sfem::hessian_bsr` returns, which it now builds.

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_elasticity_test_problem.hpp"
#include "sfem_test.hpp"

namespace {
    // A displacement that makes the Neo-Hookean tangent depend on the state.
    void deform(sfem::test::CubeProblem &p) {
        const geom_t *const *const xyz = p.mesh->points()->data();
        real_t *const              x   = p.x->data();
        for (ptrdiff_t i = 0; i < p.mesh->n_nodes(); ++i) {
            x[i * 3 + 0] += real_t(0.05) * xyz[1][i] * xyz[2][i];
            x[i * 3 + 1] += real_t(0.03) * xyz[0][i];
            x[i * 3 + 2] -= real_t(0.02) * xyz[0][i] * xyz[1][i];
        }
        p.f->apply_constraints(x);
    }
}  // namespace

int test_diagonal_and_row_sums() {
    auto p = sfem::test::make_cube_problem("GeneratedNeoHookeanOgden", 3, real_t(0.1));
    deform(p);

    auto tangent = sfem::BSRTangent::create(p.f, sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(tangent->assemble(p.x->data()) == SFEM_SUCCESS);

    const ptrdiff_t      nrows = tangent->block_rows();
    const int            bs    = tangent->block_size();
    const count_t *const rowptr = tangent->rowptr();
    const idx_t *const   colidx = tangent->colidx();
    real_t *const        vals   = static_cast<real_t *>(tangent->values());

    std::vector<real_t> diag(nrows * bs);
    SFEM_TEST_ASSERT(tangent->diagonal(diag.data()) == SFEM_SUCCESS);

    real_t bound = 0;
    for (ptrdiff_t row = 0; row < nrows; ++row) {
        const real_t *const B = sfem::bsr_diagonal_block(row, rowptr, colidx, bs, vals);
        SFEM_TEST_ASSERT(B != nullptr);
        for (int d = 0; d < bs; ++d) {
            SFEM_TEST_ASSERT(diag[row * bs + d] == B[d * bs + d]);

            real_t row_sum = 0;
            for (count_t k = rowptr[row]; k < rowptr[row + 1]; ++k) {
                for (int c = 0; c < bs; ++c) row_sum += std::abs(vals[k * bs * bs + d * bs + c]);
            }
            bound = std::max(bound, row_sum);
        }
    }
    SFEM_TEST_ASSERT(bound > 0);
    SFEM_TEST_ASSERT(std::abs(tangent->max_abs_row_sum() - bound) <= 1e-12 * bound);

    std::vector<real_t> before(diag);
    SFEM_TEST_ASSERT(tangent->shift_diagonal(real_t(0.5), before.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(tangent->diagonal(diag.data()) == SFEM_SUCCESS);
    for (size_t i = 0; i < diag.size(); ++i) {
        SFEM_TEST_ASSERT(std::abs(diag[i] - (before[i] + real_t(0.5) * std::abs(before[i]))) <= 1e-14 * std::abs(before[i]));
    }
    return SFEM_TEST_SUCCESS;
}

// The packed diagonal blocks are those the operator assembles by itself, away from the constrained
// nodes, whose rows the constraints have changed in the tangent.
int test_block_diagonal() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 3, real_t(0.1));

    auto tangent = sfem::BSRTangent::create(p.f, sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(tangent->assemble(p.x->data()) == SFEM_SUCCESS);
    const ptrdiff_t     nrows = tangent->block_rows();
    std::vector<real_t> packed(nrows * 6), expected(nrows * 6, 0), constrained(nrows * 3, 0);
    SFEM_TEST_ASSERT(tangent->block_diagonal_sym(packed.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(p.f->hessian_block_diag_sym(p.x->data(), expected.data()) == SFEM_SUCCESS);
    p.f->set_value_to_constrained_dofs(1, constrained.data());

    real_t scale = 0, coupling = 0, worst = 0;
    int    compared = 0;
    for (ptrdiff_t i = 0; i < nrows; ++i) {
        if (constrained[i * 3] + constrained[i * 3 + 1] + constrained[i * 3 + 2] > 0) continue;
        compared++;
        for (int k = 0; k < 6; ++k) {
            scale = std::max(scale, std::abs(expected[i * 6 + k]));
            worst = std::max(worst, std::abs(packed[i * 6 + k] - expected[i * 6 + k]));
        }
        coupling = std::max({coupling, std::abs(expected[i * 6 + 1]), std::abs(expected[i * 6 + 2]), std::abs(expected[i * 6 + 4])});
    }
    printf("  %d free nodes, worst relative difference %.3g, largest coupling %.3g\n",
           compared, (double)(worst / scale), (double)(coupling / scale));
    SFEM_TEST_ASSERT(compared > 0 && coupling > 1e-3 * scale);
    SFEM_TEST_ASSERT(worst <= sfem::test::tol(1e-12, 4e-7) * scale);
    return SFEM_TEST_SUCCESS;
}

// The operator is K on the free dofs and the identity on the constrained ones, and is the one
// `sfem::hessian_bsr` hands out.
int test_operator() {
    auto p = sfem::test::make_cube_problem("GeneratedNeoHookeanOgden", 3, real_t(0.1));
    deform(p);

    const ptrdiff_t n       = p.fs->n_dofs();
    auto            tangent = sfem::BSRTangent::create(p.f, sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(tangent->assemble(p.x->data()) == SFEM_SUCCESS);
    auto op  = tangent->op();
    auto api = sfem::hessian_bsr(p.f, p.x, sfem::EXECUTION_SPACE_HOST);

    std::vector<real_t> h(n), y(n, 0), z(n, 0), mf(n, 0);
    for (ptrdiff_t i = 0; i < n; ++i) h[i] = std::sin(real_t(0.37) * (i + 1));
    op->apply(h.data(), y.data());
    api->apply(h.data(), z.data());
    // Two assemblies, each summed with atomics in whatever order the threads take: equal to
    // rounding, not bitwise.
    real_t ymax = 0;
    for (ptrdiff_t i = 0; i < n; ++i) ymax = std::max(ymax, std::abs(y[i]));
    for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT(std::abs(y[i] - z[i]) <= 1e-13 * ymax);

    // Against the matrix-free tangent, on the free dofs.
    p.f->update(p.x->data());
    p.f->apply(p.x->data(), h.data(), mf.data());
    std::vector<mask_t> mask(mask_count(n), 0);
    p.f->constraints_mask(mask.data());
    real_t scale = 0, error = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        if (mask_get(i, mask.data())) {
            SFEM_TEST_ASSERT(y[i] == h[i]);
            continue;
        }
        scale = std::max(scale, std::abs(mf[i]));
        error = std::max(error, std::abs(mf[i] - y[i]));
    }
    SFEM_TEST_ASSERT(error <= sfem::test::tol(1e-10, 1e-6) * scale);
    return SFEM_TEST_SUCCESS;
}

// Stored in single precision (storage_bytes 4): assembled so, each entry summed from its element
// matrices in float, so within float's rounding of the real_t tangent's (the Dirichlet rows exact);
// the product, diagonal, bound and shift read the floats into real_t.
int test_single_precision_storage() {
#if SFEM_REAL_T_IS_FLOAT32
    return SFEM_TEST_SUCCESS;
#else
    auto p = sfem::test::make_cube_problem("GeneratedNeoHookeanOgden", 3, real_t(0.1));
    deform(p);

    auto full   = sfem::BSRTangent::create(p.f, sfem::EXECUTION_SPACE_HOST);
    auto single = sfem::BSRTangent::create(p.f, sfem::EXECUTION_SPACE_HOST, 4);
    SFEM_TEST_ASSERT(full->values_type() == smesh::SMESH_FLOAT64 && single->values_type() == smesh::SMESH_FLOAT32);
    SFEM_TEST_ASSERT(full->assemble(p.x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(single->assemble(p.x->data()) == SFEM_SUCCESS);

    const ptrdiff_t      nrows   = full->block_rows();
    const int            bs      = full->block_size();
    const ptrdiff_t      nvalues = full->rowptr()[nrows] * bs * bs;
    const real_t *const  v64     = static_cast<const real_t *>(full->values());
    const float *const   v32     = static_cast<const float *>(single->values());
    const real_t         eps     = std::numeric_limits<float>::epsilon();
    real_t               vmax = 0, verr = 0;
    for (ptrdiff_t k = 0; k < nvalues; ++k) {
        vmax = std::max(vmax, std::abs(v64[k]));
        verr = std::max(verr, std::abs(real_t(v32[k]) - v64[k]));
    }
    printf("  values: |K32 - K64| / |K64| = %.3g (float eps %.3g)\n", (double)(verr / vmax), (double)eps);
    SFEM_TEST_ASSERT(verr > 0 && verr <= 32 * eps * vmax);

    const ptrdiff_t     n = p.fs->n_dofs();
    std::vector<real_t> h(n), y64(n, 0), y32(n, 0);
    for (ptrdiff_t i = 0; i < n; ++i) h[i] = std::sin(real_t(0.37) * (i + 1));
    SFEM_TEST_ASSERT(full->op()->apply(h.data(), y64.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(single->op()->apply(h.data(), y32.data()) == SFEM_SUCCESS);
    std::vector<mask_t> mask(mask_count(n), 0);
    p.f->constraints_mask(mask.data());
    real_t ymax = 0, yerr = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        if (mask_get(i, mask.data())) SFEM_TEST_ASSERT(y32[i] == h[i]);
        ymax = std::max(ymax, std::abs(y64[i]));
        yerr = std::max(yerr, std::abs(y32[i] - y64[i]));
    }
    SFEM_TEST_ASSERT(yerr <= 32 * eps * ymax);

    std::vector<real_t> d64(n), d32(n);
    SFEM_TEST_ASSERT(full->diagonal(d64.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(single->diagonal(d32.data()) == SFEM_SUCCESS);
    real_t dmax = 0;
    for (ptrdiff_t i = 0; i < n; ++i) dmax = std::max(dmax, std::abs(d64[i]));
    for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT(std::abs(d32[i] - d64[i]) <= 32 * eps * dmax);
    SFEM_TEST_ASSERT(std::abs(single->max_abs_row_sum() - full->max_abs_row_sum()) <= 32 * eps * full->max_abs_row_sum());

    SFEM_TEST_ASSERT(single->shift_diagonal(real_t(0.5), d64.data()) == SFEM_SUCCESS);
    std::vector<real_t> shifted(n);
    SFEM_TEST_ASSERT(single->diagonal(shifted.data()) == SFEM_SUCCESS);
    for (ptrdiff_t i = 0; i < n; ++i) {
        SFEM_TEST_ASSERT(std::abs(shifted[i] - (d32[i] + real_t(0.5) * std::abs(d64[i]))) <= 2 * eps * dmax);
    }
    return SFEM_TEST_SUCCESS;
#endif
}

// On a level-2 semi-structured mesh, in both bases. Micro: the generated operator takes each macro
// element as its eight trilinear micro elements, as the hand-written one does, and the two assemble
// the same matrix on the micro-element graph. High-order: the generated element spans the macro
// element and needs every macro node coupled -- on the micro-element graph it lost those couplings
// and the product was 9% off the action.
// The ledger counts the values in their width and the graph once: nnz 3x3 blocks of 8 or 4 bytes,
// the rowptr and the colidx.
int test_accounted_bytes() {
    auto p = sfem::test::make_cube_problem("GeneratedNeoHookeanOgden", 3, real_t(0.1));
    for (const int bytes : {(int)sizeof(real_t), 4}) {
        auto tangent = sfem::BSRTangent::create(p.f, sfem::EXECUTION_SPACE_HOST, bytes);
        SFEM_TEST_ASSERT(tangent->assemble(p.x->data()) == SFEM_SUCCESS);
        sfem::MemoryLedger ledger;
        tangent->account(ledger);
        const ptrdiff_t nrows = tangent->block_rows();
        const ptrdiff_t nnz   = tangent->rowptr()[nrows];
        SFEM_TEST_ASSERT(ledger.host(sfem::MemoryLedger::TANGENT_VALUES) == std::size_t(nnz * 9 * bytes));
        SFEM_TEST_ASSERT(ledger.host(sfem::MemoryLedger::TANGENT_STRUCTURE) ==
                         std::size_t((nrows + 1) * sizeof(count_t) + nnz * sizeof(idx_t)));
        SFEM_TEST_ASSERT(ledger.device(sfem::MemoryLedger::TANGENT_VALUES) == 0);
        // Counted once however often it is named.
        tangent->account(ledger);
        SFEM_TEST_ASSERT(ledger.host(sfem::MemoryLedger::TANGENT_VALUES) == std::size_t(nnz * 9 * bytes));
    }
    return SFEM_TEST_SUCCESS;
}

int test_semi_structured_mesh() {
    auto box  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 1, 0, 0, 0, 1, real_t(0.7), real_t(0.5));
    auto mesh = smesh::to_semistructured(2, box, true, false);

    std::vector<real_t> h;
    auto assemble = [&](const std::shared_ptr<sfem::FunctionSpace> &fs, const char *name, std::vector<real_t> &y) -> int {
        const ptrdiff_t n  = fs->n_dofs();
        auto            op = sfem::create_op(fs, name, sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr && op->initialize() == SFEM_SUCCESS);
        auto f = sfem::Function::create(fs);
        f->add_operator(op);
        auto tangent = sfem::BSRTangent::create(f, sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(tangent->assemble(nullptr) == SFEM_SUCCESS);
        h.resize(n);
        for (ptrdiff_t i = 0; i < n; ++i) h[i] = std::sin(real_t(0.37) * (i + 1));
        y.assign(n, 0);
        std::vector<real_t> mf(n, 0);
        SFEM_TEST_ASSERT(tangent->op()->apply(h.data(), y.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(f->apply(nullptr, h.data(), mf.data()) == SFEM_SUCCESS);
        real_t scale = 0, error = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            scale = std::max(scale, std::abs(mf[i]));
            error = std::max(error, std::abs(mf[i] - y[i]));
        }
        printf("  %s, %s basis: %td nonzero blocks, |K h - J h| / |J h| = %.3g\n",
               name, fs->micro_elements() ? "micro" : "high-order", (ptrdiff_t)fs->element_node_graph()->nnz(),
               (double)(error / scale));
        // The hand-written operator's element Jacobians are single precision (jacobian_t).
        SFEM_TEST_ASSERT(error <= (std::string(name) == "LinearElasticity" ? 1e-6 : sfem::test::tol(1e-12, 1e-6)) * scale);
        return SFEM_TEST_SUCCESS;
    };

    auto micro = sfem::FunctionSpace::create(mesh, 3);
    SFEM_TEST_ASSERT(micro->micro_elements() && micro->element_node_graph() == micro->node_to_node_graph());
    std::vector<real_t> generated, hand;
    SFEM_TEST_ASSERT(assemble(micro, "GeneratedLinearElasticity", generated) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(assemble(micro, "LinearElasticity", hand) == SFEM_TEST_SUCCESS);
    real_t scale = 0, error = 0;
    for (size_t i = 0; i < hand.size(); ++i) {
        scale = std::max(scale, std::abs(hand[i]));
        error = std::max(error, std::abs(hand[i] - generated[i]));
    }
    printf("  micro: generated against hand-written %.3g\n", (double)(error / scale));
    SFEM_TEST_ASSERT(error <= 1e-6 * scale);

    auto high = sfem::FunctionSpace::create(mesh, 3);
    high->set_semi_structured_basis(sfem::FunctionSpace::SemiStructuredBasis::HIGH_ORDER);
    SFEM_TEST_ASSERT(high->node_to_node_graph()->nnz() < high->element_node_graph()->nnz());
    std::vector<real_t> quadratic;
    SFEM_TEST_ASSERT(assemble(high, "GeneratedLinearElasticity", quadratic) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// The micro basis on a distorted mesh, where a macro element is not a parallelepiped and its micro
// elements differ, against the same micro elements as a plain HEX8 mesh: the generated operator,
// and the hand-written one on its isoparametric route. Its default takes one macro Jacobian per
// element (`ASSUME_AFFINE`), exact only on the box above.
int test_semi_structured_mesh_non_affine() {
    auto box = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
    {
        geom_t *const *const xyz = box->points()->data();
        for (ptrdiff_t i = 0; i < box->n_nodes(); ++i) {
            const geom_t x = xyz[0][i], y = xyz[1][i], z = xyz[2][i];
            xyz[0][i] += geom_t(0.15) * y * z;
            xyz[1][i] += geom_t(0.1) * x * x;
            xyz[2][i] -= geom_t(0.12) * x * y;
        }
    }
    auto ss = smesh::to_semistructured(2, box, true, false);
    // Written out and read back as HEX8, with the same node numbering.
    SFEM_TEST_ASSERT(smesh::semistructured_export_as_standard(ss, smesh::Path("bsr_tangent_non_affine_hex8")) == SFEM_SUCCESS);
    auto hex8 = sfem::Mesh::create_from_file(sfem::Communicator::self(), smesh::Path("bsr_tangent_non_affine_hex8"));
    SFEM_TEST_ASSERT(hex8 && hex8->n_nodes() == ss->n_nodes());

    auto            fs      = sfem::FunctionSpace::create(ss, 3);
    auto            fs_hex8 = sfem::FunctionSpace::create(hex8, 3);
    const ptrdiff_t n       = fs->n_dofs();

    std::vector<real_t> h(n);
    for (ptrdiff_t i = 0; i < n; ++i) h[i] = std::sin(real_t(0.37) * (i + 1));
    std::vector<real_t> blocks, diagonal;
    auto action = [&](const std::shared_ptr<sfem::FunctionSpace> &space, const char *name, std::vector<real_t> &y) -> int {
        auto op = sfem::create_op(space, name, sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        // The hand-written operator on its isoparametric route, set before initialize, which builds
        // the per-element Jacobians only for the affine one.
        op->set_option("ASSUME_AFFINE", false);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        y.assign(n, 0);
        SFEM_TEST_ASSERT(op->apply(nullptr, h.data(), y.data()) == SFEM_SUCCESS);
        // And its diagonal blocks, packed 00 01 02 11 12 22 per node, and its diagonal.
        blocks.assign(n / 3 * 6, 0);
        SFEM_TEST_ASSERT(op->hessian_block_diag_sym(nullptr, blocks.data()) == SFEM_SUCCESS);
        diagonal.assign(n, 0);
        if (std::string(name) == "LinearElasticity") {
            SFEM_TEST_ASSERT(op->hessian_diag(nullptr, diagonal.data()) == SFEM_SUCCESS);
        }
        return SFEM_TEST_SUCCESS;
    };
    std::vector<real_t> micro, hand_micro, generated_hex8, hand_hex8;
    SFEM_TEST_ASSERT(action(fs, "GeneratedLinearElasticity", micro) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(action(fs, "LinearElasticity", hand_micro) == SFEM_TEST_SUCCESS);
    const std::vector<real_t> hand_micro_blocks = blocks, hand_micro_diagonal = diagonal;
    SFEM_TEST_ASSERT(action(fs_hex8, "GeneratedLinearElasticity", generated_hex8) == SFEM_TEST_SUCCESS);
    const std::vector<real_t> reference_blocks = blocks;
    SFEM_TEST_ASSERT(action(fs_hex8, "LinearElasticity", hand_hex8) == SFEM_TEST_SUCCESS);
    const std::vector<real_t> &hand_hex8_blocks = blocks, &hand_hex8_diagonal = diagonal;

    real_t block_scale = 0, e_blocks = 0, e_diagonal = 0, e_hex8_blocks = 0, e_hex8_diagonal = 0;
    for (ptrdiff_t i = 0; i < n / 3; ++i) {
        for (int k = 0; k < 6; ++k) {
            block_scale = std::max(block_scale, std::abs(reference_blocks[i * 6 + k]));
            e_blocks    = std::max(e_blocks, std::abs(hand_micro_blocks[i * 6 + k] - reference_blocks[i * 6 + k]));
            e_hex8_blocks = std::max(e_hex8_blocks, std::abs(hand_hex8_blocks[i * 6 + k] - reference_blocks[i * 6 + k]));
        }
        const int packed_diagonal[3] = {0, 3, 5};
        for (int d = 0; d < 3; ++d) {
            const real_t reference = reference_blocks[i * 6 + packed_diagonal[d]];
            e_diagonal             = std::max(e_diagonal, std::abs(hand_micro_diagonal[i * 3 + d] - reference));
            e_hex8_diagonal        = std::max(e_hex8_diagonal, std::abs(hand_hex8_diagonal[i * 3 + d] - reference));
        }
    }
    printf("  distorted: hand-written micro diagonal blocks against generated HEX8 %.3g, diagonal %.3g\n",
           (double)(e_blocks / block_scale), (double)(e_diagonal / block_scale));
    printf("  distorted: hand-written HEX8 diagonal blocks against generated HEX8 %.3g, diagonal %.3g\n",
           (double)(e_hex8_blocks / block_scale),
           (double)(e_hex8_diagonal / block_scale));
    SFEM_TEST_ASSERT(e_hex8_blocks <= 1e-6 * block_scale);
    SFEM_TEST_ASSERT(e_hex8_diagonal <= 1e-6 * block_scale);
    SFEM_TEST_ASSERT(e_blocks <= 1e-6 * block_scale);
    SFEM_TEST_ASSERT(e_diagonal <= 1e-6 * block_scale);

    real_t scale = 0, e_micro = 0, e_hand_micro = 0, e_hand = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        scale        = std::max(scale, std::abs(generated_hex8[i]));
        e_micro      = std::max(e_micro, std::abs(micro[i] - generated_hex8[i]));
        e_hand_micro = std::max(e_hand_micro, std::abs(hand_micro[i] - generated_hex8[i]));
        e_hand       = std::max(e_hand, std::abs(hand_hex8[i] - generated_hex8[i]));
    }
    printf("  distorted, %td dofs, against generated HEX8: generated micro %.3g, hand-written micro %.3g, "
           "hand-written HEX8 %.3g\n",
           n, (double)(e_micro / scale), (double)(e_hand_micro / scale), (double)(e_hand / scale));
    SFEM_TEST_ASSERT(e_micro <= sfem::test::tol(1e-12, 4e-7) * scale);
    SFEM_TEST_ASSERT(e_hand_micro <= 1e-6 * scale);
    SFEM_TEST_ASSERT(e_hand <= 1e-6 * scale);

    // Its matrices take one Jacobian per element, which is another operator: refused.
    for (const auto &space : {fs, fs_hex8}) {
        auto op = sfem::create_op(space, "LinearElasticity", sfem::EXECUTION_SPACE_HOST);
        op->set_option("ASSUME_AFFINE", false);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        auto                graph = space->node_to_node_graph();
        std::vector<real_t> values(graph->nnz() * 9, 0);
        SFEM_TEST_ASSERT(op->hessian_bsr(nullptr, graph->rowptr()->data(), graph->colidx()->data(), values.data()) !=
                         SFEM_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

// A format a vector problem does not have gives no operator; it once gave another format.
int test_unavailable_formats() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 2, real_t(0));
    for (const char *format : {"BSR_SYM", "CRS_SYM", "bsr"}) {
        SFEM_TEST_ASSERT(!sfem::create_linear_operator(format, p.f, nullptr, sfem::EXECUTION_SPACE_HOST));
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_diagonal_and_row_sums);
    SFEM_RUN_TEST(test_block_diagonal);
    SFEM_RUN_TEST(test_operator);
    SFEM_RUN_TEST(test_single_precision_storage);
    SFEM_RUN_TEST(test_accounted_bytes);
    SFEM_RUN_TEST(test_semi_structured_mesh);
    SFEM_RUN_TEST(test_semi_structured_mesh_non_affine);
    SFEM_RUN_TEST(test_unavailable_formats);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
