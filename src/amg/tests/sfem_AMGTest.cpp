// Algebraic multigrid: the aggregates, the coarse spaces and the cycle by what they must satisfy, then as
// CG's preconditioner: the solution of CG with (block) Jacobi, in a number of iterations that does not
// grow with the mesh. SFEM_EXECUTION_SPACE=device runs the cycle on the device.

#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_aggregation.hpp"
#include "sfem_amg_codes.hpp"
#include "sfem_amg_steps.hpp"
#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_cuda.hpp"
#include "sfem_amg_steps_cuda.hpp"
#endif
#include "sfem_amg.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "sfem_corner_transfer.hpp"
#include "sfem_mask.hpp"
#include "sfem_team.h"
#include "sfem_test.hpp"
#include "smesh_env.hpp"

using namespace sfem;

namespace {
    void set_threads(const int threads) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        SFEM_UNUSED(threads);
    }

    ExecutionSpace execution_space() {
        return execution_space_from_string(smesh::Env::read_string("SFEM_EXECUTION_SPACE", "host"));
    }

    SharedBuffer<real_t> to_space(const SharedBuffer<real_t> &host, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) return smesh::to_device(host);
#endif
        SFEM_UNUSED(es);
        return host;
    }

    template <typename T>
    SharedBuffer<T> on_host(const SharedBuffer<T> &buffer) {
#ifdef SFEM_ENABLE_CUDA
        return smesh::to_host(buffer);
#else
        return buffer;
#endif
    }

    struct Problem {
        std::shared_ptr<Function>         f;
        std::shared_ptr<Operator<real_t>> A;
        SharedBuffer<real_t>              b;  // zero at the constrained dofs
        SharedBuffer<real_t>              x;  // the state the Hessian is taken at
        ptrdiff_t                         n;
    };

    struct Case {
        std::string     op;
        smesh::ElemType element;
        int             components;
        geom_t          stretch;     // the last coordinate
        int             length{1};  // of a box, along x, its elements as in a cube
        int             level{1};   // of a semi-structured mesh, its elements with a lattice of nodes
    };

    std::shared_ptr<FunctionSpace> space_of(const Case &c, const int n) {
        const bool high_order = c.element == smesh::PROTEUS_HEX27;
        const bool promoted   = c.element == smesh::TRI6 || c.element == smesh::QUAD9 || c.element == smesh::HEX27;
        const auto element    = high_order ? smesh::HEX8 : promoted ? smesh::elem_lower_order(c.element) : c.element;
        const auto world      = Communicator::world();

        std::shared_ptr<Mesh> mesh;
        switch (element) {
            case smesh::TRI3:
                mesh = Mesh::create_tri3_square(world, n, n, 0, 0, 1, c.stretch);
                break;
            case smesh::QUAD4:
                mesh = Mesh::create_quad4_square(world, n, n, 0, 0, 1, c.stretch);
                break;
            default:
                mesh = Mesh::create_cube(world, element, n * c.length, n, n, 0, 0, 0, c.length, 1, c.stretch);
                break;
        }
        if (promoted) mesh = smesh::promote_to(c.element, mesh);
        if (high_order) mesh = smesh::to_semistructured(2, mesh, true, false);
        if (c.level > 1) mesh = smesh::to_semistructured(c.level, mesh, true, false);
        auto fs = FunctionSpace::create(mesh, c.components);
        if (high_order) fs->set_semi_structured_basis(FunctionSpace::SemiStructuredBasis::HIGH_ORDER);
        return fs;
    }

    Problem problem(const Case &c, const int n, const ExecutionSpace es, const bool held = true) {
        auto fs = space_of(c, n);
        auto left =
                Sideset::create_from_selector(fs->mesh(), [](const geom_t x, const geom_t, const geom_t) { return x < 1e-5; });
        std::vector<DirichletConditions::Condition> conditions;
        for (int d = 0; d < c.components; ++d) conditions.push_back({.sidesets = left, .value = 0, .component = d});

        Problem p;
        p.f     = Function::create(fs);
        auto op = create_op(fs, c.op, es);
        op->initialize();
        p.f->add_operator(op);
        if (held) p.f->add_constraint(create_dirichlet_conditions(fs, conditions, es));
        p.n = fs->n_dofs();

        // Smooth displacements of a few percent.
        auto x      = create_host_buffer<real_t>(p.n);
        auto points = fs->points()->data();
        for (ptrdiff_t i = 0; i < p.n; ++i) {
            const ptrdiff_t node = i / c.components;
            x->data()[i]         = real_t(0.05) * points[0][node] * std::sin(2 * points[1][node] + real_t(i % c.components));
        }
        p.x = to_space(x, es);
        p.A = create_linear_operator(op_type::MATRIX_FREE, p.f, p.x, es);

        auto b = create_host_buffer<real_t>(p.n);
        for (ptrdiff_t i = 0; i < p.n; ++i) b->data()[i] = 1 + real_t(0.5) * std::sin(real_t(0.01) * i);
        p.b = to_space(b, es);
        p.f->apply_zero_constraints(p.b->data());
        return p;
    }

    std::shared_ptr<Operator<real_t>> jacobi(const Problem &p, const ExecutionSpace es) {
        if (p.f->space()->block_size() < 3) {
            auto d = create_buffer<real_t>(p.n, es);
            p.f->hessian_diag(p.x->data(), d->data());
            p.f->set_value_to_constrained_dofs(1, d->data());
            return create_inverse_diagonal_scaling(d, es);
        }
        auto d    = create_buffer<real_t>(p.n / 3 * 6, es);
        auto mask = create_buffer<mask_t>(mask_count(p.n), es);
        p.f->hessian_block_diag_sym(p.x->data(), d->data());
        p.f->constraints_mask(mask->data());
        auto M = create_shiftable_block_sym_jacobi(3, d, mask, es);
        M->set_relaxation_parameter(1);
        return M;
    }

    /// The iterations of CG with M, or -1; its solution in `out`.
    int solve(const Problem &p, const std::shared_ptr<Operator<real_t>> &M, const ExecutionSpace es, SharedBuffer<real_t> &out) {
        auto cg = create_cg<real_t>(p.A, es);
        cg->set_preconditioner_op(M);
        cg->verbose = false;
        cg->set_rtol(by_precision<real_t>(1e-10, 1e-5));
        cg->set_atol(0);
        cg->set_max_it(20000);
        out = create_buffer<real_t>(p.n, es);
        return cg->apply(p.b->data(), out->data()) == SFEM_SUCCESS ? cg->iterations() : -1;
    }

    double relative_difference(const SharedBuffer<real_t> &x, const SharedBuffer<real_t> &y, const ExecutionSpace es) {
        auto         blas = sfem::blas<real_t>(es);
        const double norm = blas->norm2(y->size(), y->data());
        blas->axpby(x->size(), -1, y->data(), 1, x->data());
        return blas->norm2(x->size(), x->data()) / norm;
    }

    /// The hierarchy of the Hessian of an operator nothing holds, the diagonal blocks as they are.
    std::shared_ptr<AMGMatrix> assembled(const Problem &p) {
        const auto fs     = p.f->space();
        const int  bs     = fs->block_size();
        const auto graph  = fs->element_node_graph();
        auto       wide   = create_host_buffer<real_t>(graph->nnz() * bs * bs);
        auto       values = create_host_buffer<float>(graph->nnz() * bs * bs);
        if (p.f->hessian_bsr(p.x->data(), graph->rowptr()->data(), graph->colidx()->data(), wide->data()) != SFEM_SUCCESS) return nullptr;
        for (size_t k = 0; k < values->size(); ++k) values->data()[k] = float(wide->data()[k]);
        const ptrdiff_t n = p.n / bs;
        return h_bsr_spmv<count_t, idx_t, float, real_t>(n, n, bs, bs, graph->rowptr(), graph->colidx(), values, real_t(1));
    }

    NearNullSpace modes_of(const Problem &p) { return near_null_space(p.f->space()->block_size(), p.f->space()->points()); }

#ifdef SFEM_ENABLE_CUDA
    std::shared_ptr<AMGMatrix> on_device(const AMGMatrix &A) {
        return d_amg_matrix(A.row_ptr->size() - 1,
                            A.block_cols_,
                            A.row_block_size(),
                            A.col_block_size(),
                            smesh::to_device(A.row_ptr),
                            smesh::to_device(A.col_idx),
                            smesh::to_device(A.values));
    }
#endif

    template <typename T>
    bool same(const SharedBuffer<T> &x, const SharedBuffer<T> &y) {
        const auto a = on_host(x), b = on_host(y);
        return a->size() == b->size() && std::equal(a->data(), a->data() + a->size(), b->data());
    }

    /// The largest difference over the largest entry; infinite for different sizes.
    template <typename T>
    double difference(const SharedBuffer<T> &x, const SharedBuffer<T> &y) {
        const auto a = on_host(x), b = on_host(y);
        if (a->size() != b->size()) return INFINITY;
        double largest = 0, most = 0;
        for (size_t i = 0; i < a->size(); ++i) {
            largest = std::max(largest, double(std::abs(a->data()[i])));
            most    = std::max(most, std::abs(double(a->data()[i]) - b->data()[i]));
        }
        return most / largest;
    }

    bool same_pattern(const AMGMatrix &A, const AMGMatrix &B) {
        return A.block_cols_ == B.block_cols_ && same(A.row_ptr, B.row_ptr) && same(A.col_idx, B.col_idx);
    }

}  // namespace

// Every node with a strong connection is in one aggregate, an aggregate is connected, and neither depends
// on the number of threads.
int test_aggregates() {
    auto            mesh   = Mesh::create_cube(Communicator::world(), smesh::TET4, 13, 11, 9, 0, 0, 0, 1, 1, 1);
    auto            graph  = FunctionSpace::create(mesh, 1)->element_node_graph();
    const ptrdiff_t n      = mesh->n_nodes();
    const count_t  *rowptr = graph->rowptr()->data();
    const idx_t    *colidx = graph->colidx()->data();
    // Symmetric couplings of all sizes, and node 7 without any.
    auto coupling = create_host_buffer<float>(graph->nnz());
    for (ptrdiff_t i = 0; i < n; ++i) {
        for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
            const uint64_t a = std::min(ptrdiff_t(colidx[k]), i), b = std::max(ptrdiff_t(colidx[k]), i);
            coupling->data()[k] = a == 7 || b == 7 ? 0.f : float((a * 7919 + b * 104729) % 1000) / 1000;
        }
    }
    const int                threads = sfem_team_max_threads();
    std::vector<idx_t>       first;
    for (const int t : {1, 3, threads}) {
        set_threads(t);
        const auto   strong     = strong_graph(n, rowptr, colidx, coupling->data(), 0.5f);
        const auto   aggregates = aggregate(n, strong);
        const idx_t *of         = aggregates.of_node->data();
        if (first.empty()) first.assign(of, of + n);
        SFEM_TEST_ASSERT(std::equal(of, of + n, first.begin()));
        if (t != 1) continue;

        std::vector<std::vector<idx_t>> members(aggregates.count);
        for (ptrdiff_t i = 0; i < n; ++i) {
            const bool alone = strong.rowptr->data()[i + 1] == strong.rowptr->data()[i];
            SFEM_TEST_ASSERT(alone == (of[i] == SFEM_IDX_INVALID));
            if (alone) continue;
            SFEM_TEST_ASSERT(of[i] >= 0 && of[i] < aggregates.count);
            members[of[i]].push_back(idx_t(i));
        }
        SFEM_TEST_ASSERT(of[7] == SFEM_IDX_INVALID);
        for (const auto &nodes : members) {
            SFEM_TEST_ASSERT(!nodes.empty());
            std::set<idx_t>    reached{nodes.front()};
            std::vector<idx_t> next{nodes.front()};
            while (!next.empty()) {
                const idx_t i = next.back();
                next.pop_back();
                for (count_t k = strong.rowptr->data()[i]; k < strong.rowptr->data()[i + 1]; ++k) {
                    const idx_t j = strong.colidx->data()[k];
                    if (of[j] == of[i] && reached.insert(j).second) next.push_back(j);
                }
            }
            SFEM_TEST_ASSERT(reached.size() == nodes.size());
        }
        printf("  %td nodes in %td aggregates\n", n, aggregates.count);
        SFEM_TEST_ASSERT(aggregates.count * 4 < n);
    }
    set_threads(threads);
    return SFEM_TEST_SUCCESS;
}

// The levels are the same, to the last digit, for any number of threads.
int test_levels_for_any_threads() {
    const int threads = sfem_team_max_threads();
    for (const auto &c : {Case{"Laplace", smesh::HEX8, 1, 0.1}, Case{"LinearElasticity", smesh::TET4, 3, 1}}) {
        const auto   p = problem(c, 14, EXECUTION_SPACE_HOST);
        const auto   A = assembled(p);
        AMGHierarchy first;
        for (const int t : {threads, 1, 3}) {
            set_threads(t);
            auto h = smoothed_aggregation(A, modes_of(p), {});
            set_threads(threads);
            if (first.levels.empty()) {
                first = std::move(h);
                SFEM_TEST_ASSERT(first.levels.size() >= 2);
                continue;
            }
            SFEM_TEST_ASSERT(h.levels.size() == first.levels.size());
            for (size_t l = 0; l < h.levels.size(); ++l) {
                const auto &a = h.levels[l], &b = first.levels[l];
                SFEM_TEST_ASSERT(a.lambda == b.lambda);
                SFEM_TEST_ASSERT(same_pattern(*a.A, *b.A) && same(a.A->values, b.A->values));
                if (l + 1 == h.levels.size()) break;
                SFEM_TEST_ASSERT(same_pattern(*a.prolongation, *b.prolongation));
                SFEM_TEST_ASSERT(same(a.prolongation->values, b.prolongation->values));
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The coarse space holds the constant (the rigid body modes): the coarse matrix of a body nothing holds has
// no more and no fewer free modes than the body, which its inverse leaves out. And each coarse matrix is
// R A P, R the transpose of P.
int test_coarse_spaces() {
    if (execution_space() != EXECUTION_SPACE_HOST) return SFEM_TEST_SKIPPED;
    for (const auto &c : {Case{"Laplace", smesh::HEX8, 1, 1},
                          Case{"Laplace", smesh::HEX8, 1, 0.1},
                          Case{"Laplace", smesh::TET4, 1, 1},
                          Case{"LinearElasticity", smesh::HEX8, 3, 1},
                          Case{"LinearElasticity", smesh::TET4, 3, 0.2},
                          Case{"LinearElasticity", smesh::TRI3, 2, 1}}) {
        const auto p       = problem(c, c.element == smesh::TRI3 ? 24 : 10, EXECUTION_SPACE_HOST, false);
        auto       A       = assembled(p);
        const int  n_modes = c.components == 1 ? 1 : 3 * (c.components - 1);
        SFEM_TEST_ASSERT(A != nullptr);
        AMGOptions options;
        options.max_levels = 2;
        const auto h       = smoothed_aggregation(A, modes_of(p), options);
        SFEM_TEST_ASSERT(h.levels.size() == 2 && h.coarsest_inverse);

        const auto     &fine = h.levels[0], &coarse = h.levels[1];
        const ptrdiff_t nc   = coarse.A->rows();
        printf("  %s %s, stretch %g: %td -> %td dofs\n", c.op.c_str(), type_to_string(c.element), double(c.stretch), p.n, nc);

        auto x = create_host_buffer<real_t>(nc), y = create_host_buffer<real_t>(nc), z = create_host_buffer<real_t>(nc);
        auto Px = create_host_buffer<real_t>(p.n), APx = create_host_buffer<real_t>(p.n);
        // Each entry of P once, in the row of its column, its rows ascending.
        const AMGMatrix     &P   = *fine.prolongation;
        const auto          &R   = fine.restriction;
        const count_t *const row = R.row_ptr->data();
        const ptrdiff_t      nnz = P.col_idx->size();
        SFEM_TEST_ASSERT(ptrdiff_t(R.row_ptr->size()) == nc / n_modes + 1 && row[nc / n_modes] == nnz && ptrdiff_t(R.entry->size()) == nnz);
        std::vector<bool> seen(nnz, false);
        for (ptrdiff_t c = 0; c < nc / n_modes; ++c) {
            for (count_t k = row[c]; k < row[c + 1]; ++k) {
                const count_t e = R.entry->data()[k];
                const idx_t   i = R.row->data()[k];
                SFEM_TEST_ASSERT(!seen[e] && P.col_idx->data()[e] == c);
                SFEM_TEST_ASSERT(P.row_ptr->data()[i] <= e && e < P.row_ptr->data()[i + 1]);
                SFEM_TEST_ASSERT(k == row[c] || R.row->data()[k - 1] < i);
                seen[e] = true;
            }
        }
        const auto restrict_to = [&](const real_t *const from, real_t *const to) {
            const int bs = c.components;
            for (ptrdiff_t i = 0; i < p.n / bs; ++i) {
                for (count_t e = P.row_ptr->data()[i]; e < P.row_ptr->data()[i + 1]; ++e) {
                    for (int d = 0; d < bs * n_modes; ++d) {
                        to[ptrdiff_t(P.col_idx->data()[e]) * n_modes + d % n_modes] +=
                                real_t(P.values->data()[ptrdiff_t(e) * bs * n_modes + d]) * from[i * bs + d / n_modes];
                    }
                }
            }
        };
        // Not the coarse dofs that no mode of their aggregate reaches: an empty column of the prolongation, a 1
        // on the coarse diagonal.
        auto empty = create_host_buffer<real_t>(nc);
        for (ptrdiff_t e = 0; e < nnz * c.components * n_modes; ++e) {
            empty->data()[ptrdiff_t(P.col_idx->data()[e / (c.components * n_modes)]) * n_modes + e % n_modes] += std::abs(P.values->data()[e]);
        }
        for (ptrdiff_t i = 0; i < nc; ++i) x->data()[i] = empty->data()[i] == 0 ? real_t(0) : std::sin(real_t(1.7) * i);
        fine.prolongation->apply(x->data(), Px->data());
        fine.A->apply(Px->data(), APx->data());
        restrict_to(APx->data(), y->data());
        coarse.A->apply(x->data(), z->data());
        // y . w = P x . A P w for R = P^T, with w = x.
        double yx = 0, PAP = 0;
        for (ptrdiff_t i = 0; i < nc; ++i) yx += double(y->data()[i]) * x->data()[i];
        for (ptrdiff_t i = 0; i < p.n; ++i) PAP += double(Px->data()[i]) * APx->data()[i];
        SFEM_TEST_ASSERT(std::abs(yx - PAP) <= sfem::test::tol(1e-6, 1e-4) * std::abs(PAP));
        SFEM_TEST_ASSERT(relative_difference(z, y, EXECUTION_SPACE_HOST) < sfem::test::tol(1e-5, 1e-4));
    }
    return SFEM_TEST_SUCCESS;
}

// The 16-bit blocks of the levels' matrices and prolongations: how far they are from the floats, closer on
// the diagonal, and the products against those of the decoded blocks. The device's codes are the host's.
int test_codes() {
    const auto es = execution_space();
    for (const auto &c : {Case{"LinearElasticity", smesh::TET4, 3, 0.2}, Case{"LinearElasticity", smesh::TRI3, 2, 1}}) {
        const auto p = problem(c, c.components == 2 ? 60 : 12, EXECUTION_SPACE_HOST, false);
        const auto h = smoothed_aggregation(assembled(p), modes_of(p), {});
        SFEM_TEST_ASSERT(h.levels.size() > 2);
        // Blocks without a value, too small for a code, and large.
        float *const odd = h.levels[0].A->values->data();
        const int    bb  = c.components * c.components;
        for (int e = 0; e < bb; ++e) {
            odd[bb + e] = 0;
            odd[2 * bb + e] *= 1e-38f;
            odd[3 * bb + e] *= 1e30f;
        }
        for (size_t l = 0; l < h.levels.size(); ++l) {
            for (const bool square : {true, false}) {
                const auto &level = h.levels[l];
                const auto  A     = square ? level.A : level.prolongation;
                if (!A) continue;
                const int       rb = A->row_block_size(), cb = A->col_block_size(), entries = rb * cb, words = amg_code_words(entries);
                const ptrdiff_t n      = block_rows(*A);
                const auto      codes  = encode(*A, square);
                const auto      decode = [&](const SharedBuffer<int> &from, const ptrdiff_t k, const int e) {
                    const auto *const block = reinterpret_cast<const int16_t *>(&from->data()[k * words]);
                    return block[entries] ? std::ldexp(double(block[e]), block[entries] - 127) : 0.;
                };

                // The products of the decoded blocks, and how large their terms are.
                std::vector<double> Ax(n * rb, 0), Atx(A->cols(), 0), size(n * rb, 0), t_size(A->cols(), 0);
                const auto          x = create_host_buffer<real_t>(A->cols()), z = create_host_buffer<real_t>(A->rows());
                for (ptrdiff_t i = 0; i < A->cols(); ++i) x->data()[i] = std::sin(real_t(1.7) * i);
                for (ptrdiff_t i = 0; i < A->rows(); ++i) z->data()[i] = std::cos(real_t(0.9) * i);
                double most = 0, diagonal = 0;
                for (ptrdiff_t i = 0; i < n; ++i) {
                    for (count_t k = A->row_ptr->data()[i]; k < A->row_ptr->data()[i + 1]; ++k) {
                        const float *const a     = &A->values->data()[ptrdiff_t(k) * entries];
                        const ptrdiff_t    j     = A->col_idx->data()[k];
                        const bool         exact = square && i == j;
                        double             largest = 0;
                        for (int e = 0; e < entries; ++e) largest = std::max(largest, std::abs(double(a[e])));
                        for (int e = 0; e < entries; ++e) {
                            const double value = decode(codes.codes, k, e) + (exact ? decode(codes.rest, i, e) : 0.);
                            const double off   = std::abs(value - a[e]);
                            if (exact) diagonal = std::max(diagonal, off / largest);
                            if (largest > 1e-30) most = std::max(most, off / largest);
                            SFEM_TEST_ASSERT(largest > 1e-30 || off <= largest);
                            const double by_row = value * x->data()[j * cb + e % cb], by_col = value * z->data()[i * rb + e / cb];
                            Ax[i * rb + e / cb] += by_row;
                            size[i * rb + e / cb] += std::abs(by_row);
                            Atx[j * cb + e % cb] += by_col;
                            t_size[j * cb + e % cb] += std::abs(by_col);
                        }
                    }
                }

                auto codes_there = codes;
                auto R           = level.restriction;
#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) {
                    codes_there = encode(*on_device(*A), square);
                    SFEM_TEST_ASSERT(same(codes_there.codes, codes.codes) && (!square || same(codes_there.rest, codes.rest)));
                    if (!square) R = {smesh::to_device(R.row_ptr), smesh::to_device(R.row), smesh::to_device(R.entry)};
                }
#endif
                const auto worst = [&](const std::shared_ptr<Operator<real_t>> &op, const SharedBuffer<real_t> &in, const std::vector<double> &right, const std::vector<double> &terms) {
                    const auto y = create_buffer<real_t>(op->rows(), es);
                    op->apply(to_space(in, es)->data(), y->data());
                    const auto got = on_host(y);
                    double     ret = 0;
                    for (size_t i = 0; i < right.size(); ++i) {
                        ret = std::max(ret, terms[i] > 0 ? std::abs(got->data()[i] - right[i]) / terms[i] : std::abs(double(got->data()[i])));
                    }
                    return ret;
                };
                const double product    = worst(product_op(codes_there), x, Ax, size);
                const double transposed = square ? 0 : worst(transposed_op(codes_there, R), z, Atx, t_size);
                printf("  level %zu, %d x %d: off by %.1e, the diagonal by %.1e, products by %.1e, %.1e\n", l, rb, cb, most, diagonal, product, transposed);
                SFEM_TEST_ASSERT(most <= std::ldexp(1., -15) && diagonal <= std::ldexp(1., -30));
                SFEM_TEST_ASSERT(product <= sfem::test::tol(1e-14, 3e-6) && transposed <= sfem::test::tol(1e-14, 3e-6));
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// From elements of order two to their corners a linear field comes back exactly.
int test_corners_of_a_linear_field() {
    const auto es = execution_space();
    for (const auto element : {smesh::TET10, smesh::HEX27, smesh::PROTEUS_HEX27, smesh::TRI6, smesh::QUAD9}) {
        for (const int bs : {1, 3}) {
            const auto      fs     = space_of({"", element, bs, 1}, 3);
            const ptrdiff_t n      = fs->mesh()->n_nodes();
            const auto      lower  = element == smesh::PROTEUS_HEX27 ? smesh::HEX8 : smesh::elem_lower_order(element);
            const auto      points = fs->points()->data();
            const bool      plane  = fs->mesh()->spatial_dimension() == 2;
            if (plane && bs == 3) continue;
            auto       space = near_null_space(bs, fs->points());
            const auto t     = create_corner_transfer(*fs, create_host_buffer<mask_t>(mask_count(n * bs)), space);
            SFEM_TEST_ASSERT(t && t->n_nodes() == n && t->n_corners() == space_of({"", lower, bs, 1}, 3)->mesh()->n_nodes());

            const auto linear = [&](const ptrdiff_t i, const int d) {
                return real_t(1 + d) + real_t(0.7) * points[0][i] - real_t(1.3) * points[1][i] +
                       (plane ? 0 : real_t(0.4 + d) * points[2][i]);
            };
            auto      x = create_host_buffer<real_t>(t->n_corners() * bs);
            ptrdiff_t k = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                if (t->corners_begin->data()[i + 1] - t->corners_begin->data()[i] != 1) continue;
                for (int d = 0; d < bs; ++d) {
                    x->data()[k * bs + d] = linear(i, d);
                    if (space.points) SFEM_TEST_ASSERT(space.points->data()[d][k] == points[d][i]);
                }
                ++k;
            }
            SFEM_TEST_ASSERT(k == t->n_corners());
            const auto y = create_buffer<real_t>(n * bs, es);
            prolongation_op(to_space(t, es))->apply(to_space(x, es)->data(), y->data());
            const auto h_y  = on_host(y);
            double     most = 0;
            for (ptrdiff_t i = 0; i < n * bs; ++i)
                most = std::max(most, std::abs(double(h_y->data()[i] - linear(i / bs, int(i % bs)))));
            printf("  %s, %td nodes, %td corners, %d components: off by %.1e\n", type_to_string(element), n, k, bs, most);
            SFEM_TEST_ASSERT(most < 1e-6);  // the coordinates are in single precision
        }
    }
    // Linear elements have nothing to step from.
    auto none = near_null_space(1, nullptr);
    SFEM_TEST_ASSERT(
            !create_corner_transfer(*space_of({"", smesh::HEX8, 1, 1}, 3), create_host_buffer<mask_t>(mask_count(64)), none));
    return SFEM_TEST_SUCCESS;
}

// P^T A P formed for four windows of its rows is that formed at once, to the bit.
int test_windows_of_the_product() {
    const auto es = execution_space();
    for (const auto &c : {Case{"Laplace", smesh::HEX8, 1, 1}, Case{"LinearElasticity", smesh::TET4, 3, 0.5}}) {
        const auto p = problem(c, 14, EXECUTION_SPACE_HOST, false);
        std::shared_ptr<AMGMatrix> once;
        for (const bool windows : {false, true}) {
            auto     steps = create_host_steps();
            AMGLevel level;
            level.A    = assembled(p);
            auto modes = modes_of(p);
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                steps   = create_device_steps();
                level.A = on_device(*level.A);
                if (modes.points) modes.points = smesh::to_device(modes.points);
            }
#endif
            if (windows) steps->product_window = 1;
            level.inverse_diagonal = steps->inverse_diagonal_blocks(*level.A);
            level.lambda           = 2;
            const auto graph       = steps->strong_graph(*level.A, 0.1f);
            const auto coarse      = steps->coarsen(level, graph, steps->aggregate(graph), modes, 1.6);
            SFEM_TEST_ASSERT(coarse && coarse->rows() > 24);
            if (windows) SFEM_TEST_ASSERT(same_pattern(*coarse, *once) && same(coarse->values, once->values));
            once = coarse;
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The restriction to the corners is the transpose, the coarse matrix P^T A P on the free dofs and the
// identity on the held ones. On the device what the host has.
int test_corner_transfer() {
    const auto es = execution_space();
    for (const auto &c : {Case{"LinearElasticity", smesh::TET10, 3, 1},
                          Case{"Laplace", smesh::TET10, 1, 0.3},
                          Case{"LinearElasticity", smesh::HEX27, 3, 1},
                          Case{"LinearElasticity", smesh::PROTEUS_HEX27, 3, 0.5},
                          Case{"Laplace", smesh::TRI6, 1, 1},
                          Case{"LinearElasticity", smesh::TRI6, 2, 1}}) {
        const auto      p      = problem(c, 5, EXECUTION_SPACE_HOST);
        const auto      fs     = p.f->space();
        const int       bs     = c.components;
        auto            mask   = create_host_buffer<mask_t>(mask_count(p.n));
        const auto      host_A = assembled(p);
        const ptrdiff_t n      = p.n / bs;
        SFEM_TEST_ASSERT(host_A != nullptr);

        // The side x = 0 held.
        p.f->constraints_mask(mask->data());
        float *const a = host_A->values->data();
        for (ptrdiff_t i = 0; i < n; ++i) {
            for (count_t k = host_A->row_ptr->data()[i]; k < host_A->row_ptr->data()[i + 1]; ++k) {
                const ptrdiff_t j = host_A->col_idx->data()[k];
                for (int e = 0; e < bs * bs; ++e) {
                    const ptrdiff_t row = i * bs + e / bs, col = j * bs + e % bs;
                    if (mask_get(row, mask->data()) || mask_get(col, mask->data())) a[ptrdiff_t(k) * bs * bs + e] = row == col;
                }
            }
        }
        auto            space       = near_null_space(bs, fs->points(), mask);
        const auto      host_t      = create_corner_transfer(*fs, mask, space);
        const ptrdiff_t nc          = host_t->n_corners() * bs;
        const auto      host_coarse = galerkin(*host_t, *host_A);
        const auto      t           = to_space(host_t, es);
        auto            A           = host_A;
        auto            coarse      = host_coarse;
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            A      = on_device(*host_A);
            coarse = galerkin(*t, *A);
            SFEM_TEST_ASSERT(coarse && same_pattern(*coarse, *host_coarse));
            SFEM_TEST_ASSERT(difference(host_coarse->values, coarse->values) < 1e-6);
        }
#endif
        auto h_x = create_host_buffer<real_t>(nc), h_z = create_host_buffer<real_t>(p.n);
        for (ptrdiff_t i = 0; i < nc; ++i) h_x->data()[i] = std::sin(real_t(1.7) * i);
        for (ptrdiff_t i = 0; i < p.n; ++i) h_z->data()[i] = std::cos(real_t(0.9) * i);
        const auto x = to_space(h_x, es), z = to_space(h_z, es);
        const auto P = prolongation_op(t), R = restriction_op(t);
        const auto of   = [&](const ptrdiff_t size) { return create_buffer<real_t>(size, es); };
        auto       blas = sfem::blas<real_t>(es);
        auto       Px = of(p.n), Rz = of(nc), APx = of(p.n), RAPx = of(nc), Ax = of(nc);

        // The held corners are not in the range of the transfers.
        for (ptrdiff_t i = 0; i < nc; ++i) {
            if (mask_get(i, host_t->held_corners->data())) h_x->data()[i] = 0;
        }
        const auto free = to_space(h_x, es);
        P->apply(free->data(), Px->data());
        R->apply(z->data(), Rz->data());
        const double zPx = blas->dot(p.n, z->data(), Px->data()), xRz = blas->dot(nc, free->data(), Rz->data());
        SFEM_TEST_ASSERT(std::abs(zPx - xRz) <
                         sfem::test::tol(1e-12, 1e-5) * blas->norm2(p.n, z->data()) * blas->norm2(p.n, Px->data()));
        A->apply(Px->data(), APx->data());
        R->apply(APx->data(), RAPx->data());
        coarse->apply(free->data(), Ax->data());
        const double in_coarse = relative_difference(Ax, RAPx, es);

        const auto h_Px = on_host(Px), h_Rz = on_host(Rz);
        for (ptrdiff_t i = 0; i < p.n; ++i) SFEM_TEST_ASSERT(!mask_get(i, mask->data()) || h_Px->data()[i] == 0);
        ptrdiff_t held = 0;
        for (ptrdiff_t i = 0; i < nc; ++i) {
            if (!mask_get(i, host_t->held_corners->data())) continue;
            ++held;
            SFEM_TEST_ASSERT(h_Rz->data()[i] == 0);
            const ptrdiff_t row = i / bs;
            for (count_t k = host_coarse->row_ptr->data()[row]; k < host_coarse->row_ptr->data()[row + 1]; ++k) {
                for (int e = 0; e < bs; ++e) {
                    const float entry = host_coarse->values->data()[(ptrdiff_t(k) * bs + i % bs) * bs + e];
                    SFEM_TEST_ASSERT(entry == (ptrdiff_t(host_coarse->col_idx->data()[k]) * bs + e == i ? 1.f : 0.f));
                }
            }
        }
        printf("  %s %s: %td -> %td dofs, %td held, coarse matrix %.1e\n",
               c.op.c_str(),
               type_to_string(c.element),
               p.n,
               nc,
               held,
               in_coarse);
        SFEM_TEST_ASSERT(held > 0);
        SFEM_TEST_ASSERT(in_coarse < sfem::test::tol(1e-6, 1e-5));
    }
    return SFEM_TEST_SUCCESS;
}

// CG needs a symmetric positive definite preconditioner that maps the constrained dofs to themselves.
int test_symmetric_and_positive() {
    const auto es   = execution_space();
    auto       blas = sfem::blas<real_t>(es);
    for (const auto &c : {Case{"Laplace", smesh::TET4, 1, 1}, Case{"LinearElasticity", smesh::HEX8, 3, 1}}) {
        const auto p   = problem(c, 9, es);
        auto       M   = create_amg(p.f, p.x, es);
        auto       h_r = create_host_buffer<real_t>(p.n), h_s = create_host_buffer<real_t>(p.n);
        for (ptrdiff_t i = 0; i < p.n; ++i) {
            h_r->data()[i] = std::sin(real_t(1.3) * i);
            h_s->data()[i] = std::cos(real_t(0.7) * i * i / p.n);
        }
        auto r = to_space(h_r, es), s = to_space(h_s, es);
        p.f->apply_zero_constraints(r->data());
        p.f->apply_zero_constraints(s->data());
        auto Mr = create_buffer<real_t>(p.n, es), Ms = create_buffer<real_t>(p.n, es), again = create_buffer<real_t>(p.n, es);
        SFEM_TEST_ASSERT(M->n_levels() >= 2);
        SFEM_TEST_ASSERT(M->apply(r->data(), Mr->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(M->apply(s->data(), Ms->data()) == SFEM_SUCCESS);
        const double sMr = blas->dot(p.n, s->data(), Mr->data()), rMs = blas->dot(p.n, r->data(), Ms->data());
        const double rMr = blas->dot(p.n, r->data(), Mr->data()), sMs = blas->dot(p.n, s->data(), Ms->data());
        printf("  %s: r.Mr %g, s.Ms %g, s.Mr - r.Ms %.1e\n", c.op.c_str(), rMr, sMs, sMr - rMs);
        SFEM_TEST_ASSERT(rMr > 0 && sMs > 0);
        SFEM_TEST_ASSERT(std::abs(sMr - rMs) < sfem::test::tol(1e-6, 1e-4) * std::sqrt(rMr * sMs));
        // The constrained dofs of a residual are zero, and stay so.
        blas->copy(p.n, Mr->data(), again->data());
        p.f->apply_zero_constraints(again->data());
        SFEM_TEST_ASSERT(relative_difference(again, Mr, es) == 0);
    }
    return SFEM_TEST_SUCCESS;
}

// Two nodes and one edge, eigenvalues 0 and 2: from (1, 0) the second direction is the kernel, without rounding.
int test_eigenvalue_of_singular_matrix() {
    struct Edge {
        double r[2] = {1, 0}, p[2] = {0, 0}, Ap[2] = {0, 0};

        double start() { return r[0] * r[0] + r[1] * r[1]; }
        double direction(const double beta) {
            for (int i = 0; i < 2; ++i) p[i] = r[i] + beta * p[i];
            Ap[0] = p[0] - p[1], Ap[1] = p[1] - p[0];
            return p[0] * Ap[0] + p[1] * Ap[1];
        }
        double residual(const double alpha) {
            for (int i = 0; i < 2; ++i) r[i] -= alpha * Ap[i];
            return start();
        }
    };
    SFEM_TEST_ASSERT(std::abs(largest_eigenvalue(Edge{}) - 2) < 1e-9);
    return SFEM_TEST_SUCCESS;
}

// Of A - s D, D the diagonal blocks of A, the largest eigenvalue is known from that of A: it is found whatever the sign
// of most others, and for -A, which has none above zero, a bound of their size.
int test_eigenvalue_of_indefinite_matrix() {
    std::vector<std::unique_ptr<AMGSteps>> steps;
    steps.push_back(create_host_steps());
#ifdef SFEM_ENABLE_CUDA
    if (execution_space() == EXECUTION_SPACE_DEVICE) steps.push_back(create_device_steps());
#endif
    for (const auto &c : {Case{"Laplace", smesh::HEX8, 1, 1}, Case{"LinearElasticity", smesh::TET4, 3, 1}}) {
        const auto            p      = problem(c, 12, EXECUTION_SPACE_HOST);
        const auto            A      = assembled(p);
        const int             bs     = A->block_size();
        const ptrdiff_t       n      = block_rows(*A);
        const auto            values = A->values;
        const std::vector<float> original(values->data(), values->data() + values->size());
        for (size_t k = 0; k < steps.size(); ++k) {
            SharedBuffer<float> D;
            // With (1 - s) D for D the eigenvalues are (those of A - s) / (1 - s).
            const auto of = [&](const double s, const double sign) {
                for (ptrdiff_t i = 0; i < n; ++i) {
                    for (count_t e = A->row_ptr->data()[i]; e < A->row_ptr->data()[i + 1]; ++e) {
                        const double factor = sign * (A->col_idx->data()[e] == i ? 1 - s : 1);
                        for (ptrdiff_t v = ptrdiff_t(e) * bs * bs; v < (ptrdiff_t(e) + 1) * bs * bs; ++v) {
                            values->data()[v] = float(factor * original[v]);
                        }
                    }
                }
                auto there = A;
#ifdef SFEM_ENABLE_CUDA
                if (k == 1) there = on_device(*A);
#endif
                if (sign > 0) D = steps[k]->inverse_diagonal_blocks(*there);
                return steps[k]->largest_eigenvalue(*there, D);
            };
            const double largest = of(0, 1);
            for (const double s : {0.5, 0.8, 0.95}) {
                const double expected = (largest - s) / (1 - s), found = of(s, 1);
                printf("  %s, D less %g of it: %g, expected %g\n", c.op.c_str(), s, found, expected);
                SFEM_TEST_ASSERT(std::abs(found - expected) < 0.1 * expected);
            }
            of(0, 1);  // D
            const double bound = of(0, -1);
            printf("  %s, -A: %g for eigenvalues down to %g\n", c.op.c_str(), bound, -largest);
            SFEM_TEST_ASSERT(bound > 0.9 * largest && bound < 4 * largest);
            std::copy(original.begin(), original.end(), values->data());
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A tangent far from the solution is indefinite. The cycle is positive definite all the same: what CG has built when
// it meets negative curvature is then a direction of descent.
int test_indefinite_matrix() {
    const auto es   = execution_space();
    auto       blas = sfem::blas<real_t>(es);
    const auto p    = problem({"NeoHookeanOgden", smesh::HEX8, 3, 1}, 12, es);
    // Pressed to a third of its length, and free to buckle.
    const auto points = p.f->space()->points()->data();
    auto       h_x    = create_host_buffer<real_t>(p.n);
    for (ptrdiff_t i = 0; i < p.n / 3; ++i) h_x->data()[i * 3] = real_t(-2. / 3) * points[0][i];
    const auto x = to_space(h_x, es);

    auto cg     = create_cg<real_t>(create_linear_operator(op_type::MATRIX_FREE, p.f, x, es), es);
    cg->verbose = false;
    cg->set_max_it(400);
    cg->set_rtol(1e-6);
    cg->set_stop_on_negative_curvature(true);
    auto y = create_buffer<real_t>(p.n, es);
    cg->apply(p.b->data(), y->data());
    SFEM_TEST_ASSERT(cg->negative_curvature());

    const auto M        = create_amg(p.f, x, es);
    double     smallest = 1, asymmetry = 0;
    for (int k = 1; k <= 12; ++k) {
        auto h_r = create_host_buffer<real_t>(p.n), h_s = create_host_buffer<real_t>(p.n);
        for (ptrdiff_t i = 0; i < p.n; ++i) {
            h_r->data()[i] = std::sin(real_t(0.37) * k * k * i);
            h_s->data()[i] = std::cos(real_t(0.11) * k * i);
        }
        auto r = to_space(h_r, es), s = to_space(h_s, es);
        p.f->apply_zero_constraints(r->data());
        p.f->apply_zero_constraints(s->data());
        auto Mr = create_buffer<real_t>(p.n, es), Ms = create_buffer<real_t>(p.n, es);
        SFEM_TEST_ASSERT(M->apply(r->data(), Mr->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(M->apply(s->data(), Ms->data()) == SFEM_SUCCESS);
        const double rMr = blas->dot(p.n, r->data(), Mr->data()), sMs = blas->dot(p.n, s->data(), Ms->data());
        const double sMr = blas->dot(p.n, s->data(), Mr->data()), rMs = blas->dot(p.n, r->data(), Ms->data());
        for (const auto &[product, v, Mv] : {std::make_tuple(rMr, r, Mr), std::make_tuple(sMs, s, Ms)}) {
            smallest = std::min(smallest, product / (blas->norm2(p.n, v->data()) * blas->norm2(p.n, Mv->data())));
        }
        asymmetry = std::max(asymmetry, std::abs(sMr - rMs) / std::sqrt(std::abs(rMr * sMs)));
        SFEM_TEST_ASSERT(rMr > 0 && sMs > 0);
    }
    printf("  the smallest cosine between r and M r is %.2e, the largest asymmetry %.1e\n", smallest, asymmetry);
    // The smoother enlarges the rounding of the levels along the modes of negative curvature.
    SFEM_TEST_ASSERT(asymmetry < sfem::test::tol(3e-4, 3e-3));
    return SFEM_TEST_SUCCESS;
}

int test_iterations_do_not_grow() {
    const auto es = execution_space();
    struct Bound {
        Case c;
        int  small, large;  // elements along an edge
        int  iterations;    // at the most, on either
    };
    for (const auto &[c, small, large, iterations] : {Bound{{"Laplace", smesh::HEX8, 1, 1}, 12, 32, 12},
                                                      Bound{{"Laplace", smesh::TET4, 1, 1}, 12, 32, 16},
                                                      Bound{{"Laplace", smesh::TET10, 1, 1}, 6, 14, 16},
                                                      Bound{{"Laplace", smesh::HEX8, 1, 0.1}, 12, 32, 60},
                                                      Bound{{"LinearElasticity", smesh::HEX8, 3, 1}, 8, 20, 16},
                                                      Bound{{"LinearElasticity", smesh::TET4, 3, 1}, 8, 20, 16},
                                                      Bound{{"LinearElasticity", smesh::TET10, 3, 1}, 4, 9, 20},
                                                      Bound{{"LinearElasticity", smesh::HEX27, 3, 1}, 4, 9, 16},
                                                      Bound{{"LinearElasticity", smesh::PROTEUS_HEX27, 3, 1}, 4, 9, 16},
                                                      Bound{{"LinearElasticity", smesh::TRI6, 2, 1}, 20, 80, 20},
                                                      Bound{{"Laplace", smesh::HEX8, 1, 1, 1, 4}, 3, 8, 16},
                                                      Bound{{"LinearElasticity", smesh::HEX8, 3, 1, 1, 4}, 2, 5, 20},
                                                      Bound{{"LinearElasticity", smesh::TET4, 3, 1, 1, 4}, 2, 5, 20},
                                                      Bound{{"Laplace", smesh::TRI3, 1, 1}, 40, 160, 16},
                                                      Bound{{"LinearElasticity", smesh::TRI3, 2, 1}, 40, 160, 24},
                                                      Bound{{"NeoHookeanOgden", smesh::HEX8, 3, 1}, 8, 20, 16}}) {
        if (es == EXECUTION_SPACE_DEVICE && (c.element == smesh::TRI3 || c.element == smesh::TRI6))
            continue;  // no device kernels in the plane
        int its[2];
        for (int k = 0; k < 2; ++k) {
            const auto           p = problem(c, k ? large : small, es);
            SharedBuffer<real_t> x, reference;
            its[k] = solve(p, create_amg(p.f, p.x, es), es, x);
            SFEM_TEST_ASSERT(its[k] > 0);
            const int cg = solve(p, jacobi(p, es), es, reference);
            SFEM_TEST_ASSERT(cg > 0);
            const double difference = relative_difference(x, reference, es);
            printf("  %s %s, lattice %d, stretch %g, %td dofs: %d iterations, CG with (block) Jacobi %d, solutions differ by %.1e\n",
                   c.op.c_str(),
                   type_to_string(c.element),
                   c.level,
                   double(c.stretch),
                   p.n,
                   its[k],
                   cg,
                   difference);
            SFEM_TEST_ASSERT(difference < sfem::test::tol(1e-7, 2e-2));
            SFEM_TEST_ASSERT(its[k] <= iterations);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The finest level with a given operator: the same preconditioner up to the matrix's rounding.
// A body nothing holds: its Hessian is singular, and so are the coarse matrices up to rounding. For a
// right-hand side in the range CG converges as for a held one.
int test_unheld_bodies() {
    const auto es = execution_space();
    for (const auto &c : {Case{"Laplace", smesh::HEX8, 1, 1},
                          Case{"Laplace", smesh::TET4, 1, 1},
                          Case{"LinearElasticity", smesh::HEX8, 3, 1},
                          Case{"LinearElasticity", smesh::TET4, 3, 1}}) {
        auto p = problem(c, 14, es, false);
        auto b = create_buffer<real_t>(p.n, es);
        p.A->apply(p.b->data(), b->data());
        p.b = b;
        SharedBuffer<real_t> x;
        const int            iterations = solve(p, create_amg(p.f, p.x, es), es, x);
        auto                 Ax         = create_buffer<real_t>(p.n, es);
        p.A->apply(x->data(), Ax->data());
        const double residual = relative_difference(Ax, p.b, es);
        printf("  %s %s, %td dofs: %d iterations, residual %.1e\n", c.op.c_str(), type_to_string(c.element), p.n, iterations, residual);
        SFEM_TEST_ASSERT(iterations > 0 && iterations <= 16);
        SFEM_TEST_ASSERT(residual < sfem::test::tol(1e-9, 1e-4));
    }
    return SFEM_TEST_SUCCESS;
}

// Held at one end the beam bends with next to no energy: its softest modes must stay in the coarsest
// inverse, single precision or not.
int test_slender_beam() {
    const auto es = execution_space();
    for (const auto element : {smesh::HEX8, smesh::TET4}) {
        const auto           p = problem({"LinearElasticity", element, 3, 1, 20}, 4, es);
        SharedBuffer<real_t> x;
        const int            iterations = solve(p, create_amg(p.f, p.x, es), es, x);
        printf("  %s, %td dofs: %d iterations\n", type_to_string(element), p.n, iterations);
        SFEM_TEST_ASSERT(iterations > 0 && iterations <= 20);
    }
    return SFEM_TEST_SUCCESS;
}

int test_matrix_free_finest_level() {
    const auto           es = execution_space();
    const auto           p  = problem({"LinearElasticity", smesh::TET4, 3, 1}, 10, es);
    SharedBuffer<real_t> x, y;
    const int            stored = solve(p, create_amg(p.f, p.x, es), es, x);
    const int            free   = solve(p, create_amg(p.f, p.x, es, {}, p.A), es, y);
    printf("  %d iterations with the matrix, %d matrix-free\n", stored, free);
    SFEM_TEST_ASSERT(stored > 0 && free > 0 && std::abs(stored - free) <= 1);
    SFEM_TEST_ASSERT(relative_difference(x, y, es) < sfem::test::tol(1e-7, 2e-2));
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_CUDA
// Each step of the set-up on the device gives what it gives on the host: the same aggregates and patterns,
// values up to rounding, those the same in every run.
int test_device_steps() {
    if (execution_space() != EXECUTION_SPACE_DEVICE) return SFEM_TEST_SKIPPED;
    for (const auto &c : {Case{"Laplace", smesh::HEX8, 1, 1},
                          Case{"Laplace", smesh::HEX8, 1, 0.1},
                          Case{"Laplace", smesh::TET4, 1, 1},
                          Case{"LinearElasticity", smesh::HEX8, 3, 1},
                          Case{"LinearElasticity", smesh::TET4, 3, 0.2},
                          Case{"LinearElasticity", smesh::TRI3, 2, 1}}) {
        const auto p       = problem(c, c.element == smesh::TRI3 ? 60 : 18, EXECUTION_SPACE_HOST, false);
        const auto host = create_host_steps(), device = create_device_steps();
        auto       modes = modes_of(p);
        AMGLevel   level;
        level.A = assembled(p);
        for (int l = 0; l < 2; ++l) {  // the second with the coarse blocks and wide rows
            AMGLevel d_level;
            d_level.A       = on_device(*level.A);
            auto   d_modes  = modes;
            if (modes.points) d_modes.points = smesh::to_device(modes.points);
            if (modes.stored) d_modes.stored = smesh::to_device(modes.stored);
            auto   d_again  = d_modes;
            double lambda   = 0, d_lambda = 0;
            level.inverse_diagonal   = host->inverse_diagonal_blocks(*level.A);
            d_level.inverse_diagonal = device->inverse_diagonal_blocks(*d_level.A);
            const double on_diagonal = difference(level.inverse_diagonal, d_level.inverse_diagonal);
            lambda                   = host->largest_eigenvalue(*level.A, level.inverse_diagonal);
            d_lambda                 = device->largest_eigenvalue(*d_level.A, d_level.inverse_diagonal);
            level.lambda = d_level.lambda = real_t(AMG_LAMBDA_SAFETY * lambda);

            const float strength = c.components == 1 ? 0.3f : 0.1f;
            const auto  graph = host->strong_graph(*level.A, strength), d_graph = device->strong_graph(*d_level.A, strength);
            SFEM_TEST_ASSERT(same(graph.rowptr, d_graph.rowptr) && same(graph.colidx, d_graph.colidx) && same(graph.coupling, d_graph.coupling));
            const auto aggregates = host->aggregate(graph), d_aggregates = device->aggregate(d_graph);
            SFEM_TEST_ASSERT(aggregates.count == d_aggregates.count && same(aggregates.of_node, d_aggregates.of_node));

            const double damping = 1.6;
            AMGLevel     again   = d_level, next, d_next;
            next.A               = host->coarsen(level, graph, aggregates, modes, damping);
            d_next.A             = device->coarsen(d_level, d_graph, d_aggregates, d_modes, damping);
            const auto A_again   = device->coarsen(again, d_graph, d_aggregates, d_again, damping);
            SFEM_TEST_ASSERT(next.A && d_next.A && A_again);
            SFEM_TEST_ASSERT(same_pattern(*level.prolongation, *d_level.prolongation));
            const auto &R = level.restriction, &d_R = d_level.restriction;
            SFEM_TEST_ASSERT(same(R.row_ptr, d_R.row_ptr) && same(R.row, d_R.row) && same(R.entry, d_R.entry));
            SFEM_TEST_ASSERT(same_pattern(*next.A, *d_next.A));
            const double in_P = difference(level.prolongation->values, d_level.prolongation->values);
            const double in_A = difference(next.A->values, d_next.A->values), in_modes = difference(modes.stored, d_modes.stored);
            printf("  %s %s, stretch %g, level %d, %td -> %td: diagonal %.1e, lambda %.1e, modes %.1e, P %.1e, RAP %.1e\n",
                   c.op.c_str(),
                   type_to_string(c.element),
                   double(c.stretch),
                   l,
                   level.A->rows(),
                   next.A->rows(),
                   on_diagonal,
                   std::abs(d_lambda - lambda) / lambda,
                   in_modes,
                   in_P,
                   in_A);
            SFEM_TEST_ASSERT(on_diagonal < 1e-6);
            SFEM_TEST_ASSERT(std::abs(d_lambda - lambda) < sfem::test::tol(1e-6, 1e-4) * lambda);
            SFEM_TEST_ASSERT(in_modes < sfem::test::tol(1e-10, 1e-5));
            SFEM_TEST_ASSERT(in_P < sfem::test::tol(1e-6, 1e-4));
            SFEM_TEST_ASSERT(in_A < sfem::test::tol(1e-6, 1e-4));
            SFEM_TEST_ASSERT(same(d_next.A->values, A_again->values) && same(d_level.prolongation->values, again.prolongation->values));
            level = next;
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A row of A P too wide for the device's shared memory: the set-up goes on on the host.
int test_row_too_wide_for_the_device() {
    if (execution_space() != EXECUTION_SPACE_DEVICE) return SFEM_TEST_SKIPPED;
    // A chain, and a node of small positive entries with all of it, which are no connections.
    const ptrdiff_t n      = 150001;
    auto            rowptr = create_host_buffer<count_t>(n + 1);
    auto            colidx = create_host_buffer<idx_t>(5 * n);
    auto            values = create_host_buffer<float>(5 * n);
    count_t         nnz    = 0;
    const auto      add    = [&](const ptrdiff_t j, const float value) {
        colidx->data()[nnz]   = idx_t(j);
        values->data()[nnz++] = value;
    };
    for (ptrdiff_t i = 0; i < n; ++i) {
        if (i == 0) {
            add(0, 100);
            for (ptrdiff_t j = 1; j < n; ++j) add(j, 1e-4f);
        } else {
            add(0, 1e-4f);
            if (i > 1) add(i - 1, -1);
            add(i, 2.001f);
            if (i + 1 < n) add(i + 1, -1);
        }
        rowptr->data()[i + 1] = nnz;
    }
    auto exact_colidx = create_host_buffer<idx_t>(nnz);
    auto exact_values = create_host_buffer<float>(nnz);
    std::copy(colidx->data(), colidx->data() + nnz, exact_colidx->data());
    std::copy(values->data(), values->data() + nnz, exact_values->data());
    const auto A = h_bsr_spmv<count_t, idx_t, float, real_t>(n, n, 1, 1, rowptr, exact_colidx, exact_values, real_t(1));

    const auto d_h = smoothed_aggregation(on_device(*A), NearNullSpace{}, {});
    const auto h   = smoothed_aggregation(A, NearNullSpace{}, {});
    SFEM_TEST_ASSERT(h.levels.size() == d_h.levels.size() && h.coarsest_inverse && d_h.coarsest_inverse);
    SFEM_TEST_ASSERT(d_h.levels[0].prolongation->row_ptr->mem_space() == smesh::MEMORY_SPACE_HOST);
    for (size_t l = 0; l < h.levels.size(); ++l) {
        printf("  level %zu: %td dofs\n", l, d_h.levels[l].A->rows());
        SFEM_TEST_ASSERT(same_pattern(*h.levels[l].A, *d_h.levels[l].A));
    }
    return SFEM_TEST_SUCCESS;
}
#endif

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
#ifdef SFEM_ENABLE_CUDA
    register_device_ops();
#endif
    SFEM_RUN_TEST(test_aggregates);
    SFEM_RUN_TEST(test_levels_for_any_threads);
    SFEM_RUN_TEST(test_coarse_spaces);
    SFEM_RUN_TEST(test_codes);
    SFEM_RUN_TEST(test_corners_of_a_linear_field);
    SFEM_RUN_TEST(test_corner_transfer);
    SFEM_RUN_TEST(test_windows_of_the_product);
    SFEM_RUN_TEST(test_symmetric_and_positive);
    SFEM_RUN_TEST(test_eigenvalue_of_singular_matrix);
    SFEM_RUN_TEST(test_eigenvalue_of_indefinite_matrix);
    SFEM_RUN_TEST(test_indefinite_matrix);
    SFEM_RUN_TEST(test_iterations_do_not_grow);
    SFEM_RUN_TEST(test_unheld_bodies);
    SFEM_RUN_TEST(test_slender_beam);
    SFEM_RUN_TEST(test_matrix_free_finest_level);
#ifdef SFEM_ENABLE_CUDA
    SFEM_RUN_TEST(test_device_steps);
    SFEM_RUN_TEST(test_row_too_wide_for_the_device);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
