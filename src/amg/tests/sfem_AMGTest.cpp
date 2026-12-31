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
#include "sfem_NewmarkScheme.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_affine_aggregation.hpp"
#include "sfem_aggregation.hpp"
#include "sfem_amg_codes.hpp"
#include "sfem_amg_steps.hpp"
#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_cuda.hpp"
#include "sfem_amg_steps_cuda.hpp"
#include "sfem_joined_nodes_cuda.hpp"
#endif
#include "sfem_amg.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "sfem_corner_transfer.hpp"
#include "sfem_element_level.hpp"
#include "sfem_joined_nodes.hpp"
#include "sfem_mask.hpp"
#include "sfem_node_bounds.hpp"
#include "sfem_team.h"
#include "sfem_test.hpp"
#include "smesh_env.hpp"

using namespace sfem;

namespace {

    ExecutionSpace execution_space() {
        return execution_space_from_string(smesh::Env::read_string("SFEM_EXECUTION_SPACE", "host"));
    }

    void set_threads(const int threads) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        SFEM_UNUSED(threads);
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
        std::shared_ptr<Op>               op;
    };

    struct Case {
        std::string     op;
        smesh::ElemType element;
        int             components;
        geom_t          stretch;     // the last coordinate
        int             length{1};  // of a box, along x, its elements as in a cube
        int             level{1};   // of a semi-structured mesh, its elements with a lattice of nodes
        bool            split{false};  // the elements near x = 0 in a block of their own
        real_t          flat{0};       // if positive, the thickness left to some tetrahedra
    };

    // Nodes far apart from each other move onto a face of one of their tetrahedra, up to `thickness` of the way.
    void flatten(Mesh &mesh, const real_t thickness) {
        const auto        points = mesh.points()->data();
        const auto        tets   = mesh.elements(0)->data();
        std::vector<bool> near(mesh.n_nodes(), false);
        const ptrdiff_t   n = mesh.n_elements();
        for (ptrdiff_t e = 0; e < n; e += 7) {
            const idx_t top    = tets[3][e];
            bool        inside = true, taken = false;
            for (int d = 0; d < 3; ++d) inside = inside && points[d][top] > 1e-3 && points[d][top] < 1 - 1e-3;
            for (int v = 0; v < 4; ++v) taken = taken || near[tets[v][e]];
            if (!inside || taken) continue;
            for (int d = 0; d < 3; ++d) {
                const real_t middle = (real_t(points[d][tets[0][e]]) + points[d][tets[1][e]] + points[d][tets[2][e]]) / 3;
                points[d][top]      = geom_t(middle + thickness * (points[d][top] - middle));
            }
            for (ptrdiff_t o = 0; o < n; ++o) {
                bool touches = false;
                for (int v = 0; v < 4; ++v) touches = touches || tets[v][o] == top;
                for (int v = 0; touches && v < 4; ++v) near[tets[v][o]] = true;
            }
        }
    }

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
        if (c.split) {
            const auto near = mesh->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.4; });
            if (near.size() != 1 || mesh->split_block(near[0].second, "near") != SFEM_SUCCESS) return nullptr;
        }
        if (c.flat > 0) flatten(*mesh, c.flat);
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
        p.op = op;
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

// Couplings at the threshold, whose two values are a rounding apart, leave a graph that is not symmetric. Of three nodes in a
// ring, each with the next for a neighbour and not the one before, no round of the independent set decides on one: they end
// in no aggregate here, where they have no other neighbour, and the set-up ends. The rest is as without them.
int test_aggregates_of_a_graph_that_is_not_symmetric() {
    const ptrdiff_t chain = 1000, rings = 50, n = chain + 3 * rings;
    StrongGraph     graph;
    graph.rowptr   = create_host_buffer<count_t>(n + 1);
    graph.colidx   = create_host_buffer<idx_t>(2 * chain - 2 + 3 * rings);
    graph.coupling = create_host_buffer<float>(graph.colidx->size());
    count_t    nnz = 0;
    const auto add = [&](const ptrdiff_t j) {
        graph.colidx->data()[nnz]     = idx_t(j);
        graph.coupling->data()[nnz++] = 1;
    };
    for (ptrdiff_t i = 0; i < n; ++i) {
        if (i < chain) {
            if (i > 0) add(i - 1);
            if (i + 1 < chain) add(i + 1);
        } else {
            const ptrdiff_t of_ring = (i - chain) % 3;
            add(i - of_ring + (of_ring + 1) % 3);
        }
        graph.rowptr->data()[i + 1] = nnz;
    }
    const auto check = [&](const Aggregates &aggregates) {
        const auto of = on_host(aggregates.of_node);
        SFEM_TEST_ASSERT(aggregates.count > chain / 6 && aggregates.count <= chain / 3 + 1);
        for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT((of->data()[i] == SFEM_IDX_INVALID) == (i >= chain));
        return SFEM_TEST_SUCCESS;
    };
    const auto aggregates = aggregate(n, graph);
    SFEM_TEST_ASSERT(check(aggregates) == SFEM_TEST_SUCCESS);
#ifdef SFEM_ENABLE_CUDA
    if (execution_space() == EXECUTION_SPACE_DEVICE) {
        const StrongGraph there{smesh::to_device(graph.rowptr), smesh::to_device(graph.colidx), smesh::to_device(graph.coupling)};
        const auto        d_aggregates = create_device_steps()->aggregate(there);
        SFEM_TEST_ASSERT(check(d_aggregates) == SFEM_TEST_SUCCESS && same(aggregates.of_node, d_aggregates.of_node));
    }
#endif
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
    // What the space keeps is of the mesh alone: other held dofs share it, and packing, which numbers the nodes anew, drops it.
    {
        const auto      fs   = space_of({"", smesh::TET10, 3, 1}, 4);
        const ptrdiff_t n    = fs->mesh()->n_nodes();
        const auto      make = [&](const bool held) {
            const auto mask = create_host_buffer<mask_t>(mask_count(n * 3));
            for (ptrdiff_t i = 0; held && i < n; ++i) {
                if (fs->points()->data()[0][i] < 1e-5) mask_set(i * 3 + 1, mask->data());
            }
            auto space = near_null_space(3, fs->points());
            return create_corner_transfer(*fs, mask, space);
        };
        const auto check = [&](const CornerTransfer &t, const bool held) {
            ptrdiff_t c = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                const count_t begin = t.corners_begin->data()[i], end = t.corners_begin->data()[i + 1];
                for (int d = 0; d < 3; ++d) {
                    double mean = 0;
                    for (count_t k = begin; k < end; ++k) {
                        // The corner's own node, one of those it is averaged in.
                        const idx_t corner = t.corners->data()[k];
                        ptrdiff_t   own    = -1;
                        for (count_t s = t.nodes_begin->data()[corner]; s < t.nodes_begin->data()[corner + 1]; ++s) {
                            const ptrdiff_t j = t.nodes->data()[s];
                            if (t.corners_begin->data()[j + 1] - t.corners_begin->data()[j] == 1) own = j;
                        }
                        SFEM_TEST_ASSERT(own >= 0);
                        mean += double(fs->points()->data()[d][own]) / (end - begin);
                    }
                    SFEM_TEST_ASSERT(std::abs(mean - fs->points()->data()[d][i]) < 1e-6);
                }
                if (end - begin != 1) continue;
                SFEM_TEST_ASSERT(t.corners->data()[begin] == c);
                const bool left = fs->points()->data()[0][i] < 1e-5;
                SFEM_TEST_ASSERT(bool(mask_get(c * 3 + 1, t.held_corners->data())) == (held && left));
                SFEM_TEST_ASSERT(!mask_get(c * 3, t.held_corners->data()) && !mask_get(c * 3 + 2, t.held_corners->data()));
                ++c;
            }
            SFEM_TEST_ASSERT(c == t.n_corners());
            return SFEM_TEST_SUCCESS;
        };
        const auto free = make(false), held = make(true);
        SFEM_TEST_ASSERT(free->corners == held->corners && free->col_idx == held->col_idx && free->tets_at == held->tets_at);
        SFEM_TEST_ASSERT(check(*free, false) == SFEM_TEST_SUCCESS && check(*held, true) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(fs->initialize_packed_mesh() == SFEM_SUCCESS);
        const auto packed = make(true);
        SFEM_TEST_ASSERT(packed->corners != held->corners && check(*packed, true) == SFEM_TEST_SUCCESS);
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

// A body that three of its corners hold, or against some of the rigid motions only: those it is held in belong to the coarsest
// inverse, however small their energy, and the others do not.
int test_barely_held_bodies() {
    const auto es = execution_space();
    for (const auto element : {smesh::HEX8, smesh::TET4}) {
        for (const bool free_along_z : {false, true}) {
            auto       p      = problem({"LinearElasticity", element, 3, 1}, 20, es, false);
            const auto fs     = p.f->space();
            const auto points = fs->points()->data();
            auto       nodes  = create_host_buffer<idx_t>(fs->mesh()->n_nodes());
            ptrdiff_t  size   = 0;
            for (ptrdiff_t i = 0; i < fs->mesh()->n_nodes(); ++i) {
                const bool x = points[0][i] < 1e-5, y = points[1][i] < 1e-5, bottom = points[2][i] < 1e-5;
                const bool corner = (x || points[0][i] > 1 - 1e-5) && (y || (x && points[1][i] > 1 - 1e-5));
                if (bottom && (free_along_z || corner)) nodes->data()[size++] = idx_t(i);
            }
            SFEM_TEST_ASSERT(free_along_z || size == 3);
            auto held = create_host_buffer<idx_t>(size);
            std::copy(nodes->data(), nodes->data() + size, held->data());
            std::vector<DirichletConditions::Condition> conditions;
            for (int d = 0; d < (free_along_z ? 2 : 3); ++d) conditions.push_back({.nodeset = held, .value = 0, .component = d});
            p.f->add_constraint(create_dirichlet_conditions(fs, conditions, es));
            p.A    = create_linear_operator(op_type::MATRIX_FREE, p.f, p.x, es);
            auto b = create_buffer<real_t>(p.n, es);
            p.f->apply_zero_constraints(p.b->data());
            p.A->apply(p.b->data(), b->data());
            p.f->apply_zero_constraints(b->data());
            p.b = b;
            for (const bool affinely : {false, true}) {
                AMGOptions options;
                if (affinely) options.coarse_space = AMGCoarseSpace::AFFINE;
                SharedBuffer<real_t> x;
                const int            iterations = solve(p, create_amg(p.f, p.x, es, options), es, x);
                printf("  %s, %td dofs, %s, %s: %d iterations\n",
                       type_to_string(element),
                       p.n,
                       free_along_z ? "free along z" : "held at three corners",
                       affinely ? "affine" : "smoothed modes",
                       iterations);
                SFEM_TEST_ASSERT(iterations > 0 && iterations <= 30);
            }
        }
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

// Bodies held at one end whose bending leaves no more than the rounding of a free one: it stays in the coarsest inverse all the
// same, or they take 1.6 times the iterations.
int test_softest_held_bodies() {
    const auto es     = execution_space();
    const auto needed = [&](const char *const name, const std::shared_ptr<Mesh> &mesh) {
        const auto      fs = FunctionSpace::create(mesh, 3);
        const auto      f  = Function::create(fs);
        const ptrdiff_t n  = fs->n_dofs();
        const auto      op = create_op(fs, "LinearElasticity", es);
        op->initialize();
        f->add_operator(op);
        const auto left =
                Sideset::create_from_selector(mesh, [](const geom_t x, const geom_t, const geom_t) { return x < 1e-5; });
        std::vector<DirichletConditions::Condition> conditions;
        for (int d = 0; d < 3; ++d) conditions.push_back({.sidesets = left, .value = 0, .component = d});
        f->add_constraint(create_dirichlet_conditions(fs, conditions, es));
        auto b = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) b->data()[i] = std::sin(real_t(0.01) * (i + 1)) + real_t(0.5);
        b = to_space(b, es);
        f->apply_zero_constraints(b->data());
        const auto x  = create_buffer<real_t>(n, es);
        const auto cg = create_cg<real_t>(create_linear_operator(op_type::MATRIX_FREE, f, x, es), es);
        cg->set_preconditioner_op(create_amg(f, x, es));
        cg->verbose = false;
        cg->set_rtol(sizeof(real_t) == 4 ? 1e-4 : 1e-8);
        cg->set_atol(0);
        cg->set_max_it(1000);
        const int status = cg->apply(b->data(), x->data());
        printf("  %s, %td dofs: %d iterations\n", name, n, cg->iterations());
        return status == SFEM_SUCCESS ? cg->iterations() : 0;
    };
    const auto world = Communicator::self();
    const int  plate = needed("plate 1:400", Mesh::create_cube(world, smesh::HEX8, 40, 40, 1, 0, 0, 0, 40, 40, 0.1));
    SFEM_TEST_ASSERT(plate > 0 && plate <= 320);
    if (sizeof(real_t) == 4)
        return SFEM_TEST_SUCCESS;  // the beam's condition number, the fourth power of its length, is beyond it
    const int beam = needed("beam 1:400", Mesh::create_cube(world, smesh::HEX8, 800, 2, 2, 0, 0, 0, 400, 1, 1));
    SFEM_TEST_ASSERT(beam > 0 && beam <= 180);
    return SFEM_TEST_SUCCESS;
}

namespace {

    AMGOptions affine() {
        AMGOptions ret;
        ret.coarse_space = AMGCoarseSpace::AFFINE;
        return ret;
    }

    SharedBuffer<real_t> waves(const ptrdiff_t n, const double rate) {
        auto ret = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) ret->data()[i] = std::sin(real_t(rate) * (i + 1));
        return ret;
    }

    // op x, where op's arrays are, on the host.
    SharedBuffer<real_t> applied(const std::shared_ptr<Operator<real_t>> &op, const SharedBuffer<real_t> &x) {
        const auto es = op->execution_space();
        const auto y  = create_buffer<real_t>(op->rows(), es);
        op->apply(to_space(x, es)->data(), y->data());
        return on_host(y);
    }

    double dot(const SharedBuffer<real_t> &x, const SharedBuffer<real_t> &y) {
        double sum = 0;
        for (size_t i = 0; i < x->size(); ++i) sum += double(x->data()[i]) * y->data()[i];
        return sum;
    }

    // Unit normals at every third node, in what its held dofs leave; every other one of them held.
    std::shared_ptr<HeldNormals> some_normals(const ptrdiff_t dofs, const SharedBuffer<mask_t> &mask) {
        const ptrdiff_t n     = dofs / 3;
        auto            nodes = create_host_buffer<idx_t>(n / 3);
        for (ptrdiff_t k = 0; k < n / 3; ++k) nodes->data()[k] = idx_t(3 * k + 1);
        auto bounds = NodeBounds::create(nodes, n, EXECUTION_SPACE_HOST);
        for (ptrdiff_t k = 0; k < n / 3; k += 2) {
            real_t v[3], size = 0;
            for (int d = 0; d < 3; ++d) {
                v[d] = mask_get(3 * (3 * k + 1) + d, mask->data()) ? real_t(0) : std::sin(real_t(k + 2 * d + 1));
                size += v[d] * v[d];
            }
            for (int d = 0; d < 3 && size > 0; ++d) bounds.held->normal->data()[3 * k + d] = v[d] / std::sqrt(size);
        }
        return bounds.held;
    }

    std::shared_ptr<HeldNormals> to_space(const std::shared_ptr<HeldNormals> &normals, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            return std::make_shared<HeldNormals>(HeldNormals{
                    smesh::to_device(normals->nodes), smesh::to_device(normals->of_node), smesh::to_device(normals->normal)});
        }
#endif
        SFEM_UNUSED(es);
        return normals;
    }

    // x . P^T y against P x . y, over their size, with x zero where `held` is.
    double transposed_by(const std::shared_ptr<Operator<real_t>> &P,
                         const std::shared_ptr<Operator<real_t>> &R,
                         const SharedBuffer<mask_t>              &held = nullptr) {
        const auto x = waves(P->cols(), 1.7), y = waves(P->rows(), 0.9);
        for (ptrdiff_t i = 0; held && i < P->cols(); ++i) {
            if (mask_get(i, held->data())) x->data()[i] = 0;
        }
        const auto Px = applied(P, x), Ry = applied(R, y);
        return std::abs(dot(Px, y) - dot(x, Ry)) / std::sqrt(dot(Px, Px) * dot(y, y));
    }

    // The most that u has along the normals held.
    double along(const HeldNormals &h, const SharedBuffer<real_t> &u) {
        double ret = 0;
        for (size_t k = 0; k < h.nodes->size(); ++k) {
            double sum = 0;
            for (int d = 0; d < 3; ++d) sum += double(h.normal->data()[3 * k + d]) * u->data()[3 * h.nodes->data()[k] + d];
            ret = std::max(ret, std::abs(sum));
        }
        return ret;
    }

}  // namespace

// The coarse spaces of affine functions on groups: a rigid motion comes through all levels exactly, the restriction is
// the transpose of the prolongation, the coarse matrices are the products of the transfers with the matrix, with
// normals held at some nodes too; on the device the same. The groups of elements of order two are of the corners. Those of
// 300 nodes are more than the device's kernel for a group takes.
int test_affine_spaces() {
    const auto es = execution_space();
    struct Grouped {
        Case c;
        int  group_nodes;
    };
    for (const auto &[c, group_nodes] : {Grouped{{"LinearElasticity", smesh::TET4, 3, 0.2}, 30},
                                         Grouped{{"LinearElasticity", smesh::TET4, 3, 0.2}, 300},
                                         Grouped{{"LinearElasticity", smesh::HEX8, 3, 1}, 30},
                                         Grouped{{"LinearElasticity", smesh::TET10, 3, 1}, 30},
                                         Grouped{{"LinearElasticity", smesh::PROTEUS_HEX27, 3, 1}, 30},
                                         Grouped{{"LinearElasticity", smesh::TRI3, 2, 1}, 30},
                                         Grouped{{"Laplace", smesh::HEX8, 1, 1}, 30}}) {
        for (const bool with_normals : {false, true}) {
            if (with_normals && c.components != 3) continue;
            const auto p          = problem(c, c.components == 2 ? 40 : 14, EXECUTION_SPACE_HOST);
            auto       options    = affine();
            options.group_nodes   = group_nodes;
            options.group_groups  = 5;
            options.coarsest_dofs = 100;
            const auto spaces     = create_affine_spaces(p.f, EXECUTION_SPACE_HOST, options);
            const int  last       = int(spaces->levels.size());
            const auto corners    = spaces->corners;
            SFEM_TEST_ASSERT(last >= 2);
            SFEM_TEST_ASSERT((corners != nullptr) == (c.element == smesh::TET10 || c.element == smesh::PROTEUS_HEX27));

            if (!with_normals) {
                const auto coarse = rigid_modes(*spaces);
                for (int q = 0; q < coarse.modes; ++q) {
                    auto v = create_host_buffer<real_t>(spaces->levels.back().count() * spaces->functions());
                    for (size_t i = 0; i < v->size(); ++i) v->data()[i] = coarse.stored->data()[i * coarse.modes + q];
                    for (int l = last - 1; l >= 0; --l) v = applied(prolongation_op(spaces, l), v);
                    // Mode C + r turns the plane (a, b) about some point: v_a + x_b and v_b - x_a are constants.
                    double     lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
                    const int  C = c.components, a = q - C, b = (q - C + 1) % C;
                    const auto points = spaces->points->data();
                    for (ptrdiff_t i = 0; i < ptrdiff_t(v->size()); ++i) {
                        const int d = int(i % C);
                        if (mask_get(i, spaces->held->data())) {
                            SFEM_TEST_ASSERT(v->data()[i] == 0);
                            continue;
                        }
                        double value = v->data()[i];
                        if (q >= C && d == a) value += points[b][i / C];
                        if (q >= C && d == b) value -= points[a][i / C];
                        lo[d] = std::min(lo[d], value);
                        hi[d] = std::max(hi[d], value);
                    }
                    for (int d = 0; d < C; ++d) SFEM_TEST_ASSERT(hi[d] - lo[d] < sfem::test::tol(1e-6, 3e-6));
                }
            } else {
                spaces->normals = some_normals(p.n, corners ? corners->held : spaces->held);
                if (corners) {
                    spaces->corner_normals = create_corner_normals(*corners, *spaces->normals);
                    update_corner_normals(*corners, *spaces->normals, *spaces->corner_normals);
                }
            }
            const auto there = sfem::to_space(spaces, es);
            if (with_normals) there->normals = to_space(spaces->normals, es);
            auto A = amg_matrix(p.f, p.x->data(), EXECUTION_SPACE_HOST);
            if (corners) {
                A = galerkin(*corners, *A);
                if (with_normals) {
                    there->corner_normals = create_corner_normals(*there->corners, *there->normals);
                    update_corner_normals(*there->corners, *there->normals, *there->corner_normals);
                    SFEM_TEST_ASSERT(difference(spaces->corner_normals->normal, there->corner_normals->normal) <
                                     sfem::test::tol(1e-13, 1e-6));
                }
                const auto   P          = prolongation_op(there->corners, there->normals),
                             R          = restriction_op(there->corners, there->normals);
                const double transposed = transposed_by(P, R, spaces->held);
                printf("  %s%s, %td -> %td of the corners: R against P^T %.1e\n",
                       type_to_string(c.element),
                       with_normals ? " with normals" : "",
                       P->rows(),
                       P->cols(),
                       transposed);
                SFEM_TEST_ASSERT(transposed < sfem::test::tol(1e-13, 1e-5));
                if (with_normals) {
                    SFEM_TEST_ASSERT(along(*spaces->normals, applied(P, waves(P->cols(), 1.7))) < sfem::test::tol(1e-13, 1e-5));
                }
            }
            for (int l = 0; l < last; ++l) {
                const auto   P = prolongation_op(there, l), R = restriction_op(there, l);
                const auto   x          = waves(P->cols(), 1.7);
                const auto   Px         = applied(P, x);
                const double transposed = transposed_by(P, R);
                const auto   coarse     = galerkin(*spaces, l, *A);
                auto         values     = coarse->values;
#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) values = galerkin(*there, l, *on_device(*A))->values;
#endif
                const double devices = difference(coarse->values, values);
                auto         RAPx    = applied(R, applied(A, Px));
                const auto   direct  = applied(coarse, x);
                const double product = relative_difference(RAPx, direct, EXECUTION_SPACE_HOST);
                printf("  %s %s%s, level %d, %td -> %td: R against P^T %.1e, P^T A P against its transfers %.1e, on the host "
                       "%.1e\n",
                       c.op.c_str(),
                       type_to_string(c.element),
                       with_normals ? " with normals" : "",
                       l,
                       P->rows(),
                       P->cols(),
                       transposed,
                       product,
                       devices);
                SFEM_TEST_ASSERT(transposed < sfem::test::tol(1e-13, 1e-5));
                SFEM_TEST_ASSERT(product < sfem::test::tol(1e-6, 1e-4));
                SFEM_TEST_ASSERT(devices < sfem::test::tol(1e-6, 1e-5));
                if (with_normals && l == 0) {
                    SFEM_TEST_ASSERT(along(*spaces->group_normals(), Px) < sfem::test::tol(1e-13, 1e-5));
                }
                A = coarse;
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// As test_iterations_do_not_grow, with affine coarse spaces.
int test_affine_iterations() {
    const auto es = execution_space();
    struct Bound {
        Case c;
        int  small, large, iterations;
    };
    for (const auto &[c, small, large, iterations] : {Bound{{"Laplace", smesh::HEX8, 1, 1}, 12, 32, 24},
                                                      Bound{{"Laplace", smesh::HEX8, 1, 0.1}, 12, 32, 60},
                                                      Bound{{"LinearElasticity", smesh::HEX8, 3, 1}, 8, 24, 30},
                                                      Bound{{"LinearElasticity", smesh::TET4, 3, 1}, 8, 24, 30},
                                                      Bound{{"LinearElasticity", smesh::TET4, 3, 0.2}, 8, 24, 70},
                                                      Bound{{"LinearElasticity", smesh::TET10, 3, 1}, 4, 9, 45},
                                                      Bound{{"LinearElasticity", smesh::HEX8, 3, 1, 1, 4}, 2, 5, 30},
                                                      Bound{{"LinearElasticity", smesh::PROTEUS_HEX27, 3, 1}, 4, 9, 45},
                                                      Bound{{"LinearElasticity", smesh::TRI3, 2, 1}, 40, 160, 40},
                                                      Bound{{"NeoHookeanOgden", smesh::HEX8, 3, 1}, 8, 24, 30}}) {
        if (es == EXECUTION_SPACE_DEVICE && c.element == smesh::TRI3) continue;  // no device kernels in the plane
        for (const int n : {small, large}) {
            const auto           p = problem(c, n, es);
            SharedBuffer<real_t> x, reference;
            const int    its = solve(p, create_amg(p.f, p.x, es, affine()), es, x), cg = solve(p, jacobi(p, es), es, reference);
            const double off = relative_difference(x, reference, es);
            printf("  %s %s, lattice %d, stretch %g, %td dofs: %d iterations, CG with (block) Jacobi %d, solutions differ by "
                   "%.1e\n",
                   c.op.c_str(),
                   type_to_string(c.element),
                   c.level,
                   double(c.stretch),
                   p.n,
                   its,
                   cg,
                   off);
            SFEM_TEST_ASSERT(its > 0 && cg > 0 && its <= iterations);
            SFEM_TEST_ASSERT(off < sfem::test::tol(1e-7, 2e-2));
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A bar among 1,500 small cubes: each cube is one group, whose block its smoother inverts, and only the bar has coarser
// levels. The last level of the cubes alone would be too large to invert.
int test_affine_many_bodies() {
    const auto es = execution_space();
    for (const bool bar : {true, false}) {
        // The nodes of a box of n x n x n cells at (at, 0, 0), its elements after the others'.
        std::vector<geom_t> points[3];
        std::vector<idx_t>  elements[8];
        const auto          add = [&](const int nx, const int n, const geom_t at, const geom_t up, const geom_t h) {
            const idx_t first = idx_t(points[0].size());
            for (int k = 0; k <= n; ++k) {
                for (int j = 0; j <= n; ++j) {
                    for (int i = 0; i <= nx; ++i) {
                        points[0].push_back(at + h * i);
                        points[1].push_back(h * j);
                        points[2].push_back(up + h * k);
                    }
                }
            }
            const auto node = [&](const int i, const int j, const int k) {
                return first + idx_t((k * (n + 1) + j) * (nx + 1) + i);
            };
            for (int k = 0; k < n; ++k) {
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const idx_t of[8] = {node(i, j, k),
                                             node(i + 1, j, k),
                                             node(i + 1, j + 1, k),
                                             node(i, j + 1, k),
                                             node(i, j, k + 1),
                                             node(i + 1, j, k + 1),
                                             node(i + 1, j + 1, k + 1),
                                             node(i, j + 1, k + 1)};
                        for (int v = 0; v < 8; ++v) elements[v].push_back(of[v]);
                    }
                }
            }
        };
        if (bar) add(48, 12, 0, 0, geom_t(1.) / 12);
        for (int b = 0; b < 1500; ++b) add(2, 2, geom_t(0.5 * (b % 50)), geom_t(2 + 0.5 * (b / 50)), geom_t(0.1));
        const ptrdiff_t n_nodes = points[0].size(), n_elements = elements[0].size();
        auto            x = create_host_buffer<geom_t>(3, n_nodes);
        auto            e = create_host_buffer<idx_t>(8, n_elements);
        for (int d = 0; d < 3; ++d) std::copy(points[d].begin(), points[d].end(), x->data()[d]);
        for (int v = 0; v < 8; ++v) std::copy(elements[v].begin(), elements[v].end(), e->data()[v]);
        auto fs = FunctionSpace::create(std::make_shared<Mesh>(Communicator::self(), smesh::HEX8, e, x), 3);
        // Held at the bottom: of the bar at its left end.
        auto held = Sideset::create_from_selector(fs->mesh(), [](const geom_t px, const geom_t, const geom_t pz) {
            return pz < 1.5 ? px < 1e-5 : std::abs(pz - (2 + 0.5 * std::floor((pz - 2) / 0.5 + 1e-3))) < 1e-4;
        });
        std::vector<DirichletConditions::Condition> conditions;
        for (int d = 0; d < 3; ++d) conditions.push_back({.sidesets = held, .value = 0, .component = d});
        Problem p;
        p.f     = Function::create(fs);
        auto op = create_op(fs, "LinearElasticity", es);
        op->initialize();
        p.f->add_operator(op);
        p.f->add_constraint(create_dirichlet_conditions(fs, conditions, es));
        p.n = fs->n_dofs();
        p.x = create_buffer<real_t>(p.n, es);
        p.A = create_linear_operator(op_type::MATRIX_FREE, p.f, p.x, es);
        p.b = to_space(waves(p.n, 0.01), es);
        p.f->apply_zero_constraints(p.b->data());

        const auto spaces = create_affine_spaces(p.f, es, affine());
        printf("  %td nodes:", n_nodes);
        for (const auto &level : spaces->levels) printf(" %td groups", level.count());
        SharedBuffer<real_t> u, reference;
        const int            its = solve(p, create_amg(p.f, p.x, es, affine(), nullptr, spaces), es, u),
                             cg  = solve(p, jacobi(p, es), es, reference);
        const double         off = relative_difference(u, reference, es);
        printf("; %d iterations, CG with block Jacobi %d, solutions differ by %.1e\n", its, cg, off);
        SFEM_TEST_ASSERT(spaces->levels[0].count() >= 1500);
        SFEM_TEST_ASSERT(bar ? spaces->levels.size() > 1 && spaces->levels[1].count() < 200 : spaces->levels.size() == 1);
        SFEM_TEST_ASSERT(its > 0 && its <= 40 && its < cg);
        SFEM_TEST_ASSERT(off < sfem::test::tol(1e-7, 2e-2));
    }
    return SFEM_TEST_SUCCESS;
}

// The bounds at nodes: a step clipped to them, the nodes held and the way to the first bound.
int test_node_bounds() {
    const auto es   = execution_space();
    const auto p    = problem({"LinearElasticity", smesh::HEX8, 3, 1}, 8, EXECUTION_SPACE_HOST);
    auto       mask = create_host_buffer<mask_t>(mask_count(p.n));
    p.f->constraints_mask(mask->data());
    const ptrdiff_t n = p.n / 3, size = n / 2;
    auto            nodes   = create_host_buffer<idx_t>(size);
    auto            normals = create_host_buffer<real_t>(3 * size), gap = create_host_buffer<real_t>(size);
    for (ptrdiff_t k = 0; k < size; ++k) {
        nodes->data()[k] = idx_t(2 * k);
        double v[3], length = 0;
        for (int d = 0; d < 3; ++d) length += (v[d] = std::sin(1.3 * k + 2 * d)) * v[d];
        for (int d = 0; d < 3; ++d) normals->data()[d * size + k] = real_t(v[d] / std::sqrt(length));
        gap->data()[k] = real_t(0.1) * std::cos(real_t(k));
    }
    const auto lift = waves(p.n, 0.3), g = waves(p.n, 2.1);
    auto       x = create_host_buffer<real_t>(p.n);
    auto       d = waves(p.n, 0.7);
    for (ptrdiff_t i = 0; i < p.n; ++i) {
        if (!mask_get(i, mask->data())) continue;
        x->data()[i] = lift->data()[i];
        d->data()[i] = g->data()[i] = 0;
    }

    auto bounds        = NodeBounds::create(nodes, n, es);
    auto there_normals = to_space(normals, es), there_gap = to_space(gap, es), there_lift = to_space(lift, es),
         there_x = create_buffer<real_t>(p.n, es), there_d = create_buffer<real_t>(p.n, es);
    auto blas = sfem::blas<real_t>(es);
    blas->copy(p.n, to_space(x, es)->data(), there_x->data());
    blas->copy(p.n, to_space(d, es)->data(), there_d->data());
    auto there_mask = mask;
#ifdef SFEM_ENABLE_CUDA
    if (es == EXECUTION_SPACE_DEVICE) there_mask = smesh::to_device(mask);
#endif
    const real_t *const rows[3] = {there_normals->data(), there_normals->data() + size, there_normals->data() + 2 * size};
    bounds.set(rows, there_gap->data(), there_mask->data(), there_lift->data());
    bounds.clip(there_x->data(), there_d->data());
    const auto   step = on_host(there_d);
    const double tol  = sfem::test::tol(1e-13, 1e-5);
    // Within the bounds, the clamped dofs where they were, and no more changed than needed.
    ptrdiff_t at = 0;
    for (ptrdiff_t k = 0; k < size; ++k) {
        const ptrdiff_t i    = 3 * ptrdiff_t(nodes->data()[k]);
        double          past = -gap->data()[k], before = past;
        bool            moves = false;
        for (int e = 0; e < 3; ++e) {
            const double m = normals->data()[e * size + k];
            past += m * (x->data()[i + e] + step->data()[i + e]);
            before += m * (x->data()[i + e] + d->data()[i + e]);
            if (mask_get(i + e, mask->data())) SFEM_TEST_ASSERT(step->data()[i + e] == 0);
            moves = moves || !mask_get(i + e, mask->data());
        }
        if (!moves) continue;
        SFEM_TEST_ASSERT(past < tol);
        SFEM_TEST_ASSERT(std::abs(past - std::min(before, 0.)) < tol);
        at += before > 0;
    }
    SFEM_TEST_ASSERT(at > size / 4 && at < size);

    // From there, against g: the nodes held are those at their bounds that -g pushes on.
    blas->axpy(p.n, 1, there_d->data(), there_x->data());
    auto there_g = to_space(g, es), free = create_buffer<real_t>(p.n, es);
    blas->copy(p.n, there_g->data(), free->data());
    const auto held  = bounds.hold(there_x->data(), there_g->data(), free->data());
    auto       again = create_buffer<real_t>(p.n, es);
    blas->copy(p.n, there_g->data(), again->data());
    bounds.remove_held(again->data());
    SFEM_TEST_ASSERT(difference(again, free) < tol);
    const auto h = on_host(bounds.held->normal), left = on_host(free);
    ptrdiff_t  count = 0;
    for (ptrdiff_t k = 0; k < size; ++k) {
        double push = 0, rest = 0, length = 0;
        for (int e = 0; e < 3; ++e) {
            const double m = h->data()[3 * k + e];
            push += m * g->data()[3 * nodes->data()[k] + e];
            rest += m * left->data()[3 * nodes->data()[k] + e];
            length += m * m;
        }
        if (length == 0) continue;
        SFEM_TEST_ASSERT(std::abs(length - 1) < tol && push < 0 && std::abs(rest) < tol);
        ++count;
    }
    SFEM_TEST_ASSERT(count == held.count && count == held.changed && count > at / 4 && count < at);
    SFEM_TEST_ASSERT(bounds.hold(there_x->data(), there_g->data(), free->data()).changed == 0);

    // Along -g / 1000 nobody but the held ones meets a bound at once; the step to the first is within all, a longer one is not.
    blas->scal(p.n, real_t(-1e-3), again->data());
    const real_t first   = bounds.first_bound(there_x->data(), again->data());
    auto         clipped = create_buffer<real_t>(p.n, es), whole = create_buffer<real_t>(p.n, es);
    const auto   shortened = [&](const real_t t) {
        blas->zaxpby(p.n, t, again->data(), 0, again->data(), whole->data());
        blas->copy(p.n, whole->data(), clipped->data());
        bounds.clip(there_x->data(), clipped->data());
        return difference(whole, clipped);
    };
    printf("  %td nodes, %td clipped, %td held, the first bound at %g: clipped by %.1e there, by %.1e past it\n",
           size,
           at,
           count,
           double(first),
           shortened(first),
           shortened(first + 1));
    SFEM_TEST_ASSERT(std::isfinite(first) && first >= 0);
    SFEM_TEST_ASSERT(shortened(first) < sfem::test::tol(1e-9, 1e-2) && shortened(first + 1) > sfem::test::tol(1e-9, 1e-2));

    // Blocked: those that -g / 1000 takes out within a step of `reach` are held with the others, at their bounds.
    const real_t reach = 200;
    const auto   n_all = on_host(bounds.normal), left_at = on_host(bounds.bound), way = on_host(again), here = on_host(there_x);
    const auto   room = [&](const ptrdiff_t k, const SharedBuffer<real_t> &v) {
        double ret = left_at->data()[k];
        for (int e = 0; e < 3; ++e) ret -= double(n_all->data()[3 * k + e]) * v->data()[3 * nodes->data()[k] + e];
        return ret;
    };
    ptrdiff_t soon = 0;
    for (ptrdiff_t k = 0; k < size; ++k) {
        double rate = 0;
        for (int e = 0; e < 3; ++e) rate += double(n_all->data()[3 * k + e]) * way->data()[3 * nodes->data()[k] + e];
        soon += h->data()[3 * k] == 0 && rate > 0 && room(k, here) <= reach * rate;
    }
    const auto holds = [&](const SharedBuffer<real_t> &gradient) {
        blas->copy(p.n, gradient->data(), free->data());
        return bounds.hold(there_x->data(), gradient->data(), free->data());
    };
    bounds.block(there_x->data(), again->data(), reach);
    const auto more = holds(there_g);
    blas->zeros(p.n, clipped->data());
    bounds.clip(there_x->data(), clipped->data());
    blas->axpy(p.n, 1, there_x->data(), clipped->data());
    const auto put = on_host(clipped), blocked = on_host(bounds.held->normal);
    for (ptrdiff_t k = 0; k < size; ++k) {
        if (blocked->data()[3 * k] != 0) SFEM_TEST_ASSERT(std::abs(room(k, put)) < tol);
    }
    printf("  %td nodes blocked of the %td that a step of %g takes out\n", more.changed, soon, double(reach));
    SFEM_TEST_ASSERT(soon > 5 && more.changed == soon && more.count == count + soon);
    bounds.unblock();
    SFEM_TEST_ASSERT(holds(there_g).count == count);
    // Against the opposite gradient those held before stay so once they are blocked, and only then.
    auto opposite = create_buffer<real_t>(p.n, es);
    blas->axpy(p.n, -1, there_g->data(), opposite->data());
    const auto others = holds(opposite).count;
    SFEM_TEST_ASSERT(holds(there_g).count == count);
    bounds.block_held();
    SFEM_TEST_ASSERT(holds(opposite).count == count + others);
    bounds.unblock();

    // A long way back leaves a node at its bound up to the rounding of where it is, not of the way.
    auto far = create_host_buffer<real_t>(p.n);
    for (ptrdiff_t k = 0; k < size; ++k) {
        for (int e = 0; e < 3; ++e)
            far->data()[3 * nodes->data()[k] + e] = by_precision<real_t>(1e8, 1e3) * n_all->data()[3 * k + e];
    }
    blas->copy(p.n, to_space(far, es)->data(), clipped->data());
    bounds.clip(there_x->data(), clipped->data());
    blas->axpy(p.n, 1, there_x->data(), clipped->data());
    const auto back = on_host(clipped);
    for (ptrdiff_t k = 0; k < size; ++k) {
        if (n_all->data()[3 * k] != 0) SFEM_TEST_ASSERT(std::abs(room(k, back)) < tol);
    }
    return SFEM_TEST_SUCCESS;
}

// Nodes that slid along a wall and are off it by the rounding of their way are at their bounds; those off by more are not.
int test_node_bounds_rounding() {
    const auto      es      = execution_space();
    const ptrdiff_t n       = 4;
    const real_t    off[n]  = {0, 1, 8, 1000};  // of the rounding of the way, 1
    auto            nodes   = create_host_buffer<idx_t>(n);
    auto            normals = create_host_buffer<real_t>(3 * n), x = create_host_buffer<real_t>(3 * n),
                    g = create_host_buffer<real_t>(3 * n);
    for (ptrdiff_t k = 0; k < n; ++k) {
        nodes->data()[k]       = idx_t(k);
        normals->data()[n + k] = -1;
        x->data()[3 * k]       = 1;
        x->data()[3 * k + 1]   = off[k] * std::numeric_limits<real_t>::epsilon();
        g->data()[3 * k + 1]   = 1;
    }
    auto                bounds  = NodeBounds::create(nodes, n, es);
    const auto          there   = to_space(normals, es);
    const real_t *const rows[3] = {there->data(), there->data() + n, there->data() + 2 * n};
    bounds.set(rows,
               create_buffer<real_t>(n, es)->data(),
               create_buffer<mask_t>(mask_count(3 * n), es)->data(),
               create_buffer<real_t>(3 * n, es)->data());
    auto       there_g = to_space(g, es), free = create_buffer<real_t>(3 * n, es);
    const auto held = bounds.hold(to_space(x, es)->data(), there_g->data(), free->data());
    const auto h    = on_host(bounds.held->normal);
    printf("  %td of %td nodes held\n", held.count, n);
    for (ptrdiff_t k = 0; k < n; ++k) SFEM_TEST_ASSERT((h->data()[3 * k + 1] != 0) == (off[k] < 16));
    return SFEM_TEST_SUCCESS;
}

// Matrices on groups: the codes of one leave its energy in a function that is affine on the whole body, here the rigid
// motions, as it is, which without the frames they do not; the inverse of the last is one where the body is held and where it is
// free, and the same on the device.
int test_affine_matrices() {
    const auto es = execution_space();
    for (const bool held : {true, false}) {
        const auto p          = problem({"LinearElasticity", smesh::TET4, 3, 0.2}, 14, EXECUTION_SPACE_HOST, held);
        auto       options    = affine();
        options.group_nodes   = 30;
        options.group_groups  = 5;
        options.coarsest_dofs = 700;
        const auto spaces     = create_affine_spaces(p.f, EXECUTION_SPACE_HOST, options);
        const int  last       = int(spaces->levels.size());
        const auto modes      = rigid_modes(*spaces);
        SFEM_TEST_ASSERT(last >= 2);
        auto A = amg_matrix(p.f, p.x->data(), EXECUTION_SPACE_HOST);
        for (int l = 1; l <= last; ++l) {
            A           = galerkin(*spaces, l - 1, *A);
            auto matrix = A;
            auto frame  = spaces->levels[l - 1].frame;
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                matrix = on_device(*A);
                frame  = smesh::to_device(frame);
            }
#endif
            const auto codes = product_op(encode(*A, true, spaces->levels[l - 1].frame)), plain = product_op(encode(*A, true));
            const auto there = product_op(encode(*matrix, true, frame));
            double     with = 0, without = 0, on_device = 0;
            auto       size = h_bsr_spmv<count_t, idx_t, float, real_t>(block_rows(*A),
                                                                        A->block_cols_,
                                                                        12,
                                                                        12,
                                                                        A->row_ptr,
                                                                        A->col_idx,
                                                                        create_host_buffer<float>(A->values->size()),
                                                                        real_t(1));
            for (size_t k = 0; k < A->values->size(); ++k) size->values->data()[k] = std::abs(A->values->data()[k]);
            for (int q = 0; q < modes.modes; ++q) {
                auto v = create_host_buffer<real_t>(spaces->levels.back().count() * spaces->functions());
                for (size_t i = 0; i < v->size(); ++i) v->data()[i] = modes.stored->data()[i * modes.modes + q];
                for (int k = last - 1; k >= l; --k) v = applied(prolongation_op(spaces, k), v);
                auto largest = create_host_buffer<real_t>(v->size());
                for (size_t i = 0; i < v->size(); ++i) largest->data()[i] = std::abs(v->data()[i]);
                // Of a body that is free the products are what the terms leave, their rounding.
                const auto   of_terms = applied(size, largest);
                const double energy = dot(v, applied(A, v)), terms = dot(largest, of_terms);
                const auto   Av = applied(codes, v), Av_there = applied(there, v);
                double       apart = 0, most = 0;
                for (size_t i = 0; i < v->size(); ++i) {
                    apart = std::max(apart, std::abs(double(Av->data()[i]) - Av_there->data()[i]));
                    most  = std::max(most, double(of_terms->data()[i]));
                }
                on_device = std::max(on_device, apart / most);
                with      = std::max({with, std::abs(dot(v, Av) - energy) / terms, std::abs(dot(v, Av_there) - energy) / terms});
                without   = std::max(without, std::abs(dot(v, applied(plain, v)) - energy) / terms);
            }
            printf("  %s, level %d, %td dofs: the codes change the energy of a rigid motion by %.1e of its terms, %.1e without "
                   "frames; "
                   "the device's product by %.1e\n",
                   held ? "held" : "free",
                   l,
                   A->rows(),
                   with,
                   without,
                   on_device);
            SFEM_TEST_ASSERT(with < sfem::test::tol(std::ldexp(1., -30), 1e-7) && without > 10 * with);
            SFEM_TEST_ASSERT(on_device < sfem::test::tol(1e-8, 1e-6));
        }

        const ptrdiff_t n       = A->rows();
        const auto      inverse = dense_inverse(*A, modes);
        auto            other   = inverse;
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE)
            other = on_host(dense_inverse(*on_device(*A), rigid_modes(*sfem::to_space(spaces, es))));
#endif
        const auto times = [n](const SharedBuffer<float> &X, const SharedBuffer<real_t> &x) {
            auto y = create_host_buffer<real_t>(n);
            for (ptrdiff_t i = 0; i < n; ++i) {
                double sum = 0;
                for (ptrdiff_t j = 0; j < n; ++j) sum += double(X->data()[i * n + j]) * x->data()[j];
                y->data()[i] = real_t(sum);
            }
            return y;
        };
        const auto   Av   = applied(A, waves(n, 1.7));
        const double here = difference(applied(A, times(inverse, Av)), Av), there = difference(applied(A, times(other, Av)), Av);
        const double apart = difference(times(inverse, Av), times(other, Av));
        printf("  %s: A X A against A by %.1e, by %.1e on the device, the two apart by %.1e\n",
               held ? "held" : "free",
               here,
               there,
               apart);
        SFEM_TEST_ASSERT(here < 1e-3 && there < 1e-3 && apart < 1e-3);
    }
    return SFEM_TEST_SUCCESS;
}

// The nodes of flat tetrahedra are joined, those of the others are not. What a group adds to the inverses of the nodes' own
// blocks makes the inverse of its matrix, with normals held that between the directions orthogonal to them. CG takes about as
// many iterations as without flat tetrahedra.
int test_joined_nodes() {
    const auto es = execution_space();
    {
        const auto regular = problem({"LinearElasticity", smesh::TET4, 3, 1}, 8, EXECUTION_SPACE_HOST);
        const auto level   = smoothed_level(amg_matrix(regular.f, regular.x->data(), EXECUTION_SPACE_HOST));
        // Those at the edges of the box, with one tetrahedron or two.
        const ptrdiff_t count = level.joined ? ptrdiff_t(level.joined->place->size()) : 0;
        printf("  a regular mesh: %td nodes of %td\n", count, regular.n / 3);
        SFEM_TEST_ASSERT(count < regular.n / 3 / 20);
    }
    for (const char *const op : {"LinearElasticity", "Laplace"}) {
        const int       b     = op[1] == 'i' ? 3 : 1;
        const auto      p     = problem({op, smesh::TET4, b, 1, 1, 1, false, 0.02}, 10, EXECUTION_SPACE_HOST);
        const auto      A     = b == 3 ? amg_matrix(p.f, p.x->data(), EXECUTION_SPACE_HOST) : assembled(p);
        const auto      level = smoothed_level(A);
        const ptrdiff_t n     = p.n / b;
        constexpr int   MOST  = JoinedNodes::MOST;
        SFEM_TEST_ASSERT(level.joined && level.joined->groups() > 5);
        const auto        &joined = *level.joined;
        const idx_t *const nodes  = joined.nodes->data();
        std::vector<int>   seen(n, 0);
        ptrdiff_t          count = 0;
        for (ptrdiff_t g = 0; g < joined.groups(); ++g) {
            int size = 0;
            while (size < MOST && nodes[g * MOST + size] != SFEM_IDX_INVALID) ++size;
            SFEM_TEST_ASSERT(size >= 2);
            for (int k = 0; k < MOST; ++k) {
                const idx_t i = nodes[g * MOST + k];
                SFEM_TEST_ASSERT((i == SFEM_IDX_INVALID) == (k >= size) && (k == 0 || k >= size || nodes[g * MOST + k - 1] < i));
                if (k < size) SFEM_TEST_ASSERT(++seen[i] == 1);
            }
            count += size;
        }
        SFEM_TEST_ASSERT(ptrdiff_t(joined.place->size()) == count && count < n / 2);
        for (ptrdiff_t k = 1; k < count; ++k)
            SFEM_TEST_ASSERT(nodes[joined.place->data()[k - 1]] < nodes[joined.place->data()[k]]);

        // H v = (D + what the group adds) v, for v on the groups' nodes; G v the product with the groups' matrices.
        const auto by_inverse = [&](const JoinedNodes &j, const float *const D, const std::vector<real_t> &v) {
            std::vector<real_t> ret(p.n, 0);
            for (ptrdiff_t i = 0; i < p.n; ++i) {
                for (int e = 0; seen[i / b] && e < b; ++e) ret[i] += real_t(D[i * b + e]) * v[i / b * b + e];
            }
            // In parts, as threads do.
            for (ptrdiff_t begin = 0; begin < n; begin += n / 3 + 1)
                add_joined(j, begin, std::min(n, begin + n / 3 + 1), v.data(), ret.data());
            return ret;
        };
        const auto by_matrix = [&](const std::vector<real_t> &v) {
            std::vector<real_t> ret(p.n, 0);
            for (ptrdiff_t at = 0; at < joined.groups() * MOST * MOST; ++at) {
                const idx_t i = nodes[at / MOST], j = nodes[at / MOST / MOST * MOST + at % MOST];
                if (i == SFEM_IDX_INVALID || j == SFEM_IDX_INVALID) continue;
                for (count_t k = A->row_ptr->data()[i]; k < A->row_ptr->data()[i + 1]; ++k) {
                    if (A->col_idx->data()[k] != j) continue;
                    for (int e = 0; e < b * b; ++e)
                        ret[i * b + e / b] += real_t(A->values->data()[k * b * b + e]) * v[j * b + e % b];
                }
            }
            return ret;
        };
        const auto apart = [&](const std::vector<real_t> &x, const std::vector<real_t> &y) {
            double most = 0, largest = 0;
            for (ptrdiff_t i = 0; i < p.n; ++i) {
                most    = std::max(most, std::abs(double(x[i]) - y[i]));
                largest = std::max(largest, std::abs(double(y[i])));
            }
            return most / largest;
        };
        std::vector<real_t> v(p.n, 0);
        for (ptrdiff_t i = 0; i < p.n; ++i) v[i] = seen[i / b] ? std::sin(real_t(0.37) * i) : 0;
        const double inverse = apart(by_inverse(joined, level.inverse_diagonal->data(), by_matrix(v)), v);

        double held = 0, along_them = 0, largest = 0;
        auto   normals = std::shared_ptr<HeldNormals>();
        auto   now     = create_host_buffer<float>(level.inverse_diagonal->size());
        if (b == 3) {
            const auto mask = create_host_buffer<mask_t>(mask_count(p.n));
            p.f->constraints_mask(mask->data());
            normals = some_normals(p.n, mask);
            std::copy_n(level.inverse_diagonal->data(), now->size(), now->data());
            hold_normals(*normals, 3, level.inverse_diagonal->data(), now->data(), EXECUTION_SPACE_HOST);
            hold_joined(*level.joined, normals.get(), now);
            // H G H = H, and no part of H v along a normal.
            const auto H = by_inverse(joined, now->data(), v);
            held         = apart(by_inverse(joined, now->data(), by_matrix(H)), H);
            for (ptrdiff_t k = 0; k < ptrdiff_t(normals->nodes->size()); ++k) {
                real_t dot = 0;
                for (int d = 0; d < 3; ++d)
                    dot += normals->normal->data()[3 * k + d] * H[3 * ptrdiff_t(normals->nodes->data()[k]) + d];
                along_them = std::max(along_them, std::abs(double(dot)));
            }
            for (const real_t h : H) largest = std::max(largest, std::abs(double(h)));
            along_them /= largest;
        }
        double device = 0;
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            const auto there = smoothed_level(on_device(*A));
            SFEM_TEST_ASSERT(there.joined && same(there.joined->nodes, joined.nodes) && same(there.joined->place, joined.place));
            device = std::max(std::abs(double(there.lambda) - level.lambda) / level.lambda,
                              difference(joined.inverse, there.joined->inverse));
            if (normals) hold_joined(*there.joined, to_space(normals, es).get(), smesh::to_device(now));
            device       = std::max(device, difference(joined.beside, there.joined->beside));
            const auto x = create_host_buffer<real_t>(p.n), y = create_host_buffer<real_t>(p.n);
            std::copy(v.begin(), v.end(), x->data());
            add_joined(joined, 0, n, x->data(), y->data());
            const auto d_y = smesh::create_device_buffer<real_t>(p.n);
            d_add_joined(*there.joined, smesh::to_device(x)->data(), d_y->data(), default_device_stream());
            device = std::max(device, difference(y, d_y));
        }
#endif
        printf("  %s: %td nodes of %td in %td groups; off the inverse by %.1e, with normals held %.1e, along them %.1e; "
               "device %.1e\n",
               op,
               count,
               n,
               joined.groups(),
               inverse,
               held,
               along_them,
               device);
        SFEM_TEST_ASSERT(inverse < 1e-3 && held < 1e-3 && along_them < 1e-4 && device < 1e-3);
    }
    for (const auto space : {AMGCoarseSpace::SMOOTHED_MODES, AMGCoarseSpace::AFFINE}) {
        int its[2];
        for (const real_t flat : {real_t(0), real_t(0.01)}) {
            const auto p         = problem({"LinearElasticity", smesh::TET4, 3, 1, 1, 1, false, flat}, 16, es);
            auto       options   = affine();
            options.coarse_space = space;
            SharedBuffer<real_t> x;
            its[flat > 0] = solve(p, create_amg(p.f, p.x, es, options), es, x);
        }
        printf("  %s: %d iterations, %d with flat tetrahedra\n",
               space == AMGCoarseSpace::AFFINE ? "affine" : "aggregation",
               its[0],
               its[1]);
        SFEM_TEST_ASSERT(its[0] > 0 && its[1] > 0 && its[1] <= 2 * its[0]);
    }
    return SFEM_TEST_SUCCESS;
}

// Levels made with no normals held follow those that are: their corrections have no part along them, and CG on the
// rest takes no more iterations than with levels made for them. Once none is held they are again as they were.
int test_affine_normals_of(const smesh::ElemType element, const int elements, const bool assembled) {
    const auto es         = execution_space();
    const auto p          = problem({"LinearElasticity", element, 3, 1}, elements, es);
    auto       options    = affine();
    options.group_groups  = 4;
    options.coarsest_dofs = 200;
    const auto blas       = sfem::blas<real_t>(es);
    auto       mask       = create_buffer<mask_t>(mask_count(p.n), es);
    p.f->constraints_mask(mask->data());
    const auto normals = some_normals(p.n, on_host(mask));
    auto       bounds  = NodeBounds::create(normals->nodes, p.n / 3, es);
    const auto spaces  = create_affine_spaces(p.f, es, options);
    SFEM_TEST_ASSERT(spaces->levels.size() >= 2);
    spaces->normals   = bounds.held;
    const auto matrix = assembled ? amg_matrix(p.f, p.x->data(), es) : nullptr;
    const auto mesh   = assembled ? nullptr : create_element_level(p.f, p.x->data(), p.A, *spaces->corners);
    const auto create = [&]() {
        return assembled ? AffineMultigrid::create(spaces, matrix, options) : AffineMultigrid::create(spaces, *mesh, options);
    };
    const auto levels = create();
    const auto cycle  = [&](const AffineMultigrid &m, const SharedBuffer<real_t> &r) {
        auto z = create_buffer<real_t>(p.n, es);
        m.cycle()->apply(r->data(), z->data());
        return z;
    };
    const auto before = cycle(*levels, p.b);
    // With the scalars of the K-cycle on the host, and for a residual of zero, which has no step along it.
    const auto steps              = levels->cycle()->krylov_steps;
    levels->cycle()->krylov_steps = {};
    const double by_host          = difference(before, cycle(*levels, p.b));
    levels->cycle()->krylov_steps = steps;
    const auto   zeros            = create_buffer<real_t>(p.n, es);
    const double of_zero          = blas->norm2(p.n, cycle(*levels, zeros)->data());
    SFEM_TEST_ASSERT(bool(steps.first) == (es == EXECUTION_SPACE_DEVICE));
    SFEM_TEST_ASSERT(by_host < sfem::test::tol(1e-10, 1e-4));
    SFEM_TEST_ASSERT(of_zero == 0);
    // Made for the corrections alone.
    const auto unsmoothed =
            assembled ? AffineMultigrid::create(spaces, matrix, options, nullptr, false)
                      : AffineMultigrid::create(
                                spaces, *create_element_level(p.f, p.x->data(), p.A, *spaces->corners, {}, false), options);
    const auto corrections_differ = [&]() {
        SharedBuffer<real_t> z[2];
        for (const int alone : {0, 1}) {
            z[alone] = create_buffer<real_t>(p.n, es);
            if ((alone ? unsmoothed : levels)->cycle()->correct(p.b->data(), z[alone]->data()) != SFEM_SUCCESS) return 1.;
        }
        return difference(z[0], z[1]);
    };
    double corrections = corrections_differ();

    const ptrdiff_t count = normals->normal->size();
    blas->copy(count, to_space(normals->normal, es)->data(), bounds.held->normal->data());
    levels->update_normals(false);
    unsmoothed->update_normals(false);
    corrections = std::max(corrections, corrections_differ());
    levels->update_normals();
    auto b = create_buffer<real_t>(p.n, es);
    blas->copy(p.n, p.b->data(), b->data());
    bounds.remove_held(b->data());
    const auto   z       = on_host(cycle(*levels, b));
    const double past    = along(*normals, z);
    double       largest = 0;
    for (ptrdiff_t i = 0; i < p.n; ++i) largest = std::max(largest, std::abs(double(z->data()[i])));

    const auto op = make_op<real_t>(
            p.n,
            p.n,
            [&](const real_t *const x, real_t *const y) {
                p.A->apply(x, y);
                bounds.remove_held(y);
            },
            es);
    int                  its[2];
    SharedBuffer<real_t> x[2];
    for (const int fresh : {0, 1}) {
        const auto m  = fresh ? create() : levels;
        auto       cg = create_cg<real_t>(op, es);
        cg->set_preconditioner_op(m->cycle());
        cg->verbose = false;
        cg->set_rtol(by_precision<real_t>(1e-8, 1e-4));
        cg->set_atol(0);
        cg->set_max_it(200);
        x[fresh] = create_buffer<real_t>(p.n, es);
        SFEM_TEST_ASSERT(cg->apply(b->data(), x[fresh]->data()) == SFEM_SUCCESS);
        its[fresh] = cg->iterations();
    }
    const double apart = relative_difference(x[0], x[1], es);

    blas->zeros(count, bounds.held->normal->data());
    levels->update_normals();
    const double undone = difference(before, cycle(*levels, p.b));
    printf("  %s%s, %td dofs: along the normals %.1e of the correction, %d iterations with the levels updated, %d with new "
           "ones, %.1e apart; undone %.1e; without the finest smoother %.1e; with the scalars on the host %.1e\n",
           type_to_string(element),
           assembled ? "" : " from its elements",
           p.n,
           past / largest,
           its[0],
           its[1],
           apart,
           undone,
           corrections,
           by_host);
    SFEM_TEST_ASSERT(corrections < sfem::test::tol(1e-10, 1e-4));
    SFEM_TEST_ASSERT(past < 1e-5 * largest);
    SFEM_TEST_ASSERT(its[0] <= its[1] + 2 && its[1] <= 30);
    SFEM_TEST_ASSERT(apart < sfem::test::tol(1e-6, 1e-2));
    SFEM_TEST_ASSERT(undone < sfem::test::tol(1e-10, 1e-4));
    return SFEM_TEST_SUCCESS;
}

// A cycle is its smoothing, the coarse levels' correction (Multigrid::correct) and its smoothing again.
int test_cycle_by_parts() {
    const auto es = execution_space();
    for (const auto space : {AMGCoarseSpace::AFFINE, AMGCoarseSpace::SMOOTHED_MODES}) {
        const auto p         = problem({"LinearElasticity", smesh::HEX8, 3, 1}, 12, es);
        auto       options   = affine();
        options.coarse_space = space;
        const auto blas      = sfem::blas<real_t>(es);
        const auto cycle     = create_amg(p.f, p.x, es, options);
        SFEM_TEST_ASSERT(cycle != nullptr && cycle->n_levels() > 1);
        const auto whole = create_buffer<real_t>(p.n, es), parts = create_buffer<real_t>(p.n, es),
                   left = create_buffer<real_t>(p.n, es), correction = create_buffer<real_t>(p.n, es);
        cycle->apply(p.b->data(), whole->data());
        const auto smoother = cycle->smoothers()[0], A = cycle->operators()[0];
        smoother->apply(p.b->data(), parts->data());
        A->apply(parts->data(), left->data());
        blas->axpby(p.n, 1, p.b->data(), -1, left->data());
        SFEM_TEST_ASSERT(cycle->correct(left->data(), correction->data()) == SFEM_SUCCESS);
        const double size = blas->norm2(p.n, correction->data()) / blas->norm2(p.n, whole->data());
        blas->axpy(p.n, 1, correction->data(), parts->data());
        smoother->apply(p.b->data(), parts->data());
        const double apart = relative_difference(whole, parts, es);
        printf("  %s, %d levels: %.1e apart, the correction %.2f of the cycle's\n",
               space == AMGCoarseSpace::AFFINE ? "affine" : "aggregation",
               cycle->n_levels(),
               apart,
               size);
        SFEM_TEST_ASSERT(size > 0.1);
        SFEM_TEST_ASSERT(apart < sfem::test::tol(1e-12, 1e-4));
    }
    return SFEM_TEST_SUCCESS;
}

int test_affine_normals() {
    SFEM_TEST_ASSERT(test_affine_normals_of(smesh::TET4, 16, true) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(test_affine_normals_of(smesh::TET10, 10, true) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(test_affine_normals_of(smesh::TET10, 10, false) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// The level of a mesh of TET10 from its elements' tangents is the one from its assembled matrix, with blocks added at the
// nodes and a mass on the diagonal too.
int test_element_level() {
    const auto es = execution_space();
    for (const char *const op : {"LinearElasticity", "NeoHookeanOgden", "MooneyRivlinProny"}) {
        for (const bool more : {false, true}) {
            // With more, of two blocks, too.
            auto p = problem({op, smesh::TET10, 3, 0.5, 1, 1, more}, 8, es);
            SFEM_TEST_ASSERT(p.f->space()->mesh()->n_blocks() == (more ? 2 : 1));
            const auto steps = std::dynamic_pointer_cast<TimeSteppable>(p.op);
            if (more && steps) {
                const auto scheme = std::make_shared<NewmarkScheme>(p.f->space(), es);
                scheme->set_density(2);
                SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);
                scheme->begin_step(0, real_t(0.1));
                steps->set_time_scheme(scheme);
            }
            const auto corners = create_affine_spaces(p.f, es, affine())->corners;
            // As those of an obstacle: at some nodes, not all of them positive.
            const auto    extra = waves(2 * p.n, 0.7);
            AddNodeBlocks add;
            for (ptrdiff_t i = 0; i < 2 * p.n; ++i) extra->data()[i] *= (i / 6) % 5 == 0 ? real_t(0.02) : 0;
            const auto there = to_space(extra, es);
            if (more) {
                add = [&](real_t *const blocks) {
                    sfem::blas<real_t>(es)->axpy(2 * p.n, 1, there->data(), blocks);
                    return SFEM_SUCCESS;
                };
            }
            const auto A = amg_matrix(p.f, p.x->data(), es, add);
            SFEM_TEST_ASSERT(A && element_level_supported(*p.f, corners.get()));
            // The product that a solver has: the columns of the held dofs are still in it.
            const auto K     = more ? std::shared_ptr<Operator<real_t>>(A) : p.A;
            const auto level = create_element_level(p.f, p.x->data(), K, *corners, add);
            SFEM_TEST_ASSERT(level != nullptr);
            const auto   reference = smoothed_level(A);
            const auto   product   = galerkin(*corners, *A);
            const double matrix    = difference(on_host(product->values), on_host(level->corners->values)),
                         inverse   = difference(on_host(reference.inverse_diagonal), on_host(level->inverse_diagonal));
            printf("  %s%s: the corners' matrix differs by %.1e, the inverse blocks by %.1e, lambda %g and %g\n",
                   op,
                   more && steps ? " with a mass and more at some nodes"
                   : more        ? " with more at some nodes"
                                 : "",
                   matrix,
                   inverse,
                   double(reference.lambda),
                   double(level->lambda));
            SFEM_TEST_ASSERT(matrix < 2e-6 && inverse < 1e-5);
            SFEM_TEST_ASSERT(std::abs(level->lambda - reference.lambda) < 0.03 * reference.lambda);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Several inner products in one pass.
int test_dots() {
    const auto es   = execution_space();
    const auto blas = sfem::blas<real_t>(es);
    for (const ptrdiff_t n : {ptrdiff_t(0), ptrdiff_t(1), ptrdiff_t(100003)}) {
        const auto          a = to_space(waves(n, 0.3), es), b = to_space(waves(n, 1.1), es), c = to_space(waves(n, 2.9), es);
        const real_t *const l[4] = {a->data(), b->data(), c->data(), a->data()}, *const r[4] = {a->data(),
                                                                                                c->data(),
                                                                                                c->data(),
                                                                                                b->data()};
        for (int count = 1; count <= 4; ++count) {
            real_t sums[4];
            blas->dots(count, n, l, r, sums);
            for (int i = 0; i < count; ++i) {
                SFEM_TEST_ASSERT(std::abs(double(sums[i]) - blas->dot(n, l[i], r[i])) <=
                                 sfem::test::tol(1e-11, 1e-4) * std::max<double>(n, 1));
            }
        }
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
    SFEM_RUN_TEST(test_aggregates_of_a_graph_that_is_not_symmetric);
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
    SFEM_RUN_TEST(test_barely_held_bodies);
    SFEM_RUN_TEST(test_slender_beam);
    SFEM_RUN_TEST(test_softest_held_bodies);
    SFEM_RUN_TEST(test_matrix_free_finest_level);
    SFEM_RUN_TEST(test_affine_spaces);
    SFEM_RUN_TEST(test_affine_iterations);
    SFEM_RUN_TEST(test_affine_many_bodies);
    SFEM_RUN_TEST(test_node_bounds);
    SFEM_RUN_TEST(test_node_bounds_rounding);
    SFEM_RUN_TEST(test_affine_matrices);
    SFEM_RUN_TEST(test_joined_nodes);
    SFEM_RUN_TEST(test_cycle_by_parts);
    SFEM_RUN_TEST(test_affine_normals);
    SFEM_RUN_TEST(test_element_level);
    SFEM_RUN_TEST(test_dots);
#ifdef SFEM_ENABLE_CUDA
    SFEM_RUN_TEST(test_device_steps);
    SFEM_RUN_TEST(test_row_too_wide_for_the_device);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
