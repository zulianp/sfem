// Time to solution of algebraic multigrid against CG with (block) Jacobi, set-up included, at the same
// true residual: each solver stops in a norm of its own, so its tolerance is first moved until the true
// residual is just below the target. One CSV row per solver:
//   problem,element,layout,space,dofs,solver,setup_s,solve_s,total_s,iterations,relative_residual
//
//   SFEM_BENCH_PROBLEM=Laplace        or LinearElasticity
//   SFEM_ELEM_TYPE=HEX8               any 3D element create_cube makes
//   SFEM_BENCH_N=32                   elements along y and z
//   SFEM_BENCH_LENGTH=1               length of the box along x, the elements stay cubes
//   SFEM_BENCH_STRETCH=1              the box, and its elements, scaled along z
//   SFEM_BENCH_MESH=                  a mesh folder instead of the box
//   SFEM_BENCH_SOLVERS=cg,amg         comma separated; the options of amg as amg:steps=3:band=0.2 (amg_options)
//   SFEM_BENCH_LAYOUT=standard        or packed, of the matrix-free operator
//   SFEM_BENCH_RTOL=1e-8              of the true residual
//   SFEM_BENCH_REPEAT=3               the fastest solve and set-up of that many
//   SFEM_EXECUTION_SPACE=host         or device

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_aliases.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "sfem_mask.hpp"
#include "smesh_env.hpp"
#include "smesh_mesh_reorder.hpp"

#ifdef SFEM_ENABLE_AMG
#include "mg_builder.hpp"
#include "sfem_amg.hpp"
#include "sfem_CooSym.hpp"
#endif

using namespace sfem;

namespace {

    struct Problem {
        std::shared_ptr<Function>         f;
        std::shared_ptr<Operator<real_t>> A;
        SharedBuffer<real_t>              b;
        ExecutionSpace                    es;
        real_t                            rtol;
        int                               max_it;
        ptrdiff_t                         n;
        int                               block_size;
    };

    struct Solver {
        std::function<int(const real_t *, real_t *)> solve;  // returns the iterations
        std::function<void(real_t)>                  set_rtol;
        explicit operator bool() const { return bool(solve); }
    };

    double true_residual(const Problem &p, const SharedBuffer<real_t> &x) {
        auto blas = sfem::blas<real_t>(p.es);
        auto r    = create_buffer<real_t>(p.n, p.es);
        blas->zeros(p.n, r->data());
        p.A->apply(x->data(), r->data());
        blas->axpby(p.n, 1, p.b->data(), -1, r->data());
        return blas->norm2(p.n, r->data()) / blas->norm2(p.n, p.b->data());
    }

    // Moves the solver's tolerance, of its own norm, until the true residual is 0.3 to 1 times p.rtol; returns it.
    real_t calibrate(const Problem &p, const Solver &solver, const SharedBuffer<real_t> &x) {
        auto   blas = sfem::blas<real_t>(p.es);
        real_t rtol = p.rtol;
        for (int k = 0; k < 8; k++) {
            solver.set_rtol(rtol);
            blas->zeros(p.n, x->data());
            solver.solve(p.b->data(), x->data());
            const double got = true_residual(p, x);
            if (!std::isfinite(got) || (got <= p.rtol && got >= 0.3 * p.rtol)) break;
            // Below the target after a step up from above it: a method that converges in large steps.
            if (k >= 4 && got <= p.rtol) break;
            rtol *= std::min(30., std::max(0.02, 0.6 * p.rtol / got));
        }
        return rtol;
    }

    Solver cg_with(const Problem &p, const std::shared_ptr<Operator<real_t>> &M) {
        auto cg = create_cg<real_t>(p.A, p.es);
        cg->set_preconditioner_op(M);
        cg->set_rtol(p.rtol);
        cg->set_atol(0);
        cg->set_max_it(p.max_it);
        cg->verbose = false;
        return {[cg](const real_t *b, real_t *x) {
                    cg->apply(b, x);
                    return cg->iterations();
                },
                [cg](const real_t rtol) { cg->set_rtol(rtol); }};
    }

    std::shared_ptr<Operator<real_t>> jacobi(const Problem &p) {
        if (p.block_size == 1) {
            auto d = create_buffer<real_t>(p.n, p.es);
            p.f->hessian_diag(nullptr, d->data());
            p.f->set_value_to_constrained_dofs(1, d->data());
            return create_inverse_diagonal_scaling(d, p.es);
        }
        auto d    = create_buffer<real_t>(p.n / 3 * 6, p.es);
        auto mask = create_buffer<mask_t>(mask_count(p.n), p.es);
        p.f->hessian_block_diag_sym(nullptr, d->data());
        p.f->constraints_mask(mask->data());
        auto M = create_shiftable_block_sym_jacobi(p.block_size, d, mask, p.es);
        M->set_relaxation_parameter(1);
        return M;
    }

#ifdef SFEM_ENABLE_AMG
    // Of "amg:steps=3:band=0.2".
    AMGOptions amg_options(const std::string &name) {
        AMGOptions ret;
        const auto value = [&](const std::string &key, const double otherwise) {
            const auto at = name.find(":" + key + "=");
            return at == std::string::npos ? otherwise : atof(&name[at + key.size() + 2]);
        };
        ret.strength             = value("strength", ret.strength);
        ret.prolongation_damping = value("damping", ret.prolongation_damping);
        ret.smoothing_steps      = value("steps", ret.smoothing_steps);
        ret.smoother_band        = value("band", ret.smoother_band);
        ret.coarsest_dofs        = value("coarsest", ret.coarsest_dofs);
        ret.verbose              = value("verbose", ret.verbose) != 0;
        return ret;
    }

    // Pairwise aggregation, piecewise constant interpolation.
    std::shared_ptr<Multigrid<real_t>> pairwise(const Problem &p, const real_t coarsening) {
        auto graph    = p.f->space()->mesh()->node_to_node_graph_upper_triangular();
        auto diag     = create_host_buffer<real_t>(p.n);
        auto off_diag = create_host_buffer<real_t>(graph->nnz());
        auto row      = create_host_buffer<idx_t>(graph->nnz());
        p.f->hessian_crs_sym(nullptr, graph->rowptr()->data(), graph->colidx()->data(), diag->data(), off_diag->data());
        for (ptrdiff_t i = 0; i < p.n; i++) {
            for (count_t k = graph->rowptr()->data()[i]; k < graph->rowptr()->data()[i + 1]; k++) row->data()[k] = i;
        }
        auto mask = create_host_buffer<mask_t>(mask_count(p.n));
        p.f->constraints_mask(mask->data());
        auto coo       = h_coosym<idx_t, real_t>(mask, row, graph->colidx(), off_diag, diag);
        auto near_null = create_host_buffer<real_t>(p.n);
        auto amg       = builder(coarsening, mask, near_null, coo);
        amg->verbose   = false;
        amg->set_atol(0);
        return amg;
    }
#endif

    Solver build(const std::string &name, const Problem &p) {
        if (name == "cg") return cg_with(p, jacobi(p));
#ifdef SFEM_ENABLE_AMG
        if (name.rfind("amg", 0) == 0) return cg_with(p, create_amg(p.f, nullptr, p.A, p.es, amg_options(name)));
        if (name == "pwc" || name == "pwc_cg") {
            if (p.es != EXECUTION_SPACE_HOST || p.block_size != 1) return {};
            if (name == "pwc_cg") {
                auto amg = pairwise(p, smesh::Env::read("SFEM_BENCH_PWC_COARSENING", real_t(7.5)));
                amg->set_max_it(1);
                amg->set_initial_guess_zero(true);
                auto M = make_op<real_t>(
                        p.n,
                        p.n,
                        [amg, n = p.n](const real_t *r, real_t *z) {
#pragma omp parallel for
                            for (ptrdiff_t i = 0; i < n; i++) z[i] = 0;
                            amg->apply(r, z);
                        },
                        p.es);
                return cg_with(p, M);
            }
            auto amg = pairwise(p, smesh::Env::read("SFEM_BENCH_PWC_COARSENING", real_t(7.5)));
            amg->set_max_it(1000);
            amg->set_rtol(p.rtol);
            return {[amg](const real_t *b, real_t *x) {
                        amg->apply(b, x);
                        return amg->iterations();
                    },
                    [amg](const real_t rtol) { amg->set_rtol(rtol); }};
        }
#endif
        return {};
    }

    std::shared_ptr<Mesh> create_mesh(const smesh::ElemType element) {
        const auto folder = smesh::Env::read_string("SFEM_BENCH_MESH", std::string());
        auto       comm   = Communicator::world();
        if (!folder.empty()) return Mesh::create_from_file(comm, smesh::Path(folder));
        const int    n       = smesh::Env::read("SFEM_BENCH_N", 32);
        const int    length  = smesh::Env::read("SFEM_BENCH_LENGTH", 1);
        const geom_t stretch = smesh::Env::read("SFEM_BENCH_STRETCH", geom_t(1));
        return Mesh::create_cube(comm, element, n * length, n, n, 0, 0, 0, length, 1, stretch);
    }

}  // namespace

int main(int argc, char **argv) {
    auto ctx = sfem::initialize(argc, argv);

    const auto            name    = smesh::Env::read_string("SFEM_BENCH_PROBLEM", std::string("Laplace"));
    const auto            layout  = smesh::Env::read_string("SFEM_BENCH_LAYOUT", std::string("standard"));
    const auto            solvers = smesh::Env::read_string("SFEM_BENCH_SOLVERS", std::string("cg,pwc_cg"));
    const smesh::ElemType element = smesh::Env::read("SFEM_ELEM_TYPE", smesh::ElemType::HEX8);
    const int             repeat  = smesh::Env::read("SFEM_BENCH_REPEAT", 3);
    const auto            es      = smesh::Env::read_string("SFEM_EXECUTION_SPACE", std::string("host")) == "device"
                                            ? EXECUTION_SPACE_DEVICE
                                            : EXECUTION_SPACE_HOST;

    auto mesh = create_mesh(element);
    smesh::SFC::create_from_env()->reorder(*mesh);

    Problem p;
    p.es         = es;
    p.block_size = name == "Laplace" ? 1 : 3;
    p.rtol       = smesh::Env::read("SFEM_BENCH_RTOL", real_t(1e-8));
    p.max_it     = smesh::Env::read("SFEM_BENCH_MAX_IT", 100000);

    // The first face of the box along x, or the nodes within a hundredth of the mesh's length of it.
    auto         points = mesh->points()->data();
    geom_t       lo = points[0][0], hi = points[0][0];
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); i++) {
        lo = std::min(lo, points[0][i]);
        hi = std::max(hi, points[0][i]);
    }
    const geom_t at   = lo + geom_t(1e-5) * (hi - lo);
    auto         left = Sideset::create_from_selector(mesh, [=](const geom_t x, const geom_t, const geom_t) { return x < at; });

    auto fs = layout == "packed"
                      ? FunctionSpace::create(FunctionSpace::PackedMesh::create(mesh, {}, true, 0), p.block_size)
                      : FunctionSpace::create(mesh, p.block_size);
    std::vector<DirichletConditions::Condition> conditions;
    for (int d = 0; d < p.block_size; d++) conditions.push_back({.sidesets = left, .value = 0, .component = d});

    p.f     = Function::create(fs);
    auto op = create_op(fs, name, es);
    op->initialize();
    p.f->add_operator(op);
    p.f->add_constraint(create_dirichlet_conditions(fs, conditions, es));
    p.n = fs->n_dofs();
    p.A = create_linear_operator(op_type::MATRIX_FREE, p.f, nullptr, es);

    // A constant load: along the last axis for elasticity.
    auto h_b = create_host_buffer<real_t>(p.n);
    for (ptrdiff_t i = p.block_size - 1; i < p.n; i += p.block_size) h_b->data()[i] = 1;
#ifdef SFEM_ENABLE_CUDA
    p.b = es == EXECUTION_SPACE_DEVICE ? smesh::to_device(h_b) : h_b;
#else
    p.b = h_b;
#endif
    p.f->apply_constraints(p.b->data());

    auto blas = sfem::blas<real_t>(es);
    auto x    = create_buffer<real_t>(p.n, es);

    std::string rest = solvers + ",";
    while (!rest.empty()) {
        const std::string solver = rest.substr(0, rest.find(','));
        rest                     = rest.substr(rest.find(',') + 1);

        double setup = std::numeric_limits<double>::max(), solve = setup;
        int    iterations = 0;
        real_t rtol       = 0;
        bool   exists     = true;
        for (int r = 0; r < repeat && exists; r++) {
            device_synchronize();
            double t      = smesh::time_seconds();
            auto   s = build(solver, p);
            device_synchronize();
            setup  = std::min(setup, smesh::time_seconds() - t);
            exists = bool(s);
            if (!exists) break;
            if (r == 0) rtol = calibrate(p, s, x);
            s.set_rtol(rtol);
            for (int k = 0; k < 2; k++) {
                blas->zeros(p.n, x->data());
                device_synchronize();
                t          = smesh::time_seconds();
                iterations = s.solve(p.b->data(), x->data());
                device_synchronize();
                solve = std::min(solve, smesh::time_seconds() - t);
            }
        }
        if (!exists) {
            fprintf(stderr, "bench_amg: no solver %s for this problem\n", solver.c_str());
            continue;
        }
        printf("ROW,%s,%s,%s,%s,%td,%s,%.5g,%.5g,%.5g,%d,%.3g\n",
               name.c_str(),
               type_to_string(mesh->element_type(0)),
               layout.c_str(),
               es == EXECUTION_SPACE_DEVICE ? "device" : "host",
               p.n,
               solver.c_str(),
               setup,
               solve,
               setup + solve,
               iterations,
               true_residual(p, x));
        fflush(stdout);
    }
    return EXIT_SUCCESS;
}
