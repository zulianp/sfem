// Time to solution of algebraic multigrid against CG with (block) Jacobi, set-up included, at the same
// true residual: each solver stops in a norm of its own, so its tolerance is first moved until the true
// residual is just below the target. One CSV row per solver:
//   problem,element,layout,space,dofs,solver,setup_s,setup_again_s,solve_s,total_s,iterations,relative_residual,ranks
// setup_s is the first set-up, the graph of the matrix included where no solver before needed it; total_s = setup_s + solve_s
//
//   SFEM_BENCH_PROBLEM=Laplace        or LinearElasticity
//   SFEM_ELEM_TYPE=HEX8               any 3D element create_cube makes
//   SFEM_BENCH_N=32                   elements along y and z
//   SFEM_BENCH_LENGTH=1               length of the box along x, the elements stay cubes
//   SFEM_BENCH_STRETCH=1              the box, and its elements, scaled along z
//   SFEM_BENCH_MESH=                  a mesh folder instead of the box, each of its bodies held at one end
//   SFEM_BENCH_SOLVERS=cg,amg         comma separated; the options of amg as amg:steps=3:band=0.2 (amg_options),
//                                     amg:matrix_free its finest level with CG's operator, without the matrix
//   SFEM_BENCH_FORMAT=MF              CG's operator: matrix-free, or INEXACT, BSR ... (create_linear_operator)
//   SFEM_BENCH_LAYOUT=standard        or packed, of the matrix-free operator
//   SFEM_BENCH_RTOL=1e-8              of the true residual
//   SFEM_BENCH_REPEAT=3               setup_again_s and solve_s are the fastest of that many
//   SFEM_EXECUTION_SPACE=host         or device
//
// On several ranks the times are the slowest rank's. On the device CG then applies the matrix.

#include <algorithm>
#include <array>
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
#include "sfem_amg.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "sfem_mask.hpp"
#include "smesh_env.hpp"
#include "smesh_mesh_reorder.hpp"

using namespace sfem;

namespace {

    struct Problem {
        std::shared_ptr<Function>         f;
        std::shared_ptr<Operator<real_t>> A;
        SharedBuffer<real_t>              b;
        ExecutionSpace                    es;
        real_t                            rtol;
        int                               max_it;
        ptrdiff_t                         n;      // on this rank, those of others included
        ptrdiff_t                         owned;  // here
        int                               block_size;
        std::shared_ptr<Communicator>     comm;

        double norm(const SharedBuffer<real_t> &v) const {
            const double here = blas<real_t>(es)->dot(owned, v->data(), v->data());
            return std::sqrt(comm->sum(here));
        }

        // Once every rank is here and its device is idle.
        double time() const {
            device_synchronize();
            comm->barrier();
            return smesh::time_seconds();
        }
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
        return p.norm(r) / p.norm(p.b);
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
        const auto owned = [](const SharedBuffer<real_t> &d, const ptrdiff_t n) {
            return Buffer<real_t>::own(n, d->data(), [d](void *) {}, d->mem_space());
        };
        if (p.block_size == 1) {
            auto d = create_buffer<real_t>(p.n, p.es);
            p.f->hessian_diag(nullptr, d->data());
            p.f->set_value_to_constrained_dofs(1, d->data());
            return create_inverse_diagonal_scaling(owned(d, p.owned), p.es);
        }
        auto d    = create_buffer<real_t>(p.n / 3 * 6, p.es);
        auto mask = create_buffer<mask_t>(mask_count(p.n), p.es);
        p.f->hessian_block_diag_sym(nullptr, d->data());
        p.f->constraints_mask(mask->data());
        auto M = create_shiftable_block_sym_jacobi(p.block_size, owned(d, p.owned / 3 * 6), mask, p.es);
        M->set_relaxation_parameter(1);
        return M;
    }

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
        ret.gathered_dofs        = value("gathered", ret.gathered_dofs);
        ret.verbose              = value("verbose", ret.verbose) != 0;
        ret.group_nodes          = value("nodes", ret.group_nodes);
        ret.group_groups         = value("groups", ret.group_groups);
        if (name.find(":affine") != std::string::npos) ret.coarse_space = AMGCoarseSpace::AFFINE;
        return ret;
    }

    Solver build(const std::string &name, const Problem &p) {
        if (name == "cg") return cg_with(p, jacobi(p));
        // The finest level matrix-free: "amg:matrix_free".
        const bool matrix_free = name.find(":matrix_free") != std::string::npos;
        if (name.rfind("amg", 0) == 0) {
            const auto options = amg_options(name);
            // The coarse spaces are the mesh's: made once, as in a nonlinear solve.
            static std::shared_ptr<AffineSpaces> spaces;
            static std::string                   spaces_of;
            if (options.coarse_space == AMGCoarseSpace::AFFINE && spaces_of != name) {
                spaces    = create_affine_spaces(p.f, p.es, options);
                spaces_of = name;
            }
            return cg_with(p, create_amg(p.f, nullptr, p.es, options, matrix_free ? p.A : nullptr, spaces));
        }
        return {};
    }

    std::shared_ptr<Mesh> create_mesh(const smesh::ElemType element) {
        const auto folder = smesh::Env::read_string("SFEM_BENCH_MESH", std::string());
        auto       comm   = Communicator::world();
        if (!folder.empty()) {
            const auto mesh = Mesh::create_from_file(comm, smesh::Path(folder));
            return element == smesh::TET10 && mesh->element_type(0) == smesh::TET4 ? smesh::promote_to(element, mesh) : mesh;
        }
        const int    n       = smesh::Env::read("SFEM_BENCH_N", 32);
        const int    length  = smesh::Env::read("SFEM_BENCH_LENGTH", 1);
        const geom_t stretch = smesh::Env::read("SFEM_BENCH_STRETCH", geom_t(1));
        return Mesh::create_cube(comm, element, n * length, n, n, 0, 0, 0, length, 1, stretch);
    }

    // Of each connected body the nodes at its lower end along x, up to `fraction` of its length: the face of
    // a box. A body no one holds would leave the problem singular. From the elements, not the graph of the
    // nodes: that one belongs to the set-up that is timed.
    SharedBuffer<idx_t> held_nodes(const Mesh &mesh, const double fraction, const bool says = true) {
        const auto      x     = mesh.points()->data()[0];
        const ptrdiff_t n     = mesh.n_nodes();
        auto            body_ = create_host_buffer<idx_t>(n);
        idx_t *const    body  = body_->data();
        for (ptrdiff_t i = 0; i < n; i++) body[i] = i;
        const auto root = [body](idx_t i) {
            while (body[i] != i) i = body[i] = body[body[i]];
            return i;
        };
        for (size_t b = 0; b < mesh.n_blocks(); b++) {
            const auto elements = mesh.elements(b);
            for (size_t v = 1; v < elements->extent(0); v++) {
                for (size_t e = 0; e < elements->extent(1); e++) {
                    const idx_t one = root(elements->data()[0][e]), other = root(elements->data()[v][e]);
                    body[std::max(one, other)] = std::min(one, other);
                }
            }
        }
        auto lo = create_host_buffer<geom_t>(n), hi = create_host_buffer<geom_t>(n);
        for (ptrdiff_t i = 0; i < n; i++) lo->data()[i] = hi->data()[i] = x[i];
        ptrdiff_t n_bodies = 0, n_held = 0;
        for (ptrdiff_t i = 0; i < n; i++) {
            const idx_t r = root(i);
            n_bodies += r == i;
            lo->data()[r] = std::min(lo->data()[r], x[i]);
            hi->data()[r] = std::max(hi->data()[r], x[i]);
        }
        auto held = create_host_buffer<idx_t>(n);
        for (ptrdiff_t i = 0; i < n; i++) {
            const idx_t r = root(i);
            if (x[i] <= lo->data()[r] + geom_t(fraction) * (hi->data()[r] - lo->data()[r])) held->data()[n_held++] = i;
        }
        if (says) printf("%td bodies, %td of %td nodes held\n", n_bodies, n_held, n);
        auto ret = create_host_buffer<idx_t>(n_held);
        std::copy(held->data(), held->data() + n_held, ret->data());
        return ret;
    }

    // The same of a mesh over the ranks: the nodes at the points of those of the whole mesh.
    SharedBuffer<idx_t> held_nodes_here(const Mesh &mesh, const Mesh &whole, const double fraction) {
        using Point   = std::array<geom_t, 3>;
        const auto at = [](const Mesh &m, const ptrdiff_t i) {
            const auto x = m.points()->data();
            return Point{x[0][i], x[1][i], x[2][i]};
        };
        const auto         held = held_nodes(whole, fraction, mesh.comm()->rank() == 0);
        std::vector<Point> points;
        for (size_t k = 0; k < held->size(); k++) points.push_back(at(whole, held->data()[k]));
        std::sort(points.begin(), points.end());
        std::vector<idx_t> here;
        for (ptrdiff_t i = 0; i < mesh.distributed()->n_nodes_owned(); i++) {
            if (std::binary_search(points.begin(), points.end(), at(mesh, i))) here.push_back(i);
        }
        auto ret = create_host_buffer<idx_t>(here.size());
        std::copy(here.begin(), here.end(), ret->data());
        return ret;
    }

    // The end of a box, on any number of ranks.
    SharedBuffer<idx_t> held_face(const Mesh &mesh) {
        const auto      x      = mesh.points()->data()[0];
        const ptrdiff_t n      = mesh.is_distributed() ? mesh.distributed()->n_nodes_owned() : mesh.n_nodes();
        ptrdiff_t       n_held = 0;
        for (ptrdiff_t i = 0; i < n; i++) n_held += x[i] < 1e-5;
        auto ret = create_host_buffer<idx_t>(n_held);
        n_held   = 0;
        for (ptrdiff_t i = 0; i < n; i++) {
            if (x[i] < 1e-5) ret->data()[n_held++] = i;
        }
        return ret;
    }

}  // namespace

int main(int argc, char **argv) {
    auto ctx = sfem::initialize(argc, argv);

    const auto            name    = smesh::Env::read_string("SFEM_BENCH_PROBLEM", std::string("Laplace"));
    const auto            layout  = smesh::Env::read_string("SFEM_BENCH_LAYOUT", std::string("standard"));
    const auto            solvers = smesh::Env::read_string("SFEM_BENCH_SOLVERS", std::string("cg,amg"));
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

    auto fs = layout == "packed"
                      ? FunctionSpace::create(FunctionSpace::PackedMesh::create(mesh, {}, true, 0), p.block_size)
                      : FunctionSpace::create(mesh, p.block_size);
    const auto folder = smesh::Env::read_string("SFEM_BENCH_MESH", std::string());
    const auto held = folder.empty() ? held_face(*mesh)
                      : !mesh->is_distributed()
                              ? held_nodes(*mesh, 0.01)
                              : held_nodes_here(*mesh, *Mesh::create_from_file(Communicator::self(), smesh::Path(folder)), 0.01);
    std::vector<DirichletConditions::Condition> conditions;
    for (int d = 0; d < p.block_size; d++) conditions.push_back({.nodeset = held, .value = 0, .component = d});

    p.f     = Function::create(fs);
    auto op = create_op(fs, name, es);
    op->initialize();
    p.f->add_operator(op);
    p.f->add_constraint(create_dirichlet_conditions(fs, conditions, es));
    p.n     = fs->n_dofs();
    p.owned = fs->n_dofs_owned();
    p.comm  = mesh->comm();
    // The operator CG applies, and the finest level of "amg:matrix_free".
    const std::string format = smesh::Env::read_string(
            "SFEM_BENCH_FORMAT",
            std::string(es == EXECUTION_SPACE_DEVICE && p.comm->size() > 1 ? op_type::BSR : op_type::MATRIX_FREE));
    if (format == op_type::INEXACT) {
        InexactOptions stored;
        stored.store    = InexactOptions::Store::AUTO;
        stored.encoding = InexactOptions::Encoding::AUTO;
        p.f->set_inexact_options(stored);
        if (p.f->inexact_update(nullptr) != SFEM_SUCCESS) SFEM_ERROR("bench_amg: no stored tangent\n");
    }
    p.A = create_linear_operator(format, p.f, nullptr, es);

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

        double again = std::numeric_limits<double>::max(), solve = again, setup = 0;
        int    iterations = 0;
        real_t rtol       = 0;
        bool   exists     = true;
        for (int r = 0; r < repeat && exists; r++) {
            double t = p.time();
            auto   s = build(solver, p);
            again    = std::min(again, p.time() - t);
            if (r == 0) setup = again;
            exists = bool(s);
            if (!exists) break;
            if (r == 0) rtol = calibrate(p, s, x);
            s.set_rtol(rtol);
            for (int k = 0; k < 2; k++) {
                blas->zeros(p.n, x->data());
                t          = p.time();
                iterations = s.solve(p.b->data(), x->data());
                solve      = std::min(solve, p.time() - t);
            }
        }
        if (!exists) {
            fprintf(stderr, "bench_amg: no solver %s for this problem\n", solver.c_str());
            continue;
        }
        const double    residual = true_residual(p, x);
        const ptrdiff_t dofs     = p.comm->sum(p.owned);
        if (p.comm->rank() != 0) continue;
        printf("ROW,%s,%s,%s,%s,%td,%s,%.5g,%.5g,%.5g,%.5g,%d,%.3g,%d\n",
               name.c_str(),
               type_to_string(mesh->element_type(0)),
               layout.c_str(),
               es == EXECUTION_SPACE_DEVICE ? "device" : "host",
               dofs,
               solver.c_str(),
               setup,
               again,
               solve,
               setup + solve,
               iterations,
               residual,
               p.comm->size());
        fflush(stdout);
    }
    return EXIT_SUCCESS;
}
