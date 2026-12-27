#include "sfem_Poisson.hpp"

#ifdef SFEM_ENABLE_RYAML

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <string>

#include "sfem_CaseMesh.hpp"
#include "sfem_CaseOptions.hpp"
#include "sfem_CaseRead.hpp"
#include "sfem_DirichletConditions.hpp"
#include "sfem_Function.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_NeumannConditions.hpp"
#include "sfem_Observers.hpp"
#include "sfem_OpFactory.hpp"
#include "sfem_SourceTerm.hpp"
#include "sfem_UnconstrainedStep.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_log.hpp"
#include "sfem_precision.hpp"
#include "smesh_common.hpp"
#ifdef SFEM_ENABLE_CUDA
#include "sfem_Function_incore_cuda.hpp"
#endif

namespace sfem {

    using namespace case_read;

    class Poisson::Impl : public CaseMesh {
    public:
        ExecutionSpace                     es{EXECUTION_SPACE_HOST};
        std::shared_ptr<FunctionSpace>     fs;
        std::shared_ptr<Function>          f;
        std::shared_ptr<Op>                material;
        std::shared_ptr<UnconstrainedStep> step;
        std::shared_ptr<FieldExport>       output;
        SharedBuffer<real_t>               u;
        real_t                             relative_residual{0};
        int                                iterations{0};

        /// The conditions of a problem without time: one that follows a load profile is refused.
        bool steady(const ryml::ConstNodeRef &conditions, const char *const what) const {
            for (auto c : conditions.children()) {
                if (!c.is_map() || !has(c, "profile")) continue;
                fprintf(stderr, "Poisson: %s: a condition with a load profile needs a time, which this problem has not\n", what);
                return false;
            }
            return true;
        }

        /// The operator of a material without a type. A semi-structured mesh has one of its own, over the macro
        /// elements, each with one metric: it needs them affine. GeneratedLaplace takes the others by their micro
        /// elements, and assembles, as an assembled matrix is that of the micro elements.
        const char *default_operator(const PoissonCase &config) const {
            const auto linear   = child(child(config.root(), "solver"), "linear");
            const bool assembled = read_string(linear, "format", op_type::MATRIX_FREE) != op_type::MATRIX_FREE;
            const bool macro    = fs->has_semi_structured_mesh() && fs->micro_elements() && affine_macro_elements(*mesh);
            return macro && !assembled ? "Laplacian" : "GeneratedLaplace";
        }

        int build_function(const PoissonCase &config) {
            auto root = config.root();

            fs = create_space(1);
            if (!fs) return SFEM_FAILURE;
            f = Function::create(fs);

            std::shared_ptr<Op> op;
            if (has(root, "material")) {
                ryml::Tree completed;
                const auto every_block = material_of_every_block(root["material"], completed);
                if (!every_block.readable()) return SFEM_FAILURE;
                const auto name = read_string(root["material"], "type", default_operator(config));
                op              = create_op(fs, name.c_str(), es);
                if (op) op = op->create_from_yaml(fs, every_block);
            } else {
                op = create_op(fs, default_operator(config), es);
                if (op && op->initialize() != SFEM_SUCCESS) op = nullptr;
            }
            if (!op) {
                fprintf(stderr, "Poisson: unable to create the material\n");
                return SFEM_FAILURE;
            }
            material = op;
            f->add_operator(op);

            auto loads = child(root, "loads");
            if (has(loads, "source")) {
                std::map<std::string, real_t> own;
                if (read_block_values(loads["source"], "loads.source", "value", own) != SFEM_SUCCESS) return SFEM_FAILURE;
                auto source = SourceTerm::create(fs, read<real_t>(loads["source"], "value", 0), own, es);
                if (!source) return SFEM_FAILURE;
                f->add_operator(source);
            }

            if (has(loads, "neumann")) {
                auto list = config.conditions(loads["neumann"], "neumann_conditions");
                if (!list.readable() || !steady(list, "loads.neumann") || !keeps_file_numbers(list)) return SFEM_FAILURE;
                auto neumann = NeumannConditions::create_from_yaml(fs, list, lookup);
                if (!neumann) return SFEM_FAILURE;
                std::shared_ptr<Op> flux = neumann;
#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) flux = to_device(neumann);
#endif
                if (!flux) return SFEM_FAILURE;
                f->add_operator(flux);
            }

            if (!has(root, "dirichlet_conditions")) {
                fprintf(stderr, "Poisson: dirichlet_conditions have to fix the solution's constant\n");
                return SFEM_FAILURE;
            }
            auto list = config.conditions(root["dirichlet_conditions"], "dirichlet_conditions");
            if (!list.readable() || !steady(list, "dirichlet_conditions") || !keeps_file_numbers(list)) return SFEM_FAILURE;
            auto dirichlet = DirichletConditions::create_from_yaml(fs, list, lookup);
            if (!dirichlet) return SFEM_FAILURE;
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                f->add_constraint(to_device(dirichlet));
                return SFEM_SUCCESS;
            }
#endif
            f->add_constraint(dirichlet);
            return SFEM_SUCCESS;
        }

        int build_solver(const PoissonCase &config) {
            auto                ln = child(child(config.root(), "solver"), "linear");
            LinearSolverOptions options;
            options.format                     = op_type::MATRIX_FREE;
            options.max_it                     = 10000;
            options.stop_on_negative_curvature = false;
            options.rtol                       = read<real_t>(ln, "rtol", by_precision<real_t>(1e-8, 1e-5));
            read_linear_solver_options(ln, options);
            step = UnconstrainedStep::create(f, es, options);
            return step ? SFEM_SUCCESS : SFEM_FAILURE;
        }

        int build_output(const PoissonCase &config) {
            auto       node = child(config.root(), "output");
            const auto path = read_string(node, "path", "");
            if (path.empty()) return SFEM_SUCCESS;
            output = std::make_shared<FieldExport>(f, smesh::Path(config.resolve(path)), 1);
            output->set_solution_name("u");
            if (mesh->comm()->size() > 1) output->write_from_every_rank();
            return SFEM_SUCCESS;
        }
    };

    Poisson::Poisson() : impl_(std::make_unique<Impl>()) {}
    Poisson::~Poisson() = default;

    std::unique_ptr<Poisson> Poisson::create(const std::shared_ptr<Communicator> &comm, const PoissonCase &config) {
        SFEM_TRACE_SCOPE("Poisson::create");
        bool past_settings = false;
        auto built         = build(comm, config, past_settings);
        // Its peers are in the set-up's collectives past where this rank stopped.
        if (!built && past_settings && comm->size() > 1) SFEM_ERROR("Poisson: rank %d could not set up the case\n", comm->rank());
        return built;
    }

    std::unique_ptr<Poisson> Poisson::build(const std::shared_ptr<Communicator> &comm,
                                            const PoissonCase                   &config,
                                            bool                                &past_settings) {
        std::unique_ptr<Poisson> ret(new Poisson());
        auto                    &impl = *ret->impl_;
        if (read_log_levels(config.root()) != SFEM_SUCCESS) return nullptr;
        if (read_execution_space(config.root(), comm, impl.es) != SFEM_SUCCESS) return nullptr;
        if (impl.es == EXECUTION_SPACE_DEVICE && comm->size() > 1) {
            if (!comm->rank()) fprintf(stderr, "Poisson: execution_space: device runs on one rank only\n");
            return nullptr;
        }

        past_settings            = true;
        impl.semistructured_distributed = true;
        if (impl.read_mesh(comm, config) != SFEM_SUCCESS) return nullptr;
        if (impl.build_function(config) != SFEM_SUCCESS) return nullptr;
        if (impl.build_solver(config) != SFEM_SUCCESS) return nullptr;
        if (impl.build_output(config) != SFEM_SUCCESS) return nullptr;
        impl.u = create_buffer<real_t>(impl.fs->n_dofs(), impl.es);
        return ret;
    }

    int Poisson::run() {
        SFEM_TRACE_SCOPE("Poisson::run");
        auto           &impl     = *impl_;
        const ptrdiff_t n        = impl.fs->n_dofs();
        auto            blas     = sfem::blas<real_t>(impl.es);
        auto            r        = create_buffer<real_t>(n, impl.es);
        auto            du       = create_buffer<real_t>(n, impl.es);
        real_t *const   u        = impl.u->data();
        auto            comm     = impl.mesh->comm();
        const auto      residual = [&]() {
            blas->zeros(n, r->data());
            if (impl.f->gradient(u, r->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            impl.f->set_value_to_constrained_dofs(0, r->data());
            return SFEM_SUCCESS;
        };

        const double start = smesh::time_seconds();
        // u_0: the prescribed values. Then K du = -r(u_0), with du zero where u is prescribed.
        blas->zeros(n, u);
        impl.f->apply_constraints(u);
        if (impl.f->update(u) != SFEM_SUCCESS || residual() != SFEM_SUCCESS) return SFEM_FAILURE;
        const real_t r0 = impl.step->measure(u, r->data()).value;
        if (impl.step->linearize(u, r->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
        const double set_up = smesh::time_seconds();
        const real_t rtol   = impl.step->options().rtol;
        const int    max_it = impl.step->options().max_it;
        int          status = SFEM_SUCCESS;
        impl.iterations     = 0;
        // An assembled matrix and the gradient read the geometry (geom_t) in different ways: they agree to its precision.
        const real_t precision = by_precision<real_t>(1e-6, 1e-5);
        // CG stops on sqrt(r . M^-1 r), where |r| can be well above the tolerance (flat elements, multigrid): then it
        // solves for what is left. |r| may not follow at first (coefficients that jump): then it aims lower.
        real_t aim = 1;
        // The residual's rounding grows with the refinement and with flat elements, in float32 above any tolerance:
        // what a further solve then adds to u is the rounding of u. A tolerance below real_t's own rounding stays unmet.
        const ptrdiff_t n_owned = impl.fs->n_dofs_owned();
        const auto      norm    = [&](const real_t *const x) { return std::sqrt(comm->sum(double(blas->dot(n_owned, x, x)))); };
        const auto      rounded = [&]() {
            constexpr real_t eps = std::numeric_limits<real_t>::epsilon();
            return rtol >= eps && norm(du->data()) <= 64 * eps * norm(u);
        };
        bool at_resolution = false;
        for (real_t before = std::numeric_limits<real_t>::max();; before = impl.relative_residual) {
            blas->zeros(n, du->data());
            status = impl.step->solve(u, r->data(), du->data());
            impl.iterations += impl.step->iterations();
            if (impl.fs->synchronize(du->data(), impl.f->execution_space()) != SFEM_SUCCESS) return SFEM_FAILURE;
            blas->axpy(n, 1, du->data(), u);
            if (residual() != SFEM_SUCCESS) return SFEM_FAILURE;
            const real_t r1        = impl.step->measure(u, r->data()).value;
            impl.relative_residual = r0 > 0 ? r1 / r0 : r1;
            if (impl.relative_residual <= rtol) break;
            const bool stays = !(impl.relative_residual < before / 2), last = impl.iterations >= max_it;
            at_resolution = (stays || last) && rounded();
            if (at_resolution || last) break;
            if (stays) {
                if (status != SFEM_SUCCESS || impl.relative_residual <= precision || aim < 1e-6) break;
                aim /= 10;
            }
            impl.step->set_rtol(aim * rtol / (2 * impl.relative_residual));
            impl.step->set_max_it(max_it - impl.iterations);
        }
        impl.step->set_rtol(rtol);
        impl.step->set_max_it(max_it);
        const double solved = smesh::time_seconds();

        // The equation's own residual, not the one the solver carried.
        if (impl.relative_residual <= rtol || at_resolution) {
            status = SFEM_SUCCESS;
        } else if (!(impl.relative_residual <= precision) || impl.iterations >= max_it) {
            status = SFEM_FAILURE;
        }

        // Over the ranks, the owned elements and dofs.
        const bool      distributed = comm->size() > 1;
        const ptrdiff_t n_elements =
                distributed ? comm->sum(impl.mesh->distributed()->n_elements_owned()) : impl.mesh->n_elements();
        const ptrdiff_t n_dofs = distributed ? comm->sum(impl.fs->n_dofs_owned()) : n;
        if (comm->rank() == 0 && log_enabled(LOG_SOLID, LOG_NORMAL)) {
            const auto &options = impl.step->options();
            log_printf(LOG_SOLID,
                       LOG_NORMAL,
                       LOG_SUMMARY,
                       "Poisson: %td elements, %td dofs, %s %s with %s: %d iterations, relative residual %.2e, set-up %.3g s, "
                       "solve %.3g s%s",
                       n_elements,
                       n_dofs,
                       options.format.c_str(),
                       options.type.c_str(),
                       options.preconditioner.c_str(),
                       impl.iterations,
                       (double)impl.relative_residual,
                       set_up - start,
                       solved - set_up,
                       status == SFEM_SUCCESS ? "" : " (NOT CONVERGED)");
        }

        if (impl.output) {
            StepRecord record;
            record.x    = u;
            record.last = true;
            if (impl.output->initial(record) != SFEM_SUCCESS) return SFEM_FAILURE;
        }
        return status;
    }

    std::shared_ptr<Function> Poisson::function() const { return impl_->f; }
    std::shared_ptr<Op>       Poisson::material() const { return impl_->material; }
    SharedBuffer<real_t>      Poisson::solution() const { return impl_->u; }
    int                       Poisson::iterations() const { return impl_->iterations; }
    real_t                    Poisson::relative_residual() const { return impl_->relative_residual; }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
