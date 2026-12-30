#include "sfem_Function.hpp"

#include <algorithm>
#include <stddef.h>
#include <vector>

#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_defs.hpp"
#include "sfem_device.hpp"
#include "sfem_logger.hpp"
#include "sfem_BLAS_openmp.hpp"
#include "smesh_env.hpp"
#include "smesh_glob.hpp"
#include "smesh_mesh.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#endif

#include "boundary_condition.hpp"

#include "dirichlet.hpp"
#include "integrate_values.hpp"

#include <sys/stat.h>
// #include <sys/wait.h>
#include <cstddef>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <sstream>
#include <vector>

// Mesh

#include "hex8_fff.hpp"
//

#include "smesh_semistructured.hpp"

#include "smesh_common.hpp"
#include "smesh_glob.hpp"
#include "smesh_restriction.hpp"
#include "smesh_sshex8.hpp"

#ifdef SFEM_ENABLE_RYAML

#if defined(RYML_SINGLE_HEADER)  // using the single header directly in the executable
#define RYML_SINGLE_HDR_DEFINE_NOW
#include <ryml_all.hpp>
#elif defined(RYML_SINGLE_HEADER_LIB)  // using the single header from a library
#include <ryml_all.hpp>
#else
#include <ryml.hpp>
// <ryml_std.hpp> is needed if interop with std containers is
// desired; ryml itself does not use any STL container.
// For this sample, we will be using std interop, so...
#include <c4/format.hpp>  // needed for the examples below
#include <ryml_std.hpp>   // optional header, provided for std:: interop
#endif

#include <sstream>
#endif

#include <map>

#include "sfem_DirichletConditions.hpp"
#include "sfem_NeumannConditions.hpp"

namespace sfem {

    class Output::Impl {
    public:
        std::shared_ptr<smesh::Output> smesh_output;
        std::shared_ptr<FunctionSpace> space;
        bool                           AoS_to_SoA{false};
        smesh::Path                    output_dir{smesh::Path(".")};
        size_t                         export_counter{0};
        // write_time_step: the time of the last number, and what has it
        real_t                         export_time{0};
        std::vector<std::string>       exported;
        Logger                         time_logger;
    };

    void Output::enable_AoS_to_SoA(const bool val) { impl_->AoS_to_SoA = val; }

    Output::Output(const std::shared_ptr<FunctionSpace> &space) : impl_(std::make_unique<Impl>()) {
        impl_->space = space;

        const char *SFEM_OUTPUT_DIR = ".";
        SFEM_READ_ENV(SFEM_OUTPUT_DIR, );
        impl_->output_dir = smesh::Path(SFEM_OUTPUT_DIR);

        impl_->smesh_output = smesh::Output::create(space->mesh(), smesh::Path(impl_->output_dir));
    }

    Output::~Output() = default;

    void Output::clear() {
        impl_->export_counter = 0;
        impl_->exported.clear();
    }

    void Output::set_output_dir(const smesh::Path &path) {
        impl_->smesh_output = smesh::Output::create(impl_->space->mesh(), smesh::Path(path));
        impl_->output_dir   = path;
    }

    int Output::write(const char *name, const real_t *const x) {
        SFEM_TRACE_SCOPE("Output::write");
        return write_field(name, x, "");
    }

    void Output::log_time(const real_t t) {
        if (impl_->time_logger.empty()) {
            char path[2048];
            snprintf(path, sizeof(path), "%s/time.txt", impl_->output_dir.c_str());
            impl_->time_logger.open_file(path, "w");
        }

        impl_->time_logger.write(t);
    }

    int Output::continue_time_log(const size_t entries) {
        char path[2048];
        snprintf(path, sizeof(path), "%s/time.txt", impl_->output_dir.c_str());
        // The first `entries` lines, written again, then appended to.
        std::vector<char> kept;
        if (FILE *in = fopen(path, "rb")) {
            size_t lines = 0;
            int    c;
            while (lines < entries && (c = fgetc(in)) != EOF) {
                kept.push_back(char(c));
                lines += c == '\n';
            }
            fclose(in);
            if (lines < entries) {
                fprintf(stderr, "Output: %s holds fewer than %zu times\n", path, entries);
                return SFEM_FAILURE;
            }
        } else if (entries > 0) {
            fprintf(stderr, "Output: cannot read %s\n", path);
            return SFEM_FAILURE;
        }
        FILE *out = fopen(path, "wb");
        if (!out) return SFEM_FAILURE;
        const bool ok = kept.empty() || fwrite(kept.data(), 1, kept.size(), out) == kept.size();
        if (fclose(out) != 0 || !ok) return SFEM_FAILURE;
        return impl_->time_logger.open_file(path, "a");
    }

    int Output::write_time_step(const char *name, const real_t t, const real_t *const x) {
        SFEM_TRACE_SCOPE("Output::write_time_step");
        auto &names = impl_->exported;
        if (!names.empty() && (t != impl_->export_time || std::find(names.begin(), names.end(), name) != names.end())) {
            impl_->export_counter++;
            names.clear();
        }
        names.push_back(name);
        impl_->export_time = t;
        return write_numbered(name, x, impl_->export_counter);
    }

    int Output::write_step(const char *name, const size_t step, const real_t *const x) {
        SFEM_TRACE_SCOPE("Output::write_step");
        return write_numbered(name, x, step);
    }

    int Output::write_numbered(const char *name, const real_t *const x, const size_t index) {
        char number[32];
        snprintf(number, sizeof(number), ".%09zu", index);
        return write_field(name, x, number);
    }

    int Output::write_field(const char *name, const real_t *const x, const std::string &suffix) {
        auto       space      = impl_->space;
        auto       comm       = space->mesh()->comm();
        const int  block_size = space->block_size();
        const bool split      = impl_->AoS_to_SoA && block_size > 1;
        const auto type       = smesh::TypeToEnum<real_t>::value();

        // On several ranks one file, in the numbering of the mesh file.
        const bool ranks = comm->size() > 1 && space->mesh()->is_distributed();
        if (ranks && block_size > 1 && !split) {
            fprintf(stderr, "Output: on several ranks the %d components of %s need enable_AoS_to_SoA\n", block_size, name);
            return SFEM_FAILURE;
        }

        auto file = [&](const std::string &field, const real_t *const values, const ptrdiff_t n) {
            if (ranks) return impl_->smesh_output->write_nodal(field, type, values, 1);
            return Buffer<real_t>::wrap(n, const_cast<real_t *>(values))
                    ->to_file(impl_->output_dir / (field + "." + smesh::str(type)), impl_->smesh_output->compression());
        };

        smesh::create_directory(impl_->output_dir.c_str());
        if (!split) return file(name + suffix, x, space->n_dofs()) == SMESH_SUCCESS ? SFEM_SUCCESS : SFEM_FAILURE;

        const ptrdiff_t n_blocks  = space->n_dofs() / block_size;
        auto            component = create_host_buffer<real_t>(n_blocks);
        auto            c         = component->data();
        for (int b = 0; b < block_size; b++) {
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n_blocks; i++) {
                c[i] = x[i * block_size + b];
            }
            if (file(name + ("." + std::to_string(b)) + suffix, c, n_blocks) != SMESH_SUCCESS) return SFEM_FAILURE;
        }

        return SFEM_SUCCESS;
    }

    class Function::Impl {
    public:
        std::shared_ptr<FunctionSpace>           space;
        std::vector<std::shared_ptr<Op>>         ops;
        std::vector<std::shared_ptr<Constraint>> constraints;
        //! Reused across `residual_merit` calls so a line search allocates
        //! nothing; a caller may supply its own through the overload.
        SharedBuffer<real_t>                     merit_accumulator;
        //! The state of the last `inexact_update`, for the operators that store no tangent;
        //! null when every operator stores its own.
        SharedBuffer<real_t> linearization_state;

        std::shared_ptr<Output> output;
        bool                    handle_constraints{true};
    };

    ExecutionSpace Function::execution_space() const {
        ExecutionSpace ret = EXECUTION_SPACE_INVALID;

        for (auto op : impl_->ops) {
            assert(ret == EXECUTION_SPACE_INVALID || ret == op->execution_space());
            ret = op->execution_space();
        }

        return ret;
    }

    void Function::describe(std::ostream &os) const {
        os << "n_dofs: " << impl_->space->n_dofs() << "\n";
        os << "n_ops: " << impl_->ops.size() << "\n";
        os << "n_constraints: " << impl_->constraints.size() << "\n";
    }

    bool Function::is_linear() const {
        for (const auto &op : impl_->ops) {
            if (op && !op->is_linear()) {
                return false;
            }
        }
        return true;
    }

    Function::Function(const std::shared_ptr<FunctionSpace> &space) : impl_(std::make_unique<Impl>()) {
        impl_->space  = space;
        impl_->output = std::make_shared<Output>(space);
    }

    std::shared_ptr<FunctionSpace> Function::space() { return impl_->space; }

    Function::~Function() {}

    void Function::remove_operator(const std::shared_ptr<Op> &op) {
        auto it = std::find(impl_->ops.begin(), impl_->ops.end(), op);

        if (it == impl_->ops.end()) {
            SFEM_ERROR("remove_operator: op does not exist!");
        }

        impl_->ops.erase(it);
    }

    void Function::add_operator(const std::shared_ptr<Op> &op) {
        // An operator with no potential mandates the residual merit, and that
        // merit is a norm of the whole assembled residual -- so it is the one
        // that finishes the sum, and it is kept last for `merit_contractor` to
        // find.  Two of them cannot be composed: `1/2*||R_a + R_b||^2` is
        // neither operator's number, and neither can compute it alone.
        const bool mandates_reduction = !op->energy_or_potential_based();

        if (mandates_reduction && !impl_->ops.empty() && !impl_->ops.back()->energy_or_potential_based()) {
            SFEM_ERROR(
                    "Function::add_operator: \"%s\" has no potential and neither does \"%s\", so "
                    "both would have to reduce the same residual; compose them into one operator\n",
                    op->name(),
                    impl_->ops.back()->name());
            return;
        }

        if (!mandates_reduction && !impl_->ops.empty() && !impl_->ops.back()->energy_or_potential_based()) {
            // The reducing operator stays last whatever order the caller adds
            // in, so a driver does not have to know the rule.
            impl_->ops.insert(impl_->ops.end() - 1, op);
            return;
        }

        impl_->ops.push_back(op);
    }
    void Function::add_constraint(const std::shared_ptr<Constraint> &c) { impl_->constraints.push_back(c); }

    void Function::remove_constraint(const std::shared_ptr<Constraint> &c) {
        auto it = std::find(impl_->constraints.begin(), impl_->constraints.end(), c);

        if (it == impl_->constraints.end()) {
            SFEM_ERROR("remove_constraint: constraint does not exist!");
        }

        impl_->constraints.erase(it);
    }

    bool Function::has_constraint(const std::shared_ptr<Constraint> &c) const {
        return std::find(impl_->constraints.begin(), impl_->constraints.end(), c) != impl_->constraints.end();
    }

    const std::vector<std::shared_ptr<Constraint>> &Function::constraints() const { return impl_->constraints; }

    void Function::clear_constraints() { impl_->constraints.clear(); }

    void Function::add_dirichlet_conditions(const std::shared_ptr<DirichletConditions> &c) { add_constraint(c); }

    int Function::constraints_mask(mask_t *mask) {
        SFEM_TRACE_SCOPE("Function::constraints_mask");

        int err = SFEM_SUCCESS;
        for (auto &c : impl_->constraints) {
            err += c->mask(mask);
        }

        return err == SFEM_SUCCESS ? SFEM_SUCCESS : SFEM_FAILURE;
    }

    std::shared_ptr<CRSGraph> Function::crs_graph() const { return impl_->space->dof_to_dof_graph(); }

    double Function::flops() const {
        double ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->flops();
        }

        return ret;
    }

    double Function::flops_value() const {
        double ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->flops_value();
        }

        return ret;
    }

    double Function::flops_gradient() const {
        double ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->flops_gradient();
        }

        return ret;
    }

    double Function::flops_apply() const {
        double ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->flops_apply();
        }

        return ret;
    }

    size_t Function::memory_traffic_bytes() const {
        size_t ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->memory_traffic_bytes();
        }

        return ret;
    }

    size_t Function::memory_traffic_bytes_value() const {
        size_t ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->memory_traffic_bytes_value();
        }

        return ret;
    }

    size_t Function::memory_traffic_bytes_gradient() const {
        size_t ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->memory_traffic_bytes_gradient();
        }

        return ret;
    }

    size_t Function::memory_traffic_bytes_apply() const {
        size_t ret = 0;
        for (const auto &op : impl_->ops) {
            ret += op->memory_traffic_bytes_apply();
        }

        return ret;
    }

    int Function::hessian_crs(const real_t *const  x,
                              const count_t *const rowptr,
                              const idx_t *const   colidx,
                              real_t *const        values) {
        SFEM_TRACE_SCOPE("Function::hessian_crs");

        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state()) continue;
            if (op->hessian_crs(x, rowptr, colidx, values) != SFEM_SUCCESS) {
                std::cerr << "Failed hessian_crs in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        if (impl_->handle_constraints) {
            for (auto &c : impl_->constraints) {
                if (c->hessian_crs(x, rowptr, colidx, values) != SFEM_SUCCESS) {
                    std::cerr << "Failed hessian_crs in a constraint\n";
                    return SFEM_FAILURE;
                }
            }
        }

        return SFEM_SUCCESS;
    }

    int Function::hessian_bsr(const real_t *const  x,
                              const count_t *const rowptr,
                              const idx_t *const   colidx,
                              real_t *const        values) {
        return hessian_bsr(x, rowptr, colidx, smesh::SMESH_DEFAULT, values);
    }

    int Function::hessian_bsr(const real_t *const        x,
                              const count_t *const       rowptr,
                              const idx_t *const         colidx,
                              const smesh::PrimitiveType values_type,
                              void *const                values,
                              const bool                 stored) {
        SFEM_TRACE_SCOPE("Function::hessian_bsr");

        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state()) continue;
            if (stored && op->inexact_bsr(rowptr, colidx, values_type, values)) continue;
            if (op->hessian_bsr_typed(x, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
                std::cerr << "Failed hessian_bsr in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        if (impl_->handle_constraints) {
            for (auto &c : impl_->constraints) {
                if (c->hessian_bsr_typed(x, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
                    std::cerr << "Failed hessian_bsr in a constraint\n";
                    return SFEM_FAILURE;
                }
            }
        }

        return SFEM_SUCCESS;
    }

    int Function::hessian_dia(const real_t *const x,
                              const int *const    diag_offsets,
                              const ptrdiff_t     ndiag,
                              real_t *const       values) {
        SFEM_TRACE_SCOPE("Function::hessian_dia");

        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state()) continue;
            if (op->hessian_dia(x, diag_offsets, ndiag, values) != SFEM_SUCCESS) {
                std::cerr << "Failed hessian_dia in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        return SFEM_SUCCESS;
    }

    int Function::hessian_crs_sym(const real_t *const  x,
                                  const count_t *const rowptr,
                                  const idx_t *const   colidx,
                                  real_t *const        diag_values,
                                  real_t *const        off_diag_values) {
        SFEM_TRACE_SCOPE("Function::hessian_crs_sym");
        const ptrdiff_t n = impl_->space->n_dofs();
        if (impl_->space->block_size() != 1) {
            SFEM_ERROR("Function::hessian_crs_sym: the format is for one unknown per node\n");
            return SFEM_FAILURE;
        }

        // The whole matrix, by the operators' own assembly; what is below the diagonal is dropped.
        auto                 graph       = impl_->space->node_to_node_graph();
        auto                 values      = sfem::create_host_buffer<real_t>(graph->nnz());
        const count_t *const full_rowptr = graph->rowptr()->data();
        const idx_t *const   full_colidx = graph->colidx()->data();
        real_t *const        full        = values->data();
        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state()) continue;
            if (!op->tangent_is_symmetric() || op->hessian_crs(x, full_rowptr, full_colidx, full) != SFEM_SUCCESS) {
                std::cerr << "Failed hessian_crs_sym in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        // The columns of a row ascend in both graphs, so those above the diagonal are in the same order.
        ptrdiff_t strays = 0;
#pragma omp parallel for reduction(+ : strays)
        for (ptrdiff_t i = 0; i < n; ++i) {
            count_t to = rowptr[i];
            for (count_t k = full_rowptr[i]; k < full_rowptr[i + 1]; ++k) {
                const idx_t column = full_colidx[k];
                if (column == i) {
                    diag_values[i] += full[k];
                } else if (column > i) {
                    if (to < rowptr[i + 1] && colidx[to] == column) {
                        off_diag_values[to++] += full[k];
                    } else {
                        ++strays;
                    }
                }
            }
            strays += rowptr[i + 1] - to;
        }
        if (strays) {
            SFEM_ERROR("Function::hessian_crs_sym: the graph is not the upper triangle of the space's\n");
            return SFEM_FAILURE;
        }
        return SFEM_SUCCESS;
    }

    int Function::hessian_diag(const real_t *const x, real_t *const values) {
        SFEM_TRACE_SCOPE("Function::hessian_diag");
        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state()) continue;
            if (op->hessian_diag(x, values) != SFEM_SUCCESS) {
                std::cerr << "Failed hessian_diag in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        if (impl_->handle_constraints) {
            for (auto &c : impl_->constraints) {
                c->apply_value(1, values);
            }
        }

        return SFEM_SUCCESS;
    }

    int Function::hessian_block_diag_sym(const real_t *const x, real_t *const values) {
        SFEM_TRACE_SCOPE("Function::hessian_block_diag_sym");

        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state()) continue;
            if (op->hessian_block_diag_sym(x, values) != SFEM_SUCCESS) {
                std::cerr << "Failed hessian_block_diag_sym in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        return SFEM_SUCCESS;
    }

    bool Function::hessian_block_diag_sym_supported() const {
        for (auto &op : impl_->ops) {
            if (op->residual_depends_on_state() && !op->hessian_block_diag_sym_supported()) return false;
        }
        return true;
    }

    int Function::element_tangents(const real_t *const x, const inexact::ElementTangents &out) {
        SFEM_TRACE_SCOPE("Function::element_tangents");
        for (auto &op : impl_->ops) {
            if (!op->residual_depends_on_state()) continue;
            if (op->element_tangents(x, out) != SFEM_SUCCESS) {
                std::cerr << "Failed element_tangents in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }
        return SFEM_SUCCESS;
    }

    bool Function::element_tangents_supported() const {
        for (auto &op : impl_->ops) {
            if (op->residual_depends_on_state() && !op->element_tangents_supported()) return false;
        }
        return true;
    }

    int Function::gradient(const real_t *const x, real_t *const out, const ElementScope scope) {
        SFEM_TRACE_SCOPE("Function::gradient");

        for (auto &op : impl_->ops) {
            if (op->gradient(x, out, scope) != SFEM_SUCCESS) {
                std::cerr << "Failed gradient in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        if (scope == ElementScope::ALL && impl_->handle_constraints) {
            constraints_gradient(x, out);
        }

        return SFEM_SUCCESS;
    }

    bool Function::gradient_recordable() const {
        for (auto &op : impl_->ops) {
            if (op->execution_context() != ExecutionContext::device() || !op->gradient_recordable()) return false;
        }
        if (impl_->handle_constraints) {
            for (auto &c : impl_->constraints) {
                if (!c->gradient_recordable()) return false;
            }
        }
        return true;
    }

    std::size_t Function::inexact_bytes() const {
        std::size_t bytes = 0;
        for (auto &op : impl_->ops) bytes += op->inexact_bytes();
        return bytes;
    }

    void Function::account(MemoryLedger &ledger) const {
        const ExecutionSpace es = execution_space();
        impl_->space->account(ledger, es);
        std::size_t geometry = 0;
        for (auto &op : impl_->ops) geometry += op->geometry_bytes();
        ledger.add(MemoryLedger::GEOMETRY, geometry, es == EXECUTION_SPACE_DEVICE ? smesh::MEMORY_SPACE_DEVICE : smesh::MEMORY_SPACE_HOST);
    }

    bool Function::inexact_supported() const {
        for (auto &op : impl_->ops) {
            if (op->inexact_supported()) return true;
        }
        return false;
    }

    bool Function::tangent_is_symmetric() const {
        for (auto &op : impl_->ops) {
            if (op->inexact_supported() && !op->tangent_is_symmetric()) return false;
        }
        return true;
    }

    void Function::set_inexact_options(const InexactOptions &options) {
        InexactOptions resolved = options;
        if (options.is_auto()) {
            // One element type for the space: `auto` picks one format for every operator.
            const auto types = impl_->space->element_types();
            for (auto type : types) {
                if (type != types.front()) {
                    SFEM_ERROR("Function: inexact store auto on a space of several element types; name the store\n");
                }
            }
            resolved = options.resolve(types.front(), execution_space());
            printf("inexact store auto: %s on %s (%s)\n",
                   resolved.describe().c_str(),
                   type_to_string(types.front()),
                   execution_space() == EXECUTION_SPACE_DEVICE ? "device" : "host");
        }
        for (auto &op : impl_->ops) op->set_inexact_options(resolved);
    }

    bool Function::tangent_projection_supported() const {
        for (auto &op : impl_->ops) {
            if (!op->tangent_projection_supported()) return false;
        }
        return true;
    }

    void Function::set_tangent_projection(const bool on) {
        for (auto &op : impl_->ops) op->set_tangent_projection(on);
    }

    bool Function::inexact_stores_every_tangent() const {
        for (auto &op : impl_->ops) {
            if (!op->is_linear() && !op->inexact_supported()) return false;
        }
        return true;
    }

    int Function::inexact_diag(const real_t *const x, real_t *const values) {
        SFEM_TRACE_SCOPE("Function::inexact_diag");
        for (auto &op : impl_->ops) {
            if (!op->residual_depends_on_state() && !op->inexact_supported()) continue;
            const int status = op->inexact_supported() ? op->inexact_diag(values) : op->hessian_diag(x, values);
            if (status != SFEM_SUCCESS) {
                std::cerr << "Failed inexact_diag in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }
        if (impl_->handle_constraints) {
            for (auto &c : impl_->constraints) c->apply_value(1, values);
        }
        return SFEM_SUCCESS;
    }

    int Function::inexact_update(const real_t *const x) {
        SFEM_TRACE_SCOPE("Function::inexact_update");

        for (auto &op : impl_->ops) {
            if (!op->inexact_supported()) continue;
            if (op->inexact_update(x) != SFEM_SUCCESS) {
                std::cerr << "Failed inexact_update in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        bool exact_apply = false;
        for (auto &op : impl_->ops) {
            if (op->residual_depends_on_state() && !op->inexact_supported()) exact_apply = true;
        }
        if (!exact_apply || !x) {
            impl_->linearization_state = nullptr;
            return SFEM_SUCCESS;
        }

        const ptrdiff_t n  = impl_->space->n_dofs();
        const auto      es = execution_space();
        if (!impl_->linearization_state || (ptrdiff_t)impl_->linearization_state->size() != n) {
            impl_->linearization_state = sfem::create_buffer<real_t>(n, es);
        }
        sfem::blas<real_t>(es)->copy(n, x, impl_->linearization_state->data());
        return SFEM_SUCCESS;
    }

    bool Function::set_inexact_extra(const inexact::DiagonalExtra *const extra, const bool overwrite) {
        // Only where one operator makes the whole product: an overwrite of `out` by one store
        // would drop the others' terms.
        std::shared_ptr<Op> only;
        for (auto &op : impl_->ops) {
            if (!op->residual_depends_on_state() && !op->inexact_supported()) continue;
            if (only) {
                if (extra) return false;
                op->set_inexact_extra(nullptr, false);
                continue;
            }
            only = op;
        }
        if (!only || !only->inexact_supported()) return false;
        return only->set_inexact_extra(extra, overwrite);
    }

    int Function::inexact_apply(const real_t *const h, real_t *const out) {
        SFEM_TRACE_SCOPE("Function::inexact_apply");

        const real_t *const state = impl_->linearization_state ? impl_->linearization_state->data() : nullptr;
        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state() && !op->inexact_supported()) continue;
            // An operator with no stored tangent is applied exactly, at the state
            // this function's tangent was assembled at.
            const int status = op->inexact_supported() ? op->inexact_apply(h, out) : op->apply(state, h, out, ElementScope::ALL);
            if (status != SFEM_SUCCESS) {
                std::cerr << "Failed inexact_apply in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        if (impl_->handle_constraints) {
            copy_constrained_dofs(h, out);
        }

        return SFEM_SUCCESS;
    }

    bool Function::team_supported() const {
        for (auto &op : impl_->ops) {
            if (op->residual_depends_on_state() && !op->team_supported()) return false;
        }
        if (impl_->handle_constraints) {
            for (auto &c : impl_->constraints) {
                if (!c->team_supported()) return false;
            }
        }
        return true;
    }

    bool Function::team_inexact_supported() const {
        for (auto &op : impl_->ops) {
            if (!op->residual_depends_on_state() && !op->inexact_supported()) continue;
            if (!op->team_supported()) return false;
        }
        if (impl_->handle_constraints) {
            for (auto &c : impl_->constraints) {
                if (!c->team_supported()) return false;
            }
        }
        return true;
    }

    // Every op and every constraint, whatever another gave; then the outcome.
    int Function::team_prepare() {
        bool failed = false;
        for (auto &op : impl_->ops) {
            if (op->team_supported() && op->team_prepare() != SFEM_SUCCESS) failed = true;
        }
        if (impl_->handle_constraints && team_prepare_constraints() != SFEM_SUCCESS) failed = true;
        return failed ? SFEM_FAILURE : SFEM_SUCCESS;
    }

    bool Function::team_constraints_supported() const {
        for (auto &c : impl_->constraints) {
            if (!c->team_supported()) return false;
        }
        return true;
    }

    int Function::team_prepare_constraints() {
        bool failed = false;
        for (auto &c : impl_->constraints) {
            if (c->team_supported() && c->team_prepare() != SFEM_SUCCESS) failed = true;
        }
        return failed ? SFEM_FAILURE : SFEM_SUCCESS;
    }

    // An operator's last phase may still write other threads' rows when the next begins:
    // each waits for the one before. The constraints' copy writes the calling thread's own.
    int Function::team_apply(const Team         &team,
                             const real_t *const x,
                             const real_t *const h,
                             real_t *const       out,
                             const ElementScope  scope) {
        int applied = 0;
        for (auto &op : impl_->ops) {
            if (!op->residual_depends_on_state()) continue;
            if (applied++ > 0) team.barrier();
            if (op->team_apply(team, x, h, out, scope) != SFEM_SUCCESS) return SFEM_FAILURE;
        }
        if (scope == ElementScope::ALL) team_copy_constrained_dofs(team, h, out);
        return SFEM_SUCCESS;
    }

    void Function::team_copy_constrained_dofs(const Team &team, const real_t *const src, real_t *const dest) {
        if (!impl_->handle_constraints) return;
        for (auto &c : impl_->constraints) c->team_copy_constrained_dofs(team, src, dest);
    }

    void Function::team_apply_zero_constraints(const Team &team, real_t *const x) {
        for (auto &c : impl_->constraints) c->team_apply_zero(team, x);
    }

    int Function::team_inexact_apply(const Team         &team,
                                     const real_t *const h,
                                     real_t *const       out,
                                     const ElementScope  scope) {
        const real_t *const state = impl_->linearization_state ? impl_->linearization_state->data() : nullptr;

        int applied = 0;
        for (auto &op : impl_->ops) {
            if (!op->residual_depends_on_state() && !op->inexact_supported()) continue;
            if (applied++ > 0) team.barrier();
            const int status = op->inexact_supported() ? op->team_inexact_apply(team, h, out, scope)
                                                       : op->team_apply(team, state, h, out, scope);
            if (status != SFEM_SUCCESS) return SFEM_FAILURE;
        }
        if (scope == ElementScope::ALL) team_copy_constrained_dofs(team, h, out);
        return SFEM_SUCCESS;
    }

    int Function::apply(const real_t *const x, const real_t *const h, real_t *const out, const ElementScope scope) {
        SFEM_TRACE_SCOPE("Function::apply");

        for (auto &op : impl_->ops) {
            // A residual that does not read the state (a load) has no tangent.
            if (!op->residual_depends_on_state()) continue;
            if (op->apply(x, h, out, scope) != SFEM_SUCCESS) {
                std::cerr << "Failed apply in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        if (scope == ElementScope::ALL && impl_->handle_constraints) {
            copy_constrained_dofs(h, out);
        }

        return SFEM_SUCCESS;
    }

    /// The one operator that moves with the state, or null when the count is
    /// anything but one.
    ///
    /// One is the case worth having: everything else is assembled once into the
    /// accumulator and this operator is asked to finish the sum at every trial
    /// step.  With none, the residual does not move and the merit is one number.
    /// With several, no single operator can be handed the rest -- each would
    /// need the others evaluated at the same step -- so the caller falls back to
    /// assembling everything per step, which is correct and slow.  It is not an
    /// error: such a `Function` is usually built for its gradient, or for the
    /// energy merit, and refusing it here would refuse those too.
    static std::shared_ptr<Op> merit_contractor(const std::vector<std::shared_ptr<Op>> &ops) {
        std::shared_ptr<Op> found;
        for (auto &op : ops) {
            if (!op->residual_depends_on_state()) {
                continue;
            }
            if (found) {
                return nullptr;
            }
            found = op;
        }
        return found;
    }

    int Function::energy_merit(const real_t       *x,
                               const real_t       *h,
                               const int           nsteps,
                               const real_t *const steps,
                               real_t *const       out) {
        SFEM_TRACE_SCOPE("Function::energy_merit");

        for (auto &op : impl_->ops) {
            if (!op->energy_or_potential_based()) {
                // Reported and refused rather than aborted: asking whether a
                // system has an energy is a fair question, and a caller that
                // asked wrongly can fall back to `residual_merit`, which every
                // system has.  Named, because the caller's next question is
                // always which operator.
                fprintf(stderr,
                        "Function::energy_merit: operator \"%s\" has no potential, so this system "
                        "has no energy to sum; use residual_merit instead\n",
                        op->name());
                return SFEM_FAILURE;
            }
        }

        for (auto &op : impl_->ops) {
            if (op->value_steps(x, h, nsteps, steps, out) != SFEM_SUCCESS) {
                std::cerr << "Failed value_steps in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        for (auto &c : impl_->constraints) {
            if (c->value_steps(x, h, nsteps, steps, out) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }
        }

        return SFEM_SUCCESS;
    }

    bool Function::has_energy_merit() const {
        for (auto &op : impl_->ops) {
            if (!op->energy_or_potential_based()) {
                return false;
            }
        }
        return true;
    }

    int Function::energy_merit(const real_t *x, real_t *const out) {
        SFEM_TRACE_SCOPE("Function::energy_merit(x)");
        for (auto &op : impl_->ops) {
            if (!op->energy_or_potential_based()) {
                fprintf(stderr,
                        "Function::energy_merit: operator \"%s\" has no potential, so this system "
                        "has no energy to sum; use residual_merit instead\n",
                        op->name());
                return SFEM_FAILURE;
            }
        }
        // At one point the operators' value, which reads x alone (value_steps would also read a
        // direction, and its kernels are built for several steps).
        for (auto &op : impl_->ops) {
            if (op->value(x, out) != SFEM_SUCCESS) {
                fprintf(stderr, "Function::energy_merit: value failed in operator %s\n", op->name());
                return SFEM_FAILURE;
            }
        }
        // The constraints' energies (penalties) through value_steps: `x` stands in for the
        // direction, unused at a step of length zero (`x + 0 * x` is `x` exactly in IEEE).
        const real_t at_x = 0;
        for (auto &c : impl_->constraints) {
            if (c->value_steps(x, x, 1, &at_x, out) != SFEM_SUCCESS) return SFEM_FAILURE;
        }
        return SFEM_SUCCESS;
    }

    int Function::residual_merit(const real_t *x, real_t *const out) {
        const real_t at_x = 0;
        return residual_merit(x, x, 1, &at_x, out);
    }

    int Function::residual_merit(const real_t       *x,
                                 const real_t       *h,
                                 const int           nsteps,
                                 const real_t *const steps,
                                 real_t *const       out) {
        const ptrdiff_t ndofs = impl_->space->n_dofs();
        if (!impl_->merit_accumulator || impl_->merit_accumulator->size() != (size_t)ndofs) {
            impl_->merit_accumulator = create_buffer<real_t>(ndofs, execution_space());
        }
        return residual_merit(x, h, nsteps, steps, impl_->merit_accumulator->data(), out);
    }

    int Function::residual_merit(const real_t       *x,
                                 const real_t       *h,
                                 const int           nsteps,
                                 const real_t *const steps,
                                 real_t *const       accumulator,
                                 real_t *const       out) {
        SFEM_TRACE_SCOPE("Function::residual_merit");

        const ptrdiff_t      ndofs = impl_->space->n_dofs();
        const ExecutionSpace es    = execution_space();
        auto                 blas  = sfem::blas<real_t>(es);

        // Explicitly, not by relying on the allocator: a caller's buffer is
        // reused across steps and a `create_buffer` one is zero only on its
        // first use.
        blas->zeros(ndofs, accumulator);

        auto contractor = merit_contractor(impl_->ops);

        // A contracting operator adds its gradient to the accumulator after the constraints
        // have set their rows, and squares the sum: a constrained row would carry the operator's
        // reaction on top of x - value, where `gradient` leaves x - value alone. With
        // constraints, every step is assembled whole.
        const bool constrained = impl_->handle_constraints && !impl_->constraints.empty();

        if ((!contractor || constrained) && !impl_->ops.empty()) {
            bool any_moves = false;
            for (auto &op : impl_->ops) {
                any_moves = any_moves || op->residual_depends_on_state();
            }
            if (any_moves) {
                // Several operators move with the state, so nothing can be
                // hoisted: assemble the whole residual at each step.  Correct,
                // and the shape this interface exists to avoid.
                auto residual = create_buffer<real_t>(ndofs, es);
                auto stepped  = create_buffer<real_t>(ndofs, es);
                for (int step = 0; step < nsteps; ++step) {
                    blas->zeros(ndofs, residual->data());
                    blas->zaxpby(ndofs, 1, x, steps[step], h, stepped->data());
                    if (gradient(stepped->data(), residual->data()) != SFEM_SUCCESS) {
                        return SFEM_FAILURE;
                    }
                    if (es == EXECUTION_SPACE_DEVICE) {
                        sfem::device_synchronize();
                        const real_t norm = blas->norm2(ndofs, residual->data());
                        out[step] += real_t(0.5) * norm * norm;
                    } else {
                        out[step] += real_t(0.5) *
                                     squared_residual_norm(ndofs, impl_->space->block_size(), residual->data());
                    }
                }
                return SFEM_SUCCESS;
            }
        }

        // Everything that does not move with the state, once.  This is the
        // saving: today every operator is re-assembled at every trial step, and
        // a traction does not depend on the step at all.
        for (auto &op : impl_->ops) {
            if (op == contractor) {
                continue;
            }
            if (op->gradient(x, accumulator) != SFEM_SUCCESS) {
                std::cerr << "Failed gradient in op: " << op->name() << "\n";
                return SFEM_FAILURE;
            }
        }

        if (impl_->handle_constraints) {
            if (constraints_gradient(x, accumulator) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }
        }

        if (!contractor) {
            // Nothing moves with the state, so the residual is the accumulator
            // at every step and the merit is one number repeated.
            const real_t merit =
                    real_t(0.5) * squared_residual_norm(ndofs, impl_->space->block_size(), accumulator);
            for (int step = 0; step < nsteps; ++step) {
                out[step] += merit;
            }
            return SFEM_SUCCESS;
        }

        // The sampling contraction closes the node sums inside a patch of
        // elements, and a patch is built within one mesh block.  A node on a
        // block boundary therefore has incident elements the patch never sees,
        // so its residual is still partial when the square is taken -- which is
        // silently wrong rather than loudly wrong, the merit simply coming out
        // too small.  Inter-block patches are the general answer and are not
        // built yet; until they are, abort rather than return a number that
        // looks like a merit.  Checked before the call, so the generated kernel
        // carries no test for it.
        //
        // Asked of the contractor and not of the space, because only a
        // patch-wise contraction has the problem: an operator that answers
        // false assembles the whole residual at each trial step through
        // `Op::gradient`, which spans blocks like any other assembly, and a
        // multi-block mesh must keep working there.
        if (contractor->contracts_residual_merit() && impl_->space->is_multi_block()) {
            SFEM_ERROR(
                    "Function::residual_merit: the sampled residual merit contracts patch-wise "
                    "and patches do not span mesh blocks, so a node shared between the %zu blocks "
                    "of this space would be squared before its sum is complete; inter-block "
                    "patches are not implemented yet\n",
                    impl_->space->n_blocks());
        }

        return contractor->residual_merit_steps(x, h, nsteps, steps, accumulator, out);
    }

    int Function::apply_constraints(real_t *const x) {
        SFEM_TRACE_SCOPE("Function::apply_constraints");

        for (auto &c : impl_->constraints) {
            c->apply(x);
        }
        return SFEM_SUCCESS;
    }

    int Function::constraints_gradient(const real_t *const x, real_t *const g) {
        SFEM_TRACE_SCOPE("Function::constraints_gradient");

        for (auto &c : impl_->constraints) {
            c->gradient(x, g);
        }
        return SFEM_SUCCESS;
    }

    int Function::apply_zero_constraints(real_t *const x) {
        SFEM_TRACE_SCOPE("Function::apply_zero_constraints");

        for (auto &c : impl_->constraints) {
            c->apply_zero(x);
        }
        return SFEM_SUCCESS;
    }

    int Function::set_value_to_constrained_dofs(const real_t val, real_t *const x) {
        SFEM_TRACE_SCOPE("Function::set_value_to_constrained_dofs");

        for (auto &c : impl_->constraints) {
            c->apply_value(val, x);
        }
        return SFEM_SUCCESS;
    }

    int Function::copy_constrained_dofs(const real_t *const src, real_t *const dest) {
        SFEM_TRACE_SCOPE("Function::copy_constrained_dofs");

        for (auto &c : impl_->constraints) {
            c->copy_constrained_dofs(src, dest);
        }
        return SFEM_SUCCESS;
    }

    int Function::report_solution(const real_t *const x) {
        SFEM_TRACE_SCOPE("Function::report_solution");

        return impl_->output->write("out", x);
    }

    int Function::initial_guess(real_t *const /*x*/) { return SFEM_SUCCESS; }

    int Function::set_output_dir(const smesh::Path &path) {
        impl_->output->set_output_dir(path);
        return SFEM_SUCCESS;
    }

    int Function::update(const real_t *const x) {
        SFEM_TRACE_SCOPE("Function::update");
        for (auto &op : impl_->ops) {
            op->update(x);
        }
        return SFEM_SUCCESS;
    }

    std::shared_ptr<Output> Function::output() { return impl_->output; }

    std::shared_ptr<Function> Function::derefine(const bool dirichlet_as_zero) {
        return derefine(impl_->space->derefine(), dirichlet_as_zero);
    }

    std::shared_ptr<Function> Function::derefine(const std::shared_ptr<FunctionSpace> &space, const bool dirichlet_as_zero) {
        SFEM_TRACE_SCOPE("Function::derefine");
        auto ret = std::make_shared<Function>(space);

        for (size_t i = 0; i < impl_->ops.size(); i++) {
            auto &o = impl_->ops[i];
            if (o->is_no_op()) {
                continue;
            }
            auto dop = o->derefine(space);
            if (!dop) {
                SFEM_ERROR("derefine returned nullptr");
                return nullptr;
            }
            if (!dop->is_no_op()) {
                ret->impl_->ops.push_back(dop);
            }
        }

        for (auto &c : impl_->constraints) {
            ret->impl_->constraints.push_back(c->derefine(space, dirichlet_as_zero));
        }

        ret->impl_->handle_constraints = impl_->handle_constraints;

        return ret;
    }

    std::shared_ptr<Function> Function::lor() { return lor(impl_->space->lor()); }
    std::shared_ptr<Function> Function::lor(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("Function::lor");

        auto ret = std::make_shared<Function>(space);

        for (auto &o : impl_->ops) {
            auto refined = o->lor(space);
            if (!refined) SFEM_ERROR("Function::lor: %s has no low-order refinement\n", o->name());
            ret->impl_->ops.push_back(refined);
        }

        for (auto &c : impl_->constraints) {
            ret->impl_->constraints.push_back(c);
        }

        ret->impl_->handle_constraints = impl_->handle_constraints;

        return ret;
    }

    std::shared_ptr<Buffer<idx_t *>> mesh_connectivity_from_file(const std::shared_ptr<Communicator> &comm, const char *folder) {
        (void)comm;

        char pattern[1024 * 10];
        snprintf(pattern, sizeof(pattern), "%s/i*.raw", folder);

        std::shared_ptr<Buffer<idx_t *>> ret;

        auto files   = smesh::find_files(pattern);
        int  n_files = files.size();

        idx_t **data = (idx_t **)malloc(n_files * sizeof(idx_t *));

        ptrdiff_t local_size = SFEM_PTRDIFF_INVALID;

        printf("n_files (%d):\n", n_files);
        int err = 0;
        for (int np = 0; np < n_files; np++) {
            printf("%s\n", files[np].c_str());

            // i<np>.raw, or i<np>.<type>.raw (file_name drops the .raw): a named type is converted from.
            char plain[1024 * 10];
            char typed[1024 * 10];
            snprintf(plain, sizeof(plain), "i%d", np);
            snprintf(typed, sizeof(typed), "i%d.", np);
            std::string path;
            for (const auto &f : files) {
                const std::string name = smesh::Path(f).file_name();
                if (name == plain || name.rfind(typed, 0) == 0) path = f;
            }

            idx_t *idx = 0;
            err |= path.empty() ||
                   (smesh::array_read_convert_from_extension<idx_t>(smesh::Path(path), &idx, &local_size) != SMESH_SUCCESS);

            data[np] = idx;
        }

        ret = std::make_shared<Buffer<idx_t *>>(
                n_files,
                local_size,
                data,
                [](int n, void **data) {
                    for (int i = 0; i < n; i++) {
                        free(data[i]);
                    }

                    free(data);
                },
                MEMORY_SPACE_HOST);

        if (err) {
            SFEM_ERROR("mesh_connectivity_from_file: failed to read connectivity from %s\n", folder);
        }

        return ret;
    }

}  // namespace sfem
