#include "sfem_Function_incore_cuda.hpp"

// The generated device Ops.  Each material emits its own
// `op/cuda/sfem_<Op>_cuda_registration.cpp`; this aggregate is the one unit
// that calls them all, and it is generated from the device manifests rather
// than hand-edited.
#include "sfem_generated_device_ops_registration.hpp"
#include <algorithm>
#include <memory>
#include <vector>
#include "boundary_condition.hpp"

#include <cuda_runtime_api.h>
#include "sfem_defs.hpp"
#include "smesh_mesh.hpp"

// CPU

// GPU
#include "boundary_condition_cuda.hpp"
#include "mask_cuda.hpp"
#include "sfem_mask.hpp"

// C++ includes
#include "sfem_Function.hpp"
#include "sfem_blas_factory.hpp"
#include "smesh_sideset.hpp"

#include "smesh_device_buffer.hpp"
#include "smesh_device_sideset.hpp"

namespace sfem {
    class GPUDirichletConditions final : public Constraint {
    public:
        std::shared_ptr<FunctionSpace>                     space;
        std::shared_ptr<DirichletConditions>               h_dirichlet;
        std::vector<struct DirichletConditions::Condition> conditions;
        //! The stream every kernel call is issued on (null: the default device stream).
        void *stream{nullptr};
        //! Whether condition i shares an entry with one before it.
        SharedBuffer<int> overlaps;
        //! The merit's buffers, kept across the line search's evaluations.
        ConstraintObjectiveScratch objective_scratch;

        GPUDirichletConditions(const GPUDirichletConditions &)            = delete;
        GPUDirichletConditions &operator=(const GPUDirichletConditions &) = delete;
        ~GPUDirichletConditions() override { d_constraint_objective_scratch_destroy(&objective_scratch); }

        GPUDirichletConditions(const std::shared_ptr<DirichletConditions> &dc) : space(dc->space()), h_dirichlet(dc) {
            for (auto &c : dc->conditions()) {
                DirichletConditions::Condition cond{.sidesets  = (!c.sidesets.empty()) ? smesh::to_device(c.sidesets)
                                                                                       : std::vector<std::shared_ptr<Sideset>>(),
                                                    .nodeset   = smesh::to_device(c.nodeset),
                                                    .values    = (c.values) ? smesh::to_device(c.values) : nullptr,
                                                    .value     = c.value,
                                                    .component = c.component};
                conditions.push_back(cond);
            }
            overlaps          = create_host_buffer<int>(conditions.size());
            const int  bs     = space->block_size();
            auto       taken  = create_host_buffer<mask_t>(mask_count(space->n_dofs()));
            for (size_t i = 0; i < dc->conditions().size(); ++i) {
                auto &c = dc->conditions()[i];
                for (size_t k = 0; k < c.nodeset->size(); ++k) {
                    const ptrdiff_t dof = ptrdiff_t(c.nodeset->data()[k]) * bs + c.component;
                    if (mask_get(dof, taken->data())) overlaps->data()[i] = 1;
                }
                for (size_t k = 0; k < c.nodeset->size(); ++k) mask_set(ptrdiff_t(c.nodeset->data()[k]) * bs + c.component, taken->data());
            }
        }

        // The host conditions' current values, after their set_time moved them.  Kernels still
        // reading the previous values finish first.
        int refresh() {
            auto &hc = h_dirichlet->conditions();
            if (hc.size() != conditions.size()) return SFEM_FAILURE;
            if (cudaDeviceSynchronize() != cudaSuccess) return SFEM_FAILURE;
            for (size_t i = 0; i < hc.size(); ++i) {
                conditions[i].value = hc[i].value;
                if (hc[i].values) {
                    if (!conditions[i].values || conditions[i].values->size() != hc[i].values->size()) return SFEM_FAILURE;
                    smesh::device::host_to_device(hc[i].values->size(), hc[i].values->data(), conditions[i].values->data());
                }
            }
            return SFEM_SUCCESS;
        }

        /// launch(batch) for the conditions, as many to a batch as it holds. `in_order`: conditions that share an
        /// entry are in different batches, so the later one's value is the one that stays.
        template <typename Launch>
        void each_batch(const bool in_order, Launch &&launch) const {
            ConstraintNodesBatch batch;
            for (size_t i = 0; i < conditions.size(); ++i) {
                auto &c = conditions[i];
                if (batch.count == ConstraintNodesBatch::capacity || (in_order && batch.count && overlaps->data()[i])) {
                    launch(batch);
                    batch = ConstraintNodesBatch();
                }
                batch.nodes[batch.count]      = c.nodeset->data();
                batch.component[batch.count]  = c.component;
                batch.values[batch.count]     = c.values ? c.values->data() : nullptr;
                batch.value[batch.count]      = c.value;
                batch.offset[batch.count + 1] = batch.offset[batch.count] + c.nodeset->size();
                batch.count++;
            }
            if (batch.count) launch(batch);
        }

        // A condition carries either one value or one value per node, as on the
        // host; the per-node values were copied to the device above and are the
        // ones prescribed when present.
        int apply(real_t *const x) override {
            each_batch(true, [&](const ConstraintNodesBatch &batch) {
                d_constraint_nodes_to_values_vec_batch(batch, space->block_size(), x, stream);
            });
            return SFEM_SUCCESS;
        }

        int gradient(const real_t *const x, real_t *const g) override {
            each_batch(true, [&](const ConstraintNodesBatch &batch) {
                d_constraint_gradient_nodes_to_values_vec_batch(batch, space->block_size(), x, g, stream);
            });
            return SFEM_SUCCESS;
        }

        bool gradient_recordable() const override { return ExecutionContext::device(stream) == ExecutionContext::device(); }

        int apply_value(const real_t value, real_t *const x) override {
            each_batch(false, [&](ConstraintNodesBatch batch) {
                for (int c = 0; c < batch.count; ++c) {
                    batch.values[c] = nullptr;
                    batch.value[c]  = value;
                }
                d_constraint_nodes_to_values_vec_batch(batch, space->block_size(), x, stream);
            });
            return SFEM_SUCCESS;
        }

        int copy_constrained_dofs(const real_t *const src, real_t *const dest) override {
            each_batch(false, [&](const ConstraintNodesBatch &batch) {
                d_constraint_nodes_copy_vec_batch(batch, space->block_size(), src, dest, stream);
            });
            return SFEM_SUCCESS;
        }

        /// The conditions' algebraic energy, as on the host: half the squared distance of the
        /// constrained entries from their values.
        int value(const real_t *const x, real_t *const out) override {
            const real_t zero = 0;
            for (auto &c : conditions) {
                if (d_constraint_objective_vec_steps(c.nodeset->size(), c.nodeset->data(), space->block_size(), c.component,
                                                     c.value, c.values ? c.values->data() : nullptr, x, nullptr, 1, &zero,
                                                     out, &objective_scratch, stream) != SFEM_SUCCESS) {
                    return SFEM_FAILURE;
                }
            }
            return SFEM_SUCCESS;
        }

        /// At x + steps[s] h, as the host's value_steps sums it (steps and out on the host).
        int value_steps(const real_t *x, const real_t *h, const int nsteps, const real_t *const steps, real_t *const out) override {
            for (auto &c : conditions) {
                if (d_constraint_objective_vec_steps(c.nodeset->size(), c.nodeset->data(), space->block_size(), c.component,
                                                     c.value, c.values ? c.values->data() : nullptr, x, h, nsteps, steps,
                                                     out, &objective_scratch, stream) != SFEM_SUCCESS) {
                    return SFEM_FAILURE;
                }
            }
            return SFEM_SUCCESS;
        }

        int hessian_bsr(const real_t *const x, const count_t *const rowptr, const idx_t *const colidx, real_t *const values) override {
            return hessian_bsr_typed(x, rowptr, colidx, smesh::SMESH_DEFAULT, values);
        }

        /// Identity rows at the constrained entries, in the tangent's value type.
        int hessian_bsr_typed(const real_t *const /*x*/,
                              const count_t *const         rowptr,
                              const idx_t *const           colidx,
                              const smesh::PrimitiveType values_type,
                              void *const                  values) override {
            const smesh::PrimitiveType t = tangent_values_type(values_type);
            for (auto &c : conditions) {
                int err = SFEM_FAILURE;
                if (t == smesh::SMESH_FLOAT64) {
                    err = d_bsr_constraint_nodes_to_identity_vec<double>(c.nodeset->size(), c.nodeset->data(), space->block_size(),
                                                                         c.component, 1, rowptr, colidx,
                                                                         static_cast<double *>(values), stream);
                } else if (t == smesh::SMESH_FLOAT32) {
                    err = d_bsr_constraint_nodes_to_identity_vec<float>(c.nodeset->size(), c.nodeset->data(), space->block_size(),
                                                                        c.component, 1, rowptr, colidx,
                                                                        static_cast<float *>(values), stream);
                }
                if (err != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        int hessian_crs(const real_t *const  /*x*/,
                        const count_t *const rowptr,
                        const idx_t *const   colidx,
                        real_t *const        values) override {
            for (auto &c : conditions) {
                cu_crs_constraint_nodes_to_identity_vec(c.nodeset->size(),
                                                        c.nodeset->data(),
                                                        space->block_size(),
                                                        c.component,
                                                        1,
                                                        rowptr,
                                                        colidx,
                                                        values,
                                                        stream);
            }

            return SFEM_SUCCESS;
        }

        std::shared_ptr<Constraint> lor() const override {
            SFEM_IMPLEMENT_ME();
            return nullptr;
        }

        std::shared_ptr<Constraint> derefine(const std::shared_ptr<sfem::FunctionSpace> &space, bool as_zeros) const override {
            auto h_derefined = std::static_pointer_cast<DirichletConditions>(h_dirichlet->derefine(space, as_zeros));
            return std::make_shared<GPUDirichletConditions>(h_derefined);
        }

        int mask(mask_t *mask) override {
            SFEM_TRACE_SCOPE("GPUDirichletConditions::mask");

            const int block_size = space->block_size();

            int err = SFEM_SUCCESS;
            for (auto &c : conditions) {
                auto nodeset = c.nodeset->data();
                err += cu_mask_nodes(c.nodeset->size(), nodeset, block_size, c.component, mask, stream);
            }

            return err;
        }
    };

    std::shared_ptr<Constraint> to_device(const std::shared_ptr<DirichletConditions> &dc) {
        return std::make_shared<GPUDirichletConditions>(dc);
    }

    int refresh_device(Constraint &constraint) {
        auto *gpu = dynamic_cast<GPUDirichletConditions *>(&constraint);
        return gpu ? gpu->refresh() : SFEM_SUCCESS;
    }

    /// The tractions are dead loads: each condition's load is one vector, assembled once on the
    /// host for a unit value (any surface element the host integrates) and added scaled by the
    /// condition's current value, which `NeumannConditions::set_time` keeps on the host object.
    class GPUNeumannConditions final : public Op {
    public:
        std::shared_ptr<FunctionSpace>     space;
        std::shared_ptr<NeumannConditions> h_neumann;
        std::vector<SharedBuffer<real_t>>  loads;
        // Condition i's unit load is loads[load_of[i]]: conditions whose unit loads are the same
        // (one sideset and component, a pressure and its offset) share one.
        std::vector<size_t>                load_of;

        GPUNeumannConditions(const std::shared_ptr<NeumannConditions> &nc) : space(nc->space()), h_neumann(nc) {
            const ptrdiff_t                   ndofs = space->n_dofs();
            std::vector<SharedBuffer<real_t>> host_loads;
            for (auto c : nc->conditions()) {
                c.value   = 1;
                auto unit = NeumannConditions::create(space, {c});
                auto load = sfem::create_host_buffer<real_t>(ndofs);
                if (unit->gradient(nullptr, load->data()) != SFEM_SUCCESS) {
                    SFEM_ERROR("GPUNeumannConditions: assembling a condition's load failed\n");
                }
                size_t j = 0;
                while (j < host_loads.size() && !std::equal(load->data(), load->data() + ndofs, host_loads[j]->data())) j++;
                if (j == host_loads.size()) {
                    host_loads.push_back(load);
                    loads.push_back(smesh::to_device(load));
                }
                load_of.push_back(j);
            }
        }

        const char *name() const override { return "gpu:NeumannConditions"; }
        bool        energy_or_potential_based() const override { return true; }
        bool        residual_depends_on_state() const override { return false; }

        // A dead load has no tangent, in any format or precision.
        int hessian_crs(const real_t *const  /*x*/,
                        const count_t *const /*rowptr*/,
                        const idx_t *const   /*colidx*/,
                        real_t *const        /*values*/) override {
            return SFEM_SUCCESS;
        }
        int hessian_bsr(const real_t *const, const count_t *const, const idx_t *const, real_t *const) override {
            return SFEM_SUCCESS;
        }
        int hessian_bsr_typed(const real_t *const, const count_t *const, const idx_t *const, const smesh::PrimitiveType, void *const) override {
            return SFEM_SUCCESS;
        }
        int hessian_block_diag_sym(const real_t *const, real_t *const) override { return SFEM_SUCCESS; }

        int gradient(const real_t *const /*x*/, real_t *const out) override {
            SFEM_TRACE_SCOPE("GPUNeumannConditions::gradient");
            const auto &conditions = h_neumann->conditions();
            for (size_t i = 0; i < load_of.size(); ++i) {
                sfem::blas<real_t>(EXECUTION_SPACE_DEVICE)->axpy(space->n_dofs(), conditions[i].value, loads[load_of[i]]->data(), out);
            }
            return SFEM_SUCCESS;
        }

        bool gradient_recordable() const override { return true; }

        int apply(const real_t *const /*x*/, const real_t *const /*h*/, real_t *const /*out*/) override { return SFEM_SUCCESS; }

        /// The work of the tractions, linear in the state as on the host.
        int value(const real_t *x, real_t *const out) override {
            const auto &conditions = h_neumann->conditions();
            for (size_t i = 0; i < load_of.size(); ++i) {
                *out += conditions[i].value * sfem::blas<real_t>(EXECUTION_SPACE_DEVICE)->dot(space->n_dofs(), loads[load_of[i]]->data(), x);
            }
            return SFEM_SUCCESS;
        }

        /// The work at x + steps[i] h: linear, so two dots per condition for every step.
        int value_steps(const real_t *x, const real_t *h, const int nsteps, const real_t *const steps, real_t *const out) override {
            const auto &conditions = h_neumann->conditions();
            auto        blas       = sfem::blas<real_t>(EXECUTION_SPACE_DEVICE);
            for (size_t i = 0; i < load_of.size(); ++i) {
                const real_t at_x  = conditions[i].value * blas->dot(space->n_dofs(), loads[load_of[i]]->data(), x);
                const real_t along = conditions[i].value * blas->dot(space->n_dofs(), loads[load_of[i]]->data(), h);
                for (int k = 0; k < nsteps; ++k) out[k] += at_x + steps[k] * along;
            }
            return SFEM_SUCCESS;
        }

        int hessian_diag(const real_t *const /*x*/, real_t *const /*values*/) override { return SFEM_SUCCESS; }

        inline bool      is_linear() const override { return true; }
        inline ptrdiff_t n_dofs_domain() const override { return space->n_dofs(); }
        inline ptrdiff_t n_dofs_image() const override { return space->n_dofs(); }

        ExecutionContext execution_context() const override { return EXECUTION_SPACE_DEVICE; }

        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &/*derefined_space*/) override { return no_op(); }
    };

    std::shared_ptr<Op> to_device(const std::shared_ptr<NeumannConditions> &nc) {
        // A follower pressure turns with the surface: its load is not one vector.
        for (const auto &c : nc->conditions()) {
            if (c.follower_pressure) {
                SFEM_ERROR("to_device: a follower pressure is host only\n");
                return nullptr;
            }
        }
        return std::make_shared<GPUNeumannConditions>(nc);
    }

    void register_device_ops() {
        register_generated_device_ops();
    }

}  // namespace sfem

