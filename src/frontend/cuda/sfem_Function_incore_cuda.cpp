#include "sfem_Function_incore_cuda.hpp"

// The generated device Ops.  Each material emits its own
// `op/cuda/sfem_<Op>_cuda_registration.cpp`; this aggregate is the one unit
// that calls them all, and it is generated from the device manifests rather
// than hand-edited.
#include "sfem_GeneratedLinearElasticity_cuda_c_abi.hpp"
#include "sfem_generated_device_ops_registration.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "boundary_condition.hpp"

#include <cuda_runtime_api.h>
#include "sfem_defs.hpp"
#include "smesh_mesh.hpp"

// CPU
#include "sshex8_laplacian.hpp"
#include "sshex8.hpp"
#include "sshex8_linear_elasticity.hpp"
#include "sshex8_linear_elasticity_cuda.hpp"
#include "sstet4_laplacian.hpp"
#include "sstet4_laplacian_cuda.hpp"

// GPU
#include "boundary_condition_cuda.hpp"
#include "laplacian_cuda.hpp"
#include "linear_elasticity_cuda.hpp"
#include "mask_cuda.hpp"
#include "sfem_mask.hpp"
#include "sshex8_elemental_matrix_cuda.hpp"

// C++ includes
#include "sfem_Function.hpp"
#include "sfem_Laplacian.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_blas_factory.hpp"
#include "smesh_env.hpp"
#include "smesh_semistructured.hpp"
#include "smesh_sideset.hpp"
#include "smesh_sshex8.hpp"

#include "smesh_device_arrays.hpp"
#include "smesh_device_buffer.hpp"
#include "smesh_device_sideset.hpp"
#include "smesh_kernel_data.hpp"

namespace sfem {
    template <typename T>
    static std::shared_ptr<Buffer<T *>> aos_to_soa(const ptrdiff_t                   n0,
                                                   const ptrdiff_t                   n1,
                                                   const ptrdiff_t                   in_stride0,
                                                   const ptrdiff_t                   in_stride1,
                                                   const std::shared_ptr<Buffer<T>> &in) {
        auto out = sfem::create_host_buffer<T>(n0, n1);

        {
            auto d_in  = in->data();
            auto d_out = out->data();

            for (ptrdiff_t i = 0; i < n0; i++) {
                for (ptrdiff_t j = 0; j < n1; j++) {
                    d_out[i][j] = d_in[i * in_stride0 + j * in_stride1];
                }
            }
        }

        return out;
    }

    std::shared_ptr<Buffer<idx_t>> create_device_elements_AoS(const std::shared_ptr<FunctionSpace> &space,
                                                              const smesh::ElemType                 element_type) {
        (void)element_type;
        if (space->mesh()->n_blocks() != 1) {
            SFEM_ERROR("create_device_elements_AoS: multi-block requires per-block AoS (n_blocks=%zu)\n",
                       space->mesh()->n_blocks());
            return nullptr;
        }
        auto nxe = space->mesh()->n_nodes_per_element(0);
        return smesh::to_device(soa_to_aos(1, nxe, space->mesh()->elements(0)));
    }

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

    namespace {
        smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh, const smesh::Mesh::Block &block) {
            for (size_t i = 0; i < mesh.n_blocks(); i++) {
                if (mesh.block(i).get() == &block) {
                    return static_cast<smesh::block_idx_t>(i);
                }
            }

            SFEM_ERROR("GPULaplacian: mesh block pointer not found in mesh.blocks()");
            return 0;
        }

        class GPULaplacianOpData {
        public:
            smesh::ElemType                     element_type{smesh::INVALID};
            std::shared_ptr<Buffer<idx_t *>>    elements;
            std::shared_ptr<Buffer<jacobian_t>> fff;
            /// Of semi-structured tetrahedra, the table of their level, on the device.
            std::shared_ptr<SSTet4LaplacianStencil> stencil;

            ptrdiff_t n_elements() const {
                assert(elements);
                return elements->extent(1);
            }

            const jacobian_t *fff_data() const {
                assert(fff);
                return fff->data();
            }
        };

        static std::shared_ptr<SSTet4LaplacianStencil> to_device(const SSTet4LaplacianStencil &stencil) {
            auto ret     = std::make_shared<SSTet4LaplacianStencil>(stencil);
            ret->rowptr  = smesh::to_device(stencil.rowptr);
            ret->entries = smesh::to_device(stencil.entries);
            ret->diag    = smesh::to_device(stencil.diag);
            ret->coeffs  = smesh::to_device(stencil.coeffs);
            return ret;
        }

        static real_t diffusion(const OpDomain &domain) { return domain.parameters->require_real_value("k"); }

        //! The metric of a block times its diffusion coefficient `k`.
        static std::shared_ptr<Buffer<jacobian_t>> create_gpu_laplacian_fff(const std::shared_ptr<FunctionSpace> &space,
                                                                            const smesh::block_idx_t              block_id,
                                                                            const real_t                          k) {
            constexpr ptrdiff_t fff_size = 6;

            auto rows = laplacian_metric(space->mesh(), block_id);
            if (!rows) {
                return nullptr;
            }

            const auto nelements = space->mesh()->n_elements(block_id);
            auto       flat_fff  = sfem::create_host_buffer<jacobian_t>(fff_size * nelements);

            auto *const       dst = flat_fff->data();
            const auto *const src = rows->data();
            for (ptrdiff_t d = 0; d < fff_size; d++) {
#pragma omp parallel for
                for (ptrdiff_t e = 0; e < nelements; e++) {
                    dst[d * nelements + e] = static_cast<jacobian_t>(k * src[d][e]);
                }
            }

            return smesh::to_device(flat_fff);
        }

        static std::shared_ptr<GPULaplacianOpData> create_gpu_laplacian_op_data(const std::shared_ptr<FunctionSpace> &space,
                                                                                const OpDomain                       &domain) {
            auto ret          = std::make_shared<GPULaplacianOpData>();
            ret->element_type = domain.element_type;
            ret->elements     = domain.block->device_elements_SoA();

            const auto block_id = block_id_for_domain(*space->mesh(), *domain.block);
            ret->fff            = create_gpu_laplacian_fff(space, block_id, diffusion(domain));
            if (sfem::is_semistructured_type(domain.element_type) && smesh::is_tet_ss_family(domain.element_type)) {
                ret->stencil = to_device(sstet4_laplacian_stencil(smesh::semistructured_level(domain.element_type)));
            }
            return ret;
        }

        class GPULinearElasticityOpData {
        public:
            std::shared_ptr<Buffer<idx_t *>>    elements;
            std::shared_ptr<Buffer<jacobian_t>> jacobian_adjugate;
            std::shared_ptr<Buffer<geom_t>>     jacobian_determinant;
            /// A hex domain without the affine approximation: its (macro) elements' corners, which the
            /// isoparametric kernels evaluate the Jacobian from (null otherwise).
            std::shared_ptr<Buffer<geom_t>> corners;
            /// HEX8 with `corners`: the elements' nodes in the order of a semi-structured element of level 1.
            std::shared_ptr<Buffer<idx_t *>> level1_elements;

            /// The connectivity the isoparametric kernels read.
            idx_t **isoparametric_elements() const { return level1_elements ? level1_elements->data() : elements->data(); }

            ptrdiff_t n_elements() const {
                assert(elements);
                return elements->extent(1);
            }
        };

        static std::shared_ptr<Buffer<jacobian_t>> create_gpu_jacobian_adjugate(const std::shared_ptr<FunctionSpace> &space,
                                                                                const smesh::block_idx_t              block_id) {
            constexpr ptrdiff_t adjugate_size = 9;

            auto jac_src =
                    smesh::JacobianAdjugateAndDeterminant::create_SoA(space->mesh(), smesh::MEMORY_SPACE_HOST, block_id);
            if (!jac_src || !jac_src->jacobian_adjugate_SoA()) {
                return nullptr;
            }

            const auto nelements = space->mesh()->n_elements(block_id);
            auto       flat_adj  = sfem::create_host_buffer<jacobian_t>(adjugate_size * nelements);

            auto *const       dst = flat_adj->data();
            const auto *const src = jac_src->jacobian_adjugate_SoA()->data();
            for (ptrdiff_t d = 0; d < adjugate_size; d++) {
                memcpy(&dst[d * nelements], src[d], nelements * sizeof(jacobian_t));
            }

            return smesh::to_device(flat_adj);
        }

        static std::shared_ptr<Buffer<geom_t>> create_gpu_jacobian_determinant(const std::shared_ptr<FunctionSpace> &space,
                                                                               const smesh::block_idx_t              block_id) {
            auto jac_src =
                    smesh::JacobianAdjugateAndDeterminant::create_SoA(space->mesh(), smesh::MEMORY_SPACE_HOST, block_id);
            if (!jac_src || !jac_src->jacobian_determinant()) {
                return nullptr;
            }

            return smesh::to_device(jac_src->jacobian_determinant());
        }

        static void gpu_linear_elasticity_seed_material(MultiDomainOp &m, const real_t mu, const real_t lambda) {
            for (auto &kv : m.domains()) {
                kv.second.parameters->set_value("mu", mu);
                kv.second.parameters->set_value("lambda", lambda);
            }
        }

        static std::shared_ptr<GPULinearElasticityOpData> create_gpu_linear_elasticity_op_data(
                const std::shared_ptr<FunctionSpace> &space,
                const OpDomain                       &domain) {
            auto ret      = std::make_shared<GPULinearElasticityOpData>();
            ret->elements = domain.block->device_elements_SoA();

            const auto block_id       = block_id_for_domain(*space->mesh(), *domain.block);
            ret->jacobian_adjugate    = create_gpu_jacobian_adjugate(space, block_id);
            ret->jacobian_determinant = create_gpu_jacobian_determinant(space, block_id);
            return ret;
        }

        static std::shared_ptr<GPULinearElasticityOpData> share_gpu_le_op_data(const OpDomain &fine_domain,
                                                                               const OpDomain &coarse_domain) {
            auto fine = std::static_pointer_cast<GPULinearElasticityOpData>(fine_domain.user_data);
            assert(fine);
            assert(fine->jacobian_adjugate);
            assert(fine->jacobian_determinant);

            auto ret                  = std::make_shared<GPULinearElasticityOpData>();
            ret->elements             = coarse_domain.block->device_elements_SoA();
            ret->jacobian_adjugate    = fine->jacobian_adjugate;
            ret->jacobian_determinant = fine->jacobian_determinant;
            // Every semi-structured level has the same macro elements; the coarsest, plain HEX8,
            // takes the affine kernels.
            if (sfem::is_semistructured_type(coarse_domain.element_type)) {
                ret->corners = fine->corners;
            }
            return ret;
        }

        /// Where a semi-structured hex element of `level` has its corners, in HEX8 order.
        static void hex8_corners(const int level, int *const corner) {
            const int lidx[8] = {sshex8_lidx(level, 0, 0, 0),
                                 sshex8_lidx(level, level, 0, 0),
                                 sshex8_lidx(level, level, level, 0),
                                 sshex8_lidx(level, 0, level, 0),
                                 sshex8_lidx(level, 0, 0, level),
                                 sshex8_lidx(level, level, 0, level),
                                 sshex8_lidx(level, level, level, level),
                                 sshex8_lidx(level, 0, level, level)};
            std::copy(lidx, lidx + 8, corner);
        }

        /// The corners of a hex domain's (macro) elements on the device, for the isoparametric kernels:
        /// `corners[(d * 8 + v) * nelements + e]` is coordinate d of corner v, in HEX8 order.
        static std::shared_ptr<Buffer<geom_t>> create_gpu_sshex8_corners(const std::shared_ptr<FunctionSpace> &space,
                                                                         const OpDomain                       &domain) {
            const ptrdiff_t nelements = domain.block->n_elements();
            idx_t **const   elements  = domain.block->elements()->data();
            geom_t **const  xyz       = space->mesh()->points()->data();
            int             corner[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            if (sfem::is_semistructured_type(domain.element_type))
                hex8_corners(smesh::semistructured_level(domain.element_type), corner);

            auto corners = sfem::create_host_buffer<geom_t>(24 * nelements);
            auto c       = corners->data();
            for (ptrdiff_t e = 0; e < nelements; ++e) {
                for (int v = 0; v < 8; ++v) {
                    for (int d = 0; d < 3; ++d) {
                        c[(d * 8 + v) * nelements + e] = xyz[d][elements[corner[v]][e]];
                    }
                }
            }
            return smesh::to_device(corners);
        }

        /// The device table of HEX8 elements, its rows in the order of a semi-structured element of level 1.
        static std::shared_ptr<Buffer<idx_t *>> create_gpu_level1_elements(const std::shared_ptr<Buffer<idx_t *>> &elements) {
            int corner[8];
            hex8_corners(1, corner);

            idx_t *hex8[8], *level1[8];
            smesh::device::device_to_host(size_t(8), elements->data(), hex8);
            for (int v = 0; v < 8; ++v) level1[corner[v]] = hex8[v];

            idx_t **table = smesh::device::alloc<idx_t *>(size_t(8));
            smesh::device::host_to_device(size_t(8), level1, table);
            // The rows stay the elements', which the deleter keeps.
            return Buffer<idx_t *>::own(
                    8,
                    elements->extent(1),
                    table,
                    [elements](int /*n*/, void **ptr) { smesh::device::destroy(ptr); },
                    smesh::MEMORY_SPACE_DEVICE);
        }

        static int populate_gpu_le_domains_sharing_jacobians(const MultiDomainOp                  &fine_domains,
                                                             const std::shared_ptr<MultiDomainOp> &coarse_domains) {
            for (auto &n2d : coarse_domains->domains()) {
                auto fine_it = fine_domains.domains().find(n2d.first);
                if (fine_it == fine_domains.domains().end() || !fine_it->second.user_data) {
                    return SFEM_FAILURE;
                }

                auto domain_op = share_gpu_le_op_data(fine_it->second, n2d.second);
                if (!domain_op || !domain_op->elements || !domain_op->jacobian_adjugate || !domain_op->jacobian_determinant) {
                    return SFEM_FAILURE;
                }

                n2d.second.user_data = std::static_pointer_cast<void>(domain_op);
            }
            return SFEM_SUCCESS;
        }

        /// Device SoA view of elements[:, begin:end). begin==0 reuses the device pointer
        /// table (SS HEX nxe is 125/729). A host `idx_t *view[32]` overflows those sizes
        /// and is not a device pointer for the kernels.
        static idx_t **device_element_soa_view(idx_t **const                     elems,
                                               const int                         nxe,
                                               const ptrdiff_t                   begin,
                                               std::shared_ptr<Buffer<idx_t *>> &owned) {
            if (begin == 0) {
                return elems;
            }

            std::vector<idx_t *> host_dev_ptrs(static_cast<size_t>(nxe));
            smesh::device::device_to_host(static_cast<size_t>(nxe), elems, host_dev_ptrs.data());
            for (int v = 0; v < nxe; ++v) {
                host_dev_ptrs[v] += begin;
            }

            idx_t **dev_buff = smesh::device::alloc<idx_t *>(static_cast<size_t>(nxe));
            smesh::device::host_to_device(static_cast<size_t>(nxe), host_dev_ptrs.data(), dev_buff);
            owned = Buffer<idx_t *>::own(
                    static_cast<size_t>(nxe),
                    1,
                    dev_buff,
                    [](int /*n*/, void **ptr) { smesh::device::destroy(ptr); },
                    smesh::MEMORY_SPACE_DEVICE);
            return owned->data();
        }
    }  // namespace

    /// A linear operator without a load: its energy at x is 1/2 x . (K x), taken from its product.
    class GPUQuadraticOp : public Op {
    public:
        int value(const real_t *x, real_t *const out) override {
            const real_t zero = 0;
            return value_steps(x, x, 1, &zero, out);
        }

        /// 1/2 x . (K x) + s x . (K h) + s^2 / 2 h . (K h): two products for any number of steps.
        int value_steps(const real_t       *x,
                        const real_t       *h,
                        const int           nsteps,
                        const real_t *const steps,
                        real_t *const       out) override {
            SFEM_TRACE_SCOPE("GPUQuadraticOp::value_steps");
            const ptrdiff_t n    = n_dofs_domain();
            auto            blas = sfem::blas<real_t>(EXECUTION_SPACE_DEVICE);
            if (!product_ || ptrdiff_t(product_->size()) != n) product_ = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
            real_t *const product = product_->data();

            blas->zeros(n, product);
            if (apply(nullptr, x, product) != SFEM_SUCCESS) return SFEM_FAILURE;
            const real_t xx = blas->dot(n, x, product);

            real_t xh = 0, hh = 0;
            if (std::any_of(steps, steps + nsteps, [](const real_t s) { return s != 0; })) {
                blas->zeros(n, product);
                if (apply(nullptr, h, product) != SFEM_SUCCESS) return SFEM_FAILURE;
                xh = blas->dot(n, x, product);
                hh = blas->dot(n, h, product);
            }

            for (int i = 0; i < nsteps; ++i) out[i] += xx / 2 + steps[i] * (xh + steps[i] * hh / 2);
            return SFEM_SUCCESS;
        }

    private:
        std::shared_ptr<Buffer<real_t>> product_;
    };

    class GPULaplacian final : public GPUQuadraticOp {
    public:
        std::shared_ptr<FunctionSpace> space;
        std::shared_ptr<MultiDomainOp> domains;
        enum smesh::PrimitiveType      real_type{smesh::SMESH_DEFAULT};
        void                          *stream{nullptr};
        smesh::ElemType                element_type{smesh::INVALID};

        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space) {
            assert(1 == space->block_size());
            return std::make_unique<GPULaplacian>(space);
        }

        const char *name() const override { return "gpu:Laplacian"; }
        bool        energy_or_potential_based() const override { return true; }
        inline bool is_linear() const override { return true; }
        ptrdiff_t   n_dofs_domain() const override { return space->n_dofs(); }
        ptrdiff_t   n_dofs_image() const override { return space->n_dofs(); }

        int initialize(const std::vector<std::string> &block_names = {}) override {
            SFEM_TRACE_SCOPE("GPULaplacian:initialize");
            domains = std::make_shared<MultiDomainOp>(space, block_names);
            domains->set_value_in_block("", "k", 1);
            if (domains->require_supported_types("gpu:Laplacian", [](const smesh::ElemType et) {
                    if (sfem::is_semistructured_type(et)) {
                        return smesh::is_hex_ss_family(et) || smesh::is_tet_ss_family(et);
                    }
                    return et == smesh::TET4 || et == smesh::TET10 || et == smesh::MACRO_TET4 || et == smesh::HEX8;
                }) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }

            for (auto &n2d : domains->domains()) {
                OpDomain &domain    = n2d.second;
                auto      domain_op = create_gpu_laplacian_op_data(space, domain);
                if (!domain_op || !domain_op->fff) {
                    return SFEM_FAILURE;
                }

                domain.user_data = std::static_pointer_cast<void>(domain_op);
            }

            return SFEM_SUCCESS;
        }

        GPULaplacian(const std::shared_ptr<FunctionSpace> &space) : space(space), element_type(space->element_type()) {}

        int iterate(const std::function<int(const OpDomain &)> &func) const {
            assert(domains);
            return domains->iterate(func);
        }

        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &derefined_space) override {
            const auto block_names = domains->block_names();

            if (derefined_space->has_semi_structured_mesh() && is_semistructured_type(derefined_space->element_type())) {
                auto ret = std::make_shared<GPULaplacian>(derefined_space);
                ret->initialize(block_names);
                for (const auto &kv : domains->domains()) {
                    ret->set_value_in_block(kv.first, "k", diffusion(kv.second));
                }
                return ret;
            }

            if (space->has_semi_structured_mesh() && is_semistructured_type(element_type)) {
                auto ret = std::make_shared<GPULaplacian>(derefined_space);
                ret->initialize(block_names);
                for (const auto &kv : domains->domains()) {
                    ret->set_value_in_block(kv.first, "k", diffusion(kv.second));
                }
                return ret;
            }

            auto ret     = std::make_shared<GPULaplacian>(derefined_space);
            ret->domains = domains->derefine(derefined_space, block_names);
            ret->domains->copy_parameters(*domains);
            for (auto &n2d : ret->domains->domains()) {
                OpDomain &domain    = n2d.second;
                auto      domain_op = create_gpu_laplacian_op_data(derefined_space, domain);
                if (!domain_op || !domain_op->fff) {
                    return nullptr;
                }
                domain.user_data = std::static_pointer_cast<void>(domain_op);
            }
            return ret;
        }

        int hessian_crs(const real_t *const  /*x*/,
                        const count_t *const rowptr,
                        const idx_t *const   colidx,
                        real_t *const        values) override {
            return iterate([&](const OpDomain &domain) {
                auto op_data = std::static_pointer_cast<GPULaplacianOpData>(domain.user_data);
                if (op_data->stencil) {
                    const auto &s = *op_data->stencil;
                    return cu_sstet4_laplacian_crs(s.level,
                                                   s.nxe,
                                                   s.rowptr->data(),
                                                   s.entries->data(),
                                                   s.coeffs->data(),
                                                   op_data->n_elements(),
                                                   op_data->elements->data(),
                                                   op_data->n_elements(),
                                                   op_data->fff_data(),
                                                   rowptr,
                                                   colidx,
                                                   real_type,
                                                   values,
                                                   stream);
                }

                return cu_laplacian_crs(domain.element_type,
                                        op_data->n_elements(),
                                        op_data->elements->data(),
                                        op_data->n_elements(),
                                        op_data->fff_data(),
                                        rowptr,
                                        colidx,
                                        real_type,
                                        values,
                                        stream);
            });
        }

        int hessian_diag(const real_t *const /*x*/, real_t *const values) override {
            return iterate([&](const OpDomain &domain) {
                auto op_data = std::static_pointer_cast<GPULaplacianOpData>(domain.user_data);
                if (op_data->stencil) {
                    const auto &s = *op_data->stencil;
                    return cu_sstet4_laplacian_diag(s.level,
                                                    s.nxe,
                                                    s.diag->data(),
                                                    s.coeffs->data(),
                                                    op_data->n_elements(),
                                                    op_data->elements->data(),
                                                    op_data->n_elements(),
                                                    op_data->fff_data(),
                                                    real_type,
                                                    values,
                                                    stream);
                }
                return cu_laplacian_diag(domain.element_type,
                                         op_data->n_elements(),
                                         op_data->elements->data(),
                                         op_data->n_elements(),
                                         op_data->fff_data(),
                                         real_type,
                                         values,
                                         stream);
            });
        }

        int gradient(const real_t *const x, real_t *const out) override { return gradient(x, out, ElementScope::ALL); }

        int apply(const real_t *const x, const real_t *const h, real_t *const out) override {
            return apply(x, h, out, ElementScope::ALL);
        }

        int gradient(const real_t *const x, real_t *const out, const ElementScope scope) override {
            auto mesh = space->mesh();
            return iterate([&](const OpDomain &domain) {
                const smesh::block_idx_t b = block_id_for_domain(*mesh, *domain.block);
                return gpu_laplacian_block_vector(domain, x, out, element_range(*mesh, b, scope));
            });
        }

        int apply(const real_t *const /*x*/, const real_t *const h, real_t *const out, const ElementScope scope) override {
            auto mesh = space->mesh();
            return iterate([&](const OpDomain &domain) {
                const smesh::block_idx_t b = block_id_for_domain(*mesh, *domain.block);
                return gpu_laplacian_block_vector(domain, h, out, element_range(*mesh, b, scope));
            });
        }

        int gpu_laplacian_block_vector(const OpDomain &domain, const real_t *const in, real_t *const out, const ElementRange range) {
            auto op_data = std::static_pointer_cast<GPULaplacianOpData>(domain.user_data);
            if (range.empty()) {
                return SFEM_SUCCESS;
            }
            const ptrdiff_t n_block = op_data->n_elements();
            if (range.begin < 0 || range.end > n_block) {
                SFEM_ERROR("GPULaplacian: block ElementRange out of bounds\n");
                return SFEM_FAILURE;
            }
            const ptrdiff_t                      ne    = range.size();
            idx_t **const                        elems = op_data->elements->data();
            const int                            nxe   = static_cast<int>(op_data->elements->extent(0));
            std::shared_ptr<Buffer<idx_t *>>     owned_view;
            idx_t **const                        view  = device_element_soa_view(elems, nxe, range.begin, owned_view);
            if (op_data->stencil) {
                const auto &s = *op_data->stencil;
                return cu_sstet4_laplacian_apply(s.level,
                                                 s.nxe,
                                                 s.n_weights,
                                                 s.rowptr->data(),
                                                 s.entries->data(),
                                                 s.coeffs->data(),
                                                 ne,
                                                 view,
                                                 n_block,
                                                 op_data->fff_data() + range.begin,
                                                 real_type,
                                                 in,
                                                 out,
                                                 stream);
            }
            return cu_laplacian_apply(domain.element_type,
                                      ne,
                                      view,
                                      n_block,
                                      op_data->fff_data() + range.begin,
                                      real_type,
                                      in,
                                      out,
                                      stream);
        }

        int gpu_laplacian_apply_block(smesh::Mesh           &mesh,
                                      const smesh::block_idx_t block,
                                      const ElementRange         range,
                                      const real_t *const        h,
                                      real_t *const              out) {
            if (range.empty()) {
                return SFEM_SUCCESS;
            }
            return iterate([&](const OpDomain &domain) {
                if (block_id_for_domain(mesh, *domain.block) != block) {
                    return SFEM_SUCCESS;
                }
                return gpu_laplacian_block_vector(domain, h, out, range);
            });
        }

        int hessian_crs_sym(const real_t *const /*x*/,
                            const count_t *const rowptr,
                            const idx_t *const   colidx,
                            real_t *const        diag_values,
                            real_t *const        off_diag_values) override {
            return iterate([&](const OpDomain &domain) {
                auto op_data = std::static_pointer_cast<GPULaplacianOpData>(domain.user_data);
                if (is_semistructured_type(domain.element_type)) {
                    SFEM_IMPLEMENT_ME();
                    return SFEM_FAILURE;
                }

                return cu_laplacian_crs_sym(domain.element_type,
                                            op_data->n_elements(),
                                            op_data->elements->data(),
                                            op_data->n_elements(),
                                            op_data->fff_data(),
                                            rowptr,
                                            colidx,
                                            real_type,
                                            diag_values,
                                            off_diag_values,
                                            stream);
            });
        }

#ifdef SFEM_ENABLE_RYAML
        std::shared_ptr<Op> create_from_yaml(const std::shared_ptr<FunctionSpace> &function_space,
                                             const ryml::ConstNodeRef             &node) override {
            auto ret = std::make_shared<GPULaplacian>(function_space);
            return laplacian_from_yaml(*ret, node) == SFEM_SUCCESS ? ret : nullptr;
        }
#endif

        int            report(const real_t *const) override { return SFEM_SUCCESS; }
        ExecutionContext execution_context() const override { return ExecutionContext(EXECUTION_SPACE_DEVICE, stream); }

        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override {
            if (!domains) return;
            domains->set_value_in_block(block_name, var_name, value);
            if (var_name != "k") return;
            // The kernels take the coefficient with the metric.
            for (auto &kv : domains->domains()) {
                if (!block_name.empty() && kv.first != block_name) continue;
                auto op_data = std::static_pointer_cast<GPULaplacianOpData>(kv.second.user_data);
                if (op_data)
                    op_data->fff = create_gpu_laplacian_fff(space, block_id_for_domain(*space->mesh(), *kv.second.block), value);
            }
        }

        void override_element_types(const std::vector<smesh::ElemType> &element_types) override {
            if (domains) {
                domains->override_element_types(element_types);
            }
        }
    };

    class GPULinearElasticity final : public GPUQuadraticOp {
    public:
        std::shared_ptr<FunctionSpace> space;
        std::shared_ptr<MultiDomainOp> domains;
        enum smesh::PrimitiveType      real_type{smesh::SMESH_DEFAULT};
        void                          *stream{nullptr};
        smesh::ElemType                element_type{smesh::INVALID};
        /// One Jacobian per (macro) element, as the host operator: on a hex mesh without it the
        /// kernels evaluate the (macro) element's Jacobian at every quadrature point.
        bool use_affine_approximation{true};

        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space) {
            assert(space->mesh()->spatial_dimension() == space->block_size());
            auto ret = std::make_unique<GPULinearElasticity>(space);

            int SFEM_HEX8_ASSUME_AFFINE = ret->use_affine_approximation ? 1 : 0;
            SFEM_READ_ENV(SFEM_HEX8_ASSUME_AFFINE, atoi);
            ret->use_affine_approximation = SFEM_HEX8_ASSUME_AFFINE;
            return ret;
        }

        void set_option(const std::string &name, const bool val) override {
            if (name == "ASSUME_AFFINE") {
                use_affine_approximation = val;
            }
        }

        /// The level the isoparametric kernels take: one micro element for a plain HEX8.
        static int isoparametric_level(const OpDomain &domain) {
            return is_semistructured_type(domain.element_type) ? smesh::semistructured_level(domain.element_type) : 1;
        }

        /// The isoparametric kernels' corners, on a hex domain without the affine approximation only.
        static const geom_t *isoparametric_corners(const OpDomain &domain) {
            auto domain_op = std::static_pointer_cast<GPULinearElasticityOpData>(domain.user_data);
            return domain_op && domain_op->corners ? domain_op->corners->data() : nullptr;
        }

        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &derefined_space) override {
            const auto block_names = domains->block_names();

            if (derefined_space->has_semi_structured_mesh() && is_semistructured_type(derefined_space->element_type())) {
                auto ret                      = std::make_shared<GPULinearElasticity>(derefined_space);
                ret->use_affine_approximation = use_affine_approximation;
                ret->domains                  = std::make_shared<MultiDomainOp>(derefined_space, block_names);
                ret->domains->copy_parameters(*domains);
                if (populate_gpu_le_domains_sharing_jacobians(*domains, ret->domains) != SFEM_SUCCESS) {
                    return nullptr;
                }
                return ret;
            }

            if (space->has_semi_structured_mesh() && is_semistructured_type(element_type)) {
                auto ret                      = std::make_shared<GPULinearElasticity>(derefined_space);
                ret->use_affine_approximation = use_affine_approximation;
                ret->domains                  = std::make_shared<MultiDomainOp>(derefined_space, block_names);
                ret->domains->copy_parameters(*domains);
                if (populate_gpu_le_domains_sharing_jacobians(*domains, ret->domains) != SFEM_SUCCESS) {
                    return nullptr;
                }
                return ret;
            }

            auto ret                      = std::make_shared<GPULinearElasticity>(derefined_space);
            ret->use_affine_approximation = use_affine_approximation;
            ret->domains                  = domains->derefine(derefined_space, block_names);
            ret->domains->copy_parameters(*domains);

            for (auto &n2d : ret->domains->domains()) {
                OpDomain &domain    = n2d.second;
                auto      domain_op = create_gpu_linear_elasticity_op_data(derefined_space, domain);
                if (!domain_op || !domain_op->jacobian_adjugate || !domain_op->jacobian_determinant) {
                    return nullptr;
                }

                domain.user_data = std::static_pointer_cast<void>(domain_op);
            }

            return ret;
        }

        const char *name() const override {
            return "gpu:LinearElasticity";
        }
        bool energy_or_potential_based() const override { return true; }
        inline bool is_linear() const override { return true; }
        ptrdiff_t   n_dofs_domain() const override { return space->n_dofs(); }
        ptrdiff_t   n_dofs_image() const override { return space->n_dofs(); }

        int initialize(const std::vector<std::string> &block_names = {}) override {
            SFEM_TRACE_SCOPE("GPULinearElasticity:initialize");
            domains = std::make_shared<MultiDomainOp>(space, block_names);
            if (domains->require_supported_types("gpu:LinearElasticity", [](const smesh::ElemType et) {
                    if (sfem::is_semistructured_type(et)) {
                        return smesh::is_hex_ss_family(et);
                    }
                    return et == smesh::TET4 || et == smesh::TET10 || et == smesh::MACRO_TET4 || et == smesh::HEX8;
                }) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }

            real_t SFEM_SHEAR_MODULUS        = 1;
            real_t SFEM_FIRST_LAME_PARAMETER = 1;
            SFEM_READ_ENV(SFEM_SHEAR_MODULUS, atof);
            SFEM_READ_ENV(SFEM_FIRST_LAME_PARAMETER, atof);
            gpu_linear_elasticity_seed_material(*domains, SFEM_SHEAR_MODULUS, SFEM_FIRST_LAME_PARAMETER);

            for (auto &n2d : domains->domains()) {
                OpDomain &domain    = n2d.second;
                auto      domain_op = create_gpu_linear_elasticity_op_data(space, domain);
                if (!domain_op || !domain_op->jacobian_adjugate || !domain_op->jacobian_determinant) {
                    return SFEM_FAILURE;
                }
                const bool plain = domain.element_type == smesh::HEX8;
                if (!use_affine_approximation && (plain || (sfem::is_semistructured_type(domain.element_type) &&
                                                            smesh::is_hex_ss_family(domain.element_type)))) {
                    domain_op->corners = create_gpu_sshex8_corners(space, domain);
                    if (plain) domain_op->level1_elements = create_gpu_level1_elements(domain_op->elements);
                    if (!domain_op->corners || (plain && !domain_op->level1_elements)) {
                        return SFEM_FAILURE;
                    }
                }

                domain.user_data = std::static_pointer_cast<void>(domain_op);
            }

            return SFEM_SUCCESS;
        }

        GPULinearElasticity(const std::shared_ptr<FunctionSpace> &space) : space(space), element_type(space->element_type()) {}

        int iterate(const std::function<int(const OpDomain &)> &func) const {
            assert(domains);
            return domains->iterate(func);
        }

        int hessian_crs(const real_t *const  /*x*/,
                        const count_t *const /*rowptr*/,
                        const idx_t *const   /*colidx*/,
                        real_t *const        /*values*/) override {
            SFEM_IMPLEMENT_ME();
            return SFEM_FAILURE;
        }

        int hessian_bsr(const real_t *const  /*x*/,
                        const count_t *const rowptr,
                        const idx_t *const   colidx,
                        real_t *const        values) override {
            SFEM_TRACE_SCOPE("cu_linear_elasticity_bsr");
            return iterate([&](const OpDomain &domain) {
                if (is_semistructured_type(domain.element_type)) {
                    SFEM_IMPLEMENT_ME();
                    return SFEM_FAILURE;
                }

                if (isoparametric_corners(domain)) {
                    fprintf(stderr,
                            "gpu:LinearElasticity: the BSR assembly of HEX8 takes one Jacobian per element; without "
                            "ASSUME_AFFINE use GeneratedLinearElasticity\n");
                    return SFEM_FAILURE;
                }

                auto domain_op = std::static_pointer_cast<GPULinearElasticityOpData>(domain.user_data);
                auto mu        = domain.parameters->require_real_value("mu");
                auto lambda    = domain.parameters->require_real_value("lambda");

                return cu_linear_elasticity_bsr(domain.element_type,
                                                domain_op->n_elements(),
                                                domain_op->elements->data(),
                                                domain_op->n_elements(),
                                                domain_op->jacobian_adjugate->data(),
                                                domain_op->jacobian_determinant->data(),
                                                mu,
                                                lambda,
                                                real_type,
                                                rowptr,
                                                colidx,
                                                values,
                                                stream);
            });
        }

        int hessian_diag(const real_t *const /*x*/, real_t *const values) override {
            SFEM_TRACE_SCOPE("cu_linear_elasticity_diag");
            return iterate([&](const OpDomain &domain) {
                auto domain_op = std::static_pointer_cast<GPULinearElasticityOpData>(domain.user_data);
                auto mu        = domain.parameters->require_real_value("mu");
                auto lambda    = domain.parameters->require_real_value("lambda");

                if (const geom_t *const corners = isoparametric_corners(domain)) {
                    return cu_sshex8_linear_elasticity_diag(isoparametric_level(domain),
                                                            domain_op->n_elements(),
                                                            domain_op->isoparametric_elements(),
                                                            domain_op->n_elements(),
                                                            corners,
                                                            mu,
                                                            lambda,
                                                            real_type,
                                                            3,
                                                            values,
                                                            &values[1],
                                                            &values[2],
                                                            stream);
                }

                return cu_linear_elasticity_diag(domain.element_type,
                                                 domain_op->n_elements(),
                                                 domain_op->elements->data(),
                                                 domain_op->n_elements(),
                                                 domain_op->jacobian_adjugate->data(),
                                                 domain_op->jacobian_determinant->data(),
                                                 mu,
                                                 lambda,
                                                 real_type,
                                                 values,
                                                 stream);
            });
        }

        int gradient(const real_t *const x, real_t *const out) override {
            return iterate([&](const OpDomain &domain) {
                SFEM_TRACE_SCOPE_VARIANT("cu_linear_elasticity_gradient_%d", smesh::elem_num_nodes(domain.element_type));

                auto domain_op = std::static_pointer_cast<GPULinearElasticityOpData>(domain.user_data);
                auto mu        = domain.parameters->require_real_value("mu");
                auto lambda    = domain.parameters->require_real_value("lambda");

                if (const geom_t *const corners = isoparametric_corners(domain)) {
                    return cu_sshex8_linear_elasticity_apply(isoparametric_level(domain),
                                                             domain_op->n_elements(),
                                                             domain_op->isoparametric_elements(),
                                                             domain_op->n_elements(),
                                                             corners,
                                                             mu,
                                                             lambda,
                                                             real_type,
                                                             3,
                                                             x,
                                                             &x[1],
                                                             &x[2],
                                                             3,
                                                             out,
                                                             &out[1],
                                                             &out[2],
                                                             stream);
                }

                return cu_linear_elasticity_apply(domain.element_type,
                                                  domain_op->n_elements(),
                                                  domain_op->elements->data(),
                                                  domain_op->n_elements(),
                                                  domain_op->jacobian_adjugate->data(),
                                                  domain_op->jacobian_determinant->data(),
                                                  mu,
                                                  lambda,
                                                  real_type,
                                                  x,
                                                  out,
                                                  stream);
            });
        }

        int apply(const real_t *const /*x*/, const real_t *const h, real_t *const out) override {
            return iterate([&](const OpDomain &domain) {
                SFEM_TRACE_SCOPE_VARIANT("cu_linear_elasticity_apply_%d", smesh::elem_num_nodes(domain.element_type));

                auto domain_op = std::static_pointer_cast<GPULinearElasticityOpData>(domain.user_data);
                auto mu        = domain.parameters->require_real_value("mu");
                auto lambda    = domain.parameters->require_real_value("lambda");

                if (const geom_t *const corners = isoparametric_corners(domain)) {
                    return cu_sshex8_linear_elasticity_apply(isoparametric_level(domain),
                                                             domain_op->n_elements(),
                                                             domain_op->isoparametric_elements(),
                                                             domain_op->n_elements(),
                                                             corners,
                                                             mu,
                                                             lambda,
                                                             real_type,
                                                             3,
                                                             h,
                                                             &h[1],
                                                             &h[2],
                                                             3,
                                                             out,
                                                             &out[1],
                                                             &out[2],
                                                             stream);
                }

                return cu_linear_elasticity_apply(domain.element_type,
                                                  domain_op->n_elements(),
                                                  domain_op->elements->data(),
                                                  domain_op->n_elements(),
                                                  domain_op->jacobian_adjugate->data(),
                                                  domain_op->jacobian_determinant->data(),
                                                  mu,
                                                  lambda,
                                                  real_type,
                                                  h,
                                                  out,
                                                  stream);
            });
        }

        bool hessian_block_diag_sym_supported() const override {
            if (!domains) return false;
            for (const auto &d : domains->domains()) {
                const auto et = d.second.element_type;
                if (et != smesh::TET4 && et != smesh::TET10 && !cu_linear_elasticity_block_diag_sym_supported(et)) return false;
            }
            return true;
        }
        int hessian_block_diag_sym(const real_t *const /*x*/, real_t *const values) override {
            SFEM_TRACE_SCOPE("LinearElasticity::hessian_block_diag_sym");
            return iterate([&](const OpDomain &domain) {
                auto domain_op = std::static_pointer_cast<GPULinearElasticityOpData>(domain.user_data);
                auto mu        = domain.parameters->require_real_value("mu");
                auto lambda    = domain.parameters->require_real_value("lambda");

                if (const geom_t *const corners = isoparametric_corners(domain)) {
                    return cu_sshex8_linear_elasticity_block_diag_sym(isoparametric_level(domain),
                                                                      domain_op->n_elements(),
                                                                      domain_op->isoparametric_elements(),
                                                                      domain_op->n_elements(),
                                                                      corners,
                                                                      mu,
                                                                      lambda,
                                                                      6,
                                                                      real_type,
                                                                      &values[0],
                                                                      &values[1],
                                                                      &values[2],
                                                                      &values[3],
                                                                      &values[4],
                                                                      &values[5],
                                                                      stream);
                }

                // The tetrahedra's are the generated operator's.
                const auto type = real_type == smesh::SMESH_DEFAULT ? smesh::TypeToEnum<real_t>::value() : real_type;
                if (domain.element_type == smesh::TET4) {
                    static_assert(sizeof(jacobian_t) == sizeof(geom_t), "the kernel reads the Jacobians as geom_t");
                    const ptrdiff_t     n   = domain_op->n_elements();
                    const geom_t *const adj = reinterpret_cast<const geom_t *>(domain_op->jacobian_adjugate->data());
                    return cu_linear_elasticity_hessian_block_diag_sym_3d_a_msoa(domain.element_type,
                                                                                 type,
                                                                                 n,
                                                                                 space->mesh()->n_nodes(),
                                                                                 domain_op->elements->data(),
                                                                                 &adj[0 * n],
                                                                                 &adj[1 * n],
                                                                                 &adj[2 * n],
                                                                                 &adj[3 * n],
                                                                                 &adj[4 * n],
                                                                                 &adj[5 * n],
                                                                                 &adj[6 * n],
                                                                                 &adj[7 * n],
                                                                                 &adj[8 * n],
                                                                                 domain_op->jacobian_determinant->data(),
                                                                                 lambda,
                                                                                 mu,
                                                                                 values,
                                                                                 stream);
                }
                if (domain.element_type == smesh::TET10) {
                    return cu_linear_elasticity_hessian_block_diag_sym_3d_i_msoa(
                            domain.element_type,
                            type,
                            domain_op->n_elements(),
                            space->mesh()->n_nodes(),
                            domain_op->elements->data(),
                            const_cast<const geom_t *const *>(space->mesh()->device_points_SoA()->data()),
                            lambda,
                            mu,
                            values,
                            stream);
                }

                return cu_linear_elasticity_block_diag_sym_aos(domain.element_type,
                                                               domain_op->n_elements(),
                                                               domain_op->elements->data(),
                                                               domain_op->n_elements(),
                                                               domain_op->jacobian_adjugate->data(),
                                                               domain_op->jacobian_determinant->data(),
                                                               mu,
                                                               lambda,
                                                               real_type,
                                                               values,
                                                               stream);
            });
        }

        int            report(const real_t *const) override { return SFEM_SUCCESS; }
        ExecutionContext execution_context() const override { return ExecutionContext(EXECUTION_SPACE_DEVICE, stream); }

        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override {
            if (domains) {
                domains->set_value_in_block(block_name, var_name, value);
            }
        }

        void override_element_types(const std::vector<smesh::ElemType> &element_types) override {
            if (domains) {
                domains->override_element_types(element_types);
            }
        }
    };

    namespace {
        static int require_gpu_em_hex_block(const char *const op_name, const smesh::Mesh &mesh, const size_t block_id) {
            const auto et = mesh.element_type(static_cast<smesh::block_idx_t>(block_id));
            if (!smesh::is_hex_ss_family(et)) {
                SFEM_ERROR("%s supports HEX8 / SSHEX8 blocks only (block %s is %s)\n",
                           op_name,
                           mesh.block(static_cast<smesh::block_idx_t>(block_id))->name().c_str(),
                           smesh::type_to_string(et));
                return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        static std::shared_ptr<Buffer<idx_t>> create_device_elements_aos_block(const std::shared_ptr<FunctionSpace> &space,
                                                                               const smesh::block_idx_t              block_id) {
            auto nxe = space->mesh()->n_nodes_per_element(block_id);
            return smesh::to_device(soa_to_aos(1, nxe, space->mesh()->elements(block_id)));
        }

        /// The mesh of the macro elements: a refined element's node rows are its lattice, not its corners.
        static std::shared_ptr<smesh::Mesh> gpu_em_element_matrix_mesh(const std::shared_ptr<FunctionSpace> &space) {
            return space->has_semi_structured_mesh() ? space->derefine(1)->mesh() : space->mesh();
        }

        /// k times the Laplacian's matrix of a micro element, one per (macro) element of the block, its rows
        /// in lattice order (`cartesian`) or in HEX8 order.
        static std::shared_ptr<Buffer<real_t>> gpu_em_laplacian_matrices(const std::shared_ptr<FunctionSpace> &space,
                                                                         const smesh::block_idx_t              block_id,
                                                                         const real_t                          k,
                                                                         const bool                            cartesian) {
            auto            mesh     = gpu_em_element_matrix_mesh(space);
            const int       level    = space->has_semi_structured_mesh() ? smesh::semistructured_level(*space->mesh()) : 1;
            const ptrdiff_t ne       = mesh->n_elements(block_id);
            auto            matrices = sfem::create_host_buffer<scalar_t>(ne * 64);
            const auto      kernel   = cartesian ? &sshex8_laplacian_element_matrix_cartesian : &sshex8_laplacian_element_matrix;
            if (kernel(level, ne, mesh->n_nodes(), mesh->elements(block_id)->data(), mesh->points()->data(), matrices->data()) !=
                SFEM_SUCCESS) {
                return nullptr;
            }
            auto                  scaled = sfem::create_host_buffer<real_t>(ne * 64);
            const scalar_t *const A      = matrices->data();
            real_t *const         kA     = scaled->data();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < ne * 64; ++i) kA[i] = k * A[i];
            return scaled;
        }

        struct GPUEMSoABlock {
            bool                             is_ss{false};
            smesh::block_idx_t                block_id{0};
            ptrdiff_t                        n_elements{0};
            std::shared_ptr<Buffer<idx_t *>> elements;
            std::shared_ptr<Buffer<real_t *>> element_matrix;
        };

        struct GPUEMAoSBlock {
            smesh::block_idx_t             block_id{0};
            std::string                    name;
            ptrdiff_t                      n_elements{0};
            std::shared_ptr<Buffer<idx_t>> elements;
            std::shared_ptr<Buffer<real_t>> element_matrix;
        };
    }  // namespace

    class GPUEMOp : public GPUQuadraticOp {
    public:
        std::shared_ptr<FunctionSpace> space;
        enum smesh::PrimitiveType      real_type{smesh::SMESH_DEFAULT};
        void                          *stream{nullptr};
        std::vector<GPUEMSoABlock>     blocks;
        std::shared_ptr<MultiDomainOp> domains;  ///< The blocks and their diffusion coefficient `k`

        GPUEMOp(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space) {
            SFEM_TRACE_SCOPE("GPUEMOp::create");
            auto ret = std::make_unique<GPUEMOp>(space);
            return ret;
        }

        std::shared_ptr<Op> lor(const std::shared_ptr<FunctionSpace> &/*space*/) override {
            SFEM_ERROR("IMPLEMENT ME!\n");
            return nullptr;
        }

        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &/*space*/) override {
            SFEM_ERROR("IMPLEMENT ME!\n");
            return nullptr;
        }

        int initialize(const std::vector<std::string> &block_names = {}) override {
            auto mesh = space->mesh();
            domains   = std::make_shared<MultiDomainOp>(space, block_names);
            domains->set_value_in_block("", "k", 1);
            blocks.clear();

            for (size_t b = 0; b < mesh->n_blocks(); ++b) {
                if (!domains->domains().count(mesh->block(b)->name())) {
                    continue;
                }

                const int err = require_gpu_em_hex_block(name(), *mesh, b);
                if (err != SFEM_SUCCESS) {
                    return err;
                }

                const auto      bid = static_cast<smesh::block_idx_t>(b);
                const ptrdiff_t ne  = mesh->n_elements(bid);
                if (ne == 0) {
                    continue;
                }

                GPUEMSoABlock bd;
                bd.is_ss          = is_semistructured_type(mesh->element_type(bid));
                bd.block_id       = bid;
                bd.n_elements     = ne;
                bd.elements       = mesh->block(bid)->device_elements_SoA();
                blocks.push_back(std::move(bd));
            }

            return assemble();
        }

        int assemble() {
            for (auto &bd : blocks) {
                const auto &domain = domains->domains().at(space->mesh()->block(bd.block_id)->name());
                // The products read the matrices in HEX8 order.
                const auto matrices = gpu_em_laplacian_matrices(space, bd.block_id, diffusion(domain), false);
                if (!matrices) return SFEM_FAILURE;
                bd.element_matrix = smesh::to_device(sfem::aos_to_soa(64, bd.n_elements, 1, 64, matrices));
            }
            return SFEM_SUCCESS;
        }

        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override {
            domains->set_value_in_block(block_name, var_name, value);
            if (var_name == "k" && assemble() != SFEM_SUCCESS) SFEM_ERROR("%s: the element matrices failed\n", name());
        }

        int apply(const real_t *const /*x*/, const real_t *const h, real_t *const out) override {
            SFEM_TRACE_SCOPE("GPUEMOp::apply");

            int err = SFEM_SUCCESS;
            for (const auto &bd : blocks) {
                if (bd.is_ss) {
                    const int level = smesh::semistructured_level(*space->mesh());
                    err             = cu_affine_sshex8_elemental_matrix_apply(level,
                                                                  bd.n_elements,
                                                                  bd.elements->data(),
                                                                  real_type,
                                                                  (void **)bd.element_matrix->data(),
                                                                  h,
                                                                  out,
                                                                  stream);
                } else {
                    err = cu_affine_hex8_elemental_matrix_apply(
                            bd.n_elements, bd.elements->data(), real_type, (void **)bd.element_matrix->data(), h, out, stream);
                }
                if (err != SFEM_SUCCESS) {
                    return err;
                }
            }

            return err;
        }

        int hessian_crs(const real_t *const  /*x*/,
                        const count_t *const /*rowptr*/,
                        const idx_t *const   /*colidx*/,
                        real_t *const        /*values*/) override {
            SFEM_ERROR("[Error] GPUEMOp::hessian_crs NOT IMPLEMENTED!\n");
            return SFEM_FAILURE;
        }

        int hessian_diag(const real_t *const, real_t *const /*out*/) override {
            SFEM_ERROR("[Error] GPUEMOp::gradient NOT IMPLEMENTED!\n");
            return SFEM_FAILURE;
        }

        int gradient(const real_t *const x, real_t *const out) override { return apply(nullptr, x, out); }

        int            report(const real_t *const) override { return SFEM_SUCCESS; }
        ExecutionContext execution_context() const override { return ExecutionContext(EXECUTION_SPACE_DEVICE, stream); }

        const char *name() const override { return "gpu:em:Laplacian"; }
        bool        energy_or_potential_based() const override { return true; }
        inline bool is_linear() const override { return true; }
        ptrdiff_t   n_dofs_domain() const override { return space->n_dofs(); }
        ptrdiff_t   n_dofs_image() const override { return space->n_dofs(); }
    };

    class GPUEMWarpOp : public GPUQuadraticOp {
    public:
        std::shared_ptr<FunctionSpace> space;
        enum smesh::PrimitiveType      real_type{smesh::SMESH_DEFAULT};
        void                          *stream{nullptr};
        std::vector<GPUEMAoSBlock>     blocks;
        std::shared_ptr<MultiDomainOp> domains;  ///< The blocks and their diffusion coefficient `k`
        bool                           cartesian_ordering{true};

        GPUEMWarpOp(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space) {
            SFEM_TRACE_SCOPE("GPUEMWarpOp::create");
            auto ret = std::make_unique<GPUEMWarpOp>(space);
            return ret;
        }

        std::shared_ptr<Op> lor(const std::shared_ptr<FunctionSpace> &/*space*/) override {
            SFEM_ERROR("IMPLEMENT ME!\n");
            return nullptr;
        }

        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &/*space*/) override {
            SFEM_ERROR("IMPLEMENT ME!\n");
            return nullptr;
        }

        int initialize(const std::vector<std::string> &block_names = {}) override {
            if (!space->has_semi_structured_mesh()) {
                SFEM_ERROR("Only works with SSMesh!\n");
                return SFEM_FAILURE;
            }

            auto &ssm = *space->mesh();
            domains   = std::make_shared<MultiDomainOp>(space, block_names);
            domains->set_value_in_block("", "k", 1);
            blocks.clear();

            int err = SFEM_SUCCESS;
            for (size_t b = 0; b < ssm.n_blocks(); ++b) {
                if (!domains->domains().count(ssm.block(b)->name())) {
                    continue;
                }

                err = require_gpu_em_hex_block(name(), ssm, b);
                if (err != SFEM_SUCCESS) {
                    return err;
                }

                const auto      bid = static_cast<smesh::block_idx_t>(b);
                const ptrdiff_t ne  = ssm.n_elements(bid);
                if (ne == 0) {
                    continue;
                }

                GPUEMAoSBlock bd;
                bd.block_id       = bid;
                bd.name           = ssm.block(b)->name();
                bd.n_elements     = ne;
                bd.elements       = create_device_elements_aos_block(space, bid);
                blocks.push_back(std::move(bd));
            }

            return assemble();
        }

        int assemble() {
            for (auto &bd : blocks) {
                const real_t k        = diffusion(domains->domains().at(bd.name));
                const auto   matrices = gpu_em_laplacian_matrices(space, bd.block_id, k, cartesian_ordering);
                if (!matrices) return SFEM_FAILURE;
                bd.element_matrix = smesh::to_device(matrices);
            }
            return SFEM_SUCCESS;
        }

        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override {
            domains->set_value_in_block(block_name, var_name, value);
            if (var_name == "k" && assemble() != SFEM_SUCCESS) SFEM_ERROR("%s: the element matrices failed\n", name());
        }

        int apply(const real_t *const /*x*/, const real_t *const h, real_t *const out) override {
            SFEM_TRACE_SCOPE("GPUEMWarpOp::apply");

            if (!space->has_semi_structured_mesh()) {
                SFEM_ERROR("Only works with SSMesh!\n");
                return SFEM_FAILURE;
            }

            auto     &ssm   = *space->mesh();
            const int level = smesh::semistructured_level(ssm);
            int       err   = SFEM_SUCCESS;
            for (const auto &bd : blocks) {
                err = cu_affine_sshex8_elemental_matrix_apply_AoS(
                        level, bd.n_elements, bd.elements->data(), real_type, (void *)bd.element_matrix->data(), h, out, stream);
                if (err != SFEM_SUCCESS) {
                    return err;
                }
            }

            return err;
        }

        int hessian_crs(const real_t *const  /*x*/,
                        const count_t *const /*rowptr*/,
                        const idx_t *const   /*colidx*/,
                        real_t *const        /*values*/) override {
            SFEM_ERROR("[Error] GPUEMWarpOp::hessian_crs NOT IMPLEMENTED!\n");
            return SFEM_FAILURE;
        }

        int hessian_diag(const real_t *const, real_t *const /*out*/) override {
            SFEM_ERROR("[Error] GPUEMWarpOp::gradient NOT IMPLEMENTED!\n");
            return SFEM_FAILURE;
        }

        int gradient(const real_t *const x, real_t *const out) override { return apply(nullptr, x, out); }

        int            report(const real_t *const) override { return SFEM_SUCCESS; }
        ExecutionContext execution_context() const override { return ExecutionContext(EXECUTION_SPACE_DEVICE, stream); }

        const char *name() const override { return "gpu:EMWarpOp"; }
        bool        energy_or_potential_based() const override { return true; }
        inline bool is_linear() const override { return true; }
        ptrdiff_t   n_dofs_domain() const override { return space->n_dofs(); }
        ptrdiff_t   n_dofs_image() const override { return space->n_dofs(); }
    };

    class GPUEMMultiVectorWarpOp : public GPUQuadraticOp {
    public:
        std::shared_ptr<FunctionSpace> space;
        enum smesh::PrimitiveType      real_type{smesh::SMESH_DEFAULT};
        void                          *stream{nullptr};
        std::vector<GPUEMAoSBlock>     blocks;
        std::shared_ptr<MultiDomainOp> domains;  ///< The blocks and their diffusion coefficient `k`
        bool                           cartesian_ordering{true};

        GPUEMMultiVectorWarpOp(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space) {
            SFEM_TRACE_SCOPE("GPUEMMultiVectorWarpOp::create");
            if (space->block_size() < 1) {
                SFEM_ERROR("GPUEMMultiVectorWarpOp requires block_size >= 1\n");
                return nullptr;
            }
            auto ret = std::make_unique<GPUEMMultiVectorWarpOp>(space);
            return ret;
        }

        std::shared_ptr<Op> lor(const std::shared_ptr<FunctionSpace> &/*space*/) override {
            SFEM_ERROR("IMPLEMENT ME!\n");
            return nullptr;
        }

        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &/*space*/) override {
            SFEM_ERROR("IMPLEMENT ME!\n");
            return nullptr;
        }

        int initialize(const std::vector<std::string> &block_names = {}) override {
            if (!space->has_semi_structured_mesh()) {
                SFEM_ERROR("Only works with SSMesh!\n");
                return SFEM_FAILURE;
            }

            auto &ssm = *space->mesh();
            domains   = std::make_shared<MultiDomainOp>(space, block_names);
            domains->set_value_in_block("", "k", 1);
            blocks.clear();

            int err = SFEM_SUCCESS;
            for (size_t b = 0; b < ssm.n_blocks(); ++b) {
                if (!domains->domains().count(ssm.block(b)->name())) {
                    continue;
                }

                err = require_gpu_em_hex_block(name(), ssm, b);
                if (err != SFEM_SUCCESS) {
                    return err;
                }

                const auto      bid = static_cast<smesh::block_idx_t>(b);
                const ptrdiff_t ne  = ssm.n_elements(bid);
                if (ne == 0) {
                    continue;
                }

                GPUEMAoSBlock bd;
                bd.block_id       = bid;
                bd.name           = ssm.block(b)->name();
                bd.n_elements     = ne;
                bd.elements       = create_device_elements_aos_block(space, bid);
                blocks.push_back(std::move(bd));
            }

            return assemble();
        }

        int assemble() {
            for (auto &bd : blocks) {
                const real_t k        = diffusion(domains->domains().at(bd.name));
                const auto   matrices = gpu_em_laplacian_matrices(space, bd.block_id, k, cartesian_ordering);
                if (!matrices) return SFEM_FAILURE;
                bd.element_matrix = smesh::to_device(matrices);
            }
            return SFEM_SUCCESS;
        }

        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override {
            domains->set_value_in_block(block_name, var_name, value);
            if (var_name == "k" && assemble() != SFEM_SUCCESS) SFEM_ERROR("%s: the element matrices failed\n", name());
        }

        int apply(const real_t *const /*x*/, const real_t *const h, real_t *const out) override {
            SFEM_TRACE_SCOPE("GPUEMMultiVectorWarpOp::apply");

            if (!space->has_semi_structured_mesh()) {
                SFEM_ERROR("Only works with SSMesh!\n");
                return SFEM_FAILURE;
            }

            auto     &ssm   = *space->mesh();
            const int level = smesh::semistructured_level(ssm);
            int       err   = SFEM_SUCCESS;
            for (const auto &bd : blocks) {
                err = cu_affine_sshex8_elemental_matrix_apply_AoS_multivector(level,
                                                                              bd.n_elements,
                                                                              bd.elements->data(),
                                                                              real_type,
                                                                              space->block_size(),
                                                                              (void *)bd.element_matrix->data(),
                                                                              h,
                                                                              out,
                                                                              stream);
                if (err != SFEM_SUCCESS) {
                    return err;
                }
            }

            return err;
        }

        int hessian_crs(const real_t *const  /*x*/,
                        const count_t *const /*rowptr*/,
                        const idx_t *const   /*colidx*/,
                        real_t *const        /*values*/) override {
            SFEM_ERROR("[Error] GPUEMMultiVectorWarpOp::hessian_crs NOT IMPLEMENTED!\n");
            return SFEM_FAILURE;
        }

        int hessian_diag(const real_t *const, real_t *const /*out*/) override {
            SFEM_ERROR("[Error] GPUEMMultiVectorWarpOp::gradient NOT IMPLEMENTED!\n");
            return SFEM_FAILURE;
        }

        int gradient(const real_t *const x, real_t *const out) override { return apply(nullptr, x, out); }

        int            report(const real_t *const) override { return SFEM_SUCCESS; }
        ExecutionContext execution_context() const override { return ExecutionContext(EXECUTION_SPACE_DEVICE, stream); }

        const char *name() const override { return "gpu:EMMultiVectorWarpOp"; }
        bool        energy_or_potential_based() const override { return true; }
        inline bool is_linear() const override { return true; }
        ptrdiff_t   n_dofs_domain() const override { return space->n_dofs(); }
        ptrdiff_t   n_dofs_image() const override { return space->n_dofs(); }
    };

    class GPUEMVectorWarpOp : public GPUQuadraticOp {
    public:
        std::shared_ptr<FunctionSpace>       space;
        enum smesh::PrimitiveType            real_type{smesh::SMESH_DEFAULT};
        void                                *stream{nullptr};
        std::vector<GPUEMAoSBlock>           blocks;
        std::shared_ptr<GPULinearElasticity> linear_elasticity;  ///< Its domains hold the blocks' `mu` and `lambda`

        GPUEMVectorWarpOp(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space) {
            SFEM_TRACE_SCOPE("GPUEMVectorWarpOp::create");
            assert(space->block_size() == 3);
            if (space->block_size() != 3) {
                SFEM_ERROR("GPUEMVectorWarpOp requires block_size == 3\n");
                return nullptr;
            }
            auto ret = std::make_unique<GPUEMVectorWarpOp>(space);
            return ret;
        }

        std::shared_ptr<Op> lor(const std::shared_ptr<FunctionSpace> &lor_space) override {
            SFEM_TRACE_SCOPE("GPUEMVectorWarpOp::lor");
            assert(linear_elasticity);
            return linear_elasticity->lor(lor_space);
        }

        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &derefined_space) override {
            SFEM_TRACE_SCOPE("GPUEMVectorWarpOp::derefine");

            assert(!blocks.empty());
            assert(linear_elasticity);
            if (blocks.empty() || !linear_elasticity) {
                SFEM_ERROR("GPUEMVectorWarpOp::derefine requires initialized operator\n");
                return nullptr;
            }

            if (derefined_space->has_semi_structured_mesh() && is_semistructured_type(derefined_space->element_type())) {
                auto ret            = std::make_shared<GPUEMVectorWarpOp>(derefined_space);
                ret->real_type      = real_type;
                ret->stream         = stream;
                ret->linear_elasticity =
                        std::static_pointer_cast<GPULinearElasticity>(linear_elasticity->derefine(derefined_space));
                if (!ret->linear_elasticity) {
                    return nullptr;
                }
                // The matrices are the micro elements': they scale with the level.
                if (ret->create_blocks() != SFEM_SUCCESS) {
                    return nullptr;
                }
                return ret;
            }

            // Coarsest level: fall back to matrix-free GPU LinearElasticity
            return linear_elasticity->derefine(derefined_space);
        }

        int assemble_block_matrix(const smesh::Mesh                 &em_mesh,
                                  const smesh::block_idx_t           bid,
                                  std::shared_ptr<Buffer<real_t>>   &out_matrix) {
            auto           &ssm              = *space->mesh();
            const auto     &parameters       = *linear_elasticity->domains->domains().at(ssm.block(bid)->name()).parameters;
            const ptrdiff_t ne               = em_mesh.n_elements(bid);
            auto h_element_matrix = sfem::create_host_buffer<scalar_t>(ne * 24 * 24);

            int err = sshex8_linear_elasticity_element_matrix_cartesian(smesh::semistructured_level(ssm),
                                                                        ne,
                                                                        em_mesh.n_nodes(),
                                                                        em_mesh.elements(bid)->data(),
                                                                        em_mesh.points()->data(),
                                                                        parameters.require_real_value("mu"),
                                                                        parameters.require_real_value("lambda"),
                                                                        h_element_matrix->data());
            if (err != SFEM_SUCCESS) {
                return err;
            }

            {
                const scalar_t *const A = h_element_matrix->data();
                const ptrdiff_t       n = (ptrdiff_t)h_element_matrix->size();
                for (ptrdiff_t i = 0; i < n; ++i) {
                    if (A[i] != A[i]) {
                        SFEM_ERROR("GPUEMVectorWarpOp: NaN in elemental matrix at %ld\n", (long)i);
                        return SFEM_FAILURE;
                    }
                }
            }

            auto h_real = sfem::create_host_buffer<real_t>(h_element_matrix->size());
            for (ptrdiff_t i = 0; i < (ptrdiff_t)h_element_matrix->size(); ++i) {
                h_real->data()[i] = (real_t)h_element_matrix->data()[i];
            }
            out_matrix = smesh::to_device(h_real);
            return SFEM_SUCCESS;
        }

        /// The blocks of `linear_elasticity`, with their element matrices.
        int create_blocks() {
            auto  em_mesh = gpu_em_element_matrix_mesh(space);
            auto &ssm     = *space->mesh();
            blocks.clear();
            for (size_t b = 0; b < ssm.n_blocks(); ++b) {
                if (!linear_elasticity->domains->domains().count(ssm.block(b)->name())) {
                    continue;
                }

                int err = require_gpu_em_hex_block(name(), ssm, b);
                if (err != SFEM_SUCCESS) {
                    return err;
                }

                const auto    bid = static_cast<smesh::block_idx_t>(b);
                GPUEMAoSBlock bd;
                bd.block_id   = bid;
                bd.name       = ssm.block(b)->name();
                bd.n_elements = ssm.n_elements(bid);
                bd.elements   = create_device_elements_aos_block(space, bid);
                err           = assemble_block_matrix(*em_mesh, bid, bd.element_matrix);
                if (err != SFEM_SUCCESS) {
                    return err;
                }
                blocks.push_back(std::move(bd));
            }
            return SFEM_SUCCESS;
        }

        int initialize(const std::vector<std::string> &block_names = {}) override {
            SFEM_TRACE_SCOPE("GPUEMVectorWarpOp::initialize");

            if (!space->has_semi_structured_mesh()) {
                SFEM_ERROR("GPUEMVectorWarpOp only works with SSMesh!\n");
                return SFEM_FAILURE;
            }

            real_t SFEM_SHEAR_MODULUS        = 1;
            real_t SFEM_FIRST_LAME_PARAMETER = 1;
            SFEM_READ_ENV(SFEM_SHEAR_MODULUS, atof);
            SFEM_READ_ENV(SFEM_FIRST_LAME_PARAMETER, atof);

            // Companion matrix-free LE for hessian_diag / block_diag / BSR / etc.
            linear_elasticity = std::make_shared<GPULinearElasticity>(space);
            const int err     = linear_elasticity->initialize(block_names);
            if (err != SFEM_SUCCESS) {
                return err;
            }
            gpu_linear_elasticity_seed_material(*linear_elasticity->domains, SFEM_SHEAR_MODULUS, SFEM_FIRST_LAME_PARAMETER);
            return create_blocks();
        }

        int apply(const real_t *const /*x*/, const real_t *const h, real_t *const out) override {
            SFEM_TRACE_SCOPE("GPUEMVectorWarpOp::apply");

            if (!space->has_semi_structured_mesh()) {
                SFEM_ERROR("GPUEMVectorWarpOp only works with SSMesh!\n");
                return SFEM_FAILURE;
            }

            auto     &ssm   = *space->mesh();
            const int level = smesh::semistructured_level(ssm);
            int       err   = SFEM_SUCCESS;
            for (const auto &bd : blocks) {
                err = cu_affine_sshex8_elemental_matrix_apply_AoS_vector(
                        level, bd.n_elements, bd.elements->data(), real_type, (void *)bd.element_matrix->data(), h, out, stream);
                if (err != SFEM_SUCCESS) {
                    return err;
                }
            }

            return err;
        }

        int hessian_crs(const real_t *const  x,
                        const count_t *const rowptr,
                        const idx_t *const   colidx,
                        real_t *const        values) override {
            assert(linear_elasticity);
            return linear_elasticity->hessian_crs(x, rowptr, colidx, values);
        }

        int hessian_bsr(const real_t *const  x,
                        const count_t *const rowptr,
                        const idx_t *const   colidx,
                        real_t *const        values) override {
            assert(linear_elasticity);
            return linear_elasticity->hessian_bsr(x, rowptr, colidx, values);
        }

        int hessian_diag(const real_t *const x, real_t *const out) override {
            assert(linear_elasticity);
            return linear_elasticity->hessian_diag(x, out);
        }

        bool hessian_block_diag_sym_supported() const override {
            return linear_elasticity && linear_elasticity->hessian_block_diag_sym_supported();
        }
        int hessian_block_diag_sym(const real_t *const x, real_t *const values) override {
            assert(linear_elasticity);
            return linear_elasticity->hessian_block_diag_sym(x, values);
        }

        int gradient(const real_t *const x, real_t *const out) override { return apply(nullptr, x, out); }

        int            report(const real_t *const) override { return SFEM_SUCCESS; }
        ExecutionContext execution_context() const override { return ExecutionContext(EXECUTION_SPACE_DEVICE, stream); }

        const char *name() const override { return "gpu:em:LinearElasticity"; }
        bool        energy_or_potential_based() const override { return true; }
        inline bool is_linear() const override { return true; }
        ptrdiff_t   n_dofs_domain() const override { return space->n_dofs(); }
        ptrdiff_t   n_dofs_image() const override { return space->n_dofs(); }

        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override {
            linear_elasticity->set_value_in_block(block_name, var_name, value);
            if (var_name != "mu" && var_name != "lambda") return;
            auto em_mesh = gpu_em_element_matrix_mesh(space);
            for (auto &bd : blocks) {
                if (!block_name.empty() && bd.name != block_name) continue;
                if (assemble_block_matrix(*em_mesh, bd.block_id, bd.element_matrix) != SFEM_SUCCESS) {
                    SFEM_ERROR("%s: the element matrices failed\n", name());
                }
            }
        }
    };

    void register_device_ops() {
        OpFactory::register_op("gpu:LinearElasticity", &GPULinearElasticity::create);
        OpFactory::register_op("gpu:Laplacian", &GPULaplacian::create);
        OpFactory::register_op("gpu:em:Laplacian", &GPUEMOp::create);
        OpFactory::register_op("gpu:em:LinearElasticity", &GPUEMVectorWarpOp::create);
        OpFactory::register_op("gpu:EMOp", &GPUEMOp::create);
        OpFactory::register_op("gpu:EMWarpOp", &GPUEMWarpOp::create);
        OpFactory::register_op("gpu:EMMultiVectorWarpOp", &GPUEMMultiVectorWarpOp::create);
        OpFactory::register_op("gpu:EMVectorWarpOp", &GPUEMVectorWarpOp::create);
        register_generated_device_ops();
    }

}  // namespace sfem

