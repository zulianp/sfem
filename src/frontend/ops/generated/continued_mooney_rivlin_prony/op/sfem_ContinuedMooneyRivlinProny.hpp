#pragma once

#include "sfem_Op.hpp"
#include "sfem_NeumannConditions.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_HistoryDependent.hpp"
#include "sfem_RelaxationGroups.hpp"

namespace sfem {
  class ContinuedMooneyRivlinProny final : public Op, public TimeSteppable, public HistoryDependent {
  public:
    static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space);

    explicit ContinuedMooneyRivlinProny(const std::shared_ptr<FunctionSpace> &space);
    ~ContinuedMooneyRivlinProny() override;

    const char *name() const override { return "ContinuedMooneyRivlinProny"; }
    //! Where this `Op` runs, which the `Function` above it needs in order to
    //! allocate anything the `Op` will write.  `Op::execution_space` defaults
    //! to the host and the device wrapper did not override it, so
    //! `Function::execution_space` reported the host for a device `Op` and
    //! `Function::node_wise_merit` allocated its residual there -- which the
    //! device `gradient` then `atomicAdd`ed into.  `compute-sanitizer`:
    //! "Invalid __global__ atomic of size 8 bytes ... Address 0x3aa240f8 is
    //! out of bounds".
    ExecutionContext execution_context() const override { return EXECUTION_SPACE_HOST; }
    bool is_linear() const override { return false; }
    ptrdiff_t n_dofs_domain() const override;
    ptrdiff_t n_dofs_image() const override;
    double flops_value() const override;
    double flops_gradient() const override;
    double flops_apply() const override;
    size_t memory_traffic_bytes_value() const override;
    size_t memory_traffic_bytes_gradient() const override;
    size_t memory_traffic_bytes_apply() const override;

    int initialize(const std::vector<std::string> &block_names = {}) override;
    //! The integration scheme this material's time derivative reads.
    //!
    //! The scheme is held rather than pushed into: `gradient` and the
    //! node-wise merit assemble the same residual twice, so both ask this one
    //! object for the shift and the history instead of agreeing only while
    //! nothing re-set a parameter between them.
    void set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) override;
    int gradient(const real_t *const x, real_t *const out) override;
    int apply(const real_t *const x,
                  const real_t *const h,
                  real_t *const out) override;
    bool team_supported() const override;
    int team_prepare() override;
    int team_apply(const Team &team,
                   const real_t *const x,
                   const real_t *const h,
                   real_t *const out,
                   const ElementScope scope) override;
    int value(const real_t *x, real_t *const out) override;
    int value_steps(const real_t *x,
            const real_t *h,
            const int nsteps,
            const real_t *const steps,
            real_t *const out) override;
    bool energy_or_potential_based() const override { return true; }
    bool inexact_supported() const override;
    bool tangent_is_symmetric() const override;
    void set_inexact_options(const InexactOptions &options) override;
    int inexact_update(const real_t *const x) override;
    int inexact_apply(const real_t *const h, real_t *const out) override;
    std::size_t inexact_bytes() const override;
    int inexact_diag(real_t *const diag) override;
    bool set_inexact_extra(const inexact::DiagonalExtra *extra, const bool overwrite) override;
    bool inexact_bsr(const count_t *const rowptr,
                     const idx_t *const colidx,
                     const enum smesh::PrimitiveType values_type,
                     void *const values) override;
    bool element_tangents_supported() const override;
    int element_tangents(const real_t *const x, const inexact::ElementTangents &out) override;
    int team_inexact_apply(const Team &team,
                           const real_t *const h,
                           real_t *const out,
                           const ElementScope scope) override;
    bool tangent_projection_supported() const override;
    void set_tangent_projection(const bool on) override;
    std::size_t geometry_bytes() const override;
    void begin_step(const real_t t, const real_t dt, const real_t *const x_n) override;
    void advance(const real_t *const x_n, const real_t *const x) override;
    void reset_history(const real_t *const x) override;
    //! The relaxation state: spectra, time-temperature shift, storage.
    RelaxationGroups &relaxation_groups();
    RelaxationGroups *relaxation_state() override { return &relaxation_groups(); }
    //! Evaluate the material's integration-point outputs at `x` into workspace
    //! slot `slot` of the relaxation, which has to be holding one.
    int quadrature_output(const real_t *const x, const int slot);
    int hessian_crs(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            real_t *const values) override;
    int hessian_bsr(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            real_t *const values) override;
    int hessian_bsr_typed(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            const enum smesh::PrimitiveType values_type,
            void *const values) override;
    int hessian_block_diag_sym(const real_t *const x,
                                   real_t *const values) override;
    bool hessian_block_diag_sym_supported() const override { return true; }
    int hessian_diag(const real_t *const x, real_t *const values) override;
    void set_option(const std::string &name, bool val) override;
    void set_value_in_block(const std::string &block_name,
                const std::string &var_name,
                real_t value) override;
    std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &space) override;
#ifdef SFEM_ENABLE_RYAML
    std::shared_ptr<Op> create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                             const ryml::ConstNodeRef             &node) override;
#endif  // SFEM_ENABLE_RYAML

    //! The scalar type the kernels are asked for at run time.
    //!
    //! Mirrors GPULaplacian, which declares the same member with the same
    //! default and hands it to every kernel call.  SMESH_DEFAULT resolves
    //! to the build's real_t, so the default costs a caller nothing and is
    //! the common path rather than a fallback.  The Op interface itself is
    //! unchanged: its methods still take real_t*, which converts to void*
    //! at the call, exactly as gpu_laplacian_block_vector relies on.
    enum smesh::PrimitiveType real_type{smesh::SMESH_DEFAULT};

  private:
    int fill_stores(const real_t *const x, const inexact::ElementTangents *const sums);
    class Impl;
    std::unique_ptr<Impl> impl_;
  };
}  // namespace sfem
