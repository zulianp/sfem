#ifndef SFEM_UNCONSTRAINED_STEP_HPP
#define SFEM_UNCONSTRAINED_STEP_HPP

#include <memory>
#include <string>

#include "sfem_AMGOptions.hpp"
#include "sfem_InexactOptions.hpp"
#include "sfem_LinearizedStep.hpp"
#include "sfem_SSGMGOptions.hpp"
#include "sfem_defs.hpp"

namespace sfem {

    class Function;

    struct LinearSolverOptions {
        /// "cg", "bcgs", or "cholmod": the sparse direct solver (SFEM_ENABLE_CHOLMOD), on format BSR
        /// stored in real_t, host, one rank. It factorises each linearisation (supernodal LL^T; an
        /// indefinite tangent is reported as negative curvature and solved by LDL^T if it can be),
        /// so `preconditioner`, `rtol`, `atol` and `max_it` do not apply. "multigrid" cycles over the
        /// levels of a semi-structured mesh (create_ssgmg) until the residual meets the tolerance, for a
        /// linear problem in format MF, without a preconditioner.
        std::string type{"cg"};
        /// An `op_type`: "BSR" assembles into one `BSRTangent`, "MF" applies the function,
        /// "INEXACT" applies the stored tangent `Function::inexact_update` builds, and the other
        /// assembled formats go through `create_linear_operator` at each linearisation.
        std::string format{op_type::BSR};
        /// "auto", "jacobi", "block_jacobi", "multigrid", "amg" or "none". Auto follows the problem: block Jacobi for 3
        /// dofs per node, Jacobi otherwise, and where a format other than BSR has an operator without
        /// blocks (`Function::hessian_block_diag_sym_supported`). Jacobi reads the BSR diagonal, or
        /// `Function::hessian_diag` for the other formats. Block Jacobi inverts the 3 x 3 diagonal
        /// blocks, which hold the couplings of a node's displacements: those of the BSR tangent, or
        /// `Function::hessian_block_diag_sym` for the other formats (the materials that generate
        /// it). It needs 3 dofs per node. Multigrid is one cycle over the levels of a semi-structured
        /// mesh (create_ssgmg, matrix-free), for a linear problem: it is built at the first
        /// linearisation, and again where the constrained dofs have changed. "amg" is one cycle of algebraic
        /// multigrid (create_amg), for a symmetric tangent: its levels serve the following
        /// linearisations, until those need markedly more iterations. After a solve that met negative curvature
        /// auto's choice preconditions, until one meets none.
        std::string preconditioner{"auto"};
        /// The levels of type or preconditioner multigrid (`solver.linear.multigrid`): the smoother, its
        /// steps, the cycle and the coarsest operator's format. The tolerances are those below.
        SSGMGOptions multigrid;
        /// The levels of preconditioner amg.
        AMGOptions amg;
        /// Inexact Newton: the step needs no more accuracy than the Newton direction has.
        real_t rtol{real_t(1e-3)};
        real_t atol{real_t(1e-16)};
        int    max_it{2000};
        /// CG stops at a direction of non-positive curvature and returns the descent direction it
        /// has built: a direction for a line search to scale, so only with one.
        bool stop_on_negative_curvature{true};
        /// Bytes per stored value of an assembled BSR tangent: 2, 4 or sizeof(real_t)
        /// (BSRTangent::create).
        int storage_bytes{(int)sizeof(real_t)};
        /// What format INEXACT stores (`solver.linear.inexact`).
        InexactOptions inexact;
        /// The values of format SELL on a vector problem (`solver.linear.sell.encoding`): f32, f16, i8
        /// (SELLTangent).
        InexactOptions::Encoding sell_encoding{InexactOptions::Encoding::F32};
        /// Its time scheme's inertia (`solver.linear.sell.inertia`): auto, fused, separate.
        InexactOptions::Inertia sell_inertia{InexactOptions::Inertia::AUTO};
        /// A diagnostic (`solver.linear.error_probe`): each solve also applies the exact tangent
        /// (matrix-free) to every Krylov direction p and to the step d, and prints per solve the
        /// largest |p'(K~ - K)p| / p'Kp, the same ratio on d, and the relative residual of the step
        /// on the exact tangent. About one matrix-free apply per iteration more; off by default.
        bool error_probe{false};
    };

    /// The linearised step without constraints beyond the Dirichlet rows: K dx = -r by a Krylov
    /// method, converged on ||r||.
    class UnconstrainedStep final : public LinearizedStep {
    public:
        static std::shared_ptr<UnconstrainedStep> create(const std::shared_ptr<Function> &f,
                                                         const ExecutionSpace             es,
                                                         const LinearSolverOptions       &options = LinearSolverOptions());
        ~UnconstrainedStep() override;

        const char *name() const override { return "unconstrained"; }
        /// It carries nothing from one step to the next: its tangent and preconditioner are built
        /// at each linearisation, the levels of preconditioner `amg` at the first after a checkpoint.
        int         write_state(Checkpoint &) const override;
        int         read_state(const Checkpoint &) override { return SFEM_SUCCESS; }
        int         begin_step(const StepContext &context) override;
        StepMeasure measure(const real_t *const x, const real_t *const r) override;
        int         linearize(const real_t *const x, const real_t *const r) override;
        int         solve(const real_t *const x, const real_t *const r, real_t *const dx) override;
        int         iterations() const override;
        bool        met_negative_curvature() const override;
        /// How many times the levels of preconditioner `amg` were built: they serve several linearisations.
        int amg_setups() const;

        /// On the assembled (BSR) tangent only.
        bool tangent_projection_supported() const override;
        void set_tangent_projection(const bool on) override;

        /// Solve to `rtol` rather than the inexact tolerance, as a linear problem is solved by one
        /// step.
        void set_rtol(const real_t rtol);
        /// Of the next solves, from linearize on.
        void set_max_it(const int max_it);

        const LinearSolverOptions &options() const;

    private:
        UnconstrainedStep();

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_UNCONSTRAINED_STEP_HPP
