#include "sfem_UnconstrainedStep.hpp"

#include "sfem_BSR.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_DIA.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_OwnedReductions.hpp"
#include "sfem_ParallelOperator.hpp"
#include "sfem_SELLTangent.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_amg.hpp"
#include "sfem_bcgs.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "sfem_log.hpp"
#include "sfem_ssgmg.hpp"

#ifdef SFEM_ENABLE_CHOLMOD
#include "sfem_CholmodSolver.hpp"
#include "smesh_graph.hpp"
#endif

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sfem {

    namespace {
        /// The operator the Krylov method applies, with the exact tangent applied beside it: the
        /// encoding's error in the energy on each vector the method applies it to, |x'(K~ - K)x| / x'Kx.
        /// Distributed, it is the encoded operator's ParallelOperator (its ranks and allocation), so
        /// the Krylov method's sums span the ranks as without it, and its own dots are over every
        /// rank's owned rows.
        class ErrorProbe final : public ParallelOperator<real_t> {
        public:
            ErrorProbe(const std::shared_ptr<Operator<real_t>> &exact,
                       const std::shared_ptr<BLAS<real_t>>     &blas,
                       const ptrdiff_t                          n,
                       const ExecutionSpace                     es,
                       const OwnedReductions                   &reductions)
                : exact_(exact),
                  blas_(blas),
                  n_(n),
                  w_(create_buffer<real_t>(n, es)),
                  z_(create_buffer<real_t>(n, es)),
                  reductions_(reductions) {}

            void set_encoded(const std::shared_ptr<Operator<real_t>> &encoded) {
                encoded_  = encoded;
                parallel_ = std::dynamic_pointer_cast<ParallelOperator<real_t>>(encoded);
            }
            void reset() {
                max_ratio_ = 0;
                count_     = 0;
            }

            /// |x'(K~ - K)x| / x'Kx for x, or -1 where x'Kx is not positive (x zero off the
            /// constrained rows).
            real_t ratio(const real_t *const x) {
                blas_->zeros(n_, w_->data());
                blas_->zeros(n_, z_->data());
                encoded_->apply(x, w_->data());
                exact_->apply(x, z_->data());
                // x'Kx and x'K~x over the owned rows, summed over the ranks in one message.
                const ptrdiff_t n_owned = reductions_.n_owned();
                real_t          dots[2] = {blas_->dot(n_owned, x, z_->data()), blas_->dot(n_owned, x, w_->data())};
                if (reductions_.comm()->size() > 1) reductions_.comm()->sum(dots, 2, smesh::TypeToEnum<real_t>::value());
                const real_t xKx = dots[0];
                const real_t xDx = dots[1] - xKx;
                return xKx > 0 ? std::abs(xDx) / xKx : real_t(-1);
            }

            std::shared_ptr<Communicator> comm() const override { return parallel_ ? parallel_->comm() : reductions_.comm(); }
            std::ptrdiff_t row_allocation_size() const override { return parallel_ ? parallel_->row_allocation_size() : rows(); }
            std::ptrdiff_t col_allocation_size() const override { return parallel_ ? parallel_->col_allocation_size() : cols(); }

            int apply(const real_t *const x, real_t *const y) override {
                const real_t r = ratio(x);
                if (r >= 0) {
                    max_ratio_ = std::max(max_ratio_, r);
                    count_++;
                }
                blas_->axpy(n_, 1, w_->data(), y);
                return SFEM_SUCCESS;
            }

            std::ptrdiff_t   rows() const override { return encoded_->rows(); }
            std::ptrdiff_t   cols() const override { return encoded_->cols(); }
            ExecutionContext execution_context() const override { return encoded_->execution_context(); }

            const std::shared_ptr<Operator<real_t>> &exact() const { return exact_; }
            real_t                                   max_ratio() const { return max_ratio_; }
            int                                      count() const { return count_; }

        private:
            std::shared_ptr<Operator<real_t>>         encoded_;
            std::shared_ptr<ParallelOperator<real_t>> parallel_;
            std::shared_ptr<Operator<real_t>>         exact_;
            std::shared_ptr<BLAS<real_t>>     blas_;
            ptrdiff_t                         n_;
            SharedBuffer<real_t>              w_, z_;
            real_t                            max_ratio_{0};
            int                               count_{0};
            const OwnedReductions            &reductions_;  // the step's, which outlives its probe
        };

        /// create_linear_operator falls back to CRS on a scalar problem's unknown name: a misspelt
        /// format has to stop here.
        bool known_format(const std::string &format) {
            const OperatorType formats[] = {op_type::MATRIX_FREE,
                                            op_type::CRS,
                                            op_type::SPLITCRS,
                                            op_type::ALIGNEDCRS,
                                            op_type::CRS_SYM,
                                            op_type::BSR,
                                            op_type::DIA,
                                            op_type::COO_SYM,
                                            op_type::SPLITDACRS,
                                            op_type::SELL,
                                            op_type::INEXACT};
            std::string        names;
            for (auto name : formats) {
                if (format == name) return true;
                names += (names.empty() ? "" : ", ") + std::string(name);
            }
            fprintf(stderr, "UnconstrainedStep: unknown format \"%s\" (%s)\n", format.c_str(), names.c_str());
            return false;
        }
    }  // namespace

    class UnconstrainedStep::Impl {
    public:
        std::shared_ptr<Function>     f;
        ExecutionSpace                es{EXECUTION_SPACE_HOST};
        LinearSolverOptions           options;
        bool                          automatic{false};  // options.preconditioner came as auto
        std::shared_ptr<BLAS<real_t>> blas;
        ptrdiff_t                     ndofs{0};
        // The residual's measure over the owned rows of every rank: Newton's decisions read it.
        std::unique_ptr<OwnedReductions> reductions;

        std::shared_ptr<BSRTangent>                       tangent;  // format BSR
        std::shared_ptr<SELLTangent>                      sell;     // format SELL on a vector problem
        SharedBuffer<real_t>                              state;    // the iterate the formats that read one see
        std::shared_ptr<Operator<real_t>>                 op;
        std::shared_ptr<MatrixFreeLinearSolver<real_t>>   solver;
        SharedBuffer<real_t>                              diag;
        SharedBuffer<real_t>                              owned_diag;  // its owned nodes, for block_jacobi
        std::shared_ptr<ShiftableJacobi<real_t>>          jacobi;
        std::shared_ptr<ShiftableBlockSymJacobi<real_t>>  block_jacobi;  // on owned_diag, 6 entries per node
        SharedBuffer<mask_t>                              constrained_mask;
        std::shared_ptr<Multigrid<real_t>>                multigrid;
        SharedBuffer<mask_t>                              multigrid_mask;  // host: the constrained dofs it was built for
        real_t                                            multigrid_shift{0}, multigrid_alpha{0};  // the time scheme's
        bool                                              amg{false};         // the preconditioner asked for is amg
        bool                                              indefinite{false};  // its last solve met negative curvature
        std::shared_ptr<AffineSpaces>                     amg_spaces;         // its groups of nodes, for coarse_space affine
        int                                               amg_setups{0};
        int                                               amg_first{0};   // the iterations of the first solve with its levels
        int                                               amg_excess{0};  // those of the solves since, over the first's
        SharedBuffer<real_t>                              rhs;
        std::shared_ptr<ErrorProbe>                       probe;  // solver.linear.error_probe
        SharedBuffer<real_t>                              probe_w, probe_e;
        int                                               iterations{0};
        bool                                              negative_curvature{false};

#ifdef SFEM_ENABLE_CHOLMOD
        // type cholmod: the factorisation, on the scalar pattern of the BSR graph; which dofs are
        // constrained (1) at the last linearisation; K x_c of the solve's constrained values.
        std::shared_ptr<CholmodSolver> cholmod;
        SharedBuffer<real_t>           constrained, eliminated;
        bool                           factorised{false};

        /// The BSR tangent into CHOLMOD's values, in place: the constrained rows and columns the
        /// identity, the rest as assembled. Dirichlet makes a constrained row the identity but keeps
        /// its column (CG never reads it); CHOLMOD reads one triangle of a symmetric matrix, so the
        /// column goes here, and its coupling to the prescribed values moves to the right-hand
        /// side (solve).
        void fill_cholmod_values() {
            const ptrdiff_t      nb    = tangent->block_rows();
            const int            bs    = tangent->block_size();
            const count_t *const rp    = tangent->rowptr();
            const idx_t *const   ci    = tangent->colidx();
            const real_t *const  v     = (const real_t *)tangent->values();
            const real_t *const  mask  = constrained->data();
            double *const        out   = cholmod->values();
            const int            bs2   = bs * bs;
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < nb; ++i) {
                const count_t begin = rp[i];
                const count_t ncols = rp[i + 1] - begin;
                for (int a = 0; a < bs; ++a) {
                    const ptrdiff_t row  = i * bs + a;
                    const bool      cr   = mask[row] != 0;
                    // crs_graph_block_to_scalar: row bs i + a holds, block by block, its bs columns.
                    double *const   dest = out + (ptrdiff_t)bs2 * begin + (ptrdiff_t)ncols * bs * a;
                    for (count_t k = begin; k < begin + ncols; ++k) {
                        const real_t *const block = v + (ptrdiff_t)bs2 * k + a * bs;
                        double *const       d     = dest + (ptrdiff_t)(k - begin) * bs;
                        for (int b = 0; b < bs; ++b) {
                            const ptrdiff_t col = (ptrdiff_t)ci[k] * bs + b;
                            d[b] = (cr || mask[col] != 0) ? real_t(row == col) : block[b];
                        }
                    }
                }
            }
        }
#endif

        /// The probe's line for this solve: the largest ratio over the Krylov directions, the ratio on
        /// the step's free part, and ||b - K d|| / ||b - K d0|| on the exact tangent K (d0 the start,
        /// the constrained values only), the forcing the step meets on the exact Newton system.
        void report_probe(const real_t *const dx) {
            const auto &w = probe_w;
            const auto &e = probe_e;
            const auto &K = probe->exact();
            blas->copy(ndofs, dx, w->data());
            f->set_value_to_constrained_dofs(0, w->data());
            const real_t step = probe->ratio(w->data());

            blas->zeros(ndofs, e->data());
            K->apply(dx, e->data());
            blas->axpby(ndofs, 1, rhs->data(), -1, e->data());
            // Over every rank's owned rows; rank 0 reports.
            const real_t res = reductions->norm2(e->data());
            blas->zeros(ndofs, w->data());
            f->copy_constrained_dofs(rhs->data(), w->data());
            blas->zeros(ndofs, e->data());
            K->apply(w->data(), e->data());
            blas->axpby(ndofs, 1, rhs->data(), -1, e->data());
            const real_t res0 = reductions->norm2(e->data());
            if (reductions->comm()->rank() != 0) return;
            printf("error_probe: iterations %d directions %d max_ratio %.6e step_ratio %.6e exact_forcing %.6e\n",
                   iterations,
                   probe->count(),
                   (double)probe->max_ratio(),
                   (double)step,
                   (double)(res0 > 0 ? res / res0 : 0));
            fflush(stdout);
        }

        bool is_bsr() const { return options.format == op_type::BSR && f->space()->block_size() > 1; }
        bool is_sell() const { return options.format == op_type::SELL && f->space()->block_size() > 1; }
        /// The solver itself, not a Krylov method's preconditioner.
        bool cycles_alone() const { return options.type == "multigrid"; }

        /// `auto` for the operators the function has now.
        const char *default_preconditioner() const {
            if (f->space()->block_size() != 3) return "jacobi";
            return is_bsr() || f->hessian_block_diag_sym_supported() ? "block_jacobi" : "jacobi";
        }

        int check_multigrid() const {
            if (f->space()->has_semi_structured_mesh() && f->is_linear()) return SFEM_SUCCESS;
            fprintf(stderr,
                    "UnconstrainedStep: %s multigrid needs a semi-structured mesh and a linear problem\n",
                    cycles_alone() ? "type" : "preconditioner");
            return SFEM_FAILURE;
        }

        /// The keys of `multigrid`, whether they are used or not: a mistake in them is one.
        int check_multigrid_options() const {
            const auto       &mg    = options.multigrid;
            const char *const wrong = mg.smoother != "jacobi" && mg.smoother != "chebyshev" ? "smoother jacobi or chebyshev"
                                      : mg.smoothing_steps < 1                              ? "smoothing_steps of 1 or more"
                                      : mg.cycle != 1 && mg.cycle != 2                      ? "cycle V or W"
                                      : mg.coarse_format == op_type::INEXACT ? "a coarse_format that is not linearised"
                                                                             : nullptr;
            if (!wrong) return known_format(mg.coarse_format) ? SFEM_SUCCESS : SFEM_FAILURE;
            fprintf(stderr, "UnconstrainedStep: the options of multigrid need %s\n", wrong);
            return SFEM_FAILURE;
        }

        int set_preconditioner(const std::string &name) {
            diag = owned_diag = nullptr;
            jacobi            = nullptr;
            block_jacobi      = nullptr;
            constrained_mask  = nullptr;
            if (name == "jacobi") {
                if (automatic && f->space()->block_size() == 3) {
                    log_printf(LOG_SETUP,
                               LOG_NORMAL,
                               LOG_SUMMARY,
                               "UnconstrainedStep: an operator here does not assemble its diagonal blocks, format %s takes the "
                               "scalar Jacobi preconditioner; format BSR has the blocks",
                               options.format.c_str());
                }
                diag   = create_buffer<real_t>(ndofs, es);
                jacobi = create_shiftable_jacobi(diag, es);
            } else if (name == "block_jacobi") {
                if (f->space()->block_size() != 3) {
                    fprintf(stderr, "UnconstrainedStep: preconditioner block_jacobi needs 3 dofs per node\n");
                    return SFEM_FAILURE;
                }
                diag = create_buffer<real_t>(ndofs / 3 * 6, es);
                // Distributed, the ghost nodes' blocks are not complete: the owned ones are inverted.
                owned_diag       = view(diag, 0, reductions->n_owned() / 3 * 6);
                constrained_mask = create_buffer<mask_t>(mask_count(ndofs), es);
            } else if (name == "multigrid") {
                if (check_multigrid() != SFEM_SUCCESS) return SFEM_FAILURE;
                constrained_mask = create_buffer<mask_t>(mask_count(ndofs), es);
            } else if (name == "amg") {
                const int bs = f->space()->block_size();
                if (bs > 1 && bs != f->space()->mesh()->spatial_dimension()) {
                    fprintf(stderr, "UnconstrainedStep: preconditioner amg needs a scalar or a displacement\n");
                    return SFEM_FAILURE;
                }
                if (options.amg.coarse_space == AMGCoarseSpace::AFFINE && f->space()->mesh()->comm()->size() > 1) {
                    fprintf(stderr, "UnconstrainedStep: linear.amg.coarse_space affine runs on one rank\n");
                    return SFEM_FAILURE;
                }
                constrained_mask = create_buffer<mask_t>(mask_count(ndofs), es);
            } else if (name != "none") {
                fprintf(stderr,
                        "UnconstrainedStep: unknown preconditioner \"%s\" (auto, jacobi, block_jacobi, multigrid, amg or none)\n",
                        name.c_str());
                return SFEM_FAILURE;
            }
            options.preconditioner = name;
            return SFEM_SUCCESS;
        }

        /// The constrained dofs, as they now stand, into constrained_mask.
        void update_constrained_mask() {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                d_memset(constrained_mask->data(), 0, constrained_mask->size() * sizeof(mask_t));
            } else
#endif
            {
                std::fill(constrained_mask->data(), constrained_mask->data() + constrained_mask->size(), mask_t(0));
            }
            f->constraints_mask(constrained_mask->data());
        }

        /// Whether there are levels for the constrained dofs as they now stand, which multigrid_mask holds after it.
        bool multigrid_stands() {
            update_constrained_mask();
            auto now = constrained_mask;
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) now = smesh::to_host(constrained_mask);
#endif
            // Every rank builds or none: the set-up communicates.
            const bool same = multigrid && std::equal(now->data(), now->data() + now->size(), multigrid_mask->data());
            if (reductions->all(same)) return true;
            if (!multigrid_mask) multigrid_mask = create_host_buffer<mask_t>(now->size());
            std::copy(now->data(), now->data() + now->size(), multigrid_mask->data());
            return false;
        }

        /// The iterations a set-up costs: 12 to 34 of them measured on Grace and a GH200, about 10 with affine coarse
        /// spaces.
        int setup_cost() const { return options.amg.coarse_space == AMGCoarseSpace::AFFINE ? 10 : 20; }

        /// The iterations of a solve with levels of an earlier linearisation. Where the tangent has left the smoothers'
        /// bounds CG may converge no more: new levels take over then.
        int most_with_old_levels() const { return 3 * amg_first + 2 * setup_cost(); }

        /// The levels are those of the linearisation they were built at. They are built anew once the solves have taken
        /// about as many iterations more than the first one as a set-up costs.
        int update_amg() {
            const bool affine = options.amg.coarse_space == AMGCoarseSpace::AFFINE;
            const bool same   = multigrid_stands();
            if (same && amg_excess <= setup_cost()) return SFEM_SUCCESS;
            if (!f->tangent_is_symmetric()) {
                fprintf(stderr, "UnconstrainedStep: preconditioner amg needs a symmetric tangent\n");
                return SFEM_FAILURE;
            }
            // The old levels go before there are new ones.
            multigrid = nullptr;
            if (solver) solver->set_preconditioner_op(nullptr);
            // The groups are the mesh's: only other constrained dofs change them.
            if (!same) amg_spaces = nullptr;
            if (affine && !amg_spaces) amg_spaces = create_affine_spaces(f, es, options.amg);
            // The finest level applies the stored tangent, as the solver does: as fast as a copy of the matrix in 16 bits,
            // which a double precision BSR and the matrix-free product of most materials are not.
            const bool stored = options.format == op_type::INEXACT || is_sell();
            multigrid         = create_amg(f, state, es, options.amg, stored ? op : nullptr, amg_spaces);
            amg_first = amg_excess = 0;
            ++amg_setups;
            return SFEM_SUCCESS;
        }

        int update_multigrid() {
            if (multigrid_stands()) return SFEM_SUCCESS;

            SSGMGOptions levels = options.multigrid;
            levels.verbose      = false;
            // As a preconditioner one cycle per application, whatever the residual.
            levels.max_it = cycles_alone() ? options.max_it : 1;
            levels.atol   = cycles_alone() ? options.atol : real_t(0);
            levels.rtol   = cycles_alone() ? options.rtol : real_t(0);
            multigrid     = create_ssgmg(f, es, levels);
            if (!multigrid) return SFEM_FAILURE;
            if (solver) solver->set_preconditioner_op(multigrid);
            return SFEM_SUCCESS;
        }

        int create_solver(const std::shared_ptr<Operator<real_t>> &applied) {
            if (options.type == "cg") {
                auto cg     = create_cg<real_t>(applied, es);
                cg->verbose = false;
                // The tangent away from the solution can be indefinite: the step is then the
                // descent direction CG has built before it met negative curvature.
                cg->set_stop_on_negative_curvature(options.stop_on_negative_curvature);
                cg->set_rtol(options.rtol);
                cg->set_atol(options.atol);
                solver = cg;
            } else if (options.type == "bcgs") {
                auto bcgs     = create_bcgs<real_t>(applied, es);
                bcgs->verbose = false;
                bcgs->set_rtol(options.rtol);
                bcgs->set_atol(options.atol);
                solver = bcgs;
            } else {
                fprintf(stderr, "UnconstrainedStep: unknown linear solver \"%s\" (cg, bcgs, cholmod or multigrid)\n", options.type.c_str());
                return SFEM_FAILURE;
            }

            // The operator's rows: distributed, the owned ones (the solver's sums span the ranks).
            solver->set_n_dofs(applied->rows());
            solver->set_max_it(options.max_it);
            give_preconditioner();
            return SFEM_SUCCESS;
        }

        void give_preconditioner() {
            if (jacobi) {
                solver->set_preconditioner_op(jacobi);
            } else if (block_jacobi) {
                solver->set_preconditioner_op(block_jacobi);
            } else if (multigrid) {
                solver->set_preconditioner_op(multigrid);
            }
        }

        /// On an indefinite tangent a cycle weights the modes of negative curvature most, and CG ends within its first
        /// iterations: they do not pay for the levels. The default preconditioner takes over until a solve meets no
        /// negative curvature, unless its diagonal may be missing. Bars bent far, nearly incompressible, in less than
        /// half the time it takes with amg throughout; the default alone does not get through most of them.
        std::string amg_or_default() const {
            return indefinite && (is_bsr() || std::string(default_preconditioner()) == "block_jacobi") ? default_preconditioner() : "amg";
        }
    };

    UnconstrainedStep::UnconstrainedStep() : impl_(std::make_unique<Impl>()) {}
    UnconstrainedStep::~UnconstrainedStep() = default;

    std::shared_ptr<UnconstrainedStep> UnconstrainedStep::create(const std::shared_ptr<Function> &f,
                                                                 const ExecutionSpace             es,
                                                                 const LinearSolverOptions       &options) {
        std::shared_ptr<UnconstrainedStep> ret(new UnconstrainedStep());
        auto                              &impl = *ret->impl_;
        impl.f                                  = f;
        impl.es                                 = es;
        impl.options                            = options;
        impl.blas                               = blas<real_t>(es);
        impl.ndofs                              = f->space()->n_dofs();
        impl.reductions                         = std::make_unique<OwnedReductions>(f->space(), es);
        impl.state                              = create_buffer<real_t>(impl.ndofs, es);
        impl.rhs                                = create_buffer<real_t>(impl.ndofs, es);

        if (!known_format(options.format) || impl.check_multigrid_options() != SFEM_SUCCESS) return nullptr;

        if (options.type == "cholmod") {
#ifdef SFEM_ENABLE_CHOLMOD
            if (es != EXECUTION_SPACE_HOST || f->space()->mesh()->comm()->size() > 1 || !impl.is_bsr() ||
                options.storage_bytes != (int)sizeof(real_t) || options.error_probe) {
                fprintf(stderr,
                        "UnconstrainedStep: solver.linear.type cholmod needs format BSR stored in real_t (storage_bytes "
                        "%d), a vector problem on the host and one rank, and no error_probe\n",
                        (int)sizeof(real_t));
                return nullptr;
            }
            impl.tangent = BSRTangent::create(f, es, options.storage_bytes);
            if (!impl.tangent) return nullptr;
            impl.constrained = create_host_buffer<real_t>(impl.ndofs);
            impl.eliminated  = create_host_buffer<real_t>(impl.ndofs);
            return ret;
#else
            fprintf(stderr, "UnconstrainedStep: solver.linear.type cholmod needs SFEM built with SFEM_ENABLE_CHOLMOD\n");
            return nullptr;
#endif
        }

        if (impl.cycles_alone()) {
            if (options.format != op_type::MATRIX_FREE || (options.preconditioner != "auto" && options.preconditioner != "none") ||
                options.error_probe) {
                fprintf(stderr,
                        "UnconstrainedStep: solver.linear.type multigrid needs format MF, no preconditioner and no error_probe\n");
                return nullptr;
            }
            if (impl.check_multigrid() != SFEM_SUCCESS) return nullptr;
            impl.options.preconditioner = "none";
            impl.constrained_mask       = create_buffer<mask_t>(mask_count(impl.ndofs), es);
            return ret;
        }

        impl.automatic = options.preconditioner == "auto";
        impl.amg       = options.preconditioner == "amg";
        if (impl.set_preconditioner(impl.automatic ? impl.default_preconditioner() : options.preconditioner) != SFEM_SUCCESS) {
            return nullptr;
        }

        if (impl.is_bsr()) {
            impl.tangent = BSRTangent::create(f, es, options.storage_bytes);
            if (!impl.tangent) return nullptr;
        } else if (impl.is_sell()) {
            impl.sell = SELLTangent::create(f, es, options.sell_encoding, options.sell_inertia);
        } else if (options.format == op_type::MATRIX_FREE) {
            // Reads the iterate the Newton loop handed to `Function::update`; built once.
            impl.op = create_linear_operator(op_type::MATRIX_FREE, f, impl.state, es);
        }
        // INEXACT is built at the first linearisation: an operator that stores a tangent may join
        // the function after the step is created.

        return ret;
    }

    bool UnconstrainedStep::tangent_projection_supported() const {
        const bool stored = (impl_->options.format == op_type::INEXACT || impl_->sell) && impl_->f->inexact_stores_every_tangent();
        return (impl_->tangent || stored) && impl_->f->tangent_projection_supported();
    }

    void UnconstrainedStep::set_tangent_projection(const bool on) {
        impl_->f->set_tangent_projection(on);
        if (on) impl_->indefinite = false;
    }

    int UnconstrainedStep::begin_step(const StepContext &context) {
        // The levels keep the time scheme's weights they were built with: a tangent with others (BDF2 after
        // its first step, another step length) is a new hierarchy.
        if (context.scheme) {
            auto        &impl  = *impl_;
            const real_t shift = context.scheme->shift();
            const real_t alpha = context.scheme->has_acceleration() ? context.scheme->weight("alpha_a") : real_t(0);
            if (shift != impl.multigrid_shift || alpha != impl.multigrid_alpha) impl.multigrid = nullptr;
            impl.multigrid_shift = shift;
            impl.multigrid_alpha = alpha;
        }
        return SFEM_SUCCESS;
    }

    StepMeasure UnconstrainedStep::measure(const real_t *const, const real_t *const r) {
        StepMeasure m;
        m.value     = impl_->reductions->norm2(r);
        m.reference = m.value;
        return m;
    }

    int UnconstrainedStep::linearize(const real_t *const x, const real_t *const) {
        SFEM_TRACE_SCOPE("UnconstrainedStep::linearize");

        auto &impl = *impl_;
        impl.blas->copy(impl.ndofs, x, impl.state->data());

        // An operator may have joined the function, or been initialised, after the step was created.
        if (impl.automatic && !impl.solver && impl.options.preconditioner != impl.default_preconditioner()) {
            if (impl.set_preconditioner(impl.default_preconditioner()) != SFEM_SUCCESS) return SFEM_FAILURE;
        }

        if (impl.amg && impl.options.preconditioner != impl.amg_or_default()) {
            if (impl.set_preconditioner(impl.amg_or_default()) != SFEM_SUCCESS) return SFEM_FAILURE;
        }

        if (impl.cycles_alone()) return impl.update_multigrid();

#ifdef SFEM_ENABLE_CHOLMOD
        if (impl.options.type == "cholmod") {
            if (impl.tangent->assemble(x) != SFEM_SUCCESS) return SFEM_FAILURE;
            impl.op = impl.tangent->op();
            if (!impl.cholmod) {
                // The pattern is the graph's, fixed: ordered and analysed once.
                const ptrdiff_t nb     = impl.tangent->block_rows();
                const int       bs     = impl.tangent->block_size();
                const count_t   nnzb   = impl.tangent->rowptr()[nb];
                auto            rowptr = create_host_buffer<count_t>(nb * bs + 1);
                auto            colidx = create_host_buffer<idx_t>((ptrdiff_t)nnzb * bs * bs);
                smesh::crs_graph_block_to_scalar<idx_t, count_t>(
                        nb, bs, impl.tangent->rowptr(), impl.tangent->colidx(), rowptr->data(), colidx->data());
                impl.cholmod = CholmodSolver::create();
                if (impl.cholmod->analyse(nb * bs, rowptr, colidx) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            // Which dofs are constrained now (a release frees some).
            impl.blas->zeros(impl.ndofs, impl.constrained->data());
            impl.f->set_value_to_constrained_dofs(1, impl.constrained->data());
            impl.fill_cholmod_values();
            // Indefinite: reported as negative curvature (Newton's tangent_projection on_failure
            // projects), and the LDL^T direction for a line search to judge.
            impl.negative_curvature = !impl.cholmod->factorise_cholesky();
            impl.factorised         = !impl.negative_curvature;
            // cholmod_factorize leaves the matrix as it is: the same values.
            if (impl.negative_curvature) impl.factorised = impl.cholmod->factorise_ldlt();
            return SFEM_SUCCESS;
        }
#endif

        if (impl.tangent) {
            if (impl.tangent->assemble(x) != SFEM_SUCCESS) return SFEM_FAILURE;
            impl.op = impl.tangent->op();
            if (impl.jacobi && impl.tangent->diagonal(impl.diag->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
        } else if (impl.sell) {
            if (!impl.op && impl.options.type == "cg" && !impl.f->tangent_is_symmetric()) {
                fprintf(stderr, "UnconstrainedStep: the tangent is not symmetric and CG needs a symmetric operator; use solver.linear.type bcgs\n");
                return SFEM_FAILURE;
            }
            if (impl.sell->assemble(x) != SFEM_SUCCESS) return SFEM_FAILURE;
            if (!impl.op) impl.op = impl.sell->op(impl.state);
            if (impl.jacobi) {
                // The diagonal of the encoded operator, the one the Krylov method applies.
                impl.blas->zeros(impl.ndofs, impl.diag->data());
                if (impl.sell->diagonal(x, impl.diag->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
        } else {
            if (impl.options.format == op_type::INEXACT) {
                if (impl.f->inexact_supported()) {
                    if (!impl.op) {
                        // Before the first store is built: the options decide its type.
                        auto inexact         = impl.options.inexact;
                        inexact.few_products = impl.amg;
                        impl.f->set_inexact_options(inexact);
                        if (impl.options.type == "cg" && !impl.f->tangent_is_symmetric()) {
                            fprintf(stderr,
                                    "UnconstrainedStep: the stored tangent is not symmetric (a residual's Jacobian), "
                                    "and CG needs a symmetric operator; use solver.linear.type bcgs\n");
                            return SFEM_FAILURE;
                        }
                    }
                    if (impl.f->inexact_update(x) != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                // Matrix-free when no operator stores a tangent (create_linear_operator says so).
                if (!impl.op) impl.op = create_linear_operator(op_type::INEXACT, impl.f, impl.state, impl.es);
            } else if (impl.options.format != op_type::MATRIX_FREE && impl.options.format != op_type::INEXACT) {
                impl.op = create_linear_operator(impl.options.format, impl.f, impl.state, impl.es);
                if (!impl.op) return SFEM_FAILURE;
            }

            if (impl.jacobi && impl.options.format == op_type::INEXACT && impl.f->inexact_supported()) {
                // The diagonal of the stored operator, the one the Krylov method applies.
                impl.blas->zeros(impl.ndofs, impl.diag->data());
                if (impl.f->inexact_diag(x, impl.diag->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            } else if (impl.jacobi) {
                impl.blas->zeros(impl.ndofs, impl.diag->data());
                if (impl.f->hessian_diag(x, impl.diag->data()) != SFEM_SUCCESS) {
                    fprintf(stderr,
                            "UnconstrainedStep: the Jacobi preconditioner needs Function::hessian_diag, which an "
                            "operator here does not provide; use format BSR or preconditioner none\n");
                    return SFEM_FAILURE;
                }
            }
        }

        if (impl.jacobi) {
            // The constrained rows of the operator are the identity (compose_constraints_op).
            impl.f->set_value_to_constrained_dofs(1, impl.diag->data());
            impl.jacobi->set_diag(impl.diag);
        } else if (impl.options.preconditioner == "multigrid") {
            if (impl.update_multigrid() != SFEM_SUCCESS) return SFEM_FAILURE;
        } else if (impl.options.preconditioner == "amg") {
            if (impl.update_amg() != SFEM_SUCCESS) return SFEM_FAILURE;
        } else if (impl.constrained_mask) {
            if (impl.tangent) {
                if (impl.tangent->block_diagonal_sym(impl.diag->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            } else {
                impl.blas->zeros((ptrdiff_t)impl.diag->size(), impl.diag->data());
                if (impl.f->hessian_block_diag_sym(x, impl.diag->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            // The constraints as they now stand: a release frees some.
            impl.update_constrained_mask();
            if (!impl.block_jacobi) {
                impl.block_jacobi =
                        create_shiftable_block_sym_jacobi(3, impl.owned_diag, impl.constrained_mask, ExecutionContext(impl.es));
                impl.block_jacobi->set_relaxation_parameter(1);
            }
            // The first time too: rescaled from another relaxation, the inverse differs in its last bits
            // from the one a run that is not restarted here has.
            impl.block_jacobi->set_diag(impl.owned_diag);
        }

        std::shared_ptr<Operator<real_t>> applied = impl.op;
        if (impl.options.error_probe) {
            if (!impl.probe) {
                // Reads the iterate in impl.state, as the formats that read one do.
                auto exact = create_linear_operator(op_type::MATRIX_FREE, impl.f, impl.state, impl.es);
                if (!exact) return SFEM_FAILURE;
                impl.probe   = std::make_shared<ErrorProbe>(exact, impl.blas, impl.ndofs, impl.es, *impl.reductions);
                impl.probe_w = create_buffer<real_t>(impl.ndofs, impl.es);
                impl.probe_e = create_buffer<real_t>(impl.ndofs, impl.es);
            }
            impl.probe->set_encoded(impl.op);
            applied = impl.probe;
        }

        if (!impl.solver) return impl.create_solver(applied);
        impl.solver->set_op(applied);
        if (impl.amg) impl.give_preconditioner();
        return SFEM_SUCCESS;
    }

    int UnconstrainedStep::solve(const real_t *const, const real_t *const r, real_t *const dx) {
        SFEM_TRACE_SCOPE("UnconstrainedStep::solve");

        auto &impl = *impl_;
#ifdef SFEM_ENABLE_CHOLMOD
        if (impl.cholmod) {
            // K x = -r with the constrained entries of x prescribed (dx's): their columns move to
            // the right-hand side, b_f = -r_f - K_fc dx_c, and their rows are the identity.
            real_t *const b = impl.rhs->data();
            real_t *const w = impl.eliminated->data();
            impl.blas->zeros(impl.ndofs, w);
            impl.f->copy_constrained_dofs(dx, w);
            impl.blas->copy(impl.ndofs, r, b);
            // Only in the solve that carries a prescribed increment: b = -(r + K w).
            if (impl.blas->norm2(impl.ndofs, w) > 0) impl.op->apply(w, b);
            impl.blas->scal(impl.ndofs, -1, b);
            impl.f->copy_constrained_dofs(dx, b);
            impl.iterations = 1;
            if (!impl.factorised) return SFEM_FAILURE;
            return impl.cholmod->solve(b, dx);
        }
#endif
        // The constrained rows are the identity: their right-hand side is the increment dx
        // arrives with, and a Krylov start that already holds it keeps the iteration on the
        // interior, which follows the increment through the tangent's coupling.
        impl.blas->zaxpby(impl.ndofs, -1, r, 0, r, impl.rhs->data());
        impl.f->copy_constrained_dofs(dx, impl.rhs->data());
        impl.blas->zeros(impl.ndofs, dx);
        impl.f->copy_constrained_dofs(impl.rhs->data(), dx);
        if (impl.probe) impl.probe->reset();
        if (impl.cycles_alone()) {
            const int status = impl.multigrid->apply(impl.rhs->data(), dx);
            impl.iterations  = impl.multigrid->iterations();
            return status;
        }
        const int  most       = impl.amg && impl.multigrid && impl.amg_first ? impl.most_with_old_levels() : impl.options.max_it;
        const bool old_levels = most < impl.options.max_it;
        if (old_levels) impl.solver->set_max_it(most);
        int status      = impl.solver->apply(impl.rhs->data(), dx);
        impl.iterations = impl.solver->iterations();
        if (old_levels) {
            impl.solver->set_max_it(impl.options.max_it);
            if (status != SFEM_SUCCESS && impl.iterations >= most) {
                impl.multigrid = nullptr;
                if (impl.update_amg() != SFEM_SUCCESS) return SFEM_FAILURE;
                impl.give_preconditioner();
                impl.blas->zeros(impl.ndofs, dx);
                impl.f->copy_constrained_dofs(impl.rhs->data(), dx);
                status         = impl.solver->apply(impl.rhs->data(), dx);
                impl.amg_first = impl.solver->iterations();
                impl.iterations += impl.amg_first;
            }
        }
        if (impl.probe) impl.report_probe(dx);
        auto cg          = std::dynamic_pointer_cast<ConjugateGradient<real_t>>(impl.solver);
        impl.negative_curvature = cg && cg->negative_curvature();
        if (impl.amg) {
            if (!impl.amg_first) impl.amg_first = impl.iterations;
            impl.amg_excess += std::max(0, impl.solver->iterations() - impl.amg_first);
            impl.indefinite = impl.negative_curvature;
            // The next cycle has levels of its own.
            if (impl.indefinite || status != SFEM_SUCCESS) impl.multigrid = nullptr;
        }
        return status;
    }

    int UnconstrainedStep::write_state(Checkpoint &) const {
        // A restarted run builds its levels at its first linearisation, and so does the one that goes on.
        if (impl_->amg) {
            impl_->multigrid  = nullptr;
            impl_->indefinite = false;
        }
        return SFEM_SUCCESS;
    }

    int UnconstrainedStep::iterations() const { return impl_->iterations; }

    int UnconstrainedStep::amg_setups() const { return impl_->amg_setups; }

    bool UnconstrainedStep::met_negative_curvature() const { return impl_->negative_curvature; }

    void UnconstrainedStep::set_rtol(const real_t rtol) {
        impl_->options.rtol = rtol;
        if (impl_->cycles_alone() && impl_->multigrid) impl_->multigrid->set_rtol(rtol);
        if (!impl_->solver) return;
        if (auto cg = std::dynamic_pointer_cast<ConjugateGradient<real_t>>(impl_->solver)) cg->set_rtol(rtol);
        if (auto bcgs = std::dynamic_pointer_cast<BiCGStab<real_t>>(impl_->solver)) bcgs->set_rtol(rtol);
    }

    void UnconstrainedStep::set_max_it(const int max_it) {
        impl_->options.max_it = max_it;
        if (impl_->cycles_alone() && impl_->multigrid) impl_->multigrid->set_max_it(max_it);
        if (impl_->solver) impl_->solver->set_max_it(max_it);
    }

    const LinearSolverOptions &UnconstrainedStep::options() const { return impl_->options; }

}  // namespace sfem
