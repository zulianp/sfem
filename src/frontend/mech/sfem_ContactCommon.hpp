#ifndef SFEM_CONTACT_COMMON_HPP
#define SFEM_CONTACT_COMMON_HPP

#include <cmath>
#include <functional>
#include <memory>

#include "sfem_Merit.hpp"
#include "sfem_Observers.hpp"
#include "sfem_OwnedReductions.hpp"
#include "sfem_tpl_blas.hpp"

namespace sfem {

        // The KKT residual with the penetration counted as a force, k_max times it. Where the
        // obstacle's normal turns quickly (a crease, a corner) the full step can cycle between two
        // contact states; a step must decrease this, or the energy: `stationary` is its gradient
        // along the obstacle, the residual less the reactions, as `at` and `value` leave it.
        class KKTMerit final : public Merit {
        public:
            using At    = std::function<real_t(const real_t *const, const real_t *const)>;
            using Value = std::function<real_t(const real_t *const)>;

            KKTMerit(const At                             &at,
                     const Value                          &value,
                     const SharedBuffer<real_t>           &residual,
                     const SharedBuffer<real_t>           &stationary,
                     const std::shared_ptr<FunctionSpace> &space,
                     const ExecutionSpace                  es)
                : at_(at),
                  value_(value),
                  residual_(residual),
                  stationary_(stationary),
                  blas_(blas<real_t>(es)),
                  reductions_(space, es),
                  ndofs_(space->n_dofs()),
                  trial_(create_buffer<real_t>(ndofs_, es)) {}

            const char *name() const override { return "kkt"; }

            int evaluate(const real_t *const x,
                         const real_t *const h,
                         const int           nsteps,
                         const real_t *const steps,
                         real_t *const       out) override {
                for (int i = 0; i < nsteps; ++i) {
                    blas_->copy(ndofs_, x, trial_->data());
                    blas_->axpy(ndofs_, steps[i], h, trial_->data());
                    out[i] = value_(trial_->data());
                    last_  = steps[i];
                    known_ = std::isfinite(out[i]);
                }
                return SFEM_SUCCESS;
            }

            // The residual of the last trial, which `value` left in the step's trial residual.
            bool residual_at(const real_t step, real_t *const r) const override {
                if (!known_ || step != last_) return false;
                blas_->copy(ndofs_, residual_->data(), r);
                return true;
            }

            real_t at(const real_t *const x, const real_t *const r) override { return at_(x, r); }

            // A decrease in proportion to the merit itself: m(s) <= (1 - c1 s) m0. The energy's slope follows from `at`.
            real_t slope(const real_t *const, const real_t *const, const real_t *const h, const real_t m0) override {
                energy_slope_ = reductions_.dot(stationary_->data(), h);
                return -m0;
            }

            bool energy_falls(const real_t *const h) override {
                return energy_slope_ < 0 && reductions_.dot(stationary_->data(), h) <= 0;
            }

            bool batched() const override { return false; }

        private:
            At                            at_;
            Value                         value_;
            SharedBuffer<real_t>          residual_;
            SharedBuffer<real_t>          stationary_;
            std::shared_ptr<BLAS<real_t>> blas_;
            OwnedReductions               reductions_;
            ptrdiff_t                     ndofs_;
            SharedBuffer<real_t>          trial_;
            real_t                        last_{0};
            real_t                        energy_slope_{0};
            bool                          known_{false};
        };

    /// Columns reaction_x, reaction_y, reaction_z and touched: the resultant of the obstacle's
    /// physical force on the body -- `force_scale` times the step's reaction: 2 beta of it in a
    /// Newmark step (the force on a body at rest on the obstacle, half for the trapezoidal rule),
    /// the whole of it in a static one -- and whether a node is on the obstacle (the smallest gap
    /// at most `touch_gap`; the reaction of a body in flight is the residual's rounding, not zero), read
    /// before the step is committed. `reaction` writes the step's reaction (ndofs, in `es`),
    /// `min_gap` returns the smallest gap of the contact nodes.
    std::shared_ptr<Probe> create_contact_probe(const std::function<void(real_t *const)> &reaction,
                                                const std::function<real_t()>             &min_gap,
                                                const ptrdiff_t                           ndofs,
                                                const ExecutionSpace                      es,
                                                const real_t                              touch_gap,
                                                const real_t                              force_scale,
                                                const std::shared_ptr<Communicator>      &comm);

}  // namespace sfem

#endif  // SFEM_CONTACT_COMMON_HPP
