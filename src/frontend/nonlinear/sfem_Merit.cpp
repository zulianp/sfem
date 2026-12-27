#include "sfem_Merit.hpp"

#include <cmath>
#include <limits>

#include "sfem_Function.hpp"
#include "sfem_OwnedReductions.hpp"
#include "sfem_blas_factory.hpp"

namespace sfem {

    namespace {
        void non_finite_to_infinity(const int n, real_t *const out) {
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(out[i])) out[i] = std::numeric_limits<real_t>::infinity();
            }
        }

        class EnergyMerit final : public Merit {
        public:
            explicit EnergyMerit(const std::shared_ptr<Function> &f)
                : f_(f), blas_(blas<real_t>(f->execution_space())), ndofs_(f->space()->n_dofs()) {}

            const char *name() const override { return "energy"; }

            int evaluate(const real_t *const x,
                         const real_t *const h,
                         const int           nsteps,
                         const real_t *const steps,
                         real_t *const       out) override {
                for (int i = 0; i < nsteps; ++i) out[i] = 0;
                if (f_->energy_merit(x, h, nsteps, steps, out) != SFEM_SUCCESS) {
                    for (int i = 0; i < nsteps; ++i) out[i] = std::numeric_limits<real_t>::infinity();
                }
                non_finite_to_infinity(nsteps, out);
                return SFEM_SUCCESS;
            }

            real_t at(const real_t *const x, const real_t *const) override {
                const real_t zero = 0;
                real_t       m    = 0;
                evaluate(x, x, 1, &zero, &m);
                return m;
            }

            real_t slope(const real_t *const, const real_t *const r, const real_t *const h, const real_t) override {
                return blas_->dot(ndofs_, r, h);
            }

            bool residual_is_gradient() const override { return true; }

            bool batched() const override { return true; }

        private:
            std::shared_ptr<Function>     f_;
            std::shared_ptr<BLAS<real_t>> blas_;
            ptrdiff_t                     ndofs_;
        };

        class ResidualMerit final : public Merit {
        public:
            explicit ResidualMerit(const std::shared_ptr<Function> &f)
                : f_(f), blas_(blas<real_t>(f->execution_space())), ndofs_(f->space()->n_dofs()) {}

            const char *name() const override { return "residual"; }

            int evaluate(const real_t *const x,
                         const real_t *const h,
                         const int           nsteps,
                         const real_t *const steps,
                         real_t *const       out) override {
                for (int i = 0; i < nsteps; ++i) out[i] = 0;
                if (f_->residual_merit(x, h, nsteps, steps, out) != SFEM_SUCCESS) {
                    for (int i = 0; i < nsteps; ++i) out[i] = std::numeric_limits<real_t>::infinity();
                }
                non_finite_to_infinity(nsteps, out);
                return SFEM_SUCCESS;
            }

            real_t at(const real_t *const, const real_t *const r) override {
                const real_t norm = blas_->norm2(ndofs_, r);
                return real_t(0.5) * norm * norm;
            }

            real_t slope(const real_t *const, const real_t *const, const real_t *const, const real_t m0) override {
                return -2 * m0;
            }

            bool batched() const override { return true; }

        private:
            std::shared_ptr<Function>     f_;
            std::shared_ptr<BLAS<real_t>> blas_;
            ptrdiff_t                     ndofs_;
        };

        // On several ranks: the squares of the owned rows, each complete on its rank, summed over the ranks. Every
        // rank gets the same number and takes the same step.
        class DistributedResidualMerit final : public Merit {
        public:
            explicit DistributedResidualMerit(const std::shared_ptr<Function> &f)
                : f_(f),
                  blas_(blas<real_t>(f->execution_space())),
                  reductions_(f->space(), f->execution_space()),
                  ndofs_(f->space()->n_dofs()),
                  trial_(create_buffer<real_t>(ndofs_, f->execution_space())),
                  residual_(create_buffer<real_t>(ndofs_, f->execution_space())) {}

            const char *name() const override { return "residual"; }

            int evaluate(const real_t *const x,
                         const real_t *const h,
                         const int           nsteps,
                         const real_t *const steps,
                         real_t *const       out) override {
                for (int i = 0; i < nsteps; ++i) {
                    blas_->zeros(ndofs_, residual_->data());
                    blas_->zaxpby(ndofs_, 1, x, steps[i], h, trial_->data());
                    const bool ok = f_->gradient(trial_->data(), residual_->data()) == SFEM_SUCCESS;
                    f_->set_value_to_constrained_dofs(0, residual_->data());
                    out[i] = reductions_.all(ok) ? at(nullptr, residual_->data()) : std::numeric_limits<real_t>::infinity();
                    last_  = steps[i];
                }
                non_finite_to_infinity(nsteps, out);
                known_ = nsteps > 0 && std::isfinite(out[nsteps - 1]);
                return SFEM_SUCCESS;
            }

            bool residual_at(const real_t step, real_t *const r) const override {
                if (!known_ || step != last_) return false;
                blas_->copy(ndofs_, residual_->data(), r);
                return true;
            }

            real_t at(const real_t *const, const real_t *const r) override { return real_t(0.5) * reductions_.dot(r, r); }

            real_t slope(const real_t *const, const real_t *const, const real_t *const, const real_t m0) override {
                return -2 * m0;
            }

            bool batched() const override { return false; }

        private:
            std::shared_ptr<Function>     f_;
            std::shared_ptr<BLAS<real_t>> blas_;
            OwnedReductions               reductions_;
            ptrdiff_t                     ndofs_;
            SharedBuffer<real_t>          trial_, residual_;
            real_t                        last_{0};
            bool                          known_{false};
        };
    }  // namespace

    std::shared_ptr<Merit> create_energy_merit(const std::shared_ptr<Function> &f) {
        return std::make_shared<EnergyMerit>(f);
    }

    std::shared_ptr<Merit> create_residual_merit(const std::shared_ptr<Function> &f) {
        if (f->space()->mesh()->comm()->size() > 1) return std::make_shared<DistributedResidualMerit>(f);
        return std::make_shared<ResidualMerit>(f);
    }

    std::shared_ptr<Merit> create_merit(const std::shared_ptr<Function> &f, const std::string &choice) {
        // The operators' energies are over the local elements, the aura's among them, which another rank sums too.
        const bool energy_adds_up = f->space()->mesh()->comm()->size() == 1;
        if (choice == "energy") {
            if (!energy_adds_up) {
                fprintf(stderr, "create_merit: \"energy\" is serial; on several ranks use \"residual\" or \"auto\"\n");
                return nullptr;
            }
            if (!f->has_energy_merit()) {
                fprintf(stderr, "create_merit: \"energy\" requested, but an operator of this function has no potential\n");
                return nullptr;
            }
            return create_energy_merit(f);
        }
        if (choice == "residual") return create_residual_merit(f);
        if (choice == "auto") {
            return energy_adds_up && f->has_energy_merit() ? create_energy_merit(f) : create_residual_merit(f);
        }

        fprintf(stderr, "create_merit: unknown merit \"%s\" (energy, residual or auto)\n", choice.c_str());
        return nullptr;
    }

}  // namespace sfem
