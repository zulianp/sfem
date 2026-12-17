#include "sfem_PronyRelaxation.hpp"
#include "sfem_StateFiles.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "sfem_blas_factory.hpp"
#include "sfem_logger.hpp"
#include "sfem_prony_kernels.hpp"

#ifdef SFEM_ENABLE_CUDA
#include <cuda_runtime_api.h>

#include "sfem_prony_kernels_cuda.hpp"
#endif

namespace sfem {

    namespace {
        /// `n` values of `src`, in `es`, as real_t on the host.
        template <typename T>
        std::vector<real_t> on_host(const T *const src, const ptrdiff_t n, const ExecutionSpace es) {
            std::vector<T> copy;
            const T       *host = src;
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                copy.resize(n);
                if (cudaMemcpy(copy.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    SFEM_ERROR("PronyRelaxation: copying the reference stress from the device failed\n");
                }
                host = copy.data();
            }
#else
            (void)es;
#endif
            return std::vector<real_t>(host, host + n);
        }

        PronyRelaxation::Options complete(PronyRelaxation::Options options) {
            if (!options.integrator) options.integrator = std::make_shared<LinearInterpolationIntegrator>();
            if (!options.shift) options.shift = std::make_shared<NoShift>();
            return options;
        }
    }  // namespace

    PronyRelaxation::PronyRelaxation(PronySeries series, const int n_components, const int n_qp, const ptrdiff_t n_elements)
        : PronyRelaxation(std::move(series), n_components, n_qp, n_elements, Options{}) {}

    PronyRelaxation::PronyRelaxation(PronySeries     series,
                                     const int       n_components,
                                     const int       n_qp,
                                     const ptrdiff_t n_elements,
                                     Options         options)
        : series_(std::move(series)),
          options_(complete(std::move(options))),
          n_components_(n_components),
          n_qp_(n_qp),
          n_elements_(n_elements),
          temperature_(options_.temperature),
          slot_(series_.n_terms(), -1),
          coefficient_(series_.n_terms(), 0),
          relaxed_(series_.n_terms(), 0),
          beta_(series_.n_terms(), 0),
          history_(create_buffer<real_t>(static_cast<ptrdiff_t>(n_components) * n_qp * n_elements, options_.execution_space)),
          alpha_(series_.n_terms(), 0),
          b_(series_.n_terms(), 0) {
#ifdef SFEM_ENABLE_CUDA
        if (options_.execution_space == EXECUTION_SPACE_DEVICE && series_.n_terms() > cu_prony_max_terms()) {
            SFEM_ERROR("PronyRelaxation: %d terms, the device loops take at most %d\n", series_.n_terms(), cu_prony_max_terms());
        }
#endif
        if (options_.history_rounding == HistoryRounding::STOCHASTIC && !is_integer(options_.history_storage)) {
            SFEM_ERROR("PronyRelaxation: stochastic rounding needs an integer history storage, not %s\n",
                       to_string(options_.history_storage));
        }
        if (options_.execution_space != EXECUTION_SPACE_HOST && is_grid(options_.history_storage) &&
            !is_packed(options_.history_storage)) {
            SFEM_ERROR("PronyRelaxation: %s is host only; quant_block runs on the device\n", to_string(options_.history_storage));
        }
        if (!(options_.history_error_budget >= 0) || !std::isfinite(options_.history_error_budget)) {
            SFEM_ERROR("PronyRelaxation: the history's error budget %g must be a finite non-negative stress\n",
                       (double)options_.history_error_budget);
        }
        if (options_.history_error_budget > 0 &&
            (!is_packed(options_.history_storage) || options_.history_rounding != HistoryRounding::STOCHASTIC)) {
            SFEM_ERROR("PronyRelaxation: an error budget needs quant_block with stochastic rounding, not %s with %s rounding\n",
                       to_string(options_.history_storage),
                       options_.history_rounding == HistoryRounding::STOCHASTIC ? "stochastic" : "nearest");
        }
        zero_history();
    }

    void PronyRelaxation::zero_history() {
        sfem::blas<real_t>(options_.execution_space)->zeros(history_->size(), history_->data());
    }

    void PronyRelaxation::set_temperature(const real_t temperature) { temperature_ = temperature; }

    void PronyRelaxation::reserve(const int n_slots) {
        if (H_ && H_->n_tensors() >= n_slots) return;
        // Grown to exactly what the step stores: a term comes back only when
        // the step shrinks, so the store holds the most terms any step kept.
        auto grown = std::make_shared<QuadratureState>(
                n_slots,
                n_components_,
                n_qp_,
                n_elements_,
                options_.history_storage,
                options_.execution_space,
                options_.history_elements_per_mean,
                options_.history_tolerance,
                options_.stream);
        for (int s = 0; s < n_live_; s++) grown->copy_tensor(*H_, s, s, options_.stream);
        H_ = grown;
    }

    template <typename S_t>
    const S_t *PronyRelaxation::reference() const {
        if constexpr (std::is_same_v<S_t, real_t>) {
            return reference_full_ ? reference_full_->data() : nullptr;
        } else {
            return reference_narrow_ ? reference_narrow_->data() : nullptr;
        }
    }

    template <typename S_t>
    void PronyRelaxation::take_reference(const S_t *const relaxed_stress_n) {
        const ptrdiff_t n = static_cast<ptrdiff_t>(n_components_) * n_qp_ * n_elements_;
        S_t            *R = nullptr;
        if constexpr (std::is_same_v<S_t, real_t>) {
            reference_full_ = create_buffer<real_t>(n, options_.execution_space);
            R               = reference_full_->data();
        } else {
            reference_narrow_ = create_buffer<float>(n, options_.execution_space);
            R                 = reference_narrow_->data();
        }
        if (n == 0) return;
#ifdef SFEM_ENABLE_CUDA
        if (options_.execution_space == EXECUTION_SPACE_DEVICE) {
            if (cu_prony_copy(n * sizeof(S_t), relaxed_stress_n, R, 0, nullptr, nullptr, options_.stream) != SFEM_SUCCESS) {
                SFEM_ERROR("PronyRelaxation: copying the reference stress failed on the device\n");
            }
            return;
        }
#endif
        std::copy(relaxed_stress_n, relaxed_stress_n + n, R);
    }

    template <typename S_t>
    void PronyRelaxation::update_slots(const int           first,
                                       const int           count,
                                       const real_t *const alpha,
                                       const real_t *const b,
                                       const real_t *const beta,
                                       const S_t *const    S_n,
                                       const S_t *const    S_new) {
        if (count == 0 || n_elements_ == 0) return;
        const ptrdiff_t rows  = static_cast<ptrdiff_t>(n_components_) * n_qp_;
        if (is_packed(options_.history_storage)) {
            // Each slot written anew: its old codes are read while its new ones are packed.
            const S_t *const R = reference<S_t>();
            const ptrdiff_t  n = n_elements_;
            for (int j = 0; j < count; j++) {
                const int                 s  = first + j;
                const prony::PackedTensor H  = H_->packed(s);
                const real_t              a  = alpha[j], bj = b[j], be = beta ? beta[j] : real_t(0);
                const uint64_t            sd = 0x5851f42d4c957f2dull * ++writes_;
                const bool                budget = options_.history_error_budget > 0;
                if (budget) H_->request_step(s, budget_step(s));
                if (options_.execution_space == EXECUTION_SPACE_DEVICE) {
                    H_->write_packed_device(s, a, bj, be, (int)sizeof(S_t), S_n, S_new, R, options_.history_rounding, sd,
                                            static_cast<uint64_t>(s) * rows * n, options_.stream);
                    if (budget) slot_variance_[s] = a * a * slot_variance_[s] + H_->rounding_variance(s);
                    continue;
                }
                H_->write_packed(
                        s,
                        [&](const ptrdiff_t r, const ptrdiff_t e) {
                            // Both passes of the write call this and must get the same bits
                            // (prony::packed_new_value).
                            const ptrdiff_t k  = r * n + e;
                            const real_t    sp = static_cast<real_t>(S_n[k]), sn = static_cast<real_t>(S_new[k]);
                            const real_t    Rk = be == 0 ? real_t(0) : static_cast<real_t>(R[k]);
                            return prony::packed_new_value(H.code(r, e), H.step, a, bj, be, sp, sn, Rk);
                        },
                        options_.history_rounding,
                        sd,
                        static_cast<uint64_t>(s) * rows * n);
                if (budget) slot_variance_[s] = a * a * slot_variance_[s] + H_->rounding_variance(s);
            }
            return;
        }
        const S_t *const R     = reference<S_t>();
        prony::Means     means = H_->means_view();
        if (means.data) means.data = means.tensor(first, rows);
        scaling_t *const scales =
                H_->scales() ? H_->scales() + (is_grid(options_.history_storage) ? 2 * first : first * n_elements_) : nullptr;
        // Every write draws its own stochastic rounding.
        const uint64_t seed = 0x5851f42d4c957f2dull * ++writes_;
        uint8_t *const   data   = static_cast<uint8_t *>(H_->raw()) + first * rows * n_elements_ * bytes_per_value(options_.history_storage);
#ifdef SFEM_ENABLE_CUDA
        if (options_.execution_space == EXECUTION_SPACE_DEVICE) {
            if (cu_prony_advance(options_.history_storage,
                                 count,
                                 rows,
                                 n_elements_,
                                 alpha,
                                 b,
                                 (int)sizeof(S_t),
                                 S_n,
                                 S_new,
                                 data,
                                 scales,
                                 means,
                                 beta,
                                 R,
                                 options_.history_rounding == HistoryRounding::STOCHASTIC,
                                 seed,
                                 options_.stream) != SFEM_SUCCESS) {
                SFEM_ERROR("PronyRelaxation: updating the history failed on the device\n");
            }
            return;
        }
#endif
        dispatch_history_codec(options_.history_storage, [&](auto h_codec) {
            using HCodec = decltype(h_codec);
            prony::advance<HCodec>(count,
                                   rows,
                                   n_elements_,
                                   alpha,
                                   b,
                                   S_n,
                                   S_new,
                                   reinterpret_cast<typename HCodec::storage_t *>(data),
                                   scales,
                                   means,
                                   beta,
                                   R,
                                   options_.history_tolerance,
                                   options_.history_rounding,
                                   seed);
            return 0;
        });
    }

    template <typename S_t>
    void PronyRelaxation::store(const int i, const S_t *const relaxed_stress_n, const S_t *const relaxed_stress_prev) {
        const int s = n_live_++;
        slot_[i]    = s;
        term_of_slot_.resize(n_live_);
        term_of_slot_[s] = i;
        slot_beta_.resize(n_live_);
        slot_beta_[s] = beta_[i];
        slot_variance_.resize(n_live_);
        slot_variance_[s] = 0;
        H_->zero_tensor(s, options_.stream);
        const real_t c = coefficient_[i];
        if (c == 0 && beta_[i] == 0) return;
        if (c != 0 && !relaxed_stress_prev && n_elements_ > 0) {
            SFEM_ERROR("PronyRelaxation::begin_step: a term comes back, and its history needs the last step's starting "
                       "stress\n");
        }
        // H_i = c_i (S_n - S_prev), in the store's form: the update of a zero
        // store with alpha = 0 and b = c_i from S_prev to S_n.
        static const real_t zero = 0;
        update_slots(s, 1, &zero, &c, &beta_[i], c != 0 ? relaxed_stress_prev : relaxed_stress_n, relaxed_stress_n);
    }

    void PronyRelaxation::unstore(const int i) {
        const int s    = slot_[i];
        const int last = --n_live_;
        if (s != last) {
            H_->copy_tensor(*H_, last, s, options_.stream);
            term_of_slot_[s]             = term_of_slot_[last];
            slot_[term_of_slot_[s]]      = s;
            slot_beta_[s]                = slot_beta_[last];
            slot_variance_[s]            = slot_variance_[last];
        }
        slot_[i] = -1;
        term_of_slot_.resize(n_live_);
        slot_beta_.resize(n_live_);
        slot_variance_.resize(n_live_);
    }

    bool PronyRelaxation::holds_coefficients() const {
        for (int i = 0; i < series_.n_terms(); i++) {
            if (slot_[i] < 0 && coefficient_[i] != 0) return true;
        }
        return false;
    }

    bool PronyRelaxation::needs_previous_stress(const real_t dt) const {
        if (!holds_coefficients() || !(dt > 0)) return false;
        // begin_step's weights and its test for a term that relaxes completely.
        const int           n = series_.n_terms();
        std::vector<real_t> alpha(n), b(n);
        options_.integrator->weights(series_, dt / options_.shift->factor(temperature_), alpha.data(), b.data());
        const real_t complete = std::numeric_limits<real_t>::epsilon() / 2;
        for (int i = 0; i < n; i++) {
            if (coefficient_[i] != 0 && slot_[i] < 0 && alpha[i] > complete) return true;
        }
        return false;
    }

    void PronyRelaxation::begin_step(const real_t        t,
                                     const real_t        dt,
                                     const real_t *const relaxed_stress_n,
                                     const real_t *const relaxed_stress_prev) {
        begin_step_typed(t, dt, relaxed_stress_n, relaxed_stress_prev);
    }

#if SFEM_REAL_T_IS_FLOAT64
    void PronyRelaxation::begin_step(const real_t       t,
                                     const real_t       dt,
                                     const float *const relaxed_stress_n,
                                     const float *const relaxed_stress_prev) {
        begin_step_typed(t, dt, relaxed_stress_n, relaxed_stress_prev);
    }
#endif

    void PronyRelaxation::advance(const real_t *const relaxed_stress_n, const real_t *const relaxed_stress) {
        advance_typed(relaxed_stress_n, relaxed_stress);
    }

#if SFEM_REAL_T_IS_FLOAT64
    void PronyRelaxation::advance(const float *const relaxed_stress_n, const float *const relaxed_stress) {
        advance_typed(relaxed_stress_n, relaxed_stress);
    }
#endif

    template <typename S_t>
    void PronyRelaxation::begin_step_typed(const real_t t, const real_t dt, const S_t *const relaxed_stress_n, const S_t *const relaxed_stress_prev) {
        SFEM_TRACE_SCOPE("PronyRelaxation::begin_step");

        if (!(dt > 0)) {
            SFEM_ERROR("PronyRelaxation::begin_step: dt = %g must be positive\n", (double)dt);
        }

        const real_t a_T        = options_.shift->factor(temperature_);
        const real_t reduced_dt = dt / a_T;
        options_.integrator->weights(series_, reduced_dt, alpha_.data(), b_.data());

        real_t b_sum = 0;
        for (int i = 0; i < series_.n_terms(); i++) b_sum += b_[i];
        gamma_ = series_.g_inf() + b_sum;

        if (series_.n_terms() > 0 && !relaxed_stress_n && n_elements_ > 0) {
            // (A rank holding none of the block's elements has an empty stress, null on the device.)
            SFEM_ERROR("PronyRelaxation::begin_step: a series with terms needs the relaxed stress S_r^n\n");
        }

        // Below half a unit of precision, alpha_i H_i does not reach the last
        // bit of H_i: the term relaxes completely within this step.  A term
        // slower than the horizon is stored as a remainder.
        const real_t complete  = std::numeric_limits<real_t>::epsilon() / 2;
        const bool   remainder = options_.remainder_horizon > 0 && options_.history_storage != HistoryStorage::FULL;
        bool         any_beta  = false;
        int          n_stored  = n_live_;
        for (int i = 0; i < series_.n_terms(); i++) {
            relaxed_[i] = alpha_[i] <= complete;
            beta_[i]    = remainder && !relaxed_[i] && series_.tau(i) * a_T > options_.remainder_horizon ? series_.g(i) : real_t(0);
            any_beta    = any_beta || beta_[i] != 0;
            if (!relaxed_[i] && slot_[i] < 0) n_stored++;
        }
        // The error budget's projection: the terms that share it, and the steps of this length
        // left after this one (t is the time this step ends at).
        budget_terms_ = 0;
        for (int i = 0; i < series_.n_terms(); i++) budget_terms_ += relaxed_[i] ? 0 : 1;
        steps_left_ = -1;
        if (options_.history_error_horizon >= 0) {
            const double left = (static_cast<double>(options_.history_error_horizon) - static_cast<double>(t)) / static_cast<double>(dt);
            steps_left_       = std::max(0.0, std::ceil(left - 1e-6));
        }
        if (any_beta && !reference<S_t>()) take_reference(relaxed_stress_n);
        reserve(n_stored);
        for (int i = 0; i < series_.n_terms(); i++) {
            if (!relaxed_[i] && slot_[i] < 0) store(i, relaxed_stress_n, relaxed_stress_prev);
        }

        // A store whose beta changed (the shift moved a term across the horizon):
        // G += (beta_old - beta_new)(S_n - R), the update with alpha = 1, b = 0 and
        // beta = beta_old - beta_new from S_n to R.
        for (int s = 0; s < n_live_; s++) {
            const real_t target = beta_[term_of_slot_[s]];
            if (target == slot_beta_[s]) continue;
            static const real_t one = 1, zero = 0;
            const real_t        delta = slot_beta_[s] - target;
            update_slots(s, 1, &one, &zero, &delta, relaxed_stress_n, reference<S_t>());
            slot_beta_[s] = target;
        }

        slot_alpha_.resize(n_live_);
        slot_b_.resize(n_live_);
        for (int s = 0; s < n_live_; s++) {
            const int i    = term_of_slot_[s];
            slot_alpha_[s] = relaxed_[i] ? real_t(0) : alpha_[i];
            slot_b_[s]     = b_[i];
        }

        if (series_.n_terms() > 0 && n_elements_ > 0 && is_packed(options_.history_storage)) {
            std::vector<prony::PackedTensor> H(n_live_);
            for (int s = 0; s < n_live_; s++) H[s] = H_->packed(s);
#ifdef SFEM_ENABLE_CUDA
            if (options_.execution_space == EXECUTION_SPACE_DEVICE) {
                if (cu_prony_packed_frozen_history(static_cast<ptrdiff_t>(n_components_) * n_qp_,
                                                   n_elements_,
                                                   n_live_,
                                                   H.data(),
                                                   slot_alpha_.data(),
                                                   b_sum,
                                                   slot_beta_.data(),
                                                   (int)sizeof(S_t),
                                                   relaxed_stress_n,
                                                   reference<S_t>(),
                                                   history_->data(),
                                                   options_.stream) != SFEM_SUCCESS) {
                    SFEM_ERROR("PronyRelaxation::begin_step failed on the device\n");
                }
            } else
#endif
            if (n_live_ == 0) {
                // No stored term: S_hist = -b_sum S_n alone.
                const ptrdiff_t n = static_cast<ptrdiff_t>(n_components_) * n_qp_ * n_elements_;
                for (ptrdiff_t k = 0; k < n; k++) history_->data()[k] = -b_sum * static_cast<real_t>(relaxed_stress_n[k]);
            } else {
                prony::frozen_history_packed(
                        n_live_, H.data(), slot_alpha_.data(), b_sum, relaxed_stress_n, history_->data(), slot_beta_.data(), reference<S_t>());
            }
        } else if (series_.n_terms() == 0 || n_elements_ == 0) {
            // Nothing relaxes, or nothing is here: the frozen history stays the zero it was made.
#ifdef SFEM_ENABLE_CUDA
        } else if (options_.execution_space == EXECUTION_SPACE_DEVICE) {
            if (cu_prony_frozen_history(options_.history_storage,
                                        n_live_,
                                        n_components_ * n_qp_,
                                        n_elements_,
                                        slot_alpha_.data(),
                                        b_sum,
                                        H_ ? H_->raw() : nullptr,
                                        H_ ? H_->scales() : nullptr,
                                        (int)sizeof(S_t),
                                        relaxed_stress_n,
                                        history_->data(),
                                        H_ ? H_->means_view() : prony::Means{},
                                        slot_beta_.data(),
                                        reference<S_t>(),
                                        options_.stream) != SFEM_SUCCESS) {
                SFEM_ERROR("PronyRelaxation::begin_step failed on the device\n");
            }
#endif
        } else {
            dispatch_history_codec(options_.history_storage, [&](auto h_codec) {
                using HCodec = decltype(h_codec);
                prony::frozen_history<HCodec>(n_live_,
                                              n_components_ * n_qp_,
                                              n_elements_,
                                              slot_alpha_.data(),
                                              b_sum,
                                              H_ ? H_->data<HCodec>() : nullptr,
                                              H_ ? H_->scales() : nullptr,
                                              relaxed_stress_n,
                                              history_->data(),
                                              H_ ? H_->means_view() : prony::Means{},
                                              slot_beta_.data(),
                                              reference<S_t>());
                return 0;
            });
        }

        step_open_ = true;
    }

    template <typename S_t>
    void PronyRelaxation::advance_typed(const S_t *const relaxed_stress_n, const S_t *const relaxed_stress) {
        SFEM_TRACE_SCOPE("PronyRelaxation::advance");

        if (!step_open_) {
            SFEM_ERROR("PronyRelaxation::advance: no step is open; call begin_step first\n");
        }

        if (series_.n_terms() > 0 && n_elements_ > 0 && (!relaxed_stress_n || !relaxed_stress)) {
            SFEM_ERROR("PronyRelaxation::advance: a series with terms needs both relaxed stresses\n");
        }

        update_slots(0, n_live_, slot_alpha_.data(), slot_b_.data(), slot_beta_.data(), relaxed_stress_n, relaxed_stress);

        // A term that relaxed completely is now b_i (S_r^{n+1} - S_r^n), whatever it held.
        for (int i = 0; i < series_.n_terms(); i++) {
            if (!relaxed_[i]) continue;
            coefficient_[i] = b_[i];
            if (slot_[i] >= 0) unstore(i);
        }

        step_open_ = false;
    }

    void PronyRelaxation::reset() {
        n_live_ = 0;
        std::fill(slot_.begin(), slot_.end(), -1);
        std::fill(coefficient_.begin(), coefficient_.end(), real_t(0));
        term_of_slot_.clear();
        slot_beta_.clear();
        // The history is zero again: the next step's stress is the new R.
        reference_full_.reset();
        reference_narrow_.reset();
        slot_variance_.clear();
        zero_history();
        gamma_     = 1;
        step_open_ = false;
    }

    real_t PronyRelaxation::budget_step(const int s) const {
        const double E = static_cast<double>(options_.history_error_budget);
        const int    i = term_of_slot_[s];
        const double a = static_cast<double>(alpha_[i]);
        if (!(E > 0) || relaxed_[i] || !(a > 0) || budget_terms_ == 0) return 0;
        // Term i's share of E^2, as the stress reads it (alpha_i H_i), against the variance it
        // holds decayed to the horizon and what this write and the r after it add at a step h:
        //     a^(2(r+1)) V + h^2 / 6 sum_{k<=r} a^(2k) <= E^2 / (K a^2).
        const double share = E * E / (budget_terms_ * a * a);
        const double la2   = 2 * std::log(a);  // log a^2, <= 0
        double       decay = 0, gain = 0;
        if (la2 == 0) {
            decay = 1;
            gain  = steps_left_ < 0 ? std::numeric_limits<double>::infinity() : steps_left_ + 1;
        } else if (steps_left_ < 0) {
            gain = 1 / -std::expm1(la2);
        } else {
            decay = std::exp((steps_left_ + 1) * la2);
            gain  = std::expm1((steps_left_ + 1) * la2) / std::expm1(la2);
        }
        const double room = share - decay * static_cast<double>(slot_variance_[s]);
        const double h    = std::sqrt(6 * std::max(room, 0.0) / gain);
        // The largest power of two at most h; the finest normal one when nothing is left, which
        // the store raises to its finest step (prony::write_step).
        if (!(h >= std::numeric_limits<real_t>::min())) return std::numeric_limits<real_t>::min();
        return static_cast<real_t>(std::ldexp(1.0, std::ilogb(h)));
    }

    real_t PronyRelaxation::rounding_variance(const int i) const {
        return slot_[i] >= 0 && slot_[i] < (int)slot_variance_.size() ? slot_variance_[slot_[i]] : real_t(0);
    }

    real_t PronyRelaxation::stress_error_estimate() const {
        double sum = 0;
        for (int s = 0; s < (int)slot_variance_.size() && s < n_live_; s++) {
            const double a = static_cast<double>(alpha_[term_of_slot_[s]]);
            sum += a * a * static_cast<double>(slot_variance_[s]);
        }
        return static_cast<real_t>(std::sqrt(sum));
    }

    void PronyRelaxation::decode_history(const int           i,
                                         real_t *const       values,
                                         const real_t *const relaxed_stress_n,
                                         const real_t *const relaxed_stress_prev) const {
        const ptrdiff_t n = static_cast<ptrdiff_t>(n_components_) * n_qp_ * n_elements_;
        if (slot_[i] >= 0) {
            H_->decode(slot_[i], values);
            const real_t beta = slot_beta_[slot_[i]];
            if (beta == 0) return;
            // H = G + beta (S_n - R), R brought to the host.
            const std::vector<real_t> R = reference_full_ ? on_host(reference_full_->data(), n, options_.execution_space)
                                                          : on_host(reference_narrow_->data(), n, options_.execution_space);
            for (ptrdiff_t k = 0; k < n; k++) values[k] += beta * (relaxed_stress_n[k] - R[k]);
        } else if (coefficient_[i] != 0) {
            for (ptrdiff_t k = 0; k < n; k++) values[k] = coefficient_[i] * (relaxed_stress_n[k] - relaxed_stress_prev[k]);
        } else {
            std::fill(values, values + n, real_t(0));
        }
    }

    void PronyRelaxation::squared_norms(const real_t *const relaxed_stress_n,
                                        const real_t *const relaxed_stress_prev,
                                        const int           n_diagonal,
                                        real_t *const       out) const {
        squared_norms_typed(relaxed_stress_n, relaxed_stress_prev, n_diagonal, out);
    }

#if SFEM_REAL_T_IS_FLOAT64
    void PronyRelaxation::squared_norms(const float *const relaxed_stress_n,
                                        const float *const relaxed_stress_prev,
                                        const int          n_diagonal,
                                        real_t *const      out) const {
        squared_norms_typed(relaxed_stress_n, relaxed_stress_prev, n_diagonal, out);
    }
#endif

    template <typename S_t>
    void PronyRelaxation::squared_norms_typed(const S_t *const relaxed_stress_n,
                                              const S_t *const relaxed_stress_prev,
                                              const int        n_diagonal,
                                              real_t *const    out) const {
        SFEM_TRACE_SCOPE("PronyRelaxation::squared_norms");
        const int n_terms = series_.n_terms();
        std::fill(out, out + n_terms, real_t(0));
        if (n_elements_ == 0 || n_terms == 0) return;
        const ptrdiff_t rows = static_cast<ptrdiff_t>(n_components_) * n_qp_;

        // The stored terms, by slot; then the terms held as a coefficient on the last increment.
        norm_slots_.assign(n_live_, real_t(0));
        real_t *const slots     = norm_slots_.data();
        real_t        increment = 0;
        bool                any_coefficient = false;
        for (int i = 0; i < n_terms; i++) any_coefficient = any_coefficient || (slot_[i] < 0 && coefficient_[i] != 0);
#ifdef SFEM_ENABLE_CUDA
        if (options_.execution_space == EXECUTION_SPACE_DEVICE) {
            if (!norm_scratch_) norm_scratch_ = create_buffer<real_t>(cu_prony_max_terms(), options_.execution_space);
            std::vector<prony::PackedTensor> packed;
            if (is_packed(options_.history_storage)) {
                for (int s = 0; s < n_live_; s++) packed.push_back(H_->packed(s));
            }
            if ((n_live_ > 0 && is_packed(options_.history_storage) &&
                 cu_prony_packed_squared_norms(n_live_,
                                               packed.data(),
                                               n_qp_,
                                               n_diagonal,
                                               slot_beta_.data(),
                                               (int)sizeof(S_t),
                                               relaxed_stress_n,
                                               reference<S_t>(),
                                               norm_scratch_->data(),
                                               slots,
                                               options_.stream) != SFEM_SUCCESS) ||
                (n_live_ > 0 && !is_packed(options_.history_storage) && cu_prony_squared_norms(options_.history_storage,
                                                       n_live_,
                                                       rows,
                                                       n_elements_,
                                                       n_qp_,
                                                       n_diagonal,
                                                       H_->raw(),
                                                       H_->scales(),
                                                       H_->means_view(),
                                                       slot_beta_.data(),
                                                       (int)sizeof(S_t),
                                                       relaxed_stress_n,
                                                       reference<S_t>(),
                                                       norm_scratch_->data(),
                                                       slots,
                                                       options_.stream) != SFEM_SUCCESS) ||
                (any_coefficient && cu_prony_squared_increment(rows,
                                                               n_elements_,
                                                               n_qp_,
                                                               n_diagonal,
                                                               (int)sizeof(S_t),
                                                               relaxed_stress_n,
                                                               relaxed_stress_prev,
                                                               norm_scratch_->data(),
                                                               &increment,
                                                               options_.stream) != SFEM_SUCCESS)) {
                SFEM_ERROR("PronyRelaxation::squared_norms failed on the device\n");
            }
        } else
#endif
        {
            if (n_live_ > 0 && is_packed(options_.history_storage)) {
                // Host only here: a device store goes through the device branch above.
                std::vector<prony::PackedTensor> H(n_live_);
                for (int s = 0; s < n_live_; s++) H[s] = H_->packed(s);
                prony::squared_norms_packed(
                        n_live_, H.data(), n_qp_, n_diagonal, slot_beta_.data(), relaxed_stress_n, reference<S_t>(), slots);
            } else if (n_live_ > 0) {
                dispatch_history_codec(options_.history_storage, [&](auto h_codec) {
                    using HCodec = decltype(h_codec);
                    prony::squared_norms<HCodec>(n_live_,
                                                 rows,
                                                 n_elements_,
                                                 n_qp_,
                                                 n_diagonal,
                                                 H_->data<HCodec>(),
                                                 H_->scales(),
                                                 H_->means_view(),
                                                 slot_beta_.data(),
                                                 relaxed_stress_n,
                                                 reference<S_t>(),
                                                 slots);
                    return 0;
                });
            }
            if (any_coefficient) {
                increment = prony::squared_increment(rows, n_elements_, n_qp_, n_diagonal, relaxed_stress_n, relaxed_stress_prev);
            }
        }
        for (int i = 0; i < n_terms; i++) {
            if (slot_[i] >= 0) {
                out[i] = slots[slot_[i]];
            } else if (coefficient_[i] != 0) {
                out[i] = coefficient_[i] * coefficient_[i] * increment;
            }
        }
    }

    std::size_t PronyRelaxation::bytes() const { return history_bytes() + reference_bytes() + frozen_bytes(); }

    std::size_t PronyRelaxation::history_bytes() const { return H_ ? H_->bytes() : 0; }

    std::size_t PronyRelaxation::history_packed_bytes() const { return H_ ? H_->packed_bytes() : 0; }

    std::size_t PronyRelaxation::reference_bytes() const {
        return reference_full_ ? reference_full_->size() * sizeof(real_t)
                               : reference_narrow_ ? reference_narrow_->size() * sizeof(float) : 0;
    }

    std::size_t PronyRelaxation::frozen_bytes() const { return history_->size() * sizeof(real_t); }

    int PronyRelaxation::write_state(const std::string &prefix) const {
        if (step_open_) {
            fprintf(stderr, "PronyRelaxation::write_state: a step is open\n");
            return SFEM_FAILURE;
        }
        const int                                     n_terms = static_cast<int>(slot_.size());
        std::vector<std::pair<std::string, double>> numbers = {
                {"n_terms", (double)n_terms},
                {"n_components", (double)n_components_},
                {"n_qp", (double)n_qp_},
                {"n_elements", (double)n_elements_},
                {"storage", (double)static_cast<int>(options_.history_storage)},
                {"temperature", (double)temperature_},
                {"n_live", (double)n_live_},
                {"n_tensors", (double)(H_ ? H_->n_tensors() : 0)},
                {"reference_full", reference_full_ ? 1.0 : 0.0},
                {"reference_narrow", reference_narrow_ ? 1.0 : 0.0},
                {"writes", (double)writes_}};
        for (int i = 0; i < n_terms; i++) {
            numbers.push_back({"slot_" + std::to_string(i), (double)slot_[i]});
            numbers.push_back({"coefficient_" + std::to_string(i), (double)coefficient_[i]});
        }
        for (size_t s = 0; s < term_of_slot_.size(); s++) {
            numbers.push_back({"term_of_slot_" + std::to_string(s), (double)term_of_slot_[s]});
            numbers.push_back({"slot_beta_" + std::to_string(s), (double)slot_beta_[s]});
            if (s < slot_variance_.size()) numbers.push_back({"slot_variance_" + std::to_string(s), (double)slot_variance_[s]});
        }
        numbers.push_back({"n_slot_terms", (double)term_of_slot_.size()});
        if (write_state_numbers(smesh::Path(prefix + ".txt"), numbers)) return SFEM_FAILURE;
        if (H_ && H_->n_tensors() > 0 && H_->write_state(prefix + "_H")) return SFEM_FAILURE;
        if (reference_full_ && write_state_buffer(smesh::Path(prefix + "_R.raw"), reference_full_)) return SFEM_FAILURE;
        if (reference_narrow_ && write_state_buffer(smesh::Path(prefix + "_R.float32"), reference_narrow_)) return SFEM_FAILURE;
        return SFEM_SUCCESS;
    }

    int PronyRelaxation::read_state(const std::string &prefix) {
        std::map<std::string, double> numbers;
        if (read_state_numbers(smesh::Path(prefix + ".txt"), numbers)) return SFEM_FAILURE;
        auto get = [&](const std::string &name, double *const v) { return state_number(numbers, name.c_str(), v); };
        double n_terms = 0, n_components = 0, n_qp = 0, n_elements = 0, storage = 0, temperature = 0, n_live = 0,
               n_tensors = 0, ref_full = 0, ref_narrow = 0, n_slot_terms = 0;
        if (get("n_terms", &n_terms) || get("n_components", &n_components) || get("n_qp", &n_qp) ||
            get("n_elements", &n_elements) || get("storage", &storage) || get("temperature", &temperature) ||
            get("n_live", &n_live) || get("n_tensors", &n_tensors) || get("reference_full", &ref_full) ||
            get("reference_narrow", &ref_narrow) || get("n_slot_terms", &n_slot_terms)) {
            return SFEM_FAILURE;
        }
        if ((int)n_terms != (int)slot_.size() || (int)n_components != n_components_ || (int)n_qp != n_qp_ ||
            (ptrdiff_t)n_elements != n_elements_ || (int)storage != static_cast<int>(options_.history_storage)) {
            fprintf(stderr, "PronyRelaxation::read_state: %s was saved from another series, shape or storage\n", prefix.c_str());
            return SFEM_FAILURE;
        }
        for (int i = 0; i < (int)n_terms; i++) {
            double s = 0, c = 0;
            if (get("slot_" + std::to_string(i), &s) || get("coefficient_" + std::to_string(i), &c)) return SFEM_FAILURE;
            slot_[i]        = (int)s;
            coefficient_[i] = (real_t)c;
        }
        term_of_slot_.assign((size_t)n_slot_terms, -1);
        slot_beta_.assign((size_t)n_slot_terms, 0);
        for (size_t s = 0; s < term_of_slot_.size(); s++) {
            double t = 0, b = 0;
            if (get("term_of_slot_" + std::to_string(s), &t) || get("slot_beta_" + std::to_string(s), &b)) return SFEM_FAILURE;
            term_of_slot_[s] = (int)t;
            slot_beta_[s]    = (real_t)b;
        }
        // The error budget's variances; states saved before it, or without one, had none.
        slot_variance_.assign((size_t)n_slot_terms, 0);
        for (size_t s = 0; s < slot_variance_.size(); s++) {
            double v = 0;
            const std::string name = "slot_variance_" + std::to_string(s);
            if (numbers.count(name)) get(name, &v);
            slot_variance_[s] = (real_t)v;
        }
        temperature_ = (real_t)temperature;
        n_live_      = (int)n_live;
        // The stochastic rounding's seed goes on from where it was; states saved before it had none.
        double writes = 0;
        if (numbers.count("writes")) get("writes", &writes);
        writes_ = (uint64_t)writes;
        if ((int)n_tensors > 0) {
            // A store of exactly the saved shape, its bytes read as they were written.
            H_ = std::make_shared<QuadratureState>((int)n_tensors,
                                                   n_components_,
                                                   n_qp_,
                                                   n_elements_,
                                                   options_.history_storage,
                                                   options_.execution_space,
                                                   options_.history_elements_per_mean,
                                                   options_.history_tolerance,
                                                   options_.stream);
            if (H_->read_state(prefix + "_H")) return SFEM_FAILURE;
        }
        const ptrdiff_t n = static_cast<ptrdiff_t>(n_components_) * n_qp_ * n_elements_;
        reference_full_.reset();
        reference_narrow_.reset();
        if (ref_full != 0) {
            reference_full_ = create_buffer<real_t>(n, options_.execution_space);
            if (read_state_buffer(smesh::Path(prefix + "_R.raw"), reference_full_)) return SFEM_FAILURE;
        }
        if (ref_narrow != 0) {
            reference_narrow_ = create_buffer<float>(n, options_.execution_space);
            if (read_state_buffer(smesh::Path(prefix + "_R.float32"), reference_narrow_)) return SFEM_FAILURE;
        }
        step_open_ = false;
        return SFEM_SUCCESS;
    }

}  // namespace sfem
