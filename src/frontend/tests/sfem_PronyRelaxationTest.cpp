// The material-independent half of Prony viscoelasticity, against closed forms.
//
// `PronyRelaxation` is pointwise: every (component, point, element) evolves on
// its own, so a store of many elements driven by a scalar stress history times
// a per-entry amplitude must reproduce the scalar hereditary integral at every
// entry.  For a stress that is linear in time over each step that integral is
//
//     H_i(t_{n+1}) = exp(-dt/tau_i) H_i(t_n) + g_i tau_i/dt (1 - exp(-dt/tau_i)) (S_{n+1} - S_n),
//
// which is the linear-interpolation recursion exactly, so it must match to
// round-off for any sequence of step lengths.  The midpoint recursion is
// second order and is checked by its convergence rate.

#include "sfem_test.hpp"

#include "sfem_Checkpoint.hpp"
#include "sfem_HistoryStorage.hpp"
#include "sfem_PronyRelaxation.hpp"
#include "sfem_QuadratureState.hpp"
#include "sfem_prony_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

    constexpr int       N_COMPONENTS = 6;
    constexpr int       N_QP         = 8;
    constexpr ptrdiff_t N_ELEMENTS   = 100;  // one full block and a remainder
    constexpr ptrdiff_t N_ENTRIES    = N_COMPONENTS * N_QP * N_ELEMENTS;

    sfem::PronySeries series() { return sfem::PronySeries({0.3, 0.25, 0.15}, {0.1, 1.0, 10.0}); }

    // A spread of signs and magnitudes, and a per-element range of eight
    // decades, so a codec that scales per element is exercised where it matters.
    std::vector<real_t> amplitudes() {
        std::vector<real_t> a(N_ENTRIES);
        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
            const ptrdiff_t e = k % N_ELEMENTS;
            const real_t    m = std::pow(real_t(10), real_t(e % 9) - 3);
            a[k]              = m * (real_t(1) + real_t((k * 37) % 11) / 7) * ((k % 3) ? 1 : -1);
        }
        return a;
    }

    // A ramp to 1 over [0, t_ramp], then held.  Piecewise linear, so the
    // linear-interpolation recursion is exact on any grid that has t_ramp on it.
    real_t ramp(const real_t t, const real_t t_ramp) { return std::min(t / t_ramp, real_t(1)); }

    // H_i of the scalar ramp history, in closed form.
    real_t exact_H(const sfem::PronySeries &s, const int i, const real_t t, const real_t t_ramp) {
        const real_t tau = s.tau(i);
        const real_t k   = 1 / t_ramp;
        if (t <= t_ramp) return s.g(i) * k * tau * (1 - std::exp(-t / tau));
        return s.g(i) * k * tau * (1 - std::exp(-t_ramp / tau)) * std::exp(-(t - t_ramp) / tau);
    }

    // Total algorithmic stress, g_inf S + sum_i H_i, of the scalar history.
    real_t exact_stress(const sfem::PronySeries &s, const real_t t, const real_t t_ramp) {
        real_t sigma = s.g_inf() * ramp(t, t_ramp);
        for (int i = 0; i < s.n_terms(); i++) sigma += exact_H(s, i, t, t_ramp);
        return sigma;
    }

    // Drive `relaxation` through the ramp on the grid `times` (times[0] = 0) and
    // return, per step, the max over entries of the relative error of the
    // algorithmic stress gamma S + S_hist.
    //
    // The relaxed stress is the caller's to evaluate at both ends of a step, as
    // an operator evaluates it from the displacements; here it is the scalar
    // history times the amplitudes, at the previous and the current time.
    //
    // S_t is the type the stresses are handed over in: real_t, or float as the
    // float32 stress slots hold them.
    //
    // With a `prestress` p, the relaxed stress is a (p + ramp) and the history
    // starts at rest there, as after a reset under a held load: the equilibrium
    // part carries g_inf p on top of the ramp's stress.
    template <typename S_t = real_t>
    real_t drive(sfem::PronyRelaxation &relaxation, const std::vector<real_t> &times, const real_t t_ramp, const real_t prestress = 0) {
        const auto          a = amplitudes();
        std::vector<S_t>    S(N_ENTRIES), S_n(N_ENTRIES), S_prev(N_ENTRIES);
        real_t              worst = 0;

        for (size_t n = 1; n < times.size(); n++) {
            const real_t t  = times[n];
            const real_t dt = times[n] - times[n - 1];

            const real_t s_n = prestress + ramp(times[n - 1], t_ramp);
            for (ptrdiff_t k = 0; k < N_ENTRIES; k++) S_n[k] = static_cast<S_t>(a[k] * s_n);
            // The stress the last step started from: what the caller's other slot holds.
            relaxation.begin_step(t, dt, S_n.data(), n > 1 ? S_prev.data() : nullptr);

            const real_t s = prestress + ramp(t, t_ramp);
            for (ptrdiff_t k = 0; k < N_ENTRIES; k++) S[k] = static_cast<S_t>(a[k] * s);

            const real_t *const hist  = relaxation.history();
            const real_t        exact = exact_stress(relaxation.series(), t, t_ramp) + relaxation.series().g_inf() * prestress;
            for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
                // The operator's current stress is real_t whatever the slots hold.
                const real_t computed = relaxation.gamma() * (a[k] * s) + hist[k];
                const real_t error    = std::abs(computed - a[k] * exact) / std::abs(a[k]);
                if (!(error <= worst)) worst = error;  // one that is not a number counts
            }

            relaxation.advance(S_n.data(), S.data());
            S_prev = S_n;
        }

        return worst;
    }

    // The relaxed stresses after `drive` on `times`: the one the next step
    // starts from and the one the last step started from, as decode_history takes them.
    std::vector<real_t> stress_at(const real_t t, const real_t t_ramp, const real_t prestress = 0) {
        const auto          a = amplitudes();
        std::vector<real_t> S(N_ENTRIES);
        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) S[k] = a[k] * (prestress + ramp(t, t_ramp));
        return S;
    }

    std::vector<real_t> uniform_grid(const real_t t_end, const int n) {
        std::vector<real_t> t(n + 1);
        for (int i = 0; i <= n; i++) t[i] = t_end * i / n;
        return t;
    }

}  // namespace

int test_the_instantaneous_response_before_any_step() {
    sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS);
    SFEM_TEST_ASSERT(relaxation.gamma() == 1);
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) SFEM_TEST_ASSERT(relaxation.history()[k] == 0);
    return SFEM_TEST_SUCCESS;
}

int test_the_weights_have_their_limits() {
    const auto                           s = series();
    std::vector<real_t>                  alpha(s.n_terms()), b(s.n_terms());
    sfem::LinearInterpolationIntegrator linear;

    // dt -> 0 recovers the instantaneous response, gamma -> 1.
    linear.weights(s, real_t(1e-12), alpha.data(), b.data());
    real_t gamma = s.g_inf();
    for (int i = 0; i < s.n_terms(); i++) gamma += b[i];
    SFEM_TEST_APPROXEQ(gamma, real_t(1), real_t(1e-10));

    // dt -> infinity relaxes every term, gamma -> g_inf, and no weight is
    // dropped to get there.
    linear.weights(s, real_t(1e6), alpha.data(), b.data());
    gamma = s.g_inf();
    for (int i = 0; i < s.n_terms(); i++) gamma += b[i];
    SFEM_TEST_APPROXEQ(gamma, s.g_inf(), real_t(1e-5));
    for (int i = 0; i < s.n_terms(); i++) SFEM_TEST_ASSERT(alpha[i] == 0 || alpha[i] < real_t(1e-30));
    return SFEM_TEST_SUCCESS;
}

int test_linear_interpolation_is_exact_for_a_ramp() {
    sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS);
    const real_t          err = drive(relaxation, uniform_grid(20, 40), 1);
    SFEM_TEST_ASSERT(err < sfem::test::tol(1e-12, 6e-7));
    return SFEM_TEST_SUCCESS;
}

int test_variable_steps_stay_exact() {
    // Steps that double then shrink: the recursion carries no assumption that
    // dt is fixed, and retrying a step with another dt before committing is
    // allowed.
    std::vector<real_t> t{0, real_t(0.25), real_t(0.5), 1};
    real_t              dt = real_t(0.125);
    while (t.back() < 30) {
        t.push_back(t.back() + dt);
        dt = dt < 4 ? dt * 2 : real_t(0.3);
    }

    sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS);
    const std::vector<real_t> at_rest(N_ENTRIES, 0);
    relaxation.begin_step(0, 5, at_rest.data());  // a trial that is retried below
    const real_t err = drive(relaxation, t, 1);
    SFEM_TEST_ASSERT(err < sfem::test::tol(1e-12, 6e-7));
    return SFEM_TEST_SUCCESS;
}

int test_completely_relaxed_terms_are_not_stored() {
    // A term a thousand times faster than the step relaxes completely within
    // it and is held as a coefficient, not a tensor.  Shrinking the step ten
    // thousand times in the middle of the ramp brings it back -- materialised
    // from that coefficient -- and growing it again lets it go.  The history
    // stays the closed form throughout.
    const sfem::PronySeries fast({real_t(0.3), real_t(0.25), real_t(0.15)}, {real_t(1e-3), real_t(1), real_t(10)});
    const real_t            t_ramp = 20;

    std::vector<real_t> coarse{0}, fine, again;
    while (coarse.back() < 5) coarse.push_back(coarse.back() + 1);
    fine = coarse;
    for (int k = 0; k < 20; k++) fine.push_back(fine.back() + real_t(1e-4));
    again = fine;
    while (again.back() < 15) again.push_back(again.back() + 1);  // inside the ramp: no kink off the grid

    sfem::PronyRelaxation coarse_run(fast, N_COMPONENTS, N_QP, N_ELEMENTS);
    SFEM_TEST_ASSERT(drive(coarse_run, coarse, t_ramp) < sfem::test::tol(1e-12, 8e-8));
    SFEM_TEST_ASSERT(coarse_run.n_stored_terms() == 2);

    sfem::PronyRelaxation fine_run(fast, N_COMPONENTS, N_QP, N_ELEMENTS);
    SFEM_TEST_ASSERT(drive(fine_run, fine, t_ramp) < sfem::test::tol(1e-12, 4e-7));
    SFEM_TEST_ASSERT(fine_run.n_stored_terms() == 3);

    sfem::PronyRelaxation again_run(fast, N_COMPONENTS, N_QP, N_ELEMENTS);
    SFEM_TEST_ASSERT(drive(again_run, again, t_ramp) < sfem::test::tol(1e-12, 4e-7));
    SFEM_TEST_ASSERT(again_run.n_stored_terms() == 2);
    return SFEM_TEST_SUCCESS;
}

int test_bytes_by_part() {
    // Two terms still relaxing and one held as a coefficient on the last
    // increment, which the stress slots hold: H holds two tensors, the frozen
    // history one in real_t.  With a horizon that makes the slowest term a
    // remainder, R adds one tensor in the stresses' type.
    const sfem::PronySeries fast({real_t(0.3), real_t(0.25), real_t(0.15)}, {real_t(1e-3), real_t(1), real_t(10)});
    std::vector<real_t>     grid{0};
    while (grid.back() < 5) grid.push_back(grid.back() + 1);

    sfem::PronyRelaxation::Options options;
    options.history_storage = sfem::HistoryStorage::INT8_SCALED;
    sfem::PronyRelaxation relaxation(fast, N_COMPONENTS, N_QP, N_ELEMENTS, options);
    drive(relaxation, grid, 20);
    SFEM_TEST_ASSERT(relaxation.n_stored_terms() == 2);

    const size_t tensor = size_t(N_ENTRIES) * sfem::bytes_per_value(options.history_storage) + size_t(N_ELEMENTS) * sizeof(scaling_t);
    SFEM_TEST_ASSERT(relaxation.history_bytes() == 2 * tensor);
    SFEM_TEST_ASSERT(relaxation.reference_bytes() == 0);
    SFEM_TEST_ASSERT(relaxation.frozen_bytes() == size_t(N_ENTRIES) * sizeof(real_t));
    SFEM_TEST_ASSERT(relaxation.bytes() == 2 * tensor + size_t(N_ENTRIES) * sizeof(real_t));

    options.remainder_horizon = 5;
    sfem::PronyRelaxation remainder(fast, N_COMPONENTS, N_QP, N_ELEMENTS, options);
    drive(remainder, grid, 20);
    SFEM_TEST_ASSERT(remainder.remainder(2) && !remainder.remainder(1));
    SFEM_TEST_ASSERT(remainder.reference_bytes() == size_t(N_ENTRIES) * sizeof(real_t));
    SFEM_TEST_ASSERT(remainder.bytes() == 2 * tensor + 2 * size_t(N_ENTRIES) * sizeof(real_t));
    return SFEM_TEST_SUCCESS;
}

int test_midpoint_is_second_order() {
    // On a smooth history (a ramp that does not end before the grid) the midpoint recursion
    // converges at second order.
    const int coarsest = sizeof(real_t) == 4 ? 20 : 80;  // steps; the errors above the rounding
    real_t    errors[3];
    for (int r = 0; r < 3; r++) {
        sfem::PronyRelaxation::Options options;
        options.integrator = std::make_shared<sfem::MidpointIntegrator>();
        sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
        errors[r] = drive(relaxation, uniform_grid(2, coarsest << r), 2);
    }

    const real_t rate0 = std::log2(errors[0] / errors[1]);
    const real_t rate1 = std::log2(errors[1] / errors[2]);
    SFEM_TEST_ASSERT(rate0 > real_t(1.9) && rate1 > real_t(1.9));
    return SFEM_TEST_SUCCESS;
}

int test_wlf_shifts_time_and_nothing_else() {
    // At a temperature with shift a_T, a step dt advances the reduced time
    // dt / a_T: the history at time t equals the unshifted history at t / a_T.
    const real_t C1 = real_t(8.86), C2 = real_t(101.6), T_ref = 0, T = 10;
    auto         wlf = std::make_shared<sfem::WLFShift>(C1, C2, T_ref);
    const real_t a_T = wlf->factor(T);
    SFEM_TEST_ASSERT(a_T < 1);  // warmer than the reference relaxes faster
    SFEM_TEST_APPROXEQ(std::log10(a_T), -C1 * (T - T_ref) / (C2 + T - T_ref), real_t(1e-14));

    sfem::PronyRelaxation::Options options;
    options.shift       = wlf;
    options.temperature = T;
    sfem::PronyRelaxation shifted(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    sfem::PronyRelaxation reference(series(), N_COMPONENTS, N_QP, N_ELEMENTS);

    auto grid    = uniform_grid(10, 25);
    auto reduced = grid;
    for (auto &t : reduced) t /= a_T;

    // The ramp lives in reduced time too, so the two runs see one history.
    drive(shifted, grid, a_T * real_t(0.8));
    drive(reference, reduced, real_t(0.8));

    std::vector<real_t> h0(N_ENTRIES), h1(N_ENTRIES);
    const auto          S_n = stress_at(grid.back(), real_t(0.8) * a_T), S_prev = stress_at(grid[grid.size() - 2], real_t(0.8) * a_T);
    for (int i = 0; i < series().n_terms(); i++) {
        shifted.decode_history(i, h0.data(), S_n.data(), S_prev.data());
        reference.decode_history(i, h1.data(), S_n.data(), S_prev.data());
        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
            SFEM_TEST_ASSERT(std::abs(h0[k] - h1[k]) <= sfem::test::tol(1e-12, 1e-5) * (std::abs(h1[k]) + 1e-30));
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_every_codec_round_trips_within_its_bound() {
    const auto         a = amplitudes();
    const sfem::HistoryStorage formats[] = {sfem::HistoryStorage::FULL,
                                            sfem::HistoryStorage::FLOAT32,
                                            sfem::HistoryStorage::FLOAT16_SCALED,
                                            sfem::HistoryStorage::INT16_SCALED,
                                            sfem::HistoryStorage::INT8_SCALED};
    // Relative to the max-abs of the tensor of an element: what a per-element
    // scale can promise.
    const real_t bounds[] = {0, real_t(6e-8), real_t(1e-3), real_t(2e-5), real_t(4.5e-3)};

    for (int f = 0; f < 5; f++) {
        sfem::QuadratureState state(2, N_COMPONENTS, N_QP, N_ELEMENTS, formats[f]);
        state.encode(1, a.data());

        std::vector<real_t> back(N_ENTRIES);
        state.decode(1, back.data());

        std::vector<real_t> max_abs(N_ELEMENTS, 0);
        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
            max_abs[k % N_ELEMENTS] = std::max(max_abs[k % N_ELEMENTS], std::abs(a[k]));
        }

        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
            const real_t rel = std::abs(back[k] - a[k]) / max_abs[k % N_ELEMENTS];
            if (!(rel <= bounds[f])) {
                printf("%s: entry %ld relative error %g above %g\n", sfem::to_string(formats[f]), (long)k, rel, bounds[f]);
                return SFEM_TEST_FAILURE;
            }
        }

        // Tensor 0 was never written and is still zero.
        state.decode(0, back.data());
        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) SFEM_TEST_ASSERT(back[k] == 0);

        // Scales for the scaled formats only.
        SFEM_TEST_ASSERT(state.bytes() == size_t(2 * N_ENTRIES) * sfem::bytes_per_value(formats[f]) +
                                                  (sfem::is_scaled(formats[f]) ? size_t(2 * N_ELEMENTS) * sizeof(scaling_t) : 0));
        SFEM_TEST_ASSERT((state.scales() != nullptr) == sfem::is_scaled(formats[f]));
    }
    return SFEM_TEST_SUCCESS;
}


// The grid format: every value of a tensor on one power-of-two grid from the tolerance and the
// tensor's largest magnitude, so the error is absolute, the same for every entry.
int test_grid_round_trips_within_its_tolerance() {
    const auto   a   = amplitudes();
    const real_t tol = real_t(1e-6);
    real_t       M   = 0;
    for (const real_t v : a) M = std::max(M, std::abs(v));

    sfem::QuadratureState state(2, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::QUANT_GRID, sfem::EXECUTION_SPACE_HOST, 0, tol);
    state.encode(1, a.data());
    std::vector<real_t> back(N_ENTRIES);
    state.decode(1, back.data());
    real_t worst = 0;
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) worst = std::max(worst, std::abs(back[k] - a[k]));
    printf("  quant_grid: worst error %.3e of max %.3e (tolerance %.0e), step %.3e\n",
           (double)worst,
           (double)M,
           (double)tol,
           (double)state.scales()[2]);
    SFEM_TEST_ASSERT(worst <= tol * M);
    // The step is a power of two no larger than twice the tolerance.
    const real_t step = state.scales()[2];
    int exponent = 0;
    SFEM_TEST_ASSERT(step <= 2 * tol * M && step > tol * M && std::frexp(step, &exponent) == real_t(0.5));

    state.decode(0, back.data());
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) SFEM_TEST_ASSERT(back[k] == 0);
    SFEM_TEST_ASSERT(state.bytes() == size_t(2 * N_ENTRIES) * 4 + 4 * sizeof(scaling_t));
    return SFEM_TEST_SUCCESS;
}

namespace {
    // `steps` writes of tensor 0 of a grid store holding `a`, each adding `delta` (b = 1, alpha = 1):
    // returns the decoded tensor.
    std::vector<real_t> grid_accumulate(const std::vector<real_t> &a,
                                        const real_t               tol,
                                        const real_t               delta,
                                        const int                  steps,
                                        const sfem::HistoryRounding rounding) {
        sfem::QuadratureState state(1, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::QUANT_GRID, sfem::EXECUTION_SPACE_HOST, 0, tol);
        state.encode(0, a.data());
        const std::vector<real_t> S_n(N_ENTRIES, 0), S_new(N_ENTRIES, delta);
        const real_t              one = 1;
        for (int n = 0; n < steps; n++) {
            sfem::prony::advance<sfem::GridCodec, real_t>(1,
                                                  N_COMPONENTS * N_QP,
                                                  N_ELEMENTS,
                                                  &one,
                                                  &one,
                                                  S_n.data(),
                                                  S_new.data(),
                                                  state.data<sfem::GridCodec>(),
                                                  state.scales(),
                                                  sfem::prony::Means{},
                                                  nullptr,
                                                  nullptr,
                                                  tol,
                                                  rounding,
                                                  0x5851f42d4c957f2dull * (n + 1));
        }
        std::vector<real_t> back(N_ENTRIES);
        state.decode(0, back.data());
        return back;
    }
}  // namespace

int test_stochastic_rounding_keeps_increments_below_a_step() {
    // An increment of a tenth of a step, a thousand times: rounded to the nearest every write
    // loses it entirely; rounded stochastically it arrives on average, with an error that walks
    // (about step sqrt(steps) / 3 per value), and the same on any thread count.
    const auto   a     = amplitudes();
    // In float32 coarser: a tenth of a step has to be a number next to the largest value.
    const real_t tol   = sfem::by_precision<real_t>(1e-6, 1e-3);
    real_t       M     = 0;
    for (const real_t v : a) M = std::max(M, std::abs(v));
    const real_t step  = sfem::prony::grid_step(M, tol);
    const real_t delta = step / 10;
    const int    steps = 1000;

    sfem::QuadratureState coded(1, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::QUANT_GRID, sfem::EXECUTION_SPACE_HOST, 0, tol);
    coded.encode(0, a.data());
    std::vector<real_t> start(N_ENTRIES);
    coded.decode(0, start.data());

    const auto nearest = grid_accumulate(a, tol, delta, steps, sfem::HistoryRounding::NEAREST);
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) SFEM_TEST_ASSERT(nearest[k] == start[k]);

    const auto stochastic = grid_accumulate(a, tol, delta, steps, sfem::HistoryRounding::STOCHASTIC);
    real_t     mean = 0, worst = 0;
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
        const real_t e = stochastic[k] - (start[k] + steps * delta);
        mean += e;
        worst = std::max(worst, std::abs(e));
    }
    mean /= N_ENTRIES;
    printf("  %d increments of step/10: nearest kept 0; stochastic mean error %.3f steps, worst %.1f steps\n",
           steps,
           (double)(mean / step),
           (double)(worst / step));
    SFEM_TEST_ASSERT(std::abs(mean) < step);
    SFEM_TEST_ASSERT(worst < 10 * step * std::sqrt(real_t(steps)) / 3);

#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto serial = grid_accumulate(a, tol, delta, 20, sfem::HistoryRounding::STOCHASTIC);
    omp_set_num_threads(7);
    const auto threaded = grid_accumulate(a, tol, delta, 20, sfem::HistoryRounding::STOCHASTIC);
    omp_set_num_threads(max_threads);
    SFEM_TEST_ASSERT(std::memcmp(serial.data(), threaded.data(), N_ENTRIES * sizeof(real_t)) == 0);
#endif
    return SFEM_TEST_SUCCESS;
}

int test_an_unchanged_value_keeps_its_code() {
    // The grid is stable: an update that changes nothing (alpha = 1, no increment) leaves every
    // code as it was, where a per-element scale would re-round it.
    const auto   a   = amplitudes();
    const real_t tol = real_t(1e-6);
    sfem::QuadratureState state(1, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::QUANT_GRID, sfem::EXECUTION_SPACE_HOST, 0, tol);
    state.encode(0, a.data());
    const std::vector<int32_t> before(state.data<sfem::GridCodec>(), state.data<sfem::GridCodec>() + N_ENTRIES);
    const std::vector<real_t>  S(N_ENTRIES, real_t(3));
    const real_t               one = 1, zero = 0;
    for (int n = 0; n < 5; n++) {
        sfem::prony::advance<sfem::GridCodec, real_t>(
                1, N_COMPONENTS * N_QP, N_ELEMENTS, &one, &zero, S.data(), S.data(), state.data<sfem::GridCodec>(), state.scales(),
                sfem::prony::Means{}, nullptr, nullptr, tol);
    }
    SFEM_TEST_ASSERT(std::memcmp(before.data(), state.data<sfem::GridCodec>(), N_ENTRIES * sizeof(int32_t)) == 0);
    return SFEM_TEST_SUCCESS;
}

int test_quant_grid_tracks_full_storage() {
    // Each write rounds a term by at most tol M_i, M_i its largest magnitude over the run, and the
    // recursion carries that forward with weight alpha_i: at most tol M_i / (1 - alpha_i), the
    // same absolute bound for every entry, small or large.
    const real_t tol    = real_t(1e-6);
    const real_t t_ramp = real_t(0.9), dt = real_t(0.3);
    const auto   grid   = uniform_grid(30, 100);
    const auto   a      = amplitudes();
    real_t       a_max  = 0;
    for (const real_t v : a) a_max = std::max(a_max, std::abs(v));

    sfem::PronyRelaxation full(series(), N_COMPONENTS, N_QP, N_ELEMENTS);
    sfem::PronyRelaxation::Options options;
    options.history_storage   = sfem::HistoryStorage::QUANT_GRID;
    options.history_tolerance = tol;
    sfem::PronyRelaxation coded(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    drive(full, grid, t_ramp);
    drive(coded, grid, t_ramp);

    const auto S_n = stress_at(grid.back(), t_ramp), S_prev = stress_at(grid[grid.size() - 2], t_ramp);
    std::vector<real_t> h_full(N_ENTRIES), h_coded(N_ENTRIES);
    for (int i = 0; i < series().n_terms(); i++) {
        full.decode_history(i, h_full.data(), S_n.data(), S_prev.data());
        coded.decode_history(i, h_coded.data(), S_n.data(), S_prev.data());
        real_t worst = 0;
        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) worst = std::max(worst, std::abs(h_coded[k] - h_full[k]));
        const real_t M     = a_max * exact_H(series(), i, t_ramp, t_ramp);
        const real_t bound = tol * M / (1 - std::exp(-dt / series().tau(i)));
        printf("  quant_grid term %d: worst %.3e, bound %.3e\n", i, (double)worst, (double)bound);
        SFEM_TEST_ASSERT(worst <= bound);
    }
    return SFEM_TEST_SUCCESS;
}

int test_packed_bytes_follow_the_spread_of_the_codes() {
    // Constant runs pack to their headers; the full spread of int16 codes to 16 bits a value. As a
    // quant_block store holds them: a 9-byte header a block (base, width, offset), each block's
    // codes in whole 64-bit words, and the code area's slack.
    const ptrdiff_t       ne = 3 * sfem::prony::PACKED_BLOCK + 5;
    const int             nc = 2, nq = 1;
    const size_t          header = 9, slack = smesh::compression::kSlack;
    sfem::QuadratureState state(1, nc, nq, ne, sfem::HistoryStorage::QUANT_GRID, sfem::EXECUTION_SPACE_HOST, 0, real_t(1e-3));
    std::vector<real_t>   v(nc * ne, real_t(7));
    state.encode(0, v.data());
    const size_t blocks = nc * 4;
    SFEM_TEST_ASSERT(state.packed_bytes() == blocks * header + slack + 2 * sizeof(scaling_t));

    sfem::QuadratureState wide(1, nc, nq, ne, sfem::HistoryStorage::INT16_SCALED);
    for (ptrdiff_t k = 0; k < nc * ne; k++) v[k] = (k % 2) ? real_t(1) : real_t(-1);
    wide.encode(0, v.data());
    // Codes -32767 and 32767: a width of 16 bits; the last block's 5 codes, 10 bytes, take 16.
    const size_t packed = nc * (3 * (header + 128 * 2) + (header + 16)) + slack + ne * sizeof(scaling_t);
    SFEM_TEST_ASSERT(wide.packed_bytes() == packed);
    return SFEM_TEST_SUCCESS;
}


// The packed store holds the grid's codes, packed per block of elements: the same values as
// quant_grid, to the bit, in fewer bytes.
int test_packed_decodes_as_the_grid() {
    const auto   a   = amplitudes();
    const real_t tol = real_t(1e-6);
    sfem::QuadratureState grid(2, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::QUANT_GRID, sfem::EXECUTION_SPACE_HOST, 0, tol);
    sfem::QuadratureState packed(2, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::QUANT_BLOCK, sfem::EXECUTION_SPACE_HOST, 0, tol);
    grid.encode(1, a.data());
    packed.encode(1, a.data());
    std::vector<real_t> g(N_ENTRIES), p(N_ENTRIES);
    grid.decode(1, g.data());
    packed.decode(1, p.data());
    SFEM_TEST_ASSERT(std::memcmp(g.data(), p.data(), N_ENTRIES * sizeof(real_t)) == 0);
    packed.decode(0, p.data());
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) SFEM_TEST_ASSERT(p[k] == 0);
    printf("  quant_block holds %zu bytes, quant_grid %zu, for %td values\n", packed.bytes(), grid.bytes(), 2 * N_ENTRIES);
    SFEM_TEST_ASSERT(packed.bytes() < grid.bytes());

    // Driven through a run, nearest rounding: the same history as the grid's, to the bit.
    sfem::PronyRelaxation::Options options;
    options.history_tolerance = tol;
    options.history_storage   = sfem::HistoryStorage::QUANT_GRID;
    sfem::PronyRelaxation on_grid(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    options.history_storage = sfem::HistoryStorage::QUANT_BLOCK;
    sfem::PronyRelaxation on_blocks(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    const auto grid_times = uniform_grid(5, 17);
    drive(on_grid, grid_times, real_t(0.9));
    drive(on_blocks, grid_times, real_t(0.9));
    const auto S_n = stress_at(grid_times.back(), real_t(0.9)), S_prev = stress_at(grid_times[grid_times.size() - 2], real_t(0.9));
    for (int i = 0; i < series().n_terms(); i++) {
        on_grid.decode_history(i, g.data(), S_n.data(), S_prev.data());
        on_blocks.decode_history(i, p.data(), S_n.data(), S_prev.data());
        SFEM_TEST_ASSERT(std::memcmp(g.data(), p.data(), N_ENTRIES * sizeof(real_t)) == 0);
    }
    return SFEM_TEST_SUCCESS;
}

// x y rounded, never fused into a sum after it.
static real_t rounded_product(const real_t x, const real_t y) {
    volatile real_t p = x * y;
    return p;
}

// The plan and the pack of a host write compute each new value to the same bit
// (prony::packed_new_value), also within an ulp of a tie between two codes, where rounding alpha
// H first or fusing it into the sum gives different codes.  H <- alpha H + (S_new - S_n), S_n =
// 0: alpha H rounded plus S_new is the tie (k + 1/2) step exactly, in block 0 and block 1, and
// alpha H rounds by more than a quarter of its ulp there; every other value is k - 3, so a pack
// one code above its plan is outside the block's planned range (pack_packed stops).
int test_packed_plan_and_pack_agree_on_a_tie() {
    const ptrdiff_t     n = 2 * sfem::prony::PACKED_BLOCK;
    const real_t        alpha = real_t(0.9), tol = real_t(1e-4);
    std::vector<real_t> old(n, real_t(0));
    for (int side = 0; side < 2; side++) {
        for (int j = 2458; j < 4014; j++) {  // H in [0.6, 0.98), on a grid of 2^-12
            const real_t h = real_t(j) / 4096, a = rounded_product(alpha, h), err = std::fma(alpha, h, -a);
            if ((side == 0 ? err : -err) > std::ldexp(real_t(1), std::ilogb(a) - std::numeric_limits<real_t>::digits - 1)) {
                old[side * sfem::prony::PACKED_BLOCK] = h;
                break;
            }
        }
    }
    SFEM_TEST_ASSERT(old[0] != 0 && old[sfem::prony::PACKED_BLOCK] != 0);
    sfem::QuadratureState state(1, 1, 1, n, sfem::HistoryStorage::QUANT_BLOCK, sfem::EXECUTION_SPACE_HOST, 0, tol);
    state.encode(0, old.data());
    const real_t step = sfem::prony::grid_step(static_cast<real_t>(state.scales()[1]), tol);

    std::vector<real_t> d(n), expected(n);
    for (int side = 0; side < 2; side++) {
        const ptrdiff_t p = side * sfem::prony::PACKED_BLOCK;
        const real_t    a = rounded_product(alpha, old[p]);
        int64_t         k = (int64_t)std::ceil(a / (2 * step));
        if ((k & 1) != side) k++;
        const real_t tie = (real_t(k) + real_t(0.5)) * step;  // in [a/2, a): tie - a is exact
        d[p]             = tie - a;
        SFEM_TEST_ASSERT(tie < std::ldexp(real_t(1), std::ilogb(a)) && a + d[p] == tie);
        SFEM_TEST_ASSERT(std::nearbyint(std::fma(alpha, old[p], d[p]) / step) != std::nearbyint(tie / step));
        for (ptrdiff_t e = p + 1; e < std::min(n, p + sfem::prony::PACKED_BLOCK); e++) d[e] = real_t(k - 3) * step;
    }
    const sfem::prony::PackedTensor H = state.packed(0);
    auto z = [&](const ptrdiff_t r, const ptrdiff_t e) { return sfem::prony::packed_new_value(H.code(r, e), H.step, alpha, 1, 0, 0, d[e], 0); };
    for (ptrdiff_t e = 0; e < n; e++) expected[e] = std::nearbyint(z(0, e) / step) * step;
    state.write_packed(0, z);
    SFEM_TEST_ASSERT(real_t(state.scales()[0]) == step);
    std::vector<real_t> back(n);
    state.decode(0, back.data());
    for (ptrdiff_t e = 0; e < n; e++) SFEM_TEST_ASSERT(back[e] == expected[e]);
    return SFEM_TEST_SUCCESS;
}

// Values that vary little over neighbouring elements pack to few bits: a smooth field on a fine
// grid takes a fraction of the 4 bytes the grid's own codes hold.
int test_packed_bytes_follow_the_variation() {
    const ptrdiff_t ne = 4096;
    const int       nc = 6;
    std::vector<real_t> v(nc * ne);
    for (int c = 0; c < nc; c++) {
        for (ptrdiff_t e = 0; e < ne; e++) v[c * ne + e] = (c + 1) * std::sin(real_t(6.283185307179586) * e / ne);
    }
    sfem::QuadratureState packed(1, nc, 1, ne, sfem::HistoryStorage::QUANT_BLOCK, sfem::EXECUTION_SPACE_HOST, 0, real_t(1e-6));
    packed.encode(0, v.data());
    std::vector<real_t> back(nc * ne);
    packed.decode(0, back.data());
    real_t worst = 0;
    for (ptrdiff_t k = 0; k < nc * ne; k++) worst = std::max(worst, std::abs(back[k] - v[k]));
    const double per_value = double(packed.bytes()) / double(nc * ne);
    printf("  a sine over %td elements, tolerance 1e-6: %.3f bytes a value, worst error %.2e of 6\n", ne, per_value, (double)worst);
    SFEM_TEST_ASSERT(worst <= real_t(6e-6));
    SFEM_TEST_ASSERT(per_value < 2.5);
    return SFEM_TEST_SUCCESS;
}

// A packed store restarts as it was: written, read into a new relaxation, and both driven on
// with stochastic rounding, the histories agree to the bit.
int test_packed_restart_continues_the_run() {
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_packed_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    sfem::PronyRelaxation::Options options;
    options.history_storage   = sfem::HistoryStorage::QUANT_BLOCK;
    options.history_tolerance = real_t(1e-6);
    options.history_rounding  = sfem::HistoryRounding::STOCHASTIC;
    sfem::PronyRelaxation first(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    const auto            head = uniform_grid(3, 10);
    drive(first, head, real_t(5));
    {
        sfem::CheckpointOptions o;
        o.path  = smesh::Path(dir);
        o.async = false;
        auto c  = sfem::Checkpoint::create(sfem::Communicator::self(), o, 0, 3);
        SFEM_TEST_ASSERT(c && first.write_state(*c, "prony") == SFEM_SUCCESS && c->write() == SFEM_SUCCESS && c->finish() == SFEM_SUCCESS);
    }
    sfem::PronyRelaxation second(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    {
        auto c = sfem::Checkpoint::open(sfem::Communicator::self(), smesh::Path(dir));
        SFEM_TEST_ASSERT(c && second.read_state(*c, "prony") == SFEM_SUCCESS);
    }

    // Both on from t = 3: the same steps, the same stresses.
    std::vector<real_t> tail{0};
    for (int k = 1; k <= 10; k++) tail.push_back(real_t(3) + real_t(0.3) * k);
    const auto a = amplitudes();
    std::vector<real_t> S_n(N_ENTRIES), S(N_ENTRIES);
    for (size_t k = 1; k < tail.size(); k++) {
        const real_t t0 = k == 1 ? real_t(3) : tail[k - 1], t1 = tail[k];
        for (ptrdiff_t j = 0; j < N_ENTRIES; j++) {
            S_n[j] = a[j] * ramp(t0, 5);
            S[j]   = a[j] * ramp(t1, 5);
        }
        for (auto *r : {&first, &second}) {
            r->begin_step(t1, t1 - t0, S_n.data());
            r->advance(S_n.data(), S.data());
        }
    }
    std::vector<real_t> h0(N_ENTRIES), h1(N_ENTRIES);
    for (int i = 0; i < series().n_terms(); i++) {
        first.decode_history(i, h0.data(), S.data(), S_n.data());
        second.decode_history(i, h1.data(), S.data(), S_n.data());
        SFEM_TEST_ASSERT(std::memcmp(h0.data(), h1.data(), N_ENTRIES * sizeof(real_t)) == 0);
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A requested step replaces the tolerance's, no finer than 2^-30 of the running maximum, and
// the variance the store reports for a write is that of its stochastic rounding's errors.
int test_requested_step_and_rounding_variance() {
    const auto a = amplitudes();
    real_t     a_max = 0;
    for (const real_t v : a) a_max = std::max(a_max, std::abs(v));
    sfem::QuadratureState state(1, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::QUANT_BLOCK, sfem::EXECUTION_SPACE_HOST, 0, real_t(1e-5));
    const ptrdiff_t n = N_ELEMENTS;
    auto z = [&](const ptrdiff_t r, const ptrdiff_t e) { return a[r * n + e]; };

    const real_t h = std::ldexp(real_t(1), -4);
    state.request_step(0, h);
    state.write_packed(0, z, sfem::HistoryRounding::STOCHASTIC, 17);
    SFEM_TEST_ASSERT(state.scales()[0] == h);
    std::vector<real_t> back(N_ENTRIES);
    state.decode(0, back.data());
    double sq = 0;
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
        SFEM_TEST_ASSERT(std::abs(back[k] - a[k]) < h);
        sq += double(back[k] - a[k]) * double(back[k] - a[k]);
    }
    const double measured = sq / N_ENTRIES, expected = state.rounding_variance(0);
    printf("  step 2^-4: rounding variance %.4e, measured %.4e\n", expected, measured);
    SFEM_TEST_ASSERT(std::abs(measured / expected - 1) < 0.1);

    // Finer than the codes allow: the finest step they do.
    state.request_step(0, std::ldexp(real_t(1), -80));
    state.write_packed(0, z, sfem::HistoryRounding::STOCHASTIC, 18);
    const real_t step = state.scales()[0];
    printf("  step 2^-80 asked, %.3e taken, %.3e of the maximum\n", (double)step, (double)(step / a_max));
    SFEM_TEST_ASSERT(step == sfem::prony::grid_step(a_max, real_t(sfem::prony::MIN_GRID_TOLERANCE)));

    // No request: the tolerance's step again.
    state.request_step(0, 0);
    state.write_packed(0, z, sfem::HistoryRounding::STOCHASTIC, 19);
    SFEM_TEST_ASSERT(state.scales()[0] == sfem::prony::grid_step(a_max, real_t(1e-5)));
    return SFEM_TEST_SUCCESS;
}

namespace {
    // A stress that ramps up and oscillates, so every term's history keeps changing.
    real_t wavy(const real_t t) { return ramp(t, 5) + real_t(0.3) * std::sin(real_t(2.1) * t); }

    struct BudgetRun {
        real_t      measured{0};  ///< RMS over the points of sum_i alpha_i (H_i - H_i exact) at the end
        real_t      estimate{0};  ///< the store's own estimate of it
        std::size_t bytes{0};     ///< the stored terms' bytes at the end
    };

    // `options` (with an error budget) and a FULL store driven by the same stresses over `steps`
    // steps of `dt`: the stress error the budget store's rounding added, measured and estimated.
    BudgetRun budget_run(const sfem::PronyRelaxation::Options &options, const int steps, const real_t dt) {
        sfem::PronyRelaxation coded(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
        sfem::PronyRelaxation full(series(), N_COMPONENTS, N_QP, N_ELEMENTS);
        const auto            a = amplitudes();
        std::vector<real_t>   S_n(N_ENTRIES), S(N_ENTRIES), S_prev(N_ENTRIES);
        for (int k = 1; k <= steps; k++) {
            const real_t t0 = dt * (k - 1), t1 = dt * k;
            for (ptrdiff_t j = 0; j < N_ENTRIES; j++) {
                S_n[j] = a[j] * wavy(t0);
                S[j]   = a[j] * wavy(t1);
            }
            for (auto *r : {&coded, &full}) {
                r->begin_step(t1, dt, S_n.data(), k > 1 ? S_prev.data() : nullptr);
                r->advance(S_n.data(), S.data());
            }
            S_prev = S_n;
        }
        std::vector<double> err(N_ENTRIES, 0);
        std::vector<real_t> hc(N_ENTRIES), hf(N_ENTRIES);
        for (int i = 0; i < series().n_terms(); i++) {
            coded.decode_history(i, hc.data(), S.data(), S_n.data());
            full.decode_history(i, hf.data(), S.data(), S_n.data());
            for (ptrdiff_t j = 0; j < N_ENTRIES; j++) err[j] += double(coded.alpha(i)) * double(hc[j] - hf[j]);
        }
        double sq = 0;
        for (const double e : err) sq += e * e;
        BudgetRun out;
        out.measured = real_t(std::sqrt(sq / N_ENTRIES));
        out.estimate = coded.stress_error_estimate();
        out.bytes    = coded.history_bytes();
        return out;
    }
}  // namespace

// The budget holds at the horizon, the store's estimate matches the error it measures, and the
// horizon is what lets a slow term coarsen: without one the store keeps finer steps for the same
// budget.  With and without the remainder form.
int test_error_budget_holds_at_the_horizon() {
    const int    steps = 100;
    const real_t dt    = real_t(0.3);
    // The stresses reach 2.4e5: in float32 their own rounding is 1e-2.
    for (const real_t E : {sfem::by_precision<real_t>(1e-2, 1), sfem::by_precision<real_t>(1e-3, 0.1)}) {
        for (int r = 0; r < 2; r++) {
            sfem::PronyRelaxation::Options options;
            options.history_storage       = sfem::HistoryStorage::QUANT_BLOCK;
            options.history_rounding      = sfem::HistoryRounding::STOCHASTIC;
            options.history_error_budget  = E;
            options.remainder_horizon     = r ? real_t(5) : real_t(0);
            options.history_error_horizon = dt * steps;
            const BudgetRun at = budget_run(options, steps, dt);
            options.history_error_horizon = -1;
            const BudgetRun stationary = budget_run(options, steps, dt);
            printf("  E %.0e%s: measured %.3e, estimate %.3e; bytes %zu, %zu with no horizon (error %.3e)\n",
                   (double)E,
                   r ? ", remainder" : "",
                   (double)at.measured,
                   (double)at.estimate,
                   at.bytes,
                   stationary.bytes,
                   (double)stationary.measured);
            SFEM_TEST_ASSERT(at.measured <= E);
            SFEM_TEST_ASSERT(at.estimate <= E);
            SFEM_TEST_ASSERT(std::abs(at.measured / at.estimate - 1) < real_t(0.1));
            SFEM_TEST_ASSERT(stationary.measured <= E);
            SFEM_TEST_ASSERT(at.bytes < stationary.bytes);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A budget finer than 32-bit codes reach: every term on its finest step (2^-30 of its maximum,
// 2.4e5 here), the budget missed, and the estimate saying by how much.
int test_error_budget_below_the_codes_is_reported() {
    sfem::PronyRelaxation::Options options;
    options.history_storage       = sfem::HistoryStorage::QUANT_BLOCK;
    options.history_rounding      = sfem::HistoryRounding::STOCHASTIC;
    options.history_error_budget  = real_t(1e-6);
    options.history_error_horizon = real_t(30);
    const BudgetRun run = budget_run(options, 100, real_t(0.3));
    printf("  E 1e-06: measured %.3e, estimate %.3e\n", (double)run.measured, (double)run.estimate);
    SFEM_TEST_ASSERT(run.estimate > 10 * options.history_error_budget);
    // In float32 the rounding of the arithmetic, which is not the store's, is larger.
    if (sizeof(real_t) == 8) SFEM_TEST_ASSERT(std::abs(run.measured / run.estimate - 1) < real_t(0.1));
    return SFEM_TEST_SUCCESS;
}

// An error budget restarts as it was: the variances are saved with the state, so both runs
// choose the same steps and their histories agree to the bit.
int test_error_budget_restart_continues_the_run() {
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_budget_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    sfem::PronyRelaxation::Options options;
    options.history_storage       = sfem::HistoryStorage::QUANT_BLOCK;
    options.history_rounding      = sfem::HistoryRounding::STOCHASTIC;
    options.history_error_budget  = real_t(1e-3);
    options.history_error_horizon = real_t(6);
    sfem::PronyRelaxation first(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    drive(first, uniform_grid(3, 10), real_t(5));
    {
        sfem::CheckpointOptions o;
        o.path  = smesh::Path(dir);
        o.async = false;
        auto c  = sfem::Checkpoint::create(sfem::Communicator::self(), o, 0, 3);
        SFEM_TEST_ASSERT(c && first.write_state(*c, "prony") == SFEM_SUCCESS && c->write() == SFEM_SUCCESS && c->finish() == SFEM_SUCCESS);
    }
    sfem::PronyRelaxation second(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
    {
        auto c = sfem::Checkpoint::open(sfem::Communicator::self(), smesh::Path(dir));
        SFEM_TEST_ASSERT(c && second.read_state(*c, "prony") == SFEM_SUCCESS);
    }
    for (int i = 0; i < series().n_terms(); i++) SFEM_TEST_ASSERT(first.rounding_variance(i) == second.rounding_variance(i));

    const auto          a = amplitudes();
    std::vector<real_t> S_n(N_ENTRIES), S(N_ENTRIES);
    for (int k = 1; k <= 10; k++) {
        const real_t t0 = real_t(3) + real_t(0.3) * (k - 1), t1 = real_t(3) + real_t(0.3) * k;
        for (ptrdiff_t j = 0; j < N_ENTRIES; j++) {
            S_n[j] = a[j] * ramp(t0, 5);
            S[j]   = a[j] * ramp(t1, 5);
        }
        for (auto *r : {&first, &second}) {
            r->begin_step(t1, t1 - t0, S_n.data());
            r->advance(S_n.data(), S.data());
        }
    }
    std::vector<real_t> h0(N_ENTRIES), h1(N_ENTRIES);
    for (int i = 0; i < series().n_terms(); i++) {
        first.decode_history(i, h0.data(), S.data(), S_n.data());
        second.decode_history(i, h1.data(), S.data(), S_n.data());
        SFEM_TEST_ASSERT(std::memcmp(h0.data(), h1.data(), N_ENTRIES * sizeof(real_t)) == 0);
        SFEM_TEST_ASSERT(first.rounding_variance(i) == second.rounding_variance(i));
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

int test_unscaled_float16_round_trips_below_its_range() {
    // No scale, so the values have to sit inside binary16's range on their own;
    // above 65504 it overflows, which is what the scaled format is for.
    auto a = amplitudes();
    for (auto &v : a) v *= real_t(0.1);
    sfem::QuadratureState state(1, N_COMPONENTS, N_QP, N_ELEMENTS, sfem::HistoryStorage::FLOAT16);
    state.encode(0, a.data());
    std::vector<real_t> back(N_ENTRIES);
    state.decode(0, back.data());
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
        SFEM_TEST_ASSERT(std::abs(back[k] - a[k]) <= std::ldexp(1.0, -11) * std::abs(a[k]));
    }
    return SFEM_TEST_SUCCESS;
}

int test_reduced_storage_tracks_full_storage() {
    // Only H_i is stored; the relaxed stress is evaluated in real_t at both
    // ends of every step.  The recursion re-encodes H_i every step, so its
    // rounding accumulates: a rounding of eps (relative to the largest entry of
    // an element's tensor) per step is carried forward by term i with weight
    // alpha_i per step, so it sums to at most g_i eps / (1 - alpha_i).  Relative
    // to an entry rather than to the largest, it is amplified by the spread of
    // the entries of an element.  That worst case is the bound; rounding that
    // does not always fall the same way stays well inside it.
    //
    // A mean-deviation format rounds the deviation from a mean, at most twice the
    // largest entry, and the mean to float: twice its base codec's eps plus float's.
    const sfem::HistoryStorage formats[] = {sfem::HistoryStorage::FLOAT32,
                                            sfem::HistoryStorage::FLOAT16_SCALED,
                                            sfem::HistoryStorage::INT16_SCALED,
                                            sfem::HistoryStorage::INT8_SCALED,
                                            sfem::HistoryStorage::FLOAT16_MD,
                                            sfem::HistoryStorage::INT8_MD};
    const real_t f32   = real_t(std::ldexp(1.0, -24));
    const real_t eps[] = {f32,
                          real_t(std::ldexp(1.0, -11)),
                          real_t(0.5 / 32767),
                          real_t(0.5 / 127),
                          2 * real_t(std::ldexp(1.0, -11)) + f32,
                          2 * real_t(0.5 / 127) + f32};

    // dt = 0.3 and the ramp ends on the grid, so full storage is exact and
    // what is measured is the storage alone.
    const real_t dt   = real_t(0.3);
    const auto   grid = uniform_grid(30, 100);

    const auto a      = amplitudes();
    real_t     spread = 1;
    {
        std::vector<real_t> lo(N_ELEMENTS, 1e300), hi(N_ELEMENTS, 0);
        for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
            lo[k % N_ELEMENTS] = std::min(lo[k % N_ELEMENTS], std::abs(a[k]));
            hi[k % N_ELEMENTS] = std::max(hi[k % N_ELEMENTS], std::abs(a[k]));
        }
        for (ptrdiff_t e = 0; e < N_ELEMENTS; e++) spread = std::max(spread, hi[e] / lo[e]);
    }

    real_t carried = 0;
    for (int i = 0; i < series().n_terms(); i++) carried += series().g(i) / (1 - std::exp(-dt / series().tau(i)));

    for (int f = 0; f < 6; f++) {
        sfem::PronyRelaxation::Options options;
        options.history_storage = formats[f];
        sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
        const real_t          err   = drive(relaxation, grid, real_t(0.9));
        const real_t          bound = spread * eps[f] * carried;
        printf("%-15s worst relative stress error over %d steps: %g, bound %g (%zu bytes)\n",
               sfem::to_string(formats[f]),
               (int)grid.size() - 1,
               (double)err,
               (double)bound,
               relaxation.bytes());
        SFEM_TEST_ASSERT(err < bound);
    }
    return SFEM_TEST_SUCCESS;
}

// A history that varies little over an element's points, as a smooth field
// does: per component a level spanning decades, and a variation of 1e-3 of it
// over the points.
std::vector<real_t> smooth_amplitudes(const int n_qp, const ptrdiff_t n_elements, const real_t variation) {
    std::vector<real_t> a(size_t(N_COMPONENTS) * n_qp * n_elements);
    for (int c = 0; c < N_COMPONENTS; c++) {
        for (int q = 0; q < n_qp; q++) {
            for (ptrdiff_t e = 0; e < n_elements; e++) {
                const real_t level = std::pow(real_t(10), real_t(e % 9) - 3) * (c % 2 ? -1 : 1) * (1 + c);
                const real_t x     = n_qp > 1 ? real_t(q) / (n_qp - 1) : real_t(e % 16) / 15;
                a[(size_t(c) * n_qp + q) * n_elements + e] = level * (1 + variation * (x - real_t(0.5)));
            }
        }
    }
    return a;
}

// The worst error of `storage` on `a`, relative to the largest entry of each element.
real_t round_trip_error(const sfem::HistoryStorage storage, const int n_qp, const ptrdiff_t n_elements, const std::vector<real_t> &a, const int elements_per_mean = 0) {
    sfem::QuadratureState state(1, N_COMPONENTS, n_qp, n_elements, storage, sfem::EXECUTION_SPACE_HOST, elements_per_mean);
    state.encode(0, a.data());
    std::vector<real_t> back(a.size());
    state.decode(0, back.data());
    std::vector<real_t> max_abs(n_elements, 0);
    for (size_t k = 0; k < a.size(); k++) max_abs[k % n_elements] = std::max(max_abs[k % n_elements], std::abs(a[k]));
    real_t worst = 0;
    for (size_t k = 0; k < a.size(); k++) worst = std::max(worst, std::abs(back[k] - a[k]) / max_abs[k % n_elements]);
    return worst;
}

int test_mean_deviation_codes_the_variation() {
    // Over an element's points the deviation from the mean is 1e-3 of the
    // value, so its codes resolve 1e-3 of what the plain codes do: the error
    // is the mean's float rounding and a thousandth of the plain codec's.
    const auto a = smooth_amplitudes(N_QP, N_ELEMENTS, real_t(1e-3));
    const sfem::HistoryStorage plain[] = {sfem::HistoryStorage::FLOAT16_SCALED, sfem::HistoryStorage::INT8_SCALED};
    const sfem::HistoryStorage md[]    = {sfem::HistoryStorage::FLOAT16_MD, sfem::HistoryStorage::INT8_MD};
    for (int f = 0; f < 2; f++) {
        const real_t p = round_trip_error(plain[f], N_QP, N_ELEMENTS, a);
        const real_t m = round_trip_error(md[f], N_QP, N_ELEMENTS, a);
        printf("%-15s %g   %-15s %g\n", sfem::to_string(plain[f]), (double)p, sfem::to_string(md[f]), (double)m);
        SFEM_TEST_ASSERT(m < p / 100);
        SFEM_TEST_ASSERT(m <= real_t(1e-3) * p * 2 + real_t(std::ldexp(1.0, -24)));
    }
    return SFEM_TEST_SUCCESS;
}

int test_mean_over_one_point_elements() {
    // One point per element: the mean is over runs of elements, 16 here, the
    // last run short (100 = 6 x 16 + 4).
    // A level shared by the run, varying by 1e-3 of itself along it: the codes
    // resolve the variation.  (A run whose elements differ by decades is the
    // opposite case: its mean fits none of them, and the small ones' deviations
    // are the large ones' size.)
    const int per_mean = 16;
    std::vector<real_t> level(size_t(N_COMPONENTS) * N_ELEMENTS);
    for (int c = 0; c < N_COMPONENTS; c++) {
        for (ptrdiff_t e = 0; e < N_ELEMENTS; e++) level[c * N_ELEMENTS + e] = (1 + c) * (1 + real_t(1e-3) * real_t(e % 16) / 15);
    }
    const real_t p_level = round_trip_error(sfem::HistoryStorage::INT8_SCALED, 1, N_ELEMENTS, level);
    const real_t m_level = round_trip_error(sfem::HistoryStorage::INT8_MD, 1, N_ELEMENTS, level, per_mean);
    printf("one-point elements, shared level: int8_scaled %g, int8_md %g\n", (double)p_level, (double)m_level);
    SFEM_TEST_ASSERT(m_level < p_level / 100);

    sfem::QuadratureState state(1, N_COMPONENTS, 1, N_ELEMENTS, sfem::HistoryStorage::INT8_MD, sfem::EXECUTION_SPACE_HOST, per_mean);
    SFEM_TEST_ASSERT(state.bytes() == size_t(N_COMPONENTS * N_ELEMENTS) + N_ELEMENTS * sizeof(scaling_t) +
                                              size_t(N_COMPONENTS * 7) * sizeof(sfem::history_mean_t));
    // Patches that divide the elements: ceil(n_e / P) of them, the footprint's n_p, none more.
    sfem::QuadratureState even(4, N_COMPONENTS, 1, 96, sfem::HistoryStorage::INT8_MD, sfem::EXECUTION_SPACE_HOST, per_mean);
    SFEM_TEST_ASSERT(even.bytes() == 4 * (size_t(N_COMPONENTS * 96) + 96 * sizeof(scaling_t) +
                                          size_t(N_COMPONENTS * (96 / per_mean)) * sizeof(sfem::history_mean_t)));
    return SFEM_TEST_SUCCESS;
}

int test_mean_deviation_is_thread_count_invariant() {
    // Each element's means, scale and codes are computed by the thread that
    // owns its block, from its values alone: no reduction crosses threads.
#ifdef _OPENMP
    const int           max_threads = omp_get_max_threads();
    std::vector<real_t> H[2];
    const int           threads[2] = {1, 7};
    for (int run = 0; run < 2; run++) {
        omp_set_num_threads(threads[run]);
        sfem::PronyRelaxation::Options options;
        options.history_storage = sfem::HistoryStorage::INT8_MD;
        sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS, options);
        const auto grid = uniform_grid(5, 17);
        drive(relaxation, grid, real_t(0.9));
        const auto S_n = stress_at(grid.back(), real_t(0.9)), S_prev = stress_at(grid[grid.size() - 2], real_t(0.9));
        H[run].resize(N_ENTRIES * series().n_terms());
        for (int i = 0; i < series().n_terms(); i++) relaxation.decode_history(i, &H[run][i * N_ENTRIES], S_n.data(), S_prev.data());
    }
    omp_set_num_threads(max_threads);
    SFEM_TEST_ASSERT(std::memcmp(H[0].data(), H[1].data(), H[0].size() * sizeof(real_t)) == 0);
#endif
    return SFEM_TEST_SUCCESS;
}

int test_float32_stress_slots_do_not_accumulate() {
#if SFEM_REAL_T_IS_FLOAT64
    // Both ends of every step read the same rounded stresses, so the increments
    // telescope: the error is the stress's own float rounding, carried by the
    // terms' weights, and does not grow with the number of steps.
    const real_t f32 = real_t(std::ldexp(1.0, -24));
    real_t       err[2];
    const int    steps[2] = {100, 1000};
    for (int r = 0; r < 2; r++) {
        sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS);
        err[r] = drive<float>(relaxation, uniform_grid(30, steps[r]), real_t(0.9));
    }
    printf("float32 stresses: worst relative stress error %g over 100 steps, %g over 1000\n", (double)err[0], (double)err[1]);
    SFEM_TEST_ASSERT(err[0] < 8 * f32);
    SFEM_TEST_ASSERT(err[1] < 8 * f32);
#endif
    return SFEM_TEST_SUCCESS;
}

int test_reset_restarts_from_a_prestressed_state() {
    const auto            a = amplitudes();
    sfem::PronyRelaxation relaxation(series(), N_COMPONENTS, N_QP, N_ELEMENTS);
    drive(relaxation, uniform_grid(2, 4), 1);

    // At rest under a held stress a, a fresh step sees only that stress.
    relaxation.reset();
    relaxation.begin_step(0, real_t(0.5), a.data());
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
        real_t b_sum = 0;
        for (int i = 0; i < series().n_terms(); i++) b_sum += relaxation.b(i);
        SFEM_TEST_APPROXEQ(relaxation.history()[k], -b_sum * a[k], real_t(1e-14) * std::abs(a[k]));
    }
    return SFEM_TEST_SUCCESS;
}

int test_remainder_resolves_slow_terms_finer() {
    // A term a hundred times slower than the run, at rest under a prestress
    // five times the ramp's stress, as a valve at rest on its seat: its H_i
    // tracks g_i (S - R) to within dt/tau, R the prestress, so the remainder
    // G_i = H_i - g_i (S_n - R) is a small fraction of H_i and the same codes
    // resolve it that much finer.  Without R (taken as zero) the remainder
    // would hold g_i R, larger than H_i: the reference is what makes it small.
    const sfem::PronySeries slow({real_t(0.4), real_t(0.3)}, {real_t(1e3), real_t(0.05)});
    const auto              grid      = uniform_grid(2, 200);
    const real_t            prestress = 5;

    real_t err[2];
    for (int r = 0; r < 2; r++) {
        sfem::PronyRelaxation::Options options;
        options.history_storage   = sfem::HistoryStorage::INT8_SCALED;
        options.remainder_horizon = r ? real_t(2) : real_t(0);
        sfem::PronyRelaxation relaxation(slow, N_COMPONENTS, N_QP, N_ELEMENTS, options);
        err[r] = drive(relaxation, grid, 1, prestress);
        SFEM_TEST_ASSERT(relaxation.remainder(0) == (r == 1) && !relaxation.remainder(1));
    }
    printf("int8_scaled under a prestress: worst relative stress error %g as H, %g as a remainder\n", (double)err[0], (double)err[1]);
    SFEM_TEST_ASSERT(err[1] < err[0] / 10);
    return SFEM_TEST_SUCCESS;
}

int test_remainder_decodes_to_the_history() {
    // decode_history adds g_i (S_n - R) back: H_i of a remainder store matches
    // that of a plain one to their float32 rounding.
    const sfem::PronySeries slow({real_t(0.4), real_t(0.3)}, {real_t(1e3), real_t(0.05)});
    const auto              grid      = uniform_grid(2, 50);
    const real_t            prestress = 5;
    std::vector<real_t>     H[2];
    for (int r = 0; r < 2; r++) {
        sfem::PronyRelaxation::Options options;
        options.history_storage   = sfem::HistoryStorage::FLOAT32;
        options.remainder_horizon = r ? real_t(2) : real_t(0);
        sfem::PronyRelaxation relaxation(slow, N_COMPONENTS, N_QP, N_ELEMENTS, options);
        drive(relaxation, grid, 1, prestress);
        const auto S_n = stress_at(grid.back(), 1, prestress), S_prev = stress_at(grid[grid.size() - 2], 1, prestress);
        H[r].resize(N_ENTRIES);
        relaxation.decode_history(0, H[r].data(), S_n.data(), S_prev.data());
    }
    const auto a = amplitudes();
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
        SFEM_TEST_ASSERT(std::abs(H[1][k] - H[0][k]) <= real_t(1e-5) * std::abs(a[k]));
    }
    return SFEM_TEST_SUCCESS;
}

int test_remainder_follows_the_shift_across_the_horizon() {
    // Warming shortens the slow term's tau a_T below the horizon: its store
    // goes back to H_i (G += g_i (S_n - R)), and cooling makes it a remainder
    // again.  Through both, the history matches a run that never used the
    // remainder form, to float32's rounding.
    const sfem::PronySeries slow({real_t(0.4), real_t(0.3)}, {real_t(10), real_t(0.05)});
    auto                    wlf = std::make_shared<sfem::WLFShift>(real_t(8.86), real_t(101.6), real_t(0));
    const real_t            warm = 60;  // a_T ~ 1e-3: tau a_T ~ 1e-2 < 2
    SFEM_TEST_ASSERT(10 * wlf->factor(warm) < 2);

    std::vector<real_t> H[2];
    for (int r = 0; r < 2; r++) {
        sfem::PronyRelaxation::Options options;
        options.history_storage   = sfem::HistoryStorage::FLOAT32;
        options.remainder_horizon = r ? real_t(2) : real_t(0);
        options.shift             = wlf;
        sfem::PronyRelaxation relaxation(slow, N_COMPONENTS, N_QP, N_ELEMENTS, options);
        const auto            a = amplitudes();
        std::vector<real_t>   S_n(N_ENTRIES), S(N_ENTRIES), S_prev(N_ENTRIES);
        const real_t          dt = real_t(0.01);
        for (int n = 0; n < 150; n++) {
            relaxation.set_temperature(n >= 50 && n < 100 ? warm : real_t(0));
            for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
                S_n[k] = a[k] * (5 + std::sin(real_t(0.05) * n));
                S[k]   = a[k] * (5 + std::sin(real_t(0.05) * (n + 1)));
            }
            relaxation.begin_step(n * dt, dt, S_n.data(), n > 0 ? S_prev.data() : nullptr);
            SFEM_TEST_ASSERT(relaxation.remainder(0) == (r == 1 && !(n >= 50 && n < 100)));
            relaxation.advance(S_n.data(), S.data());
            S_prev = S_n;
        }
        H[r].assign(relaxation.history(), relaxation.history() + N_ENTRIES);
    }
    const auto a = amplitudes();
    for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
        SFEM_TEST_ASSERT(std::abs(H[1][k] - H[0][k]) <= real_t(1e-5) * std::abs(a[k]));
    }
    return SFEM_TEST_SUCCESS;
}

int test_squared_norms_match_the_decoded_history() {
    // squared_norms sums |H_i|^2 where the store lives, off-diagonals twice:
    // the same as summing decode_history's tensors, for a term held as a
    // coefficient, plain stored terms and a remainder, in every format.
    const sfem::PronySeries    fast({real_t(0.3), real_t(0.25), real_t(0.15)}, {real_t(1e-3), real_t(1), real_t(10)});
    const sfem::HistoryStorage formats[] = {sfem::HistoryStorage::FULL,
                                            sfem::HistoryStorage::FLOAT32,
                                            sfem::HistoryStorage::FLOAT16_SCALED,
                                            sfem::HistoryStorage::INT16_SCALED,
                                            sfem::HistoryStorage::INT8_SCALED,
                                            sfem::HistoryStorage::FLOAT16_MD,
                                            sfem::HistoryStorage::INT8_MD,
                                            sfem::HistoryStorage::QUANT_GRID,
                                            sfem::HistoryStorage::QUANT_BLOCK};
    const int                  n_diagonal = 3;
    const real_t               prestress  = 2;
    std::vector<real_t>        grid{0};
    while (grid.back() < 5) grid.push_back(grid.back() + 1);
    const auto S_n = stress_at(grid.back(), 20, prestress), S_prev = stress_at(grid[grid.size() - 2], 20, prestress);

    for (const auto format : formats) {
        for (int r = 0; r < 2; r++) {
            sfem::PronyRelaxation::Options options;
            options.history_storage   = format;
            options.remainder_horizon = r ? real_t(5) : real_t(0);
            sfem::PronyRelaxation relaxation(fast, N_COMPONENTS, N_QP, N_ELEMENTS, options);
            drive(relaxation, grid, 20, prestress);
            SFEM_TEST_ASSERT(relaxation.n_stored_terms() == 2 && relaxation.remainder(2) == (r == 1 && format != sfem::HistoryStorage::FULL));

            real_t sums[3];
            relaxation.squared_norms(S_n.data(), S_prev.data(), n_diagonal, sums);
            std::vector<real_t> H(N_ENTRIES);
            for (int i = 0; i < fast.n_terms(); i++) {
                relaxation.decode_history(i, H.data(), S_n.data(), S_prev.data());
                double expected = 0;
                for (ptrdiff_t k = 0; k < N_ENTRIES; k++) {
                    const int comp = static_cast<int>(k / (N_QP * N_ELEMENTS));
                    expected += (comp < n_diagonal ? 1 : 2) * double(H[k]) * H[k];
                }
                SFEM_TEST_ASSERT(expected > 0);
                SFEM_TEST_ASSERT(std::abs(sums[i] - expected) <= sfem::test::tol(1e-12, 3e-5) * expected);
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_the_instantaneous_response_before_any_step);
    SFEM_RUN_TEST(test_the_weights_have_their_limits);
    SFEM_RUN_TEST(test_linear_interpolation_is_exact_for_a_ramp);
    SFEM_RUN_TEST(test_variable_steps_stay_exact);
    SFEM_RUN_TEST(test_completely_relaxed_terms_are_not_stored);
    SFEM_RUN_TEST(test_bytes_by_part);
    SFEM_RUN_TEST(test_midpoint_is_second_order);
    SFEM_RUN_TEST(test_wlf_shifts_time_and_nothing_else);
    SFEM_RUN_TEST(test_every_codec_round_trips_within_its_bound);
    SFEM_RUN_TEST(test_unscaled_float16_round_trips_below_its_range);
    SFEM_RUN_TEST(test_grid_round_trips_within_its_tolerance);
    SFEM_RUN_TEST(test_stochastic_rounding_keeps_increments_below_a_step);
    SFEM_RUN_TEST(test_an_unchanged_value_keeps_its_code);
    SFEM_RUN_TEST(test_quant_grid_tracks_full_storage);
    SFEM_RUN_TEST(test_packed_bytes_follow_the_spread_of_the_codes);
    SFEM_RUN_TEST(test_packed_decodes_as_the_grid);
    SFEM_RUN_TEST(test_packed_plan_and_pack_agree_on_a_tie);
    SFEM_RUN_TEST(test_packed_bytes_follow_the_variation);
    SFEM_RUN_TEST(test_packed_restart_continues_the_run);
    SFEM_RUN_TEST(test_requested_step_and_rounding_variance);
    SFEM_RUN_TEST(test_error_budget_holds_at_the_horizon);
    SFEM_RUN_TEST(test_error_budget_below_the_codes_is_reported);
    SFEM_RUN_TEST(test_error_budget_restart_continues_the_run);
    SFEM_RUN_TEST(test_reduced_storage_tracks_full_storage);
    SFEM_RUN_TEST(test_mean_deviation_codes_the_variation);
    SFEM_RUN_TEST(test_mean_over_one_point_elements);
    SFEM_RUN_TEST(test_mean_deviation_is_thread_count_invariant);
    SFEM_RUN_TEST(test_float32_stress_slots_do_not_accumulate);
    SFEM_RUN_TEST(test_reset_restarts_from_a_prestressed_state);
    SFEM_RUN_TEST(test_remainder_resolves_slow_terms_finer);
    SFEM_RUN_TEST(test_remainder_decodes_to_the_history);
    SFEM_RUN_TEST(test_remainder_follows_the_shift_across_the_horizon);
    SFEM_RUN_TEST(test_squared_norms_match_the_decoded_history);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
