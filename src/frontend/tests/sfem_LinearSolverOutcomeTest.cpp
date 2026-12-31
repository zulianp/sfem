// What the solvers report, on small dense problems with a known solution: success only with the
// solution in hand, failure at once where a value is not finite, and nothing kept from an operator,
// right-hand side or shift that was replaced.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Chebyshev3.hpp"
#include "sfem_LanczosMaxEigenValue.hpp"
#include "sfem_MixedPrecisionShiftableBlockSymJacobi.hpp"
#include "sfem_Multigrid.hpp"
#include "sfem_PowerMethod.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_ShiftedPenalty.hpp"
#include "sfem_ShiftedPenaltyMultigrid.hpp"
#include "sfem_Stationary.hpp"
#include "sfem_bcgs.hpp"
#include "sfem_cg.hpp"
#include "sfem_mprgp.hpp"
#include "sfem_test.hpp"

namespace {
    using V              = std::vector<real_t>;
    constexpr auto   H   = sfem::EXECUTION_SPACE_HOST;
    constexpr real_t inf = 1e30;

    sfem::SharedBuffer<real_t> buffer(const V &v) {
        auto b = sfem::create_host_buffer<real_t>(v.size());
        std::copy(v.begin(), v.end(), b->data());
        return b;
    }

    // y += A x, products counted.
    std::shared_ptr<sfem::Operator<real_t>> dense(const V &A, const ptrdiff_t n, int *const products = nullptr) {
        return sfem::make_op<real_t>(
                n,
                n,
                [A, n, products](const real_t *const x, real_t *const y) {
                    if (products) ++*products;
                    for (ptrdiff_t i = 0; i < n; ++i) {
                        real_t s = 0;
                        for (ptrdiff_t j = 0; j < n; ++j) s += A[i * n + j] * x[j];
                        y[i] += s;
                    }
                },
                H);
    }

    V laplacian(const ptrdiff_t n, const real_t scale = 1) {
        V A(n * n, 0);
        for (ptrdiff_t i = 0; i < n; ++i) {
            A[i * n + i] = 2 * scale;
            if (i) A[i * n + i - 1] = A[(i - 1) * n + i] = -scale;
        }
        return A;
    }

    V random_spd(const ptrdiff_t n, const int seed, const real_t shift) {
        std::mt19937               g(seed);
        std::normal_distribution<> d;
        V                          B(n * n), A(n * n, 0);
        for (auto &v : B) v = d(g);
        for (ptrdiff_t i = 0; i < n; ++i) {
            for (ptrdiff_t j = 0; j < n; ++j) {
                for (ptrdiff_t k = 0; k < n; ++k) A[i * n + j] += B[i * n + k] * B[j * n + k] / n;
                if (i == j) A[i * n + j] += shift;
            }
        }
        return A;
    }

    // Projected Gauss-Seidel: min 1/2 x.A x - b.x, lb <= x <= ub, in float64 whatever real_t is.
    V reference(const V &A, const V &b, const V &lb, const V &ub) {
        const ptrdiff_t     n = b.size();
        std::vector<double> x(n);
        const auto          within = [&](const double v, const ptrdiff_t i) { return std::min(std::max(v, double(lb[i])), double(ub[i])); };
        for (ptrdiff_t i = 0; i < n; ++i) x[i] = within(0, i);
        for (int k = 0; k < 200000; ++k) {
            double change = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                double s = b[i];
                for (ptrdiff_t j = 0; j < n; ++j) {
                    if (j != i) s -= A[i * n + j] * x[j];
                }
                const double xi = within(s / A[i * n + i], i);
                change          = std::max(change, std::abs(xi - x[i]));
                x[i]            = xi;
            }
            if (change < 1e-15) break;
        }
        return V(x.begin(), x.end());
    }

    // A difference that is not finite counts.
    real_t max_difference(const V &a, const V &b) {
        real_t m = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const real_t d = std::abs(a[i] - b[i]);
            if (!(d <= m)) m = d;
        }
        return m;
    }

    std::shared_ptr<sfem::MPRGP<real_t>> mprgp(const V &A, const ptrdiff_t n, const V *const lb, const V *const ub) {
        auto s     = sfem::create_mprgp<real_t>(dense(A, n), H);
        s->verbose = false;
        if (lb) s->set_lower_bound(buffer(*lb));
        if (ub) s->set_upper_bound(buffer(*ub));
        return s;
    }

    const V nan_at_7(V b) {
        b[7] = std::numeric_limits<real_t>::quiet_NaN();
        return b;
    }

    // A one-dimensional Laplacian of 2^k - 1 dofs, levels of half the size, the coarse operators
    // the stencil times 2^-level, or times coarse_scale^level.
    template <class MG>
    std::shared_ptr<MG> multigrid(ptrdiff_t n, const int levels, const real_t coarse_scale = 0.5) {
        auto mg = std::make_shared<MG>();
        mg->default_init();
        real_t s = 1;
        for (int l = 0; l < levels; ++l, s *= coarse_scale) {
            auto A = dense(laplacian(n, s), n);
            auto j = sfem::create_shiftable_jacobi(buffer(V(n, 2 * s)), H);
            j->set_relaxation_parameter(0.6);
            std::shared_ptr<sfem::MatrixFreeLinearSolver<real_t>> smoother;
            if (l + 1 < levels) {
                auto stationary = sfem::create_stationary<real_t>(A, j, H);
                stationary->set_max_it(3);
                smoother = stationary;
            } else {
                auto cg     = sfem::create_cg<real_t>(A, H);
                cg->verbose = false;
                cg->set_rtol(1e-12);
                cg->set_max_it(2000);
                cg->set_preconditioner_op(j);
                smoother = cg;
            }
            const ptrdiff_t                         nc = (n - 1) / 2, nf = 2 * n + 1;
            std::shared_ptr<sfem::Operator<real_t>> prolongation, restriction;
            if (l) {
                prolongation = sfem::make_op<real_t>(
                        nf,
                        n,
                        [n](const real_t *const c, real_t *const f) {
                            for (ptrdiff_t i = 0; i < n; ++i) {
                                f[2 * i] += c[i] / 2;
                                f[2 * i + 1] += c[i];
                                f[2 * i + 2] += c[i] / 2;
                            }
                        },
                        H);
            }
            if (l + 1 < levels) {
                restriction = sfem::make_op<real_t>(
                        nc,
                        n,
                        [nc](const real_t *const f, real_t *const c) {
                            for (ptrdiff_t i = 0; i < nc; ++i) c[i] += f[2 * i] / 2 + f[2 * i + 1] + f[2 * i + 2] / 2;
                        },
                        H);
            }
            mg->add_level(A, smoother, prolongation, restriction);
            n = nc;
        }
        return mg;
    }
}  // namespace

// Both bounds: a proportioning step off one bound ends at the other.
int test_mprgp_box() {
    {
        const V lb{0}, ub{1};
        V       x{0};
        auto    s = mprgp({1}, 1, &lb, &ub);
        SFEM_TEST_ASSERT(s->apply(V{10}.data(), x.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(std::abs(x[0] - 1) < 1e-12);
    }
    const ptrdiff_t n = 10;
    for (int seed = 0; seed < 100; ++seed) {
        const V                    A = random_spd(n, seed, 0.5);
        std::mt19937               g(seed + 999);
        std::normal_distribution<> d;
        V                          b(n), lb(n), ub(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            b[i]  = 3 * d(g);
            lb[i] = -0.3 * std::abs(d(g)) - 0.05;
            ub[i] = 0.3 * std::abs(d(g)) + 0.05;
        }
        // A dof held by equal bounds has no step to take, whatever its gradient.
        if (seed % 2) lb[seed % n] = ub[seed % n];
        const V ref = reference(A, b, lb, ub);
        for (const bool from_bound : {true, false}) {
            V    x = from_bound ? lb : V(n, 0);
            auto s = mprgp(A, n, &lb, &ub);
            SFEM_TEST_ASSERT(s->apply(b.data(), x.data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(max_difference(x, ref) < sfem::test::tol(1e-6, 2e-5));
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The power method's tolerance is relative: the estimate, and what rests on it, does not depend on
// the operator's scale.
int test_power_method_scale() {
    const ptrdiff_t n     = 200;
    const real_t    exact = 4 * std::pow(std::cos(M_PI / 2 / (n + 1)), 2);
    int             first = 0;
    for (const real_t scale : {1., 1e-3, 1e-9, 1e6}) {
        int  products = 0;
        auto cheb     = sfem::create_cheb3<real_t>(dense(laplacian(n, scale), n, &products), H);
        cheb->verbose = false;
        SFEM_TEST_ASSERT(cheb->init_with_ones() == SFEM_SUCCESS);
        printf("  Laplacian times %g: eigenvalue / exact %.4f in %d products\n",
               (double)scale,
               (double)(cheb->eig_max / (scale * exact)),
               products);
        SFEM_TEST_ASSERT(std::abs(cheb->eig_max / (scale * exact) - 1) < 5e-3);
        if (!first) first = products;
        // The same iterates, but for the rounding of the scaled entries: in float32 it is not far below the change
        // between two iterates at which the method stops.
        SFEM_TEST_ASSERT(std::abs(products - first) <= (sizeof(real_t) == 4 ? first / 10 : 2));
    }
    return SFEM_TEST_SUCCESS;
}

// 14 Lanczos steps: the end of a spectrum, and an eigenvalue above it that belongs to one unknown of many, as a
// distorted element's does. As many products of the power method do not see that one.
int test_lanczos_max_eigen_value() {
    const auto estimate =
            [](const std::shared_ptr<sfem::Operator<real_t>> &A, const std::shared_ptr<sfem::Operator<real_t>> &D_inv, V start) {
                auto                   blas = sfem::blas<real_t>(H);
                sfem::BlasExec<real_t> e(*blas, start.size());
                return sfem::lanczos_max_eigen_value(e, *A, *D_inv, 14, start.data());
            };
    const auto signs = [](const ptrdiff_t n) {
        V v(n);
        for (ptrdiff_t i = 0; i < n; ++i) v[i] = (uint32_t(i) * 2654435761u) >> 31 ? 1 : -1;
        return v;
    };
    const auto jacobi = [](const V &diag) {
        auto j = sfem::create_shiftable_jacobi(buffer(diag), H);
        j->set_relaxation_parameter(1);
        return j;
    };
    {
        // S L S with its Jacobi has the eigenvalues of L / 2. On 9 unknowns they are exact.
        for (const ptrdiff_t n : {9, 200}) {
            V A = laplacian(n), diag(n);
            for (ptrdiff_t i = 0; i < n; ++i) {
                const real_t s = std::pow(real_t(10), real_t(i % 4));
                diag[i]        = 2 * s * s;
                for (ptrdiff_t j = 0; j < n; ++j) A[i * n + j] *= s * std::pow(real_t(10), real_t(j % 4));
            }
            const double exact = 2 * std::pow(std::cos(M_PI / 2 / (n + 1)), 2);
            const auto   ritz  = estimate(dense(A, n), jacobi(diag), signs(n));
            printf("  %td unknowns: Ritz value / exact %.6f, residual %.1e\n", n, ritz.value / exact, ritz.residual);
            SFEM_TEST_ASSERT(ritz.value < exact * (1 + 1e-5) && ritz.value > (n == 9 ? 1 - 1e-5 : 0.97) * exact);
        }
    }
    {
        const ptrdiff_t n = 1000000;
        V               diag(n);
        for (ptrdiff_t i = 0; i < n; ++i) diag[i] = real_t(i + 1) / n;
        diag[n / 3]      = 1.25;
        const auto apply = [&diag](const real_t *const x, real_t *const y) {
            for (ptrdiff_t i = 0; i < ptrdiff_t(diag.size()); ++i) y[i] += diag[i] * x[i];
        };
        const auto   ritz   = estimate(sfem::make_op<real_t>(n, n, apply, H), jacobi(V(n, 1)), signs(n));
        const double lambda = std::max(1.1 * ritz.value, ritz.value + ritz.residual);

        sfem::PowerMethod<real_t> power;
        power.norm2 = [](const ptrdiff_t m, const real_t *const x) {
            return std::sqrt(std::inner_product(x, x + m, x, real_t(0)));
        };
        power.scal = [](const ptrdiff_t m, const real_t a, real_t *const x) {
            for (ptrdiff_t i = 0; i < m; ++i) x[i] *= a;
        };
        power.zeros         = [](const size_t m, real_t *const x) { std::fill(x, x + m, real_t(0)); };
        V            x      = signs(n), work(n);
        const double before = 1.1 * power.max_eigen_value(apply, 14, 0, n, x.data(), work.data());
        printf("  1 of %td unknowns at 1.25, the others below 1: bound %.4f, with the power method %.4f\n", n, lambda, before);
        SFEM_TEST_ASSERT(lambda >= 1.25 && lambda < 1.5);
        SFEM_TEST_ASSERT(before < 1.25);
    }
    // D is not positive definite; a product is not finite.
    SFEM_TEST_ASSERT(estimate(dense(laplacian(9), 9), jacobi(V(9, -2)), signs(9)).value == 0);
    V bad          = laplacian(9);
    bad[4 * 9 + 4] = std::numeric_limits<real_t>::quiet_NaN();
    SFEM_TEST_ASSERT(estimate(dense(bad, 9), jacobi(V(9, 2)), signs(9)).value == 0);
    return SFEM_TEST_SUCCESS;
}

// With the Jacobi preconditioner Chebyshev does not see a scaling of the unknowns: on S L S it takes the
// iterates of L, whose diagonal is constant, times S^-1.
int test_chebyshev_preconditioned() {
    const ptrdiff_t n = 60;
    const V         L = laplacian(n);
    V               A(L), s(n), b(n), sb(n), diag(n);
    for (ptrdiff_t i = 0; i < n; ++i) {
        s[i]    = std::pow(real_t(10), real_t(i % 4));
        b[i]    = std::sin(real_t(0.7) * (i + 1));
        sb[i]   = s[i] * b[i];
        diag[i] = 2 * s[i] * s[i];
    }
    for (ptrdiff_t i = 0; i < n; ++i) {
        for (ptrdiff_t j = 0; j < n; ++j) A[i * n + j] *= s[i] * s[j];
    }
    auto jacobi = sfem::create_shiftable_jacobi(buffer(diag), H);
    jacobi->set_relaxation_parameter(1);

    auto plain  = sfem::create_cheb3<real_t>(dense(L, n), H);
    auto scaled = sfem::create_cheb3<real_t>(dense(A, n), H);
    scaled->set_preconditioner_op(jacobi);
    for (auto &cheb : {plain, scaled}) {
        cheb->verbose = false;
        cheb->set_max_it(7);
        SFEM_TEST_ASSERT(cheb->init_with_ones() == SFEM_SUCCESS);
    }
    const real_t exact = 4 * std::pow(std::cos(M_PI / 2 / (n + 1)), 2);
    SFEM_TEST_ASSERT(std::abs(plain->eig_max / exact - 1) < 1e-2);
    SFEM_TEST_ASSERT(std::abs(scaled->eig_max / (exact / 2) - 1) < 1e-2);
    plain->eig_max  = exact;
    scaled->eig_max = exact / 2;

    for (const bool zero_guess : {true, false}) {
        V x(n, zero_guess ? 0 : 1), y(n);
        for (ptrdiff_t i = 0; i < n; ++i) y[i] = x[i] / s[i];
        plain->set_initial_guess_zero(zero_guess);
        scaled->set_initial_guess_zero(zero_guess);
        SFEM_TEST_ASSERT(plain->apply(b.data(), x.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(scaled->apply(sb.data(), y.data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < n; ++i) y[i] *= s[i];
        const real_t difference = max_difference(x, y);
        printf("  Chebyshev with Jacobi, %s guess: difference %.1e\n", zero_guess ? "zero" : "given", (double)difference);
        SFEM_TEST_ASSERT(difference < (sizeof(real_t) == 8 ? 1e-10 : 1e-3));
    }
    return SFEM_TEST_SUCCESS;
}

int test_not_finite_stops() {
    const ptrdiff_t n = 40;
    const V         A = laplacian(n), b(n, 1), bad = nan_at_7(b), ub(n, 1);
    V               D(n * n, 0);
    for (ptrdiff_t i = 0; i < n; ++i) D[i * n + i] = 1;
    V nan_operator          = A;
    nan_operator[7 * n + 7] = std::numeric_limits<real_t>::quiet_NaN();
    auto jacobi             = sfem::create_shiftable_jacobi(buffer(V(n, 2)), H);

    for (const bool preconditioned : {false, true}) {
        for (const bool curvature_stop : {false, true}) {
            for (const bool nan_in_operator : {false, true}) {
                int  products = 0;
                auto cg       = sfem::create_cg<real_t>(dense(nan_in_operator ? nan_operator : A, n, &products), H);
                cg->verbose   = false;
                cg->stop_on_negative_curvature = curvature_stop;
                if (preconditioned) cg->set_preconditioner_op(jacobi);
                V x(n, 0);
                SFEM_TEST_ASSERT(cg->apply(nan_in_operator ? b.data() : bad.data(), x.data()) != SFEM_SUCCESS);
                SFEM_TEST_ASSERT(products <= 2);
                SFEM_TEST_ASSERT(!cg->negative_curvature());
                SFEM_TEST_ASSERT(cg->iterations() == 0);
            }
        }
    }
    for (const bool nan_in_operator : {false, true}) {
        int  products = 0;
        auto s        = sfem::create_mprgp<real_t>(dense(nan_in_operator ? nan_operator : A, n, &products), H);
        s->verbose    = false;
        s->set_upper_bound(buffer(ub));
        s->set_max_eig(4);
        V x(n, 0);
        SFEM_TEST_ASSERT(s->apply(nan_in_operator ? b.data() : bad.data(), x.data()) != SFEM_SUCCESS);
        SFEM_TEST_ASSERT(products <= 3);
        SFEM_TEST_ASSERT(!s->met_negative_curvature() && !s->met_divergence());
    }
    {
        auto mg     = multigrid<sfem::Multigrid<real_t>>(127, 3);
        mg->verbose = false;
        mg->set_max_it(1000);
        V x(127, 0);
        SFEM_TEST_ASSERT(mg->apply(nan_at_7(V(127, 0.01)).data(), x.data()) != SFEM_SUCCESS);
        SFEM_TEST_ASSERT(mg->iterations() == 0);
    }
    return SFEM_TEST_SUCCESS;
}

// The preconditioner is the inverse: after one step r = 0, and the next would be 0 / 0.
int test_cg_exact_preconditioner() {
    const ptrdiff_t n = 8;
    V               D(n * n, 0), d(n), b(n);
    for (ptrdiff_t i = 0; i < n; ++i) {
        D[i * n + i] = d[i] = std::ldexp(real_t(1), int(i % 4));
        b[i]                = std::ldexp(real_t(1), int(i % 3));
    }
    auto cg      = sfem::create_cg<real_t>(dense(D, n), H);
    cg->verbose  = false;
    auto inverse = sfem::create_shiftable_jacobi(buffer(d), H);
    inverse->set_relaxation_parameter(1);
    cg->set_preconditioner_op(inverse);
    V x(n, 0), ref(n);
    for (ptrdiff_t i = 0; i < n; ++i) ref[i] = b[i] / d[i];
    SFEM_TEST_ASSERT(cg->apply(b.data(), x.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(max_difference(x, ref) < 1e-14);
    return SFEM_TEST_SUCCESS;
}

// Preconditioners that are symmetric but not positive definite: r.z is no square of a norm. CG converges with them, and
// says so: by the residual's own norm. With the negative of a positive definite one its steps are that one's.
int test_cg_indefinite_preconditioner() {
    const ptrdiff_t n = 40;
    V               A = laplacian(n), b(n);
    for (ptrdiff_t i = 0; i < n; ++i) {
        A[i * n + i] += 0.1 * (i % 5);
        b[i] = 1 + std::sin(real_t(i));
    }
    const auto solve = [&](const std::function<bool(ptrdiff_t)> &negative, V &x) {
        V d(n);
        for (ptrdiff_t i = 0; i < n; ++i) d[i] = negative(i) ? -A[i * n + i] : A[i * n + i];
        auto jacobi = sfem::create_shiftable_jacobi(buffer(d), H);
        auto cg     = sfem::create_cg<real_t>(dense(A, n), H);
        cg->verbose = false;
        cg->set_rtol(1e-8);
        cg->set_atol(1e-14);
        cg->set_max_it(200);
        cg->set_preconditioner_op(jacobi);
        x.assign(n, 0);
        return cg->apply(b.data(), x.data()) == SFEM_SUCCESS ? cg->iterations() : -1;
    };
    V         definite, x;
    const int reference = solve([](ptrdiff_t) { return false; }, definite);
    const int opposite  = solve([](ptrdiff_t) { return true; }, x);
    printf("  Jacobi %d iterations, its negative %d\n", reference, opposite);
    SFEM_TEST_ASSERT(reference > 0 && std::abs(opposite - reference) <= 3);
    SFEM_TEST_ASSERT(max_difference(x, definite) < sfem::test::tol(1e-6, 2e-5));
    for (const int every : {2, 5, 20}) {
        const int steps = solve([every](const ptrdiff_t i) { return i % every == 1; }, x);
        printf("  one entry of %d negative: %d iterations\n", every, steps);
        SFEM_TEST_ASSERT(steps > 0 && steps < 200);
        SFEM_TEST_ASSERT(max_difference(x, definite) < sfem::test::tol(1e-6, 2e-5));
    }
    return SFEM_TEST_SUCCESS;
}

// r.z = 0 where r is not: with a preconditioner that is indefinite, or zero where the residual is not. CG has no
// direction to go on in, at the start or after a step, and has not solved the system.
int test_cg_without_a_direction() {
    const ptrdiff_t n    = 40;
    const real_t    none = std::numeric_limits<real_t>::infinity();  // its inverse, the preconditioner's entry, is zero
    struct {
        const char *name;
        real_t      even, odd, b_even;
        int         iterations;
    } const cases[] = {{"indefinite", 1, -1, 1, 0}, {"zero on b", 1, none, 0, 0}, {"zero on half of b", 1, none, 1, 1}};
    V A(n * n, 0);
    for (ptrdiff_t i = 0; i < n; ++i) A[i * n + i] = 1;
    for (const auto &c : cases) {
        V d(n), b(n, 1), x(n, 0);
        for (ptrdiff_t i = 0; i < n; ++i) {
            d[i] = i % 2 ? c.odd : c.even;
            if (i % 2 == 0) b[i] = c.b_even;
        }
        auto jacobi = sfem::create_shiftable_jacobi(buffer(d), H);
        jacobi->set_relaxation_parameter(1);
        auto cg     = sfem::create_cg<real_t>(dense(A, n), H);
        cg->verbose = false;
        cg->set_preconditioner_op(jacobi);
        const int status = cg->apply(b.data(), x.data());
        printf("  %s: status %d after %d iterations, |x - b| %g\n", c.name, status, cg->iterations(), max_difference(x, b));
        SFEM_TEST_ASSERT(max_difference(x, b) == 1);
        SFEM_TEST_ASSERT(cg->iterations() == c.iterations);
        SFEM_TEST_ASSERT(status != SFEM_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

// iterations() is the number of steps taken, at most max_it: CG makes one product a step and one for
// the first residual, BiCGStab two a step, one where it stops half way.
int test_iterations_are_the_steps() {
    const ptrdiff_t n = 40;
    V               A = laplacian(n), d(n), b(n);
    for (ptrdiff_t i = 0; i < n; ++i) {
        A[i * n + i] += 0.1 * (i % 5);
        d[i] = A[i * n + i];
        b[i] = 1 + std::sin(real_t(i));
    }
    const auto jacobi = sfem::create_shiftable_jacobi(buffer(d), H);
    const auto run    = [&](const char *name, auto solver, const int &products, const int per_step) {
        solver->verbose = false;
        solver->set_rtol(1e-8);
        solver->set_atol(1e-14);
        for (const int max_it : {1000, 5, 1, 0}) {
            solver->set_max_it(max_it);
            V         x(n, 0);
            const int before = products;
            const int status = solver->apply(b.data(), x.data());
            const int steps = solver->iterations(), spent = products - before - 1;
            printf("  %s, max_it %d: %d iterations, %d products after the first residual\n", name, max_it, steps, spent);
            SFEM_TEST_ASSERT((status == SFEM_SUCCESS) == (max_it == 1000));
            SFEM_TEST_ASSERT(max_it == 1000 ? steps > 5 && steps < max_it : steps == max_it);
            SFEM_TEST_ASSERT(spent == per_step * steps || (max_it == 1000 && per_step == 2 && spent == per_step * steps - 1));
        }
        // Nothing to do, after a solve.
        V x(n, 0);
        SFEM_TEST_ASSERT(solver->apply(V(n, 0).data(), x.data()) == SFEM_SUCCESS && solver->iterations() == 0);
        return SFEM_TEST_SUCCESS;
    };
    for (const bool preconditioned : {false, true}) {
        int  products = 0;
        auto cg       = sfem::create_cg<real_t>(dense(A, n, &products), H);
        auto bcgs     = sfem::create_bcgs<real_t>(dense(A, n, &products), H);
        if (preconditioned) {
            cg->set_preconditioner_op(jacobi);
            bcgs->set_preconditioner_op(jacobi);
        }
        SFEM_TEST_ASSERT(run(preconditioned ? "CG, Jacobi" : "CG", cg, products, 1) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(run(preconditioned ? "BiCGStab, Jacobi" : "BiCGStab", bcgs, products, 2) == SFEM_TEST_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

// The multipliers stay from one solve to the next: a load that lets go of the bound must not leave
// a reaction across the open gap.
int test_shifted_penalty_reused() {
    const auto create = [](const V &A, const ptrdiff_t n, const V &ub) {
        auto op = dense(A, n);
        auto sp = std::make_shared<sfem::ShiftedPenalty<real_t>>();
        sp->set_op(op);
        sp->default_init();
        sp->set_atol(sfem::by_precision<real_t>(1e-10, 1e-5));
        sp->set_max_it(60);
        sp->set_max_inner_it(30);
        sp->set_penalty_param(10);
        sp->check_each = 1 << 30;
        auto cg        = sfem::create_cg<real_t>(op, H);
        cg->verbose    = false;
        cg->set_atol(sfem::by_precision<real_t>(1e-14, 1e-8));
        cg->set_rtol(sfem::by_precision<real_t>(1e-12, 1e-6));
        cg->set_max_it(2000);
        sp->set_linear_solver(cg);
        sp->set_upper_bound(buffer(ub));
        return sp;
    };
    const ptrdiff_t n = 12;
    for (int seed = 0; seed < 50; ++seed) {
        const V                    A = random_spd(n, seed, 1);
        std::mt19937               g(seed + 5);
        std::normal_distribution<> d;
        V                          b(n), ub(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            b[i]  = 2 * d(g);
            ub[i] = 0.1 + 0.2 * std::abs(d(g));
        }
        auto sp = create(A, n, ub);
        V    x(n, 0);
        for (const real_t load : {1., 0.8, 0.1}) {
            V b_load = b;
            for (auto &v : b_load) v *= load;
            SFEM_TEST_ASSERT(sp->apply(b_load.data(), x.data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(max_difference(x, reference(A, b_load, V(n, -inf), ub)) < sfem::test::tol(1e-6, 2e-5));
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_operator_replaced() {
    const ptrdiff_t n = 60;
    V               b(n), ub(n), x(n, 0);
    for (ptrdiff_t i = 0; i < n; ++i) {
        b[i]  = 0.01 * (1 + std::sin(0.3 * i));
        ub[i] = 1 + 0.3 * std::cos(real_t(i));
    }
    const V ref = reference(laplacian(n), b, V(n, -inf), ub);
    auto    qp  = mprgp(laplacian(n), n, nullptr, &ub);
    SFEM_TEST_ASSERT(qp->apply(b.data(), x.data()) == SFEM_SUCCESS);
    // The eigenvalue estimate is the operator's.
    qp->set_op(dense(laplacian(n, 100), n));
    V b100 = b;
    for (auto &v : b100) v *= 100;
    std::fill(x.begin(), x.end(), 0);
    SFEM_TEST_ASSERT(qp->apply(b100.data(), x.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(max_difference(x, ref) < sfem::test::tol(1e-6, 2e-5));

    auto bcgs     = sfem::create_bcgs<real_t>(dense(laplacian(n), n), H);
    bcgs->verbose = false;
    bcgs->set_op(dense(laplacian(2 * n), 2 * n));
    bcgs->set_rtol(sfem::test::tol(1e-10, 1e-5));  // the default is out of reach at this condition in float32
    SFEM_TEST_ASSERT(bcgs->rows() == 2 * n);
    V b2(2 * n, 1), x2(2 * n, 0), r2(2 * n, 0);
    SFEM_TEST_ASSERT(bcgs->apply(b2.data(), x2.data()) == SFEM_SUCCESS);
    dense(laplacian(2 * n), 2 * n)->apply(x2.data(), r2.data());
    // x reaches 1800: its rounding alone is a residual of 5e-4 in float32.
    SFEM_TEST_ASSERT(max_difference(r2, b2) < sfem::test::tol(1e-6, 5e-3));
    return SFEM_TEST_SUCCESS;
}

// The shadow residual becomes orthogonal to the residual in the first iteration, and the third direction is not a number: a
// failure, with the last iterate.
int test_bcgs_breakdown_keeps_the_iterate() {
    const V    b = {1, 0, 0};
    V          x(3, 0);
    const auto bcgs = sfem::create_bcgs<real_t>(dense({1, 0, 1, -1, 1, -1, 0, 1, 1}, 3), H);
    bcgs->verbose   = false;
    SFEM_TEST_ASSERT(bcgs->apply(b.data(), x.data()) == SFEM_FAILURE);
    for (const real_t v : x) SFEM_TEST_ASSERT(std::isfinite(v));
    return SFEM_TEST_SUCCESS;
}

// A sparse shift replaces the last one, on other nodes or on all of them.
int test_block_jacobi_shift_replaced() {
    const ptrdiff_t n_nodes = 4;
    V               d(6 * n_nodes, 0);
    for (ptrdiff_t i = 0; i < n_nodes; ++i) d[6 * i] = d[6 * i + 3] = d[6 * i + 5] = 2;
    auto       mask    = sfem::create_host_buffer<mask_t>(mask_count(3 * n_nodes));
    const auto on_node = [](const idx_t node) {
        auto idx       = sfem::create_host_buffer<idx_t>(1);
        idx->data()[0] = node;
        return sfem::create_sparse_block_vector(idx, buffer({1, 0, 0, 1, 0, 1}));
    };
    const auto check = [&](sfem::ShiftableOperator<real_t> &jacobi) {
        const V    r(3 * n_nodes, 1);
        const auto inverse = [&]() {
            V z(3 * n_nodes, 0);
            jacobi.apply(r.data(), z.data());
            return z;
        };
        const auto expected = [](const V &z, const std::vector<ptrdiff_t> &shifted) {
            for (ptrdiff_t i = 0; i < ptrdiff_t(z.size()); ++i) {
                const bool   on  = std::find(shifted.begin(), shifted.end(), i / 3) != shifted.end();
                const real_t ref = on ? real_t(1) / 10 : real_t(1) / 2;
                if (std::abs(z[i] - ref) > 1e-6) return false;
            }
            return true;
        };
        SFEM_TEST_ASSERT(jacobi.rows() == 3 * n_nodes && jacobi.cols() == 3 * n_nodes);
        const auto first = on_node(0), second = on_node(1);
        const auto scaling = buffer({8});
        SFEM_TEST_ASSERT(expected(inverse(), {}));
        jacobi.shift(first, scaling);
        jacobi.shift(first, scaling);
        SFEM_TEST_ASSERT(expected(inverse(), {0}));
        jacobi.shift(second, scaling);
        SFEM_TEST_ASSERT(expected(inverse(), {1}));
        V all(6 * n_nodes, 0);
        for (ptrdiff_t i = 0; i < n_nodes; ++i) all[6 * i] = all[6 * i + 3] = all[6 * i + 5] = 8;
        jacobi.shift(buffer(all));
        SFEM_TEST_ASSERT(expected(inverse(), {0, 1, 2, 3}));
        jacobi.shift(second, scaling);
        SFEM_TEST_ASSERT(expected(inverse(), {1}));
        return SFEM_TEST_SUCCESS;
    };
    auto jacobi = sfem::create_shiftable_block_sym_jacobi(3, buffer(d), mask, H);
    jacobi->set_relaxation_parameter(1);
    SFEM_TEST_ASSERT(check(*jacobi) == SFEM_TEST_SUCCESS);
    auto mixed = sfem::create_mixed_precision_shiftable_block_sym_jacobi<real_t, float>(3, buffer(d), mask, H);
    mixed->set_relaxation_parameter(1);
    SFEM_TEST_ASSERT(check(*mixed) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

int test_multigrid_outcome() {
    const ptrdiff_t n = 127;
    const V         b(n, 0.01);
    const auto      residual = [&](const V &x) {
        V r(n, 0);
        dense(laplacian(n), n)->apply(x.data(), r.data());
        real_t s = 0;
        for (ptrdiff_t i = 0; i < n; ++i) s += (r[i] - b[i]) * (r[i] - b[i]);
        return std::sqrt(s);
    };
    const auto solve = [&](const int levels, const real_t coarse_scale, const real_t atol, const int max_it, V &x) {
        auto mg     = multigrid<sfem::Multigrid<real_t>>(n, levels, coarse_scale);
        mg->verbose = false;
        mg->set_atol(atol);
        mg->set_max_it(max_it);
        std::fill(x.begin(), x.end(), 0);
        return mg->apply(b.data(), x.data());
    };
    V            x(n);
    const real_t atol = sfem::by_precision<real_t>(1e-10, 1e-4);  // x reaches 20
    SFEM_TEST_ASSERT(solve(3, 0.5, atol, 50, x) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(residual(x) < atol);
    // A coarse operator too stiff, then too soft (the cycle diverges).
    SFEM_TEST_ASSERT(solve(3, 50, atol, 5, x) != SFEM_SUCCESS);
    SFEM_TEST_ASSERT(solve(3, 0.05, atol, 5, x) != SFEM_SUCCESS);
    // No tolerance: the cycles asked for.
    SFEM_TEST_ASSERT(solve(3, 0.5, 0, 2, x) == SFEM_SUCCESS);
    // One level is its solver.
    SFEM_TEST_ASSERT(solve(1, 1, atol, 10, x) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(residual(x) < sfem::test::tol(1e-9, 4e-4));
    return SFEM_TEST_SUCCESS;
}

// One level, or only a lower bound with the coarse correction projected on it.
int test_shifted_penalty_multigrid_bounds() {
    const ptrdiff_t n = 127;
    for (const int levels : {1, 3}) {
        for (const bool lower : {false, true}) {
            const real_t sign = lower ? -1 : 1;
            const V      b(n, sign * 0.01), bound(n, sign * 5);
            auto         mg = multigrid<sfem::ShiftedPenaltyMultigrid<real_t>>(n, levels);
            mg->set_max_it(100);
            mg->set_atol(sfem::by_precision<real_t>(1e-9, 1e-4));
            mg->set_project_coarse_space_correction(true);
            if (lower) {
                mg->set_lower_bound(buffer(bound));
            } else {
                mg->set_upper_bound(buffer(bound));
            }
            V x(n, 0);
            SFEM_TEST_ASSERT(mg->apply(b.data(), x.data()) == SFEM_SUCCESS);
            const V ref = lower ? reference(laplacian(n), b, bound, V(n, inf)) : reference(laplacian(n), b, V(n, -inf), bound);
            printf("  %d levels, %s bound: error %.1e\n", levels, lower ? "lower" : "upper", (double)max_difference(x, ref));
            SFEM_TEST_ASSERT(max_difference(x, ref) < sfem::test::tol(1e-5, 1e-4));
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A residual asked for below its rounding: the cycles end where they no longer move x, and that is the solution as far
// as it can be computed; cut short before it, the solve still fails.
int test_shifted_penalty_multigrid_stops_at_the_resolution() {
    const ptrdiff_t n = 127;
    const V         b(n, 0.01), bound(n, 5);
    const V         ref = reference(laplacian(n), b, V(n, -inf), bound);
    for (const int max_it : {100, 2}) {
        auto mg = multigrid<sfem::ShiftedPenaltyMultigrid<real_t>>(n, 3);
        mg->set_max_it(max_it);
        mg->set_atol(sfem::by_precision<real_t>(1e-9, 1e-4));
        mg->set_rtol(0);
        mg->set_residual_atol(std::numeric_limits<real_t>::min());
        mg->set_project_coarse_space_correction(true);
        mg->set_upper_bound(buffer(bound));
        V         x(n, 0);
        const int status = mg->apply(b.data(), x.data());
        printf("  at most %d iterations: %s after %d, error %.1e\n", max_it, status == SFEM_SUCCESS ? "converged" : "failed", mg->iterations(), (double)max_difference(x, ref));
        SFEM_TEST_ASSERT((status == SFEM_SUCCESS) == (max_it == 100));
        if (status != SFEM_SUCCESS) continue;
        SFEM_TEST_ASSERT(mg->iterations() < 90);
        SFEM_TEST_ASSERT(max_difference(x, ref) < sfem::test::tol(1e-5, 1e-5));
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_mprgp_box);
    SFEM_RUN_TEST(test_power_method_scale);
    SFEM_RUN_TEST(test_lanczos_max_eigen_value);
    SFEM_RUN_TEST(test_chebyshev_preconditioned);
    SFEM_RUN_TEST(test_not_finite_stops);
    SFEM_RUN_TEST(test_cg_exact_preconditioner);
    SFEM_RUN_TEST(test_cg_indefinite_preconditioner);
    SFEM_RUN_TEST(test_cg_without_a_direction);
    SFEM_RUN_TEST(test_iterations_are_the_steps);
    SFEM_RUN_TEST(test_shifted_penalty_reused);
    SFEM_RUN_TEST(test_operator_replaced);
    SFEM_RUN_TEST(test_bcgs_breakdown_keeps_the_iterate);
    SFEM_RUN_TEST(test_block_jacobi_shift_replaced);
    SFEM_RUN_TEST(test_multigrid_outcome);
    SFEM_RUN_TEST(test_shifted_penalty_multigrid_bounds);
    SFEM_RUN_TEST(test_shifted_penalty_multigrid_stops_at_the_resolution);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
