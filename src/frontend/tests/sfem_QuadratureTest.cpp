#include "sfem_test.hpp"

#include "hex8_quadrature.hpp"
#include "line_quadrature.hpp"
#include "line_quadrature_gauss_lobatto.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

// The hand-written rules on [0, 1] and [0, 1]^3 integrate the monomials up to their degree. The sums are formed
// in long double: what is left are the last digits of the tables.
static int check_moments(const char *const name, const long double worst) {
    const long double tol = 4 * (long double)std::numeric_limits<scalar_t>::epsilon();
    if (!(worst < tol)) std::printf("%s: moments off by %Lg\n", name, worst);
    SFEM_TEST_ASSERT(worst < tol);
    return SFEM_TEST_SUCCESS;
}

template <int N>
static int check_line_rule(const char *const name, const int degree, const scalar_t (&x)[N], const scalar_t (&w)[N]) {
    long double worst = 0;
    for (int k = 0; k <= degree; k++) {
        long double sum = 0;
        for (int q = 0; q < N; q++) {
            sum += w[q] * std::pow((long double)x[q], k);
        }
        worst = std::max(worst, std::abs(sum - 1.L / (k + 1)));
    }
    return check_moments(name, worst);
}

template <int N>
static int check_hex8_rule(const char *const name,
                           const int         degree,
                           const scalar_t (&x)[N],
                           const scalar_t (&y)[N],
                           const scalar_t (&z)[N],
                           const scalar_t (&w)[N]) {
    long double worst = 0;
    for (int i = 0; i <= degree; i++) {
        for (int j = 0; i + j <= degree; j++) {
            for (int k = 0; i + j + k <= degree; k++) {
                long double sum = 0;
                for (int q = 0; q < N; q++) {
                    sum += w[q] * std::pow((long double)x[q], i) * std::pow((long double)y[q], j) *
                           std::pow((long double)z[q], k);
                }
                worst = std::max(worst, std::abs(sum - 1.L / ((i + 1) * (j + 1) * (k + 1))));
            }
        }
    }
    return check_moments(name, worst);
}

#define CHECK_GAUSS(n) \
    SFEM_TEST_ASSERT(check_line_rule("line_q" #n, 2 * n - 1, line_q##n##_x, line_q##n##_w) == SFEM_TEST_SUCCESS)
#define CHECK_LOBATTO(n) \
    SFEM_TEST_ASSERT(check_line_rule("line_GL_q" #n, 2 * n - 3, line_GL_q##n##_x, line_GL_q##n##_w) == SFEM_TEST_SUCCESS)
#define CHECK_HEX8(n, degree) \
    SFEM_TEST_ASSERT(check_hex8_rule("q" #n, degree, q##n##_x, q##n##_y, q##n##_z, q##n##_w) == SFEM_TEST_SUCCESS)

int test_gauss() {
    CHECK_GAUSS(2);
    CHECK_GAUSS(3);
    CHECK_GAUSS(4);
    CHECK_GAUSS(5);
    CHECK_GAUSS(6);
    CHECK_GAUSS(7);
    CHECK_GAUSS(8);
    CHECK_GAUSS(9);
    CHECK_GAUSS(10);
    CHECK_GAUSS(11);
    CHECK_GAUSS(12);
    CHECK_GAUSS(13);
    CHECK_GAUSS(16);
    CHECK_GAUSS(17);
    CHECK_GAUSS(22);
    CHECK_GAUSS(23);
    CHECK_GAUSS(24);
    CHECK_GAUSS(25);
    CHECK_GAUSS(47);
    CHECK_GAUSS(48);
    return SFEM_TEST_SUCCESS;
}

int test_lobatto() {
    CHECK_LOBATTO(2);
    CHECK_LOBATTO(3);
    CHECK_LOBATTO(5);
    CHECK_LOBATTO(7);
    CHECK_LOBATTO(9);
    CHECK_LOBATTO(17);
    CHECK_LOBATTO(19);
    return SFEM_TEST_SUCCESS;
}

int test_hex8() {
    CHECK_HEX8(6, 3);
    CHECK_HEX8(8, 3);
    CHECK_HEX8(27, 5);
    CHECK_HEX8(58, 9);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_gauss);
    SFEM_RUN_TEST(test_lobatto);
    SFEM_RUN_TEST(test_hex8);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
