#include "sfem_test.hpp"

#include "line_quadrature.hpp"

#include <math.h>
#include <stdio.h>

// The Gauss rule with n points on [0, 1] integrates x^k exactly for k < 2n
static int check_rule(const int n, const scalar_t *const x, const scalar_t *const w) {
    double worst = 0;
    for (int k = 0; k < 2 * n; k++) {
        double sum = 0;
        for (int q = 0; q < n; q++) {
            sum += w[q] * pow(x[q], k);
        }
        worst = fmax(worst, fabs(sum - 1. / (k + 1)));
    }

    const double tol = sizeof(scalar_t) == sizeof(double) ? 1e-9 : 1e-6;  // the tables have ten digits
    if (!(worst < tol)) {
        printf("rule with %d points: moments off by %g\n", n, worst);
    }
    SFEM_TEST_ASSERT(worst < tol);
    return SFEM_TEST_SUCCESS;
}

#define CHECK_RULE(n) SFEM_TEST_ASSERT(check_rule(line_q##n##_n, line_q##n##_x, line_q##n##_w) == SFEM_TEST_SUCCESS)

int test_moments() {
    CHECK_RULE(2);
    CHECK_RULE(3);
    CHECK_RULE(4);
    CHECK_RULE(5);
    CHECK_RULE(6);
    CHECK_RULE(7);
    CHECK_RULE(8);
    CHECK_RULE(9);
    CHECK_RULE(10);
    CHECK_RULE(11);
    CHECK_RULE(12);
    CHECK_RULE(13);
    CHECK_RULE(16);
    CHECK_RULE(17);
    CHECK_RULE(22);
    CHECK_RULE(23);
    CHECK_RULE(24);
    CHECK_RULE(25);
    CHECK_RULE(47);
    CHECK_RULE(48);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_moments);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
