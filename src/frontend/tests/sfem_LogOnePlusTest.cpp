// `sfem_log1p` is only correct while its floating-point fence survives.
//
// The generated kernels compute `log(det F)`, and a deformation gradient is
// the identity plus something small, so the argument lands near 1 and a plain
// logarithm discards everything below eps relative to 1.  `sfem_log1p` recovers
// it from the part of `x` that `1 + x` rounded away -- arithmetic that
// `-ffast-math`, which this project builds with, is entitled to fold to zero.
// `float_control` / `__builtin_assoc_barrier` stop it.
//
// The failure mode this test exists for is silent.  A compiler that does not
// recognise the fence, or a build that inlines through it, leaves a function
// that still returns an answer -- just the one a plain `log(1 + x)` would give,
// four orders worse, with nothing to show for it.  The assertions below are
// chosen to sit in that gap: at x = 1e-8 the accurate answer is right to a few
// ulp and the unfenced one is wrong at 8e-5.

#include "sfem_test.hpp"

#include "kernel_math.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

    // Values spanning the range a deformation gradient produces, from a strain
    // far below eps-relative-to-1 up to a large deformation.
    const double kProbes[] = {1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, -0.1, -0.5, 1.0, 3.0};

    int test_log1p_matches_the_library() {
        for (const double x : kProbes) {
            const double ours = sfem::codegen::sfem_log1p(x);
            const double scalar = sfem::codegen::sfem_log1p_scalar(x);
            const double reference = std::log1p(x);
            SFEM_TEST_ASSERT(std::abs(ours - reference) <= 1e-15 * std::abs(reference));
            SFEM_TEST_ASSERT(std::abs(scalar - reference) <= 1e-15 * std::abs(reference));
        }
        return SFEM_TEST_SUCCESS;
    }

    /// The same, evaluated where the kernels evaluate it.
    ///
    /// A fence can hold for a direct call and be lost when the function is
    /// inlined into a vectorized loop compiled with the project's flags, which
    /// is the only place that matters, so it is checked there too.
    int test_log1p_survives_a_vectorized_loop() {
        constexpr int n = sizeof(kProbes) / sizeof(kProbes[0]);
        double        out[n];

#pragma omp simd
        for (int i = 0; i < n; ++i) {
            out[i] = sfem::codegen::sfem_log1p(kProbes[i]);
        }

        for (int i = 0; i < n; ++i) {
            const double reference = std::log1p(kProbes[i]);
            SFEM_TEST_ASSERT(std::abs(out[i] - reference) <= 1e-15 * std::abs(reference));
        }
        return SFEM_TEST_SUCCESS;
    }

    /// float has coefficients of its own.
    int test_log1p_in_float() {
        constexpr int n = sizeof(kProbes) / sizeof(kProbes[0]);
        float         in[n], out[n];
        for (int i = 0; i < n; ++i) {
            in[i] = static_cast<float>(kProbes[i]);
        }

#pragma omp simd
        for (int i = 0; i < n; ++i) {
            out[i] = sfem::codegen::sfem_log1p(in[i]);
        }

        for (int i = 0; i < n; ++i) {
            const double reference = std::log1p(static_cast<double>(in[i]));
            const float  scalar    = sfem::codegen::sfem_log1p_scalar(in[i]);
            SFEM_TEST_ASSERT(std::abs(out[i] - reference) <= 2e-7 * std::abs(reference));
            SFEM_TEST_ASSERT(std::abs(scalar - reference) <= 2e-7 * std::abs(reference));
        }
        return SFEM_TEST_SUCCESS;
    }

    /// det F <= 0: an inverted element must not give a finite energy, a line search rejects the
    /// step by it. On the bits, since fast-math lets the compiler drop `isnan`.
    template <typename T, typename Bits>
    int inverted_elements_are_not_finite(const Bits exponent) {
        volatile T opaque[4] = {T(-1), T(-1.5), T(-100), T(-1e30)};
        T          in[4], out[4];
        for (int i = 0; i < 4; ++i) {
            in[i] = opaque[i];
        }

#pragma omp simd
        for (int i = 0; i < 4; ++i) {
            out[i] = sfem::codegen::sfem_log1p(in[i]);
        }

        for (int i = 0; i < 4; ++i) {
            Bits bits;
            std::memcpy(&bits, &out[i], sizeof(bits));
            SFEM_TEST_ASSERT((bits & exponent) == exponent);
            const T scalar = sfem::codegen::sfem_log1p_scalar(in[i]);
            std::memcpy(&bits, &scalar, sizeof(bits));
            SFEM_TEST_ASSERT((bits & exponent) == exponent);
        }
        return SFEM_TEST_SUCCESS;
    }

    int test_log1p_of_an_inverted_element() {
        SFEM_TEST_ASSERT(inverted_elements_are_not_finite<double>(uint64_t(0x7ff0000000000000ull)) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(inverted_elements_are_not_finite<float>(uint32_t(0x7f800000u)) == SFEM_TEST_SUCCESS);
        return SFEM_TEST_SUCCESS;
    }

    /// And that it is doing something a plain logarithm does not.
    ///
    /// Without this the two tests above would pass on a build where the fence
    /// was gone but the tolerance happened to be generous.
    int test_a_plain_logarithm_would_fail_these() {
        // `volatile` so the compiler evaluates this at run time.  Folded at
        // compile time it is computed exactly and the control passes for the
        // wrong reason, which would leave the two tests above unable to tell a
        // working fence from a dead one.
        volatile double opaque = 1e-8;
        const double    x = opaque;
        const double    plain = std::log(1.0 + x);
        const double reference = std::log1p(x);
        // The gap the tests above live in: an accurate log1p holds 1e-15 or
        // better here, a plain logarithm is out by about 6e-9.  Asserting the
        // middle of that keeps the control honest without pinning the exact
        // error of somebody else's libm.
        SFEM_TEST_ASSERT(std::abs(plain - reference) > 1e-12 * std::abs(reference));
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_log1p_matches_the_library);
    SFEM_RUN_TEST(test_log1p_survives_a_vectorized_loop);
    SFEM_RUN_TEST(test_log1p_in_float);
    SFEM_RUN_TEST(test_log1p_of_an_inverted_element);
    SFEM_RUN_TEST(test_a_plain_logarithm_would_fail_these);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
