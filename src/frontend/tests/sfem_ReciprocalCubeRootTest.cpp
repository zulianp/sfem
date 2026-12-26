// `sfem_rcbrt(J) = J^(-1/3)`, from which the generated kernels make J^(-2/3), J^(-4/3) and their
// derivatives. It is evaluated in a vectorized loop, where the kernels evaluate it.

#include "sfem_test.hpp"

#include "kernel_math.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

    constexpr int kCount = 4096;

    /// det F from a nearly collapsed to a much enlarged element, then the range of the format.
    template <typename T>
    T probe(const int i, const double low, const double high) {
        return static_cast<T>(std::exp(std::log(low) + (std::log(high) - std::log(low)) * i / (kCount - 1)));
    }

    /// The error is read off the cube, `r^3 x = 1 + 3 error`: a library cube root would bring one
    /// as large as the one looked for.
    template <typename T>
    int matches_the_cube_root(const double low, const double high) {
        static T in[kCount], out[kCount];
        for (int i = 0; i < kCount; ++i) {
            in[i] = probe<T>(i, low, high);
        }

#pragma omp simd
        for (int i = 0; i < kCount; ++i) {
            out[i] = sfem::codegen::sfem_rcbrt(in[i]);
        }

        for (int i = 0; i < kCount; ++i) {
            const long double r     = out[i];
            const long double error = (r * r * r * static_cast<long double>(in[i]) - 1) / 3;
            SFEM_TEST_ASSERT(std::abs(static_cast<double>(error)) <= 1.5 * std::numeric_limits<T>::epsilon());
        }
        return SFEM_TEST_SUCCESS;
    }

    int test_rcbrt_is_the_cube_root() {
        SFEM_TEST_ASSERT(matches_the_cube_root<double>(1e-3, 1e3) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(matches_the_cube_root<double>(1e-300, 1e300) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(matches_the_cube_root<float>(1e-3, 1e3) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(matches_the_cube_root<float>(1e-37, 1e37) == SFEM_TEST_SUCCESS);
        return SFEM_TEST_SUCCESS;
    }

    /// Without strain the energy is zero only if the root of one is one.
    int test_rcbrt_of_one() {
        volatile double one  = 1;
        volatile float  onef = 1;
        SFEM_TEST_ASSERT(sfem::codegen::sfem_rcbrt(static_cast<double>(one)) == 1.0);
        SFEM_TEST_ASSERT(sfem::codegen::sfem_rcbrt(static_cast<float>(onef)) == 1.0f);
        return SFEM_TEST_SUCCESS;
    }

    /// det F <= 0: an inverted element must not give a finite energy, a line search rejects the
    /// step by it. Nor one that is not a number. On the bits, since fast-math lets the compiler drop
    /// `isnan`.
    template <typename T, typename Bits>
    int inverted_elements_are_not_finite(const Bits exponent) {
        const T    nan       = std::numeric_limits<T>::quiet_NaN();
        volatile T opaque[6] = {T(0), T(-1e-3), T(-1), T(-1e30), nan, -nan};
        T          in[6], out[6];
        for (int i = 0; i < 6; ++i) {
            in[i] = opaque[i];
        }

#pragma omp simd
        for (int i = 0; i < 6; ++i) {
            out[i] = sfem::codegen::sfem_rcbrt(in[i]);
        }

        for (int i = 0; i < 6; ++i) {
            Bits bits;
            std::memcpy(&bits, &out[i], sizeof(bits));
            SFEM_TEST_ASSERT((bits & exponent) == exponent);
        }
        return SFEM_TEST_SUCCESS;
    }

    int test_rcbrt_of_infinity() {
        volatile double inf  = std::numeric_limits<double>::infinity();
        volatile float  inff = std::numeric_limits<float>::infinity();
        SFEM_TEST_ASSERT(sfem::codegen::sfem_rcbrt(static_cast<double>(inf)) == 0.0);
        SFEM_TEST_ASSERT(sfem::codegen::sfem_rcbrt(static_cast<float>(inff)) == 0.0f);
        return SFEM_TEST_SUCCESS;
    }

    int test_rcbrt_of_an_inverted_element() {
        SFEM_TEST_ASSERT(inverted_elements_are_not_finite<double>(uint64_t(0x7ff0000000000000ull)) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(inverted_elements_are_not_finite<float>(uint32_t(0x7f800000u)) == SFEM_TEST_SUCCESS);
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_rcbrt_is_the_cube_root);
    SFEM_RUN_TEST(test_rcbrt_of_one);
    SFEM_RUN_TEST(test_rcbrt_of_infinity);
    SFEM_RUN_TEST(test_rcbrt_of_an_inverted_element);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
