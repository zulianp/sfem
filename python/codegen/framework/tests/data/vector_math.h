// The functions a density calls, declared with the vector variants libmvec gives
// them in a recent glibc.  Included ahead of a source that is compiled and never
// linked, so that gcc's vectorization report is about the loops and not about the
// libm of the machine.
#ifndef SFEM_CODEGEN_TESTS_VECTOR_MATH_H
#define SFEM_CODEGEN_TESTS_VECTOR_MATH_H

extern "C" {
__attribute__((__simd__("notinbranch"))) double log(double) noexcept;
__attribute__((__simd__("notinbranch"))) double exp(double) noexcept;
__attribute__((__simd__("notinbranch"))) double pow(double, double) noexcept;
__attribute__((__simd__("notinbranch"))) float logf(float) noexcept;
__attribute__((__simd__("notinbranch"))) float expf(float) noexcept;
__attribute__((__simd__("notinbranch"))) float powf(float, float) noexcept;
}

#endif
