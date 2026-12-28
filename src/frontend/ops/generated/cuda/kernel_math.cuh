#ifndef SFEM_CODEGEN_KERNEL_MATH_CUH
#define SFEM_CODEGEN_KERNEL_MATH_CUH

#include <cmath>
#include <cstdint>

#ifndef SFEM_RESTRICT
#define SFEM_RESTRICT __restrict__
#endif
#ifndef RSTR
#define RSTR SFEM_RESTRICT
#endif

#ifndef SFEM_SUCCESS
#define SFEM_SUCCESS 0
#endif

#ifndef SFEM_FAILURE
#define SFEM_FAILURE 1
#endif

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// HIP compiles a kernel without launch bounds for blocks of 1024 threads, which caps a
// thread at 128 VGPRs; the generated kernels then spill (half of them did). Empty elsewhere.
#ifndef SFEM_GENERATED_LAUNCH_BOUNDS
#if defined(__HIP_PLATFORM_AMD__)
#define SFEM_GENERATED_LAUNCH_BOUNDS(threads_per_block) __launch_bounds__(threads_per_block)
#else
#define SFEM_GENERATED_LAUNCH_BOUNDS(threads_per_block)
#endif
#endif

namespace sfem {
namespace codegen {

// log(1 + x) without forming 1 + x and losing the small part of x.
//
// A hyperelastic density needs log(det F), and a deformation gradient is
// the identity plus something small, so the argument lands near 1 and a
// plain log discards everything below eps relative to 1.  Measured
// against exact arithmetic that is 5.5e-14 relative at x ~ 1e-3, and it
// is what puts a floor under an energy-based line search.
//
// libm log1p is accurate but is a call with no vector form.  This one is
// arithmetic only and vectorizes in a simd loop: FreeBSD's log on
// f = 2^-k x + (2^-k - 1), both terms exact and f = x for k = 0.  Below
// 0.9 ulp, and 1.5 for 1 + x in [sqrt(2), 3/2), where ln 2 and log(1 + f) cancel, in
// double and in float, with fast-math and without.  The selection at the end
// is made with masks: gcc moves the sums behind a `?:`, and a loop with
// arithmetic that may trap in a branch stays scalar.
//
// The arithmetic depends on IEEE semantics that -ffast-math is allowed
// to optimise away -- it would turn f into (1 + x) 2^-k - 1 -- so it is
// fenced.  Without the fence the function silently degrades to plain
// log(1 + x); sfem_LogOnePlusTest is what catches that.  GCC's `optimize`
// pragma keeps the function out of its callers' loops: only where fast-math is
// on and GCC, before 12, has no barrier of its own.
//
// Coefficients: FreeBSD msun, e_log.c and e_logf.c, Copyright (C) 1993 by Sun
// Microsystems, Inc. All rights reserved. Permission to use, copy, modify, and
// distribute this software is freely granted, provided that this notice is
// preserved.
#if defined(__clang__) && !defined(__CUDACC__)
#define SFEM_PRECISE_FP_BEGIN _Pragma("float_control(push)") _Pragma("float_control(precise, on)")
#define SFEM_PRECISE_FP_END _Pragma("float_control(pop)")
#elif defined(__FAST_MATH__) && defined(__GNUC__) && __GNUC__ < 12 && !defined(__CUDACC__)
#define SFEM_PRECISE_FP_BEGIN _Pragma("GCC push_options") _Pragma("GCC optimize (\"no-fast-math\")")
#define SFEM_PRECISE_FP_END _Pragma("GCC pop_options")
#else
#define SFEM_PRECISE_FP_BEGIN
#define SFEM_PRECISE_FP_END
#endif
#if defined(__FAST_MATH__) && defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__) && !defined(__CUDACC__)
#define SFEM_AS_WRITTEN(expression) __builtin_assoc_barrier(expression)
#else
#define SFEM_AS_WRITTEN(expression) (expression)
#endif

SFEM_PRECISE_FP_BEGIN
static __host__ __device__ __forceinline__ double sfem_log1p(const double x) {
#if defined(__CUDACC__)
  // Device code is SIMT, so the library function costs nothing here.
  return ::log1p(x);
#else
  // 1 + x = 2^k (1 + f) with 1 + f in [sqrt(1/2), sqrt(2)); biased = k + 1023
  const double u = 1.0 + x;
  int64_t ubits;
  __builtin_memcpy(&ubits, &u, sizeof(u));
  const int64_t biased = (int64_t)(((uint64_t)ubits + 0x00095f619980c433ull) >> 52);
  const int64_t scale_bits = (int64_t)((uint64_t)(2046 - biased) << 52);
  const int64_t k_bits = biased | 0x4330000000000000ll;
  double scale, k;
  __builtin_memcpy(&scale, &scale_bits, sizeof(scale));
  __builtin_memcpy(&k, &k_bits, sizeof(k));
  k = SFEM_AS_WRITTEN(k - (4503599627370496.0 + 1023.0));
  const double f = SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(scale * x) + SFEM_AS_WRITTEN(scale - 1.0));

  const double s = f / (2.0 + f);
  const double z = s * s;
  const double w = z * z;
  const double even = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * (1.531383769920937332e-01)));
  const double odd = z * (6.666666666666735130e-01 + w * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 + w * (1.479819860511658591e-01))));
  const double half_square = 0.5 * f * f;
  const double tail = SFEM_AS_WRITTEN(s * (half_square + (even + odd)) + k * 1.90821492927058770002e-10);
  const double value = SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(tail - half_square) + f) + k * 6.93147180369123816490e-01);

  // log(0) = -inf, not a number below, inf and not a number as they came
  int64_t bits;
  __builtin_memcpy(&bits, &value, sizeof(value));
  const int64_t regular = -(int64_t)((ubits > 0) & (ubits < 0x7ff0000000000000ll));
  const int64_t special = ubits | (-(int64_t)(ubits < 0) & 0x7ff8000000000000ll) |
                          (-(int64_t)(ubits == 0) & (int64_t)0xfff0000000000000ull);
  bits = (bits & regular) | (special & ~regular);
  double result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

static __host__ __device__ __forceinline__ float sfem_log1p(const float x) {
#if defined(__CUDACC__)
  // Device code is SIMT, so the library function costs nothing here.
  return ::log1p(x);
#else
  // 1 + x = 2^k (1 + f) with 1 + f in [sqrt(1/2), sqrt(2)); biased = k + 127
  const float u = 1.0f + x;
  int32_t ubits;
  __builtin_memcpy(&ubits, &u, sizeof(u));
  const int32_t biased = (int32_t)(((uint32_t)ubits + 0x004afb0du) >> 23);
  const int32_t scale_bits = (int32_t)((uint32_t)(254 - biased) << 23);
  const int32_t k_bits = biased | 0x4b000000;
  float scale, k;
  __builtin_memcpy(&scale, &scale_bits, sizeof(scale));
  __builtin_memcpy(&k, &k_bits, sizeof(k));
  k = SFEM_AS_WRITTEN(k - (8388608.0f + 127.0f));
  const float f = SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(scale * x) + SFEM_AS_WRITTEN(scale - 1.0f));

  const float s = f / (2.0f + f);
  const float z = s * s;
  const float w = z * z;
  const float even = w * (0.40000972152f + w * (0.24279078841f));
  const float odd = z * (0.66666662693f + w * (0.28498786688f));
  const float half_square = 0.5f * f * f;
  const float tail = SFEM_AS_WRITTEN(s * (half_square + (even + odd)) + k * 9.0580006145e-06f);
  const float value = SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(tail - half_square) + f) + k * 6.9313812256e-01f);

  // log(0) = -inf, not a number below, inf and not a number as they came
  int32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(value));
  const int32_t regular = -(int32_t)((ubits > 0) & (ubits < 0x7f800000));
  const int32_t special = ubits | (-(int32_t)(ubits < 0) & 0x7fc00000) |
                          (-(int32_t)(ubits == 0) & (int32_t)0xff800000u);
  bits = (bits & regular) | (special & ~regular);
  float result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

// x^(-1/3), from which J^(-2/3), J^(-4/3) and their derivatives are made: a loop with
// pow stays scalar.  Two corrections r (1 + e/3 + 2/9 e^2 + 14/81 e^3), e = 1 - x r^3,
// of an estimate from the bits; before the second, r is rounded to 17 bits (float: 8),
// whose cube is exact.  Not a number for x < 0, as pow: det F < 0 must not
// give a finite energy, which a cube root would.  For normal numbers, 0.6 ulp.
static __host__ __device__ __forceinline__ double sfem_rcbrt(const double x) {
#if defined(__CUDACC__)
  return x < double(0) ? double(NAN) : ::rcbrt(x);
#else
  int64_t xbits;
  __builtin_memcpy(&xbits, &x, sizeof(x));
  int64_t bits = (int64_t)((uint64_t)xbits >> 32) | 0x4330000000000000ll;
  double upper;
  __builtin_memcpy(&upper, &bits, sizeof(upper));
  upper -= 4503599627370496.0;
  const double estimate = 4503601057558096.0 - upper * (1.0 / 3.0);
  __builtin_memcpy(&bits, &estimate, sizeof(estimate));
  bits = (int64_t)((uint64_t)bits << 32);
  double r;
  __builtin_memcpy(&r, &bits, sizeof(r));
  double e = 1.0 - x * SFEM_AS_WRITTEN(r * r * r);
  r += SFEM_AS_WRITTEN(r * (e * (1.0 / 3.0 + e * (2.0 / 9.0 + e * (14.0 / 81.0)))));

  __builtin_memcpy(&bits, &r, sizeof(r));
  bits = (bits + 0x0000000800000000ll) & (int64_t)0xfffffff000000000ull;
  __builtin_memcpy(&r, &bits, sizeof(r));
  e = 1.0 - SFEM_AS_WRITTEN(x * SFEM_AS_WRITTEN(r * r * r));
  r += SFEM_AS_WRITTEN(r * (e * (1.0 / 3.0 + e * (2.0 / 9.0 + e * (14.0 / 81.0)))));

  // Not a number below 0 or for one, inf at 0, 0 at inf.  Constants behind the masks: gcc makes
  // a product of `-(x > y) & x`, and NEON has none of 64-bit integers.
  __builtin_memcpy(&bits, &r, sizeof(r));
  const int64_t regular = -(int64_t)((xbits > 0) & (xbits < 0x7ff0000000000000ll));
  const int64_t special = (-(int64_t)((xbits < 0) | (xbits > 0x7ff0000000000000ll)) & 0x7ff8000000000000ll) |
                          (-(int64_t)(xbits == 0) & 0x7ff0000000000000ll);
  bits = (bits & regular) | (special & ~regular);
  double result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

static __host__ __device__ __forceinline__ float sfem_rcbrt(const float x) {
#if defined(__CUDACC__)
  return x < float(0) ? float(NAN) : ::rcbrt(x);
#else
  int32_t xbits;
  __builtin_memcpy(&xbits, &x, sizeof(x));
  int32_t bits = (int32_t)((uint32_t)xbits >> 8) | 0x4b000000;
  float upper;
  __builtin_memcpy(&upper, &bits, sizeof(upper));
  upper -= 8388608.0f;
  const float estimate = 13935133.0f - upper * (1.0f / 3.0f);
  __builtin_memcpy(&bits, &estimate, sizeof(estimate));
  bits = (int32_t)((uint32_t)bits << 8);
  float r;
  __builtin_memcpy(&r, &bits, sizeof(r));
  float e = 1.0f - x * SFEM_AS_WRITTEN(r * r * r);
  r += SFEM_AS_WRITTEN(r * (e * (1.0f / 3.0f + e * (2.0f / 9.0f + e * (14.0f / 81.0f)))));

  __builtin_memcpy(&bits, &r, sizeof(r));
  bits = (bits + 0x00008000) & (int32_t)0xffff0000u;
  __builtin_memcpy(&r, &bits, sizeof(r));
  e = 1.0f - SFEM_AS_WRITTEN(x * SFEM_AS_WRITTEN(r * r * r));
  r += SFEM_AS_WRITTEN(r * (e * (1.0f / 3.0f + e * (2.0f / 9.0f + e * (14.0f / 81.0f)))));

  // Not a number below 0 or for one, inf at 0, 0 at inf.  Constants behind the masks: gcc makes
  // a product of `-(x > y) & x`, and NEON has none of 64-bit integers.
  __builtin_memcpy(&bits, &r, sizeof(r));
  const int32_t regular = -(int32_t)((xbits > 0) & (xbits < 0x7f800000));
  const int32_t special = (-(int32_t)((xbits < 0) | (xbits > 0x7f800000)) & 0x7fc00000) |
                          (-(int32_t)(xbits == 0) & 0x7f800000);
  bits = (bits & regular) | (special & ~regular);
  float result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

// A value of a field on an element, before a kernel adds it to others and takes differences of the sums: in
// single precision less the first value.  A sum of the values themselves is rounded to their size, and the
// gradient loses as many digits as they are larger than their differences: three at a displacement of 1
// that varies by 1/1000 over the element.  Double has those digits to spare.
template <typename T>
static __host__ __device__ __forceinline__ T sfem_less_first(const T value, const T first) {
  return sizeof(T) < sizeof(double) ? SFEM_AS_WRITTEN(value - first) : value;
}

SFEM_PRECISE_FP_END

// The continuation of J^(-m) below Jc for a Mooney-Rivlin energy that stays
// finite through J = 0: J^(-m) for J >= Jc; for Jmin < J < Jc the quartic in
// z = (J - Jc) / (Jc - Jmin) that matches it in value, slope and curvature at
// Jc and has zero slope and curvature at Jmin; constant below Jmin.  The
// quartic's coefficients a_k follow from those conditions.
template <typename T>
static __host__ __device__ __forceinline__ T sfem_continued_power(const T J, const T m, const T Jc, const T Jmin) {
  const T delta = Jc - Jmin;
  const T hc = pow(Jc, -m);
  const T a1 = -m * delta * hc / Jc;
  const T a2 = T(0.5) * m * (m + T(1)) * delta * delta * hc / (Jc * Jc);
  const T a3 = T(4) / T(3) * a2 - a1;
  const T a4 = T(0.5) * (a2 - a1);
  const T zr = (J - Jc) / delta;
  const T z = zr > T(-1) ? zr : T(-1);
  const T Jp = J > Jc ? J : Jc;
  const T hp = pow(Jp, -m);
  const T quartic = hc + z * (a1 + z * (a2 + z * (a3 + z * a4)));
  return J >= Jc ? hp : quartic;
}

template <typename T>
static __host__ __device__ __forceinline__ T sfem_continued_power_d1(const T J, const T m, const T Jc, const T Jmin) {
  const T delta = Jc - Jmin;
  const T hc = pow(Jc, -m);
  const T a1 = -m * delta * hc / Jc;
  const T a2 = T(0.5) * m * (m + T(1)) * delta * delta * hc / (Jc * Jc);
  const T a3 = T(4) / T(3) * a2 - a1;
  const T a4 = T(0.5) * (a2 - a1);
  const T zr = (J - Jc) / delta;
  const T z = zr > T(-1) ? zr : T(-1);
  const T Jp = J > Jc ? J : Jc;
  const T hp = pow(Jp, -m);
  const T quartic = (a1 + z * (T(2) * a2 + z * (T(3) * a3 + z * T(4) * a4))) / delta;
  return J >= Jc ? -m * hp / Jp : (J > Jmin ? quartic : T(0));
}

template <typename T>
static __host__ __device__ __forceinline__ T sfem_continued_power_d2(const T J, const T m, const T Jc, const T Jmin) {
  const T delta = Jc - Jmin;
  const T hc = pow(Jc, -m);
  const T a1 = -m * delta * hc / Jc;
  const T a2 = T(0.5) * m * (m + T(1)) * delta * delta * hc / (Jc * Jc);
  const T a3 = T(4) / T(3) * a2 - a1;
  const T a4 = T(0.5) * (a2 - a1);
  const T zr = (J - Jc) / delta;
  const T z = zr > T(-1) ? zr : T(-1);
  const T Jp = J > Jc ? J : Jc;
  const T hp = pow(Jp, -m);
  const T quartic = (T(2) * a2 + z * (T(6) * a3 + z * T(12) * a4)) / (delta * delta);
  return J >= Jc ? m * (m + T(1)) * hp / (Jp * Jp) : (J > Jmin ? quartic : T(0));
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_2(const T x) {
  return x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_3(const T x) {
  return x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_4(const T x) {
  return x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_5(const T x) {
  return x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_6(const T x) {
  return x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_7(const T x) {
  return x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_8(const T x) {
  return x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_9(const T x) {
  return x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_10(const T x) {
  return x * x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_11(const T x) {
  return x * x * x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_12(const T x) {
  return x * x * x * x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_13(const T x) {
  return x * x * x * x * x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_14(const T x) {
  return x * x * x * x * x * x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_15(const T x) {
  return x * x * x * x * x * x * x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_16(const T x) {
  return x * x * x * x * x * x * x * x * x * x * x * x * x * x * x * x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m1(const T x) {
  return T(1) / x;
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m2(const T x) {
  return T(1) / pow_2(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m3(const T x) {
  return T(1) / pow_3(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m4(const T x) {
  return T(1) / pow_4(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m5(const T x) {
  return T(1) / pow_5(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m6(const T x) {
  return T(1) / pow_6(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m7(const T x) {
  return T(1) / pow_7(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m8(const T x) {
  return T(1) / pow_8(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m9(const T x) {
  return T(1) / pow_9(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m10(const T x) {
  return T(1) / pow_10(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m11(const T x) {
  return T(1) / pow_11(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m12(const T x) {
  return T(1) / pow_12(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m13(const T x) {
  return T(1) / pow_13(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m14(const T x) {
  return T(1) / pow_14(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m15(const T x) {
  return T(1) / pow_15(x);
}

template <typename T>
static __host__ __device__ __forceinline__ T pow_m16(const T x) {
  return T(1) / pow_16(x);
}

} // namespace codegen
} // namespace sfem

#endif
