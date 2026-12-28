"""C and C++ syntax for SFEM kernels: the printer and its naming helpers.

Everything here turns a SymPy expression or a symbol into text.  It lived in
``symbolic/core.py`` until the layering work, which put a ``C99CodePrinter``
subclass inside the layer that is supposed to hold no syntax at all.  Nothing
above the emission layer needs any of it.
"""

import re

import sympy as sp
from codegen.framework.plans.conventions import restrict_prelude
from codegen.framework.symbolic.constitutive import CONTINUED_POWER_FUNCTIONS
from sympy.printing.c import C99CodePrinter


_SFEM_SPECIALIZED_POW_MAX_EXPONENT = 16

# Printers are cached per scalar type; building one is not cheap and the
# emitters call _sfem_ccode once per generated expression.
_SFEM_CCODE_PRINTERS = {}


class _SfemCCodePrinter(C99CodePrinter):
    def __init__(self, scalar_type="s_t", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._scalar_type = scalar_type
        # The kernel math header's own helpers, which the base printer has no
        # reason to know about.  `sfem_log1p` is `log(1 + x)` written so that it
        # keeps the small part of `x` and still vectorizes.
        self.known_functions = dict(self.known_functions)
        self.known_functions["sfem_log1p"] = "sfem_log1p"
        # The same for a kernel that takes one point at a time (`one_point_arithmetic`).
        self.known_functions["sfem_log1p_scalar"] = "sfem_log1p_scalar"
        # `x^(-1/3)`, the root every power in thirds is made from (`cube_roots_once`).
        self.known_functions["sfem_rcbrt"] = "sfem_rcbrt"
        # A field's value before a kernel adds it to others (`plans.affine_modes`).
        self.known_functions["sfem_less_first"] = "sfem_less_first"

    def _print_Function(self, expr):
        # The continued powers take the scalar type explicitly: their arguments
        # mix the state with material parameters, whose types need not agree.
        name = expr.func.__name__
        if name in CONTINUED_POWER_FUNCTIONS:
            return "%s<%s>(%s)" % (name, self._scalar_type, ", ".join(self._print(a) for a in expr.args))
        return super()._print_Function(expr)

    def _scalar_literal(self, value):
        return "%s(%s)" % (self._scalar_type, value)

    def _print_Integer(self, expr):
        return self._scalar_literal("%d" % int(expr))

    def _print_Float(self, expr):
        return self._scalar_literal(super()._print_Float(expr))

    def _print_Rational(self, expr):
        return "(%s / %s)" % (
            self._scalar_literal("%d" % int(expr.p)),
            self._scalar_literal("%d" % int(expr.q)),
        )

    def _print_Pow(self, expr):
        base, exponent = expr.as_base_exp()
        if exponent.is_Integer:
            exponent_value = int(exponent)
            if abs(exponent_value) <= _SFEM_SPECIALIZED_POW_MAX_EXPONENT:
                if exponent_value == 0:
                    return self._scalar_literal("1")
                if exponent_value == 1:
                    return self._print(base)
                suffix = "m%d" % abs(exponent_value) if exponent_value < 0 else "%d" % exponent_value
                return "pow_%s(%s)" % (suffix, self._print(base))
        return super()._print_Pow(expr)


def _sfem_ccode(expression, scalar_type="s_t"):
    printer = _SFEM_CCODE_PRINTERS.get(scalar_type)
    if printer is None:
        printer = _SfemCCodePrinter(scalar_type)
        _SFEM_CCODE_PRINTERS[scalar_type] = printer
    return printer.doprint(expression)


def _sfem_pow_function_name(exponent):
    exponent = int(exponent)
    if exponent < 0:
        return "pow_m%d" % abs(exponent)
    return "pow_%d" % exponent


def _sfem_pow_product_expression(exponent):
    exponent = int(exponent)
    if exponent == 0:
        return "T(1)"
    return " * ".join("x" for _ in range(exponent))


#: What `sfem_log1p` and `sfem_rcbrt` need of a floating-point format.
#:
#: `ln2`, `coefficients`: `log(1 + f)` on [sqrt(1/2), sqrt(2)] and `ln 2` in two parts, from
#: FreeBSD's msun (`e_log.c`, `e_logf.c`; Sun Microsystems 1993, freely redistributable):
#: `2 s + s R(s^2)` with `s = f / (2 + f)`, R from the coefficients in order.
#:
#: `root_*`: the bits of `x^(-1/3)` are `root_offset` minus a third of the bits of `x`, taken on
#: the upper bits, which an integer in the mantissa holds: at most 3.5 % off.  The offset is
#: 0x54a21d2a of Moroz et al., Algorithm 1 (Energies 14, 1058, 2021), after an idea of Kahan's,
#: and the same with the bias of double.  `root_half`, `root_mask` round to the 17 bits (float: 8)
#: whose cube is exact.
_FLOAT_FORMATS = (
    {
        "scalar": "double",
        "suffix": "",
        "integer": "int64_t",
        "unsigned": "uint64_t",
        "mantissa_bits": 52,
        "bias": 1023,
        "one_minus_sqrt_half": "0x00095f619980c433ull",
        "integer_in_mantissa": "0x4330000000000000ll",
        "two_to_mantissa_bits": "4503599627370496.0",
        "infinity": "0x7ff0000000000000ll",
        "not_a_number": "0x7ff8000000000000ll",
        "minus_infinity": "0xfff0000000000000ull",
        "ln2": ("6.93147180369123816490e-01", "1.90821492927058770002e-10"),
        "root_shift": 32,
        "root_offset": "%d.0" % (2**52 + round((0x54A21D2A / 2**23 + 4 * (1023 - 127) / 3) * 2**20)),
        "root_half": "0x0000000800000000ll",
        "root_mask": "(int64_t)0xfffffff000000000ull",
        "coefficients": (
            "6.666666666666735130e-01",
            "3.999999999940941908e-01",
            "2.857142874366239149e-01",
            "2.222219843214978396e-01",
            "1.818357216161805012e-01",
            "1.531383769920937332e-01",
            "1.479819860511658591e-01",
        ),
    },
    {
        "scalar": "float",
        "suffix": "f",
        "integer": "int32_t",
        "unsigned": "uint32_t",
        "mantissa_bits": 23,
        "bias": 127,
        "one_minus_sqrt_half": "0x004afb0du",
        "integer_in_mantissa": "0x4b000000",
        "two_to_mantissa_bits": "8388608.0",
        "infinity": "0x7f800000",
        "not_a_number": "0x7fc00000",
        "minus_infinity": "0xff800000u",
        "ln2": ("6.9313812256e-01", "9.0580006145e-06"),
        "root_shift": 8,
        "root_offset": "%d.0" % (2**23 + round(0x54A21D2A / 2**8)),
        "root_half": "0x00008000",
        "root_mask": "(int32_t)0xffff0000u",
        "coefficients": ("0.66666662693", "0.40000972152", "0.28498786688", "0.24279078841"),
    },
)


def _horner(variable, coefficients, suffix):
    text = coefficients[-1] + suffix
    for coefficient in reversed(coefficients[:-1]):
        text = "%s%s + %s * (%s)" % (coefficient, suffix, variable, text)
    return text


def _sfem_log1p_lines(inline_qualifier, number):
    """`sfem_log1p` for one floating-point format (`_FLOAT_FORMATS`)."""
    n = dict(number, inline=inline_qualifier)
    n["even"] = _horner("w", number["coefficients"][1::2], number["suffix"])
    n["odd"] = _horner("w", number["coefficients"][0::2], number["suffix"])
    n["ln2_high"], n["ln2_low"] = (part + number["suffix"] for part in number["ln2"])
    n["twice_bias"] = 2 * number["bias"]
    text = """\
static %(inline)s %(scalar)s sfem_log1p(const %(scalar)s x) {
#if defined(__CUDACC__)
  // Device code is SIMT, so the library function costs nothing here.
  return ::log1p(x);
#else
  // 1 + x = 2^k (1 + f) with 1 + f in [sqrt(1/2), sqrt(2)); biased = k + %(bias)d
  const %(scalar)s u = 1.0%(suffix)s + x;
  %(integer)s ubits;
  __builtin_memcpy(&ubits, &u, sizeof(u));
  const %(integer)s biased = (%(integer)s)(((%(unsigned)s)ubits + %(one_minus_sqrt_half)s) >> %(mantissa_bits)d);
  const %(integer)s scale_bits = (%(integer)s)((%(unsigned)s)(%(twice_bias)d - biased) << %(mantissa_bits)d);
  const %(integer)s k_bits = biased | %(integer_in_mantissa)s;
  %(scalar)s scale, k;
  __builtin_memcpy(&scale, &scale_bits, sizeof(scale));
  __builtin_memcpy(&k, &k_bits, sizeof(k));
  k = SFEM_AS_WRITTEN(k - (%(two_to_mantissa_bits)s%(suffix)s + %(bias)d.0%(suffix)s));
  const %(scalar)s f = SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(scale * x) + SFEM_AS_WRITTEN(scale - 1.0%(suffix)s));

  const %(scalar)s s = f / (2.0%(suffix)s + f);
  const %(scalar)s z = s * s;
  const %(scalar)s w = z * z;
  const %(scalar)s even = w * (%(even)s);
  const %(scalar)s odd = z * (%(odd)s);
  const %(scalar)s half_square = 0.5%(suffix)s * f * f;
  const %(scalar)s tail = SFEM_AS_WRITTEN(s * (half_square + (even + odd)) + k * %(ln2_low)s);
  const %(scalar)s value = SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(tail - half_square) + f) + k * %(ln2_high)s);

  // log(0) = -inf, not a number below, inf and not a number as they came
  %(integer)s bits;
  __builtin_memcpy(&bits, &value, sizeof(value));
  const %(integer)s regular = -(%(integer)s)((ubits > 0) & (ubits < %(infinity)s));
  const %(integer)s special = ubits | (-(%(integer)s)(ubits < 0) & %(not_a_number)s) |
                          (-(%(integer)s)(ubits == 0) & (%(integer)s)%(minus_infinity)s);
  bits = (bits & regular) | (special & ~regular);
  %(scalar)s result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}
""" % n
    return text.splitlines()


def _sfem_log1p_scalar_lines(inline_qualifier):
    """`sfem_log1p` for one number at a time: libm's logarithm, and what `1 + x` rounded away."""
    return [
        "// The same for a kernel that takes one point at a time, as the element matrices: with",
        "// libm's log and no division. In them the vectorizable form cost a TET4 assembly 15 %.",
        "// Beyond |x| = 1/2 nothing is corrected.  Below 1.2 ulp to there (float: 1.7), 1.9 above.",
        "template <typename T>",
        "static %s T sfem_log1p_scalar(const T x) {" % inline_qualifier,
        "  const T u = SFEM_AS_WRITTEN(T(1) + x);",
        "  const T lost = SFEM_AS_WRITTEN(SFEM_AS_WRITTEN(T(1) - u) + x);",
        "  return std::log(u) + (T(2) * std::fabs(x) < T(1) ? lost * (T(2) - u) : T(0));",
        "}",
    ]


def _sfem_rcbrt_lines(inline_qualifier, number):
    """`sfem_rcbrt` for one floating-point format (`_FLOAT_FORMATS`)."""
    n = dict(number, inline=inline_qualifier)
    series = ("1.0%s / 3.0%s", "2.0%s / 9.0%s", "14.0%s / 81.0%s")
    n["correction"] = "e * (%s)" % _horner(
        "e", [fraction % ((number["suffix"],) * 2) for fraction in series], ""
    )
    text = """\
static %(inline)s %(scalar)s sfem_rcbrt(const %(scalar)s x) {
#if defined(__CUDACC__)
  return x < %(scalar)s(0) ? %(scalar)s(NAN) : ::rcbrt(x);
#else
  %(integer)s xbits;
  __builtin_memcpy(&xbits, &x, sizeof(x));
  %(integer)s bits = (%(integer)s)((%(unsigned)s)xbits >> %(root_shift)d) | %(integer_in_mantissa)s;
  %(scalar)s upper;
  __builtin_memcpy(&upper, &bits, sizeof(upper));
  upper -= %(two_to_mantissa_bits)s%(suffix)s;
  const %(scalar)s estimate = %(root_offset)s%(suffix)s - upper * (1.0%(suffix)s / 3.0%(suffix)s);
  __builtin_memcpy(&bits, &estimate, sizeof(estimate));
  bits = (%(integer)s)((%(unsigned)s)bits << %(root_shift)d);
  %(scalar)s r;
  __builtin_memcpy(&r, &bits, sizeof(r));
  %(scalar)s e = 1.0%(suffix)s - x * SFEM_AS_WRITTEN(r * r * r);
  r += SFEM_AS_WRITTEN(r * (%(correction)s));

  __builtin_memcpy(&bits, &r, sizeof(r));
  bits = (bits + %(root_half)s) & %(root_mask)s;
  __builtin_memcpy(&r, &bits, sizeof(r));
  e = 1.0%(suffix)s - SFEM_AS_WRITTEN(x * SFEM_AS_WRITTEN(r * r * r));
  r += SFEM_AS_WRITTEN(r * (%(correction)s));

  // Not a number below 0 or for one, inf at 0, 0 at inf.  Constants behind the masks: gcc makes
  // a product of `-(x > y) & x`, and NEON has none of 64-bit integers.
  __builtin_memcpy(&bits, &r, sizeof(r));
  const %(integer)s regular = -(%(integer)s)((xbits > 0) & (xbits < %(infinity)s));
  const %(integer)s special = (-(%(integer)s)((xbits < 0) | (xbits > %(infinity)s)) & %(not_a_number)s) |
                          (-(%(integer)s)(xbits == 0) & %(infinity)s);
  bits = (bits & regular) | (special & ~regular);
  %(scalar)s result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}
""" % n
    return text.splitlines()


def _sfem_math_function_lines(inline_qualifier="SFEM_INLINE"):
    lines = [
        "// log(1 + x) without forming 1 + x and losing the small part of x.",
        "//",
        "// A hyperelastic density needs log(det F), and a deformation gradient is",
        "// the identity plus something small, so the argument lands near 1 and a",
        "// plain log discards everything below eps relative to 1.  Measured",
        "// against exact arithmetic that is 5.5e-14 relative at x ~ 1e-3, and it",
        "// is what puts a floor under an energy-based line search.",
        "//",
        "// libm log1p is accurate but is a call with no vector form.  This one is",
        "// arithmetic only and vectorizes in a simd loop: FreeBSD's log on",
        "// f = 2^-k x + (2^-k - 1), both terms exact and f = x for k = 0.  Below",
        "// 0.9 ulp, and 1.5 for 1 + x in [sqrt(2), 3/2), where ln 2 and log(1 + f) cancel, in",
        "// double and in float, with fast-math and without.  The selection at the end",
        "// is made with masks: gcc moves the sums behind a `?:`, and a loop with",
        "// arithmetic that may trap in a branch stays scalar.",
        "//",
        "// The arithmetic depends on IEEE semantics that -ffast-math is allowed",
        "// to optimise away -- it would turn f into (1 + x) 2^-k - 1 -- so it is",
        "// fenced.  Without the fence the function silently degrades to plain",
        "// log(1 + x); sfem_LogOnePlusTest is what catches that.  GCC's `optimize`",
        "// pragma keeps the function out of its callers' loops: only where fast-math is",
        "// on and GCC, before 12, has no barrier of its own.",
        "//",
        "// Coefficients: FreeBSD msun, e_log.c and e_logf.c, Copyright (C) 1993 by Sun",
        "// Microsystems, Inc. All rights reserved. Permission to use, copy, modify, and",
        "// distribute this software is freely granted, provided that this notice is",
        "// preserved.",
        "#if defined(__clang__) && !defined(__CUDACC__)",
        "#define SFEM_PRECISE_FP_BEGIN _Pragma(\"float_control(push)\") _Pragma(\"float_control(precise, on)\")",
        "#define SFEM_PRECISE_FP_END _Pragma(\"float_control(pop)\")",
        "#elif defined(__FAST_MATH__) && defined(__GNUC__) && __GNUC__ < 12 && !defined(__CUDACC__)",
        "#define SFEM_PRECISE_FP_BEGIN _Pragma(\"GCC push_options\") _Pragma(\"GCC optimize (\\\"no-fast-math\\\")\")",
        "#define SFEM_PRECISE_FP_END _Pragma(\"GCC pop_options\")",
        "#else",
        "#define SFEM_PRECISE_FP_BEGIN",
        "#define SFEM_PRECISE_FP_END",
        "#endif",
        "#if defined(__FAST_MATH__) && defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__) && !defined(__CUDACC__)",
        "#define SFEM_AS_WRITTEN(expression) __builtin_assoc_barrier(expression)",
        "#else",
        "#define SFEM_AS_WRITTEN(expression) (expression)",
        "#endif",
        "",
        "SFEM_PRECISE_FP_BEGIN",
    ]
    for number in _FLOAT_FORMATS:
        lines.extend(_sfem_log1p_lines(inline_qualifier, number))
        lines.append("")
    if "__device__" not in inline_qualifier:
        lines.extend(_sfem_log1p_scalar_lines(inline_qualifier))
        lines.append("")
    lines.extend([
        "// x^(-1/3), from which J^(-2/3), J^(-4/3) and their derivatives are made: a loop with",
        "// pow stays scalar.  Two corrections r (1 + e/3 + 2/9 e^2 + 14/81 e^3), e = 1 - x r^3,",
        "// of an estimate from the bits; before the second, r is rounded to 17 bits (float: 8),",
        "// whose cube is exact.  Not a number for x < 0, as pow: det F < 0 must not",
        "// give a finite energy, which a cube root would.  For normal numbers, 0.6 ulp.",
    ])
    for number in _FLOAT_FORMATS:
        lines.extend(_sfem_rcbrt_lines(inline_qualifier, number))
        lines.append("")
    lines.extend([
        "// A value of a field on an element, before a kernel adds it to others and takes differences of the sums: in",
        "// single precision less the first value.  A sum of the values themselves is rounded to their size, and the",
        "// gradient loses as many digits as they are larger than their differences: three at a displacement of 1",
        "// that varies by 1/1000 over the element.  Double has those digits to spare.",
        "template <typename T>",
        "static %s T sfem_less_first(const T value, const T first) {" % inline_qualifier,
        "  return sizeof(T) < sizeof(double) ? SFEM_AS_WRITTEN(value - first) : value;",
        "}",
        "",
        "SFEM_PRECISE_FP_END",
        "",
    ])
    lines.extend(_sfem_continued_power_lines(inline_qualifier))
    for exponent in range(2, _SFEM_SPECIALIZED_POW_MAX_EXPONENT + 1):
        lines.extend(
            [
                "template <typename T>",
                "static %s T %s(const T x) {"
                % (inline_qualifier, _sfem_pow_function_name(exponent)),
                "  return %s;" % _sfem_pow_product_expression(exponent),
                "}",
                "",
            ]
        )
    for exponent in range(1, _SFEM_SPECIALIZED_POW_MAX_EXPONENT + 1):
        lines.extend(
            [
                "template <typename T>",
                "static %s T %s(const T x) {"
                % (inline_qualifier, _sfem_pow_function_name(-exponent)),
                "  return T(1) / %s(x);" % _sfem_pow_function_name(exponent)
                if exponent > 1
                else "  return T(1) / x;",
                "}",
                "",
            ]
        )
    return lines


def _sfem_continued_power_lines(inline_qualifier):
    """h_m(J) and its first two derivatives (`symbolic/constitutive.py`).

    Branch-free, so a lane loop that calls them still vectorizes: both pieces
    are evaluated and one is selected, and the physical piece takes its power
    of max(J, Jc), so the unselected lane never forms a power of a negative
    number.
    """
    q = inline_qualifier
    common = [
        "  const T delta = Jc - Jmin;",
        "  const T hc = pow(Jc, -m);",
        "  const T a1 = -m * delta * hc / Jc;",
        "  const T a2 = T(0.5) * m * (m + T(1)) * delta * delta * hc / (Jc * Jc);",
        "  const T a3 = T(4) / T(3) * a2 - a1;",
        "  const T a4 = T(0.5) * (a2 - a1);",
        "  const T zr = (J - Jc) / delta;",
        "  const T z = zr > T(-1) ? zr : T(-1);",
        "  const T Jp = J > Jc ? J : Jc;",
        "  const T hp = pow(Jp, -m);",
    ]
    return [
        "// The continuation of J^(-m) below Jc for a Mooney-Rivlin energy that stays",
        "// finite through J = 0: J^(-m) for J >= Jc; for Jmin < J < Jc the quartic in",
        "// z = (J - Jc) / (Jc - Jmin) that matches it in value, slope and curvature at",
        "// Jc and has zero slope and curvature at Jmin; constant below Jmin.  The",
        "// quartic's coefficients a_k follow from those conditions.",
        "template <typename T>",
        "static %s T sfem_continued_power(const T J, const T m, const T Jc, const T Jmin) {" % q,
        *common,
        "  const T quartic = hc + z * (a1 + z * (a2 + z * (a3 + z * a4)));",
        "  return J >= Jc ? hp : quartic;",
        "}",
        "",
        "template <typename T>",
        "static %s T sfem_continued_power_d1(const T J, const T m, const T Jc, const T Jmin) {" % q,
        *common,
        "  const T quartic = (a1 + z * (T(2) * a2 + z * (T(3) * a3 + z * T(4) * a4))) / delta;",
        "  return J >= Jc ? -m * hp / Jp : (J > Jmin ? quartic : T(0));",
        "}",
        "",
        "template <typename T>",
        "static %s T sfem_continued_power_d2(const T J, const T m, const T Jc, const T Jmin) {" % q,
        *common,
        "  const T quartic = (T(2) * a2 + z * (T(6) * a3 + z * T(12) * a4)) / (delta * delta);",
        "  return J >= Jc ? m * (m + T(1)) * hp / (Jp * Jp) : (J > Jmin ? quartic : T(0));",
        "}",
        "",
    ]


#: The status codes and the one macro every generated kernel body uses.
#:
#: A generated tree must compile without `sfem_base.hpp`, so these guarded
#: definitions have to exist somewhere in it.  They were emitted into the
#: preamble of every operator, element and dispatch source -- 116 copies of
#: three blocks.  Emitting them into the three shared headers instead costs
#: three copies, and every generated file includes at least one of them:
#: `kernel_math.hpp` and `kernel_diagnostics.hpp` directly, and the element
#: headers through `geometry_kernels.hpp`.
def kernel_status_macro_lines():
    """The `SFEM_SUCCESS`, `SFEM_FAILURE` and `MIN` definitions, guarded."""
    return [
        "#ifndef SFEM_SUCCESS",
        "#define SFEM_SUCCESS 0",
        "#endif",
        "",
        "#ifndef SFEM_FAILURE",
        "#define SFEM_FAILURE 1",
        "#endif",
        "",
        "#ifndef MIN",
        "#define MIN(a, b) ((a) < (b) ? (a) : (b))",
        "#endif",
        "",
        # A mesh kernel's block size, for HIP's register allocation (`targets.MESH_BLOCK_SIZE`).
        "// HIP compiles a kernel without launch bounds for blocks of 1024 threads, which caps a",
        "// thread at 128 VGPRs; the generated kernels then spill (half of them did). Empty elsewhere.",
        "#ifndef SFEM_GENERATED_LAUNCH_BOUNDS",
        "#if defined(__HIP_PLATFORM_AMD__)",
        "#define SFEM_GENERATED_LAUNCH_BOUNDS(threads_per_block) __launch_bounds__(threads_per_block)",
        "#else",
        "#define SFEM_GENERATED_LAUNCH_BOUNDS(threads_per_block)",
        "#endif",
        "#endif",
        "",
    ]


def _sfem_math_header_source(
    header_guard_suffix="HPP",
    inline_qualifier="SFEM_INLINE",
    define_sfem_inline=True,
):
    guard = "SFEM_CODEGEN_KERNEL_MATH_%s" % header_guard_suffix
    lines = [
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        # At file scope, above the namespaces the functions themselves are emitted into.
        "#include <cmath>",
        "#include <cstdint>",
        "",
    ]
    if define_sfem_inline:
        lines.extend(
            [
                "#ifndef SFEM_INLINE",
                "#define SFEM_INLINE inline",
                "#endif",
                "",
            ]
        )
    # The qualifier, too: a generated header that spells `RSTR` in a signature
    # has to be compilable on its own, and `<prefix>_inexact_apply_inline.hpp`
    # includes this one and nothing else.  Including it first is what makes
    # such a header self-contained; `restrict_prelude` defers to SFEM's own
    # `SFEM_RESTRICT` when the real header is present.
    lines.extend(restrict_prelude())
    lines.append("")
    lines.extend(kernel_status_macro_lines())
    lines.extend(["namespace sfem {", "namespace codegen {", ""])
    lines.extend(_sfem_math_function_lines(inline_qualifier))
    lines.extend(["} // namespace codegen", "} // namespace sfem", "", "#endif", ""])
    return "\n".join(lines)


def _component_name(component):
    return ("x", "y", "z")[component]


def _cpp_symbol(symbol, output_name):
    if isinstance(symbol, str) and symbol.startswith("output:"):
        index = symbol.rsplit(":", 1)[-1]
        return "%s[%s]" % (output_name, index)
    return str(symbol)


def _cpp_lvalue(symbol, output_name):
    base, _ = _indexed_symbol(symbol)
    if isinstance(symbol, str) and symbol.startswith("output:"):
        return _cpp_symbol(symbol, output_name)
    if base is not None:
        return _cpp_symbol(symbol, output_name)
    return "*%s" % _cpp_symbol(symbol, output_name)


def _cpp_argument_name(argument):
    return argument.replace("*", " ").split()[-1]


def _cpp_macro_name(name):
    chars = []
    for char in str(name):
        if char.isalnum():
            chars.append(char.upper())
        else:
            chars.append("_")
    return "".join(chars)


def _indexed_symbol(symbol):
    text = str(symbol)
    if not text.endswith("]"):
        return None, None
    bracket = text.rfind("[")
    if bracket <= 0:
        return None, None
    index = text[bracket + 1 : -1]
    if not index.isdigit():
        return None, None
    return text[:bracket], int(index)


def _group_kernel_symbols(symbols):
    arrays = {}
    scalars = []
    for symbol in symbols:
        base, index = _indexed_symbol(symbol)
        if base is None:
            scalars.append(symbol)
        else:
            arrays.setdefault(base, set()).add(index)
    return arrays, tuple(scalars)


def _direct_output_targets(output_targets):
    direct_output_targets = tuple(
        target
        for target in output_targets
        if not (isinstance(target, str) and target.startswith("output:"))
    )
    return direct_output_targets, len(direct_output_targets) != len(output_targets)


def parameter_list_lines(params, indent=8):
    """A C parameter list, one per line, comma-separated, the last one bare.

    Eighteen sites across the emitters and the wrapper package spelled this
    out, each as its own two- or three-line loop over ``enumerate(params)``
    recomputing ``"," if index + 1 < len(params) else ""``.  Identical every
    time, because there is only one way a C parameter list can end.

    It is a printer concern in the strictest sense -- nothing about it depends
    on the form, the element or the plan -- so it belongs here with the rest of
    the syntax rather than being rebuilt inside each function that declares a
    signature.
    """
    return [
        "%s%s%s" % (" " * indent, param, "," if index + 1 < len(params) else "")
        for index, param in enumerate(params)
    ]


def c_product(*factors):
    """A C product with the integer factors multiplied out.

    `c_product(1, "NQ", "ND", "VS")` is `NQ * ND * VS`; `c_product(3, 3)` is `9`;
    `c_product(0, "NQ")` is `0`.

    The generator knows these numbers, so emitting `1 * NQ` writes arithmetic
    into the kernel that was already done -- and writes it once per index
    expression, which is most lines of a gather or a scatter.  The compiler folds
    it, but the text is what a person reads.
    """
    constant = 1
    symbols = []
    for factor in factors:
        if isinstance(factor, int):
            constant *= factor
        elif str(factor).lstrip("-").isdigit():
            constant *= int(factor)
        else:
            symbols.append(str(factor))
    if constant == 0:
        return "0"
    if not symbols:
        return str(constant)
    if constant != 1:
        symbols.insert(0, str(constant))
    return " * ".join(symbols)


def c_sum(*terms):
    """A C sum with the integer terms added up and the zeros dropped.

    `c_sum(0, "q")` is `q`; `c_sum("q", 0)` is `q`; `c_sum(3, 4)` is `7`.  An
    index that reads `0 + q` says nothing the reader did not already know.
    """
    constant = 0
    symbols = []
    for term in terms:
        if isinstance(term, int):
            constant += term
        elif str(term).lstrip("-").isdigit():
            constant += int(term)
        elif str(term) != "0":
            symbols.append(str(term))
    if not symbols:
        return str(constant)
    if constant:
        symbols.append(str(constant))
    return " + ".join(symbols)


def c_group(expression):
    """`expression` parenthesised, unless it is a single term already.

    So a folded index reads `q * 3 + 1` where the coefficient vanished and
    `(NQ + q) * 3 + 1` where it did not, instead of `((0 * NQ + q) * 3 + 1)`.
    """
    text = str(expression)
    return text if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*|-?\d+", text) else "(%s)" % text
