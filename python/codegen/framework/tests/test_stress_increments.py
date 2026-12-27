"""A stress keeps its digits at small strain, and stays the function it was.

`stress_from_rest` rewrites what the material's energy differentiates to, so these tests hold it to
the three things that make the rewrite legitimate: the same values, an error that doesn't grow as
the strain falls, and no more arithmetic than before.
"""

import importlib
import math
import random
import unittest

import mpmath
import sympy as sp

from codegen.framework.emitters.energy_codegen import (
    _quadrature_output_expressions,
    _weak_form_deformation_gradient_substitutions,
    _weak_form_material_expression,
)
from codegen.framework.forms.weak_forms import sfem_soa_weak_form
from codegen.framework.plans.form_transformations import (
    kernel_arithmetic,
    stabilise_constant_cancellation,
)
from codegen.framework.plans.stress_increments import stress_from_rest

STRESS_FREE_AT_REST = (
    "neohookean_ogden",
    "stable_neohookean",
    "modified_mooney_rivlin",
    "mooney_rivlin_prony",
    "neohookean_kelvin_voigt",
)
DOUBLE = {
    "sfem_log1p": math.log1p,
    "sfem_rcbrt": lambda x: float(mpmath.cbrt(1 / mpmath.mpf(x))),
}
MANY_DIGITS = {
    "sfem_log1p": mpmath.log1p,
    "sfem_rcbrt": lambda x: mpmath.cbrt(1 / x),
}


def _stresses(name):
    """(label, stress as differentiated, stress as emitted, its gradient symbols) per dimension."""
    module = importlib.import_module("codegen.framework.materials." + name)
    for system in module.material.systems.systems:
        dim = system.dim
        for equation in system.equations:
            collection = system.form_collection(equation)
            weak_form = sfem_soa_weak_form(
                collection.forms[0].expression,
                sp.Matrix(len(collection.variables) // dim, dim, list(collection.variables)),
                quadrature_outputs=equation.quadrature_outputs,
            )
            at = _weak_form_deformation_gradient_substitutions(weak_form, "gu", True)
            gradient = sp.symbols("gu:%d" % len(at))
            yield (
                "%s %dD" % (name, dim),
                tuple(weak_form.first_piola().xreplace(at)),
                tuple(_weak_form_material_expression(weak_form, "gradient", at)),
                gradient,
            )
            published = _quadrature_output_expressions(weak_form, at)
            for output, components in weak_form.quadrature_outputs:
                yield (
                    "%s %dD %s" % (name, dim, output),
                    tuple(sp.sympify(component).xreplace(at) for component in components),
                    published[output],
                    gradient,
                )


def _program(expressions):
    """What the emitters print: the arithmetic rewrites, then common subexpressions."""
    return sp.cse(
        [kernel_arithmetic(stabilise_constant_cancellation(e)) for e in expressions],
        symbols=sp.numbered_symbols("tmp"),
    )


def _evaluate(program, point, functions, library):
    values = dict(point)

    def value(expression):
        symbols = sorted(expression.free_symbols, key=str)
        return sp.lambdify(symbols, expression, [functions, library])(*(values[s] for s in symbols))

    for symbol, expression in program[0]:
        values[symbol] = value(expression)
    return [value(expression) for expression in program[1]]


def _multiplications(program):
    count = 0
    for expression in [e for _, e in program[0]] + list(program[1]):
        for node in sp.preorder_traversal(expression):
            if node.is_Mul:
                count += len([factor for factor in node.args if factor != -1]) - 1
            elif node.is_Pow and node.exp.is_Integer:
                count += abs(int(node.exp)) - 1
    return count


class StressIncrementsTest(unittest.TestCase):
    def _point(self, expressions, gradient, strain, seed):
        rng = random.Random(seed)
        point = {symbol: strain * rng.uniform(-1, 1) for symbol in gradient}
        others = set().union(*(e.free_symbols for e in expressions)) - set(gradient)
        for symbol in sorted(others, key=str):
            # A stored stress is as small as the strain it comes from.
            point[symbol] = rng.uniform(1, 2) * (strain if "_qp[" in str(symbol) else 1)
        return point

    def _error(self, written, program, point):
        with mpmath.workdps(50):
            exact = _evaluate(
                _program(written), {s: mpmath.mpf(v) for s, v in point.items()}, MANY_DIGITS, "mpmath"
            )
            many = _evaluate(program, {s: mpmath.mpf(v) for s, v in point.items()}, MANY_DIGITS, "mpmath")
            double = _evaluate(program, point, DOUBLE, "math")
            size = max(abs(x) for x in exact)
            return tuple(
                float(max(abs(mpmath.mpf(a) - b) for a, b in zip(values, exact)) / size)
                for values in (many, double)
            )

    def test_the_stress_is_the_same_function_and_keeps_its_digits(self):
        for name in STRESS_FREE_AT_REST:
            for label, written, emitted, gradient in _stresses(name):
                before, after = _program(written), _program(emitted)
                for strain in (1e-8, 1e-4, 1e-2, 0.2):
                    with self.subTest(stress=label, strain=strain):
                        point = self._point(written, gradient, strain, 11)
                        identity, error = self._error(written, after, point)
                        self.assertLess(identity, 1e-35)
                        self.assertLess(error, 2e-14)
                with self.subTest(stress=label):
                    self.assertLessEqual(_multiplications(after), _multiplications(before))

    def test_the_arithmetic_stays_shared(self):
        """What the forms cost when this was written.

        SymPy distributes numbers over sums when an expression is rebuilt: `2 (J - 1)` is then no
        multiple of `J - 1` any more, and modified Mooney-Rivlin has 194 multiplications.
        """
        budgets = {
            "neohookean_ogden 3D": 52,
            "stable_neohookean 3D": 46,
            "neohookean_kelvin_voigt 3D": 116,
            "modified_mooney_rivlin 3D": 123,
            "mooney_rivlin_prony 3D": 154,
        }
        for name in STRESS_FREE_AT_REST:
            for label, _, emitted, _ in _stresses(name):
                if label in budgets:
                    with self.subTest(stress=label):
                        self.assertLessEqual(_multiplications(_program(emitted)), budgets[label])

    def test_as_written_the_digits_are_lost(self):
        """What the test above would miss if the rewrite were not applied."""
        for name in ("neohookean_ogden", "stable_neohookean", "modified_mooney_rivlin"):
            for label, written, _, gradient in _stresses(name):
                with self.subTest(stress=label):
                    point = self._point(written, gradient, 1e-8, 11)
                    self.assertGreater(self._error(written, _program(written), point)[1], 1e-11)

    def test_a_stress_without_cancelling_terms_is_left_as_it_is(self):
        # Zero through its strain, zero through its gradient, and not zero at rest at all.
        for name in ("saint_venant_kirchhoff", "laplace", "mooney_rivlin"):
            for label, written, emitted, _ in _stresses(name):
                with self.subTest(stress=label):
                    self.assertEqual(written, emitted)

    def test_a_material_with_a_stress_at_rest_keeps_it(self):
        g, mu = sp.symbols("gu:4"), sp.Symbol("mu")
        F = sp.Matrix(2, 2, [1 + g[0], g[1], g[2], 1 + g[3]])
        C, J = F.T * F, F.det()
        energies = {
            "stiffer along y": mu / 2 * (C[0, 0] + 2 * C[1, 1] - 3) - mu * sp.log(J),
            "a root in front": mu / 2 * (C[0, 0] + 2 * C[1, 1]) / J ** sp.Rational(2, 3),
        }
        for name, energy in energies.items():
            written = tuple(sp.diff(energy, symbol) for symbol in g)
            emitted = stress_from_rest(written, g)
            self.assertNotEqual(written, emitted)
            for strain in (0, 1e-8, 0.1):
                with self.subTest(energy=name, strain=strain):
                    point = self._point(written, g, strain, 5)
                    identity, error = self._error(written, _program(emitted), point)
                    self.assertLess(identity, 1e-35)
                    self.assertLess(error, 2e-14)

    def test_an_expression_without_an_increment_is_left_as_it_is(self):
        """An unknown function of the gradient has a value at rest, and no rule for its increment."""
        g, mu = sp.symbols("g mu")
        f = sp.Function("f")
        self.assertEqual(stress_from_rest([mu * f(g) - mu * f(0)], [g]), (mu * f(g) - mu * f(0),))

    def test_stored_data_is_not_taken_apart(self):
        """`s C + H` cancels in its sum, with a history H whose value at rest is not known here."""
        g, s, eta, H = sp.symbols("g s eta history_qp[0]")
        rate = s * (1 + g) ** 2 + H
        self.assertEqual(stress_from_rest([eta * rate], [g]), (eta * rate,))


if __name__ == "__main__":
    unittest.main()
