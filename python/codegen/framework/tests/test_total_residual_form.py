"""The material's whole residual is one 1-form, whatever its units are written in.

A residual merit has to square a node's *complete* value, so the residual it
squares cannot arrive in two traversals.  `total_residual_weak_coefficients`
sums every unit's 1-form into one, and these tests hold it to the property that
makes that legitimate: the combined form is the sum of the units evaluated
apart, exactly, with each part contributing something.
"""
import random
import unittest

import sympy as sp

from codegen.framework.forms.equations import (
    FormOrder,
    total_residual_weak_coefficients,
)
from codegen.framework.materials.mooney_rivlin_kelvin_voigt import (
    _build_system,
    _mooney_rivlin_energy,
)

DIM = 3
PARAMETERS = {
    sp.Symbol("mu"): sp.Rational(3),
    sp.Symbol("lmbda"): sp.Rational(7, 2),
    sp.Symbol("eta_s"): sp.Rational(1, 20),
    sp.Symbol("eta_b"): sp.Rational(1, 100),
    sp.Symbol("u_dt_shift"): sp.Rational(2),
}


def _grad(i, j):
    return sp.Symbol("u%d_grad_%d" % (i, j))


def _test_grad(i, j):
    return sp.Symbol("u%d_test_grad_%d" % (i, j))


def _test_value(i):
    return sp.Symbol("u%d_test" % i)


def _random_point(seed):
    random.seed(seed)
    point = {}
    for i in range(DIM):
        point[_test_value(i)] = sp.Rational(random.randint(-30, 30), 100)
        for j in range(DIM):
            point[_grad(i, j)] = sp.Rational(random.randint(-40, 40), 1000)
            point[_test_grad(i, j)] = sp.Rational(random.randint(-30, 30), 100)
            point[sp.Symbol("u%d_old_grad_%d" % (i, j))] = sp.Rational(
                random.randint(-40, 40), 1000
            )
    return point


def _evaluate(expression, point):
    return sp.nsimplify(sp.sympify(expression).xreplace(point).xreplace(PARAMETERS))


def _combined_weak_form(system):
    coefficients = total_residual_weak_coefficients(system)
    return sum(
        (
            sp.sympify(entry.value) * _test_value(row)
            + sum(
                sp.sympify(entry.gradient[j]) * _test_grad(row, j) for j in range(DIM)
            )
            for row, entry in enumerate(coefficients)
        ),
        sp.S.Zero,
    )


def _viscous_weak_form(system):
    equation = next(e for e in system.equations if e.name == "viscous")
    collection = system.form_collection(equation, orders=(FormOrder.ONE,))
    return sum(
        (sp.sympify(row) for row in collection.residual_expressions), sp.S.Zero
    )


def _elastic_weak_form():
    """The elastic unit from its energy, by differentiation -- an independent
    route to the same 1-form, so the test does not check the combiner against
    the machinery it is built from."""
    deformation = sp.Matrix(
        DIM, DIM, lambda i, j: (1 if i == j else 0) + _grad(i, j)
    )

    class _Variable:
        pass

    variable = _Variable()
    variable.value = deformation
    energy = _mooney_rivlin_energy(variable, DIM)
    return sum(
        (
            sp.diff(energy, _grad(i, j)) * _test_grad(i, j)
            for i in range(DIM)
            for j in range(DIM)
        ),
        sp.S.Zero,
    )


# Every material has a residual and therefore a residual merit, so the combined
# form is built for materials with one unit as well as for materials with
# several.  The two shapes that unlocks are the ones below: a material written
# as one energy, whose residual exists only as that energy's 1-form, and a
# material written as one residual, which already is its own total and must
# combine to itself rather than to something near it.


def _weak_form(coefficients):
    """The 1-form the coefficients stand for, named as the lowering names it.

    `_combined_weak_form` spells its test symbols `u0_test`, which is right for
    a vector field and wrong for a scalar one -- laplace's row is `u`, not
    `u0`.  This reads the row name the coefficients carry instead.
    """
    return sum(
        (
            sp.sympify(entry.value) * sp.Symbol("%s_test" % entry.row_field)
            + sum(
                sp.sympify(entry.gradient[j])
                * sp.Symbol("%s_test_grad_%d" % (entry.row_field, j))
                for j in range(DIM)
            )
            for entry in coefficients
        ),
        sp.S.Zero,
    )


class TotalResidualFormTest(unittest.TestCase):
    def test_the_combined_form_is_the_sum_of_the_units(self):
        system = _build_system(DIM)
        point = _random_point(11)

        combined = _evaluate(_combined_weak_form(system), point)
        elastic = _evaluate(_elastic_weak_form(), point)
        viscous = _evaluate(_viscous_weak_form(system), point)

        self.assertEqual(sp.simplify(combined - (elastic + viscous)), 0)
        # Otherwise the agreement above is agreement about zero.
        self.assertNotEqual(elastic, 0)
        self.assertNotEqual(viscous, 0)

    def test_every_unit_reaches_the_combined_form(self):
        """Dropping either unit must change the answer.

        The negative control for the test above: a combiner that silently skipped
        the energy, or the residual, would still satisfy an equality written
        against whichever half it kept.
        """
        system = _build_system(DIM)
        point = _random_point(23)

        combined = _evaluate(_combined_weak_form(system), point)
        elastic = _evaluate(_elastic_weak_form(), point)
        viscous = _evaluate(_viscous_weak_form(system), point)

        self.assertNotEqual(sp.simplify(combined - elastic), 0)
        self.assertNotEqual(sp.simplify(combined - viscous), 0)

    def test_one_row_per_lowered_field_component(self):
        system = _build_system(DIM)
        coefficients = total_residual_weak_coefficients(system)
        self.assertEqual(tuple(entry.row_field for entry in coefficients), ("u0", "u1", "u2"))
        for entry in coefficients:
            self.assertEqual(len(entry.gradient), DIM)

    def test_the_combined_collection_carries_the_combined_residual(self):
        """The sum, lowered the way a hand-written residual is lowered.

        `total_residual_collection` exists so the rest of the pipeline sees an
        ordinary residual unit.  This checks the two halves of that: the collection
        reports the combined residual, and it reports it through the same
        `residual_expressions` / `coefficients` surface a residual material fills.
        """
        from codegen.framework.forms.equations import total_residual_collection

        system = _build_system(DIM)
        collection = total_residual_collection(system)
        point = _random_point(37)

        self.assertEqual(len(collection.residual_expressions), DIM)
        lowered = sum(
            (sp.sympify(row) for row in collection.residual_expressions), sp.S.Zero
        )

        elastic = _evaluate(_elastic_weak_form(), point)
        viscous = _evaluate(_viscous_weak_form(system), point)
        self.assertEqual(sp.simplify(_evaluate(lowered, point) - (elastic + viscous)), 0)

        # The material constants have to arrive as parameters; anything left
        # unclassified would be taken for field data and asked for as a stream.
        names = set(map(str, collection.parameters))
        self.assertLessEqual({"mu", "lmbda", "eta_s", "eta_b", "u_dt_shift"}, names)

    def test_the_combined_collection_reads_the_previous_state(self):
        """Kelvin-Voigt has a rate, so the combined unit must keep its history.

        A combiner that built fields without a previous state would drop the
        viscous term's `u_old` silently -- the expressions would still evaluate,
        just against symbols nothing supplies.
        """
        from codegen.framework.forms.equations import total_residual_collection

        system = _build_system(DIM)
        collection = total_residual_collection(system)
        dependencies = collection.dependencies
        self.assertTrue(dependencies.previous)
        self.assertTrue(dependencies.current)

    def test_an_energy_only_material_combines_to_its_energy_gradient(self):
        """Laplace has no residual unit at all; its residual is the 1-form.

        Checked against the energy differentiated by hand rather than against the
        form collection the combiner reads, so this is not the machinery agreeing
        with itself.
        """
        from codegen.framework.materials.laplace import _build_system

        coefficients = total_residual_weak_coefficients(_build_system(DIM))
        self.assertEqual(tuple(entry.row_field for entry in coefficients), ("u",))

        kappa = sp.Symbol("kappa")
        expected = sum(
            (
                kappa
                * sp.Symbol("u_grad_%d" % j)
                * sp.Symbol("u_test_grad_%d" % j)
                for j in range(DIM)
            ),
            sp.S.Zero,
        )
        self.assertEqual(sp.simplify(_weak_form(coefficients) - expected), 0)
        # A gradient energy contributes nothing against the test value, and the
        # combiner leaving that row zero is the correct answer rather than a
        # dropped term -- the guard in `total_residual_weak_coefficients` is what
        # makes an energy that *would* contribute one fail instead of land here.
        self.assertTrue(all(sp.sympify(entry.value) == 0 for entry in coefficients))

    def test_the_emitted_total_residual_is_written_like_the_gradient(self):
        """`log(J)` loses the small strains and `pow` keeps the loop scalar.

        The gradient kernels are rid of both; the total residual is printed by
        another emitter, which has to do the same.
        """
        from codegen.framework.emitters import residual_codegen as rc
        from codegen.framework.forms.equations import total_residual_collection
        from codegen.framework.materials.modified_mooney_rivlin import _build_system

        for dim in (2, 3):
            collection = total_residual_collection(
                _build_system(dim), orders=(FormOrder.ONE,)
            )
            text = "\n".join(
                rc._print_statement_nodes(
                    rc._coefficient_evaluation_nodes(
                        collection, collection.coefficients[0]
                    ),
                    "",
                )
            )
            self.assertRegex(text, r"\bsfem_log1p\(")
            self.assertRegex(text, r"\bsfem_rcbrt\(")
            self.assertNotRegex(text, r"\b(log|pow)\(")

    def test_the_residual_keeps_its_digits_at_a_small_strain(self):
        """`J - 1` and the constants of the Mooney-Rivlin stress cancel at rest.

        Formed as written they leave an error of the size of eps, which a strain
        of 1e-8 turns into the loss of half the digits.
        """
        from codegen.framework.forms.equations import total_residual_collection
        from codegen.framework.plans.form_transformations import cancel_residual_constants

        collection = total_residual_collection(_build_system(DIM), orders=(FormOrder.ONE,))
        point = {
            symbol: value * sp.Rational(1, 10**7) for symbol, value in _random_point(5).items()
        }
        point.update(PARAMETERS)

        def worst(coefficients):
            errors = []
            for coefficient in coefficients:
                for entry in coefficient.gradient:
                    symbols = sorted(entry.free_symbols, key=str)
                    exact = entry.xreplace(point)
                    computed = sp.lambdify(symbols, entry, "math")(
                        *(float(point[symbol]) for symbol in symbols)
                    )
                    errors.append(abs(float((sp.Rational(computed) - exact) / exact)))
            return max(errors)

        self.assertGreater(worst(collection.coefficients[0]), 1e-11)
        self.assertLess(worst(cancel_residual_constants(collection.residual_fields, collection.coefficients[0])), 1e-13)

    def test_powers_in_thirds_become_one_cube_root(self):
        from codegen.framework.plans.form_transformations import cube_roots_once

        J, root = sp.Symbol("J", positive=True), sp.Function("sfem_rcbrt")
        for thirds in (-10, -8, -7, -5, -4, -2, -1, 1, 2, 4, 5, 7, 8, 10):
            power = J ** sp.Rational(thirds, 3)
            rewritten = cube_roots_once(power)
            self.assertEqual(rewritten.replace(root, lambda x: x ** sp.Rational(-1, 3)), power)
            self.assertEqual(rewritten.atoms(sp.Function), {root(J)})
            # at most the square of the root: its fourth power has 5 ulp of error
            self.assertLessEqual(rewritten.as_powers_dict()[root(J)], 2)
        self.assertEqual(cube_roots_once(sp.sqrt(J) + J**2), sp.sqrt(J) + J**2)

    def test_a_single_residual_unit_combines_to_itself(self):
        """A material already written as one residual is its own total.

        Exactly, not approximately: the combined form is the route the merit
        kernel lowers through, so any drift between it and the unit's own 1-form
        is a merit that disagrees with the gradient it is supposed to measure.
        """
        from codegen.framework.materials.body_force import _build_system

        system = _build_system(DIM)
        equation = system.equations[0]
        own = sum(
            (
                sp.sympify(row)
                for row in system.form_collection(
                    equation, orders=(FormOrder.ONE,)
                ).residual_expressions
            ),
            sp.S.Zero,
        )

        self.assertEqual(sp.simplify(_weak_form(total_residual_weak_coefficients(system)) - own), 0)
        # Otherwise the agreement above is agreement about zero.
        self.assertNotEqual(own, 0)


if __name__ == "__main__":
    unittest.main()
