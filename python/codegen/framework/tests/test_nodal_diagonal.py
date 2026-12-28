"""The nodes' own blocks of an element matrix, against the matrix they are taken from."""

import itertools
import random
import unittest
from types import SimpleNamespace

import sympy as sp

from codegen.framework.plans.nodal_diagonal import (
    NodalDiagonalPlan,
    axis_pairs,
    diagonal_entries,
    forms_blocks_by_points,
    nodal_diagonal_plans,
    pulled_back_tangent,
    tangent_entries,
)

FORMATS = ("bsr", "block_diag_sym")


def _form(n_components, name="apply"):
    return SimpleNamespace(name=name, weak_form=SimpleNamespace(n_field_components=n_components))


class WhichKernelsThereAre(unittest.TestCase):
    def test_a_vector_field_has_both(self):
        plans = nodal_diagonal_plans(_form(3), FORMATS)
        self.assertEqual([plan.operation for plan in plans], ["hessian_diag", "hessian_block_diag_sym"])
        self.assertEqual(plans[0].entries, ((0, 0), (1, 1), (2, 2)))
        self.assertEqual(plans[1].entries, ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)))

    def test_the_blocks_of_a_scalar_field_are_its_diagonal(self):
        plans = nodal_diagonal_plans(_form(1), FORMATS)
        self.assertEqual([plan.operation for plan in plans], ["hessian_block_diag_sym"])

    def test_a_device_may_form_the_blocks_by_points_and_then_only_the_diagonal_is_walked(self):
        self.assertEqual([p.operation for p in nodal_diagonal_plans(_form(3), FORMATS, by_points=True)], ["hessian_diag"])
        self.assertEqual(nodal_diagonal_plans(_form(1), FORMATS, by_points=True), ())
        self.assertTrue(forms_blocks_by_points(True, "PROTEUS_HEX27", False))
        self.assertTrue(forms_blocks_by_points(True, "TET10", False))
        self.assertFalse(forms_blocks_by_points(True, "TET10", True))
        self.assertFalse(forms_blocks_by_points(True, "PROTEUS_HEX8", False))
        self.assertFalse(forms_blocks_by_points(False, "PROTEUS_HEX27", False))

    def test_none_without_the_format_or_the_form(self):
        self.assertEqual(nodal_diagonal_plans(_form(3), ("bsr",)), ())
        self.assertEqual(nodal_diagonal_plans(_form(3, "gradient"), FORMATS), ())
        self.assertEqual(nodal_diagonal_plans(SimpleNamespace(name="apply", weak_form=None), FORMATS), ())


class ThePulledBackTangent(unittest.TestCase):
    """Contracted with the products of one basis function's derivatives, it is that function's
    block of the matrix: the sum over all axes of the tangent with physical derivatives."""

    def _check(self, dim, n_components, operation, zero=()):
        rng = random.Random(7)
        plan = NodalDiagonalPlan(operation, diagonal_entries(operation, n_components))
        # A tangent has the symmetry of second derivatives: D[(c, e), (d, f)] = D[(d, f), (c, e)].
        places = list(itertools.product(range(n_components), range(dim)))
        numbers, tangent = {}, {}
        for a, b in itertools.combinations_with_replacement(places, 2):
            symbol = sp.Symbol("D_%d%d_%d%d" % (a + b))
            numbers[symbol] = rng.uniform(-1, 1)
            tangent[a, b] = tangent[b, a] = sp.Integer(0) if (a, b) in zero else symbol
        adjugate = [[sp.Symbol("adj_%d%d" % (i, e)) for e in range(dim)] for i in range(dim)]
        numbers.update({symbol: rng.uniform(-1, 1) for row in adjugate for symbol in row})
        derivative = [rng.uniform(-1, 1) for _axis in range(dim)]

        steps, outputs = pulled_back_tangent(plan, tangent, lambda i, e: adjugate[i][e], dim)
        values = dict(numbers)
        for symbol, expression in steps:
            values[symbol] = float(expression.xreplace(values))
        self.assertEqual(len(outputs), len(plan.entries) * len(axis_pairs(dim)))
        outputs = iter(outputs)
        physical = [sum(derivative[i] * numbers[adjugate[i][e]] for i in range(dim)) for e in range(dim)]
        for c, d in plan.entries:
            block = 0.0
            for i, j in axis_pairs(dim):
                factor, expression = next(outputs)
                block += factor * float(sp.sympify(expression).xreplace(values)) * derivative[i] * derivative[j]
            expected = sum(
                physical[e] * float(sp.sympify(tangent[(c, e), (d, f)]).xreplace(values)) * physical[f]
                for e in range(dim)
                for f in range(dim)
            )
            self.assertAlmostEqual(block, expected, places=12)

    def test_full_tangents(self):
        for dim in (2, 3):
            for operation in ("hessian_diag", "hessian_block_diag_sym"):
                self._check(dim, dim, operation)

    def test_a_scalar_field(self):
        self._check(3, 1, "hessian_block_diag_sym")

    def test_entries_the_material_does_not_have(self):
        zero = [((c, e), (c, f)) for c in range(3) for e in range(3) for f in range(3) if e < f]
        self._check(3, 3, "hessian_block_diag_sym", zero)

    def test_it_reads_only_what_it_asks_for(self):
        plan = NodalDiagonalPlan("hessian_diag", diagonal_entries("hessian_diag", 3))
        asked = {entry: sp.Symbol("D%d" % k) for k, entry in enumerate(tangent_entries(plan, 3))}
        pulled_back_tangent(plan, asked, lambda i, e: sp.Symbol("adj_%d%d" % (i, e)), 3)


if __name__ == "__main__":
    unittest.main()
