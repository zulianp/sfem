"""The exact kernel of a linear form on an affine element, against quadrature.

The modes replace a rule that is exact for these integrands, so the two agree to
rounding: every product of two reference derivatives, for every pair of axes.
"""

import importlib
import unittest

import sympy as sp

from codegen.framework.emitters.energy_codegen import tensor_product_cartesian_shape_order
from codegen.framework.fem.reference import sfem_element_quadrature_rule
from codegen.framework.forms.weak_forms import sfem_soa_weak_form
from codegen.framework.plans.affine_modes import (
    LESS_FIRST,
    AffineModeKernelPlan,
    affine_mode_element_plan,
    linear_flux,
    node_symbol,
)
from codegen.framework.plans.nodal_diagonal import diagonal_entries


def _by_quadrature(rule, order, row_axis, column_axis):
    n, dim, gradients = rule.n_shape, rule.dim, rule.reference_gradients
    return [
        [
            sum(
                weight
                * gradients[(q * n + a) * dim + row_axis]
                * gradients[(q * n + b) * dim + column_axis]
                for q, weight in enumerate(rule.weights)
            )
            for b in order
        ]
        for a in order
    ]


class ModesAgreeWithQuadrature(unittest.TestCase):
    def _check(self, element_type, order):
        rule = sfem_element_quadrature_rule(element_type)
        plan = affine_mode_element_plan(element_type)
        for row_axis in range(rule.dim):
            for column_axis in range(rule.dim):
                exact = plan.reference_matrix(row_axis, column_axis)
                quadrature = _by_quadrature(rule, order, row_axis, column_axis)
                for a in range(rule.n_shape):
                    for b in range(rule.n_shape):
                        self.assertAlmostEqual(float(exact[a, b]), quadrature[a][b], places=13)

    def test_hexahedron(self):
        self._check("HEX8", tensor_product_cartesian_shape_order(3, 8))
        self._check("PROTEUS_HEX8", range(8))

    def test_linear_simplices(self):
        self._check("TRI3", range(3))
        self._check("TET4", range(4))

    def test_quadratic_tetrahedron(self):
        self._check("TET10", range(10))

    def test_the_cached_metric_carries_the_reference_measure(self):
        for element_type in ("TRI3", "TET4", "HEX8", "PROTEUS_HEX8", "TET10"):
            measure = sum(sfem_element_quadrature_rule(element_type).weights)
            self.assertAlmostEqual(float(affine_mode_element_plan(element_type).metric_measure), measure, places=13)

    def test_an_element_without_modes_has_no_plan(self):
        for element_type in ("HEX27", "QUAD4", "TRI6"):
            self.assertIsNone(affine_mode_element_plan(element_type))


class TheWayBackIsTheTranspose(unittest.TestCase):
    def test_transposed(self):
        for element_type in ("TRI3", "TET4", "HEX8", "TET10"):
            plan = affine_mode_element_plan(element_type)
            nodal = {node: node for node in plan.nodes}
            for symbol, expression in plan.transform:
                nodal[symbol] = sp.expand(expression.xreplace(nodal))
            produced = {symbol for mode in plan.modes for _axis, symbol in mode.derivatives}
            dual = {symbol: sp.Symbol("dual_%s" % symbol) for symbol, _expression in plan.transform}
            steps, nodes = plan.transposed(dual.__getitem__)
            values = {dual[symbol]: dual[symbol] for symbol in produced}
            for symbol, expression in steps:
                values[dual[symbol]] = sp.expand(expression.xreplace(values))
            for node, expression in zip(plan.nodes, nodes):
                back = sp.expand(expression.xreplace(values))
                for symbol in produced:
                    self.assertEqual(back.coeff(dual[symbol]), nodal[symbol].coeff(node))


def _material_flux(material, parameters, dim=3):
    module = importlib.import_module("codegen.framework.materials.%s" % material)
    system = next(system for system in module.systems.systems if system.dim == dim)
    collection = system.form_collection(list(system.equations)[0])
    weak_form = sfem_soa_weak_form(
        collection.forms[0].expression,
        sp.Matrix(len(collection.variables) // system.dim, system.dim, list(collection.variables)),
    )
    return linear_flux(weak_form, parameters)


def _run(program, values, less_first=lambda value, first: value - first):
    """The outputs of straight-line arithmetic for numbers in the place of its inputs."""
    values = dict(values)
    for symbol, expression in program.steps:
        values[symbol] = float(sp.sympify(expression).replace(LESS_FIRST, less_first).xreplace(values))
    return [float(sp.sympify(expression).xreplace(values)) for expression in program.outputs]


class TheMatrixIsThatOfTheProduct(unittest.TestCase):
    """The closed forms of the matrix and of the nodes' own blocks against the product with
    unit vectors, on an element of no symmetry."""

    #: The rows of a Jacobian's adjugate, by dimension; its determinant follows.
    ADJUGATE = {2: ((1.1, -0.2), (0.3, 0.9)), 3: ((1.1, -0.2, 0.15), (0.3, 0.9, -0.1), (-0.25, 0.05, 1.3))}

    def _plan(self, material, parameters, element_type):
        element = affine_mode_element_plan(element_type)
        flux = _material_flux(material, parameters, element.dim)
        scale = sp.Symbol(parameters[0]) if flux.n_field_components == 1 else None
        return AffineModeKernelPlan("block", element, flux, scale, "h")

    def _inputs(self, plan, parameters):
        dim = plan.element.dim
        adjugate = sp.Matrix(self.ADJUGATE[dim])
        determinant = adjugate.det() if dim == 2 else sp.sqrt(adjugate.det())
        values = {sp.Symbol(name): 0.7 + index for index, name in enumerate(parameters)}
        values.update({sp.Symbol("adj%d" % k): adjugate[k] for k in range(dim * dim)})
        values[sp.Symbol("det0")] = determinant
        metric = adjugate * adjugate.T / determinant * plan.element.metric_measure
        entries = [metric[i, j] for i in range(dim) for j in range(i, dim)]
        values.update({sp.Symbol("geom_metric%d" % k): entry for k, entry in enumerate(entries)})
        return {symbol: float(value) for symbol, value in values.items()}

    def _check(self, material, parameters, element_type):
        plan = self._plan(material, parameters, element_type)
        n, components = len(plan.element.nodes), plan.flux.n_field_components
        inputs, product = self._inputs(plan, parameters), plan.element_vector()
        streams = [node_symbol("h", k) for k in range(n * components)]
        columns = [
            _run(product, {**inputs, **{s: float(s == unit) for s in streams}}) for unit in streams
        ]

        tangent, stiffness, pairs = plan.element_matrix()
        tensors = _run(tangent, inputs)
        dim = plan.element.dim
        blocks = {
            pair: _run(stiffness, {sp.Symbol("tensor%d" % k): tensors[k * len(pairs) + p] for k in range(dim * dim)})
            for p, pair in enumerate(pairs)
        }
        for a in range(n):
            for b in range(n):
                for c in range(components):
                    for d in range(components):
                        entry = blocks[c, d][a * n + b] if c <= d else blocks[d, c][b * n + a]
                        self.assertAlmostEqual(entry, columns[b * components + d][a * components + c], places=12)

        for operation in ("hessian_diag", "hessian_block_diag_sym"):
            entries = diagonal_entries(operation, components)
            diagonal = _run(plan.diagonal(entries), inputs)
            for a in range(n):
                for k, (c, d) in enumerate(entries):
                    self.assertAlmostEqual(
                        diagonal[a * len(entries) + k], columns[a * components + d][a * components + c], places=12
                    )

    def test_scalar(self):
        for element_type in ("TRI3", "TET4", "HEX8", "TET10"):
            self._check("laplace", ("kappa",), element_type)

    def test_vector(self):
        for element_type in ("TRI3", "TET4", "HEX8", "TET10"):
            self._check("linear_elasticity", ("mu", "lmbda"), element_type)


class SinglePrecisionTakesTheFirstValueOff(unittest.TestCase):
    """`sfem_less_first`: which elements need it, and that a kernel's outputs do not see it."""

    def test_the_elements_that_add_values(self):
        for element_type, adds in (("TRI3", False), ("TET4", False), ("TET10", False), ("HEX8", True), ("PROTEUS_HEX8", True)):
            self.assertEqual(affine_mode_element_plan(element_type).adds_values, adds)

    def test_the_outputs_are_the_same(self):
        for material, parameters in (("laplace", ("kappa",)), ("linear_elasticity", ("mu", "lmbda"))):
            matrix = TheMatrixIsThatOfTheProduct()
            plan = matrix._plan(material, parameters, "HEX8")
            inputs = matrix._inputs(plan, parameters)
            inputs.update({node_symbol("h", k): (0.37 * k * k) % 1.0 for k in range(plan.n_streams)})
            in_single = _run(plan.element_vector(), inputs)
            in_double = _run(plan.element_vector(), inputs, less_first=lambda value, first: value)
            for a, b in zip(in_single, in_double):
                self.assertAlmostEqual(a, b, places=12)


class WhichFormsHaveAConstantLinearFlux(unittest.TestCase):
    def _flux(self, material, parameters):
        return _material_flux(material, parameters)

    def test_linear_materials(self):
        for material, parameters in (("laplace", ("kappa",)), ("linear_elasticity", ("mu", "lmbda"))):
            flux = self._flux(material, parameters)
            self.assertTrue(flux.scales_with_parameters)
            self.assertTrue(flux.quadratic_energy)

    def test_a_hyperelastic_material_has_none(self):
        self.assertIsNone(self._flux("neohookean_ogden", ("mu", "lmbda")))


if __name__ == "__main__":
    unittest.main()
