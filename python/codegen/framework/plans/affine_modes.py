"""The exact element kernel of a linear form on an affine element.

On an affine element the geometry is one constant per element, and a form that
is linear in the gradient with constant coefficients integrates products of
reference derivatives and nothing else.  Those products do not need a
quadrature rule: written in modes that are orthogonal over the reference
element, the reference derivatives decouple, and the element contribution is

    sum over the modes m of   weight_m * flux(derivatives of m) : derivatives of m

with as many modes as the space of the derivatives has dimensions.

A trilinear hexahedron has seven: the mean, where all three derivatives are
non-zero; the three linear ones, with two; and the three bilinear ones, with one.
The transform to them is sums and differences of nodal values along the axes
(the Legendre polynomials of degree 0 and 1), 23 additions per component, where
the 2x2x2 rule evaluates three derivatives at eight points.  A quadratic
tetrahedron has linear derivatives, so four modes: the mean and three signed
sums of the values at the vertices.

A plan states the transform and the weights.  The way back to the nodes is the
transpose of the transform, which `transposed` derives; it is not a second
thing to keep in step with the first.

Which elements have one is a statement about the element, and which forms can
use it is a statement about the form (`affine_mode_plan`); the geometry the
kernel reads stays the question of `plans.form_transformations`.
"""

from collections import OrderedDict
from dataclasses import dataclass

import sympy as sp

from codegen.framework.forms.weak_forms import flux_form_from_energy


#: A value of a field on an element, less the first one in single precision and as it is in double, which has the
#: digits to spare (`kernel_math.hpp`).
LESS_FIRST = sp.Function("sfem_less_first")


@dataclass(frozen=True)
class AffineMode:
    """One orthogonal mode: its weight and its reference derivatives.

    ``derivatives`` pairs a reference axis with the symbol of the transform that
    holds the derivative along it.  An axis that is not named has none.
    """

    weight: sp.Rational
    derivatives: tuple


@dataclass(frozen=True)
class AffineModePlan:
    """The transform from nodal values to modes, and the modes."""

    element_type: str
    dim: int
    #: The nodal values, in the order of the element's streams.
    nodes: tuple
    #: ``(symbol, expression)`` pairs, each in nodal values and earlier symbols.
    transform: tuple
    modes: tuple
    #: What the cached metric already carries of the reference measure: the volume
    #: of a simplex, nothing of a hexahedron (`smesh::FFF`).
    metric_measure: sp.Rational = sp.Integer(1)

    @property
    def base_weight(self):
        return min(mode.weight for mode in self.modes)

    @property
    def adds_values(self):
        """Whether the transform adds nodal values before it takes a difference of them.

        A derivative does not see a constant, a rounded sum of values does: what it loses is a fraction of the
        values and not of how much they vary over the element.  A kernel then transforms the values `LESS_FIRST`
        (`AffineModeKernelPlan._derivative_steps`).
        """
        of_a_constant = {node: sp.Integer(1) for node in self.nodes}
        for symbol, expression in self.transform:
            of_a_constant[symbol] = expression.xreplace(of_a_constant)
        return any(of_a_constant[symbol] != 0 for symbol, _expression in self.transform)

    def factor(self, mode):
        """The mode's weight over the smallest one: an integer for both elements."""
        return mode.weight / self.base_weight

    @property
    def factors(self):
        return tuple(OrderedDict.fromkeys(self.factor(mode) for mode in self.modes))

    def transposed(self, dual):
        """The way back: ``(symbol, expression)`` pairs, then one expression per node.

        ``dual(symbol)`` names the dual of a transform symbol.  The dual of a
        derivative is what the modes that name it produced, summed over them;
        every other dual, and every node's contribution, is the sum over the
        expressions the symbol enters.
        """
        produced = {symbol for mode in self.modes for _axis, symbol in mode.derivatives}
        contributions = OrderedDict()
        steps = []
        for symbol, expression in reversed(self.transform):
            terms = contributions.pop(symbol, [])
            if symbol not in produced:
                steps.append((symbol, sp.Add(*terms)))
            elif terms:
                raise ValueError("%s is a derivative and an intermediate" % symbol)
            for source in sorted(expression.free_symbols, key=str):
                coefficient = sp.expand(expression).coeff(source)
                contributions.setdefault(source, []).append(coefficient * dual(symbol))
        return tuple(steps), tuple(sp.Add(*contributions[node]) for node in self.nodes)

    def reference_matrix(self, row_axis, column_axis):
        """``integral of d_row(phi_a) d_column(phi_b)``, for the checks."""
        nodal = {node: node for node in self.nodes}
        for symbol, expression in self.transform:
            nodal[symbol] = sp.expand(expression.xreplace(nodal))
        matrix = sp.zeros(len(self.nodes), len(self.nodes))
        for mode in self.modes:
            derivatives = dict(mode.derivatives)
            if row_axis not in derivatives or column_axis not in derivatives:
                continue
            row, column = (nodal[derivatives[axis]] for axis in (row_axis, column_axis))
            for a, node_a in enumerate(self.nodes):
                for b, node_b in enumerate(self.nodes):
                    matrix[a, b] += mode.weight * row.coeff(node_a) * column.coeff(node_b)
        return matrix


def _hexahedron_plan():
    """Sums and differences along the axes, the first axis running fastest."""
    n = sp.symbols("n0:8")
    transform = []

    def define(name, expression):
        symbol = sp.Symbol(name)
        transform.append((symbol, expression))
        return symbol

    # Per line along the first axis: the sum and the difference.
    s = [define("s%d" % line, n[2 * line] + n[2 * line + 1]) for line in range(4)]
    d = [define("d%d" % line, n[2 * line + 1] - n[2 * line]) for line in range(4)]
    # Per layer of the third axis: along the second one.
    ss = [define("ss%d" % layer, s[2 * layer] + s[2 * layer + 1]) for layer in range(2)]
    sd = [define("sd%d" % layer, s[2 * layer + 1] - s[2 * layer]) for layer in range(2)]
    ds = [define("ds%d" % layer, d[2 * layer] + d[2 * layer + 1]) for layer in range(2)]
    dd = [define("dd%d" % layer, d[2 * layer + 1] - d[2 * layer]) for layer in range(2)]
    # Along the third axis.  Three letters, one per axis: sum or difference.
    dss = define("dss", ds[0] + ds[1])
    sds = define("sds", sd[0] + sd[1])
    dds = define("dds", dd[0] + dd[1])
    ssd = define("ssd", ss[1] - ss[0])
    dsd = define("dsd", ds[1] - ds[0])
    sdd = define("sdd", sd[1] - sd[0])
    ddd = define("ddd", dd[1] - dd[0])
    # On (0, 1) a derivative is the difference; the mean of a sum is half of it and
    # its linear part half the difference, of squared norm 1/12 against 1/4: a
    # quarter per averaged axis and a twelfth per linear one.
    mean, linear, bilinear = sp.Rational(1, 16), sp.Rational(1, 48), sp.Rational(1, 144)
    modes = (
        AffineMode(mean, ((0, dss), (1, sds), (2, ssd))),
        AffineMode(linear, ((1, dds), (2, dsd))),
        AffineMode(linear, ((0, dds), (2, sdd))),
        AffineMode(linear, ((0, dsd), (1, sdd))),
        AffineMode(bilinear, ((0, ddd),)),
        AffineMode(bilinear, ((1, ddd),)),
        AffineMode(bilinear, ((2, ddd),)),
    )
    return AffineModePlan("HEX8", 3, n, tuple(transform), modes)


#: The orthogonal sums of four vertex values: the mean and the three that take two
#: vertices against the other two.
_VERTEX_SIGNS = ((1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))


def _quadratic_tetrahedron_plan():
    """The four signed sums of each derivative over the vertices.

    Along an axis, from vertex 0 to the vertex ``tip``, the derivative at vertex
    ``a`` is ``4 e_a - 4 (e_0 + e_tip)``, with ``e_a`` a difference of two nodal
    values.  The constant leaves every signed sum but the mean, where it cancels
    ``e_0 + e_tip``.
    """
    n = sp.symbols("n0:10")
    transform = []

    def define(name, expression):
        symbol = sp.Symbol(name)
        transform.append((symbol, expression))
        return symbol

    def edge(a, b):
        return n[4 + ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)).index((min(a, b), max(a, b)))]

    derivatives = {signs: [] for signs in _VERTEX_SIGNS}
    for axis in range(3):
        tip = axis + 1
        first, second = (vertex for vertex in (1, 2, 3) if vertex != tip)
        order = (0, tip, first, second)
        e0 = define("e0_%d" % axis, edge(0, tip) - n[0])
        e1 = define("e1_%d" % axis, n[tip] - edge(0, tip))
        e2 = define("e2_%d" % axis, edge(tip, first) - edge(0, first))
        e3 = define("e3_%d" % axis, edge(tip, second) - edge(0, second))
        near = define("near_%d" % axis, e0 + e1)
        far = define("far_%d" % axis, e2 + e3)
        across = define("across_%d" % axis, e0 - e1)
        along = define("along_%d" % axis, e2 - e3)
        for signs, expression in zip(_VERTEX_SIGNS, (far, near - far, across + along, across - along)):
            by_vertex = dict(zip(order, signs))
            key = tuple(by_vertex[vertex] for vertex in range(4))
            symbol = define("g%d_%d" % (_VERTEX_SIGNS.index(key), axis), expression)
            derivatives[key].append((axis, symbol))
    # Over the reference tetrahedron the integral of g g' is (sum_a g_a g'_a +
    # sum_a g_a sum_b g'_b) / 120: in the signed sums, (5, 1, 1, 1) / 480.  The
    # factor 4 left out of every derivative is 16 of it.
    weights = (sp.Rational(1, 6),) + 3 * (sp.Rational(1, 30),)
    return AffineModePlan(
        "TET10",
        3,
        n,
        tuple(transform),
        tuple(AffineMode(weight, tuple(derivatives[signs])) for weight, signs in zip(weights, _VERTEX_SIGNS)),
        metric_measure=sp.Rational(1, 6),
    )


def _linear_simplex_plan(element_type, dim, measure):
    """The constant gradient: the differences to the first vertex."""
    n = sp.symbols("n0:%d" % (dim + 1))
    transform = tuple((sp.Symbol("g_%d" % axis), n[axis + 1] - n[0]) for axis in range(dim))
    mode = AffineMode(measure, tuple((axis, symbol) for axis, (symbol, _difference) in enumerate(transform)))
    return AffineModePlan(element_type, dim, n, transform, (mode,), metric_measure=measure)


_PLANS = {
    "TRI3": lambda: _linear_simplex_plan("TRI3", 2, sp.Rational(1, 2)),
    "TET4": lambda: _linear_simplex_plan("TET4", 3, sp.Rational(1, 6)),
    "HEX8": _hexahedron_plan,
    "PROTEUS_HEX8": _hexahedron_plan,
    "TET10": _quadratic_tetrahedron_plan,
}


def affine_mode_element_plan(element_type):
    """The element's plan, or None: a statement about the element alone."""
    build = _PLANS.get(str(element_type).upper())
    return build() if build is not None else None


#: The elements whose plans a header shared by a basis family carries.  The file is
#: written once per element of the family, and comes out the same for each.
_FAMILY_ELEMENTS = {
    ("tensor_product", 3): ("HEX8",),
    ("simplex", 3): ("TET4", "TET10"),
    ("simplex", 2): ("TRI3",),
}


def affine_mode_family_elements(local_prefix, dim):
    for (family, family_dim), element_types in _FAMILY_ELEMENTS.items():
        if int(dim) == family_dim and str(local_prefix).endswith("_%s" % family):
            return element_types
    return ()


@dataclass(frozen=True)
class LinearFlux:
    """A flux ``C : grad`` with constant ``C``, as the kernels print it."""

    #: ``flux[c * dim + j]`` in ``gradient`` symbols and the material parameters.
    flux: tuple
    gradient: tuple
    n_field_components: int
    #: Whether scaling the parameters scales the flux, so that the weight and the
    #: determinant can be folded into them once per element.
    scales_with_parameters: bool
    #: Whether the density is ``flux : grad / 2``, so that the energy along a line
    #: is the quadratic with the coefficients of the two ends.
    quadratic_energy: bool

    @property
    def folded_parameters(self):
        """The parameters that carry the weight, in order: all or none."""
        if not self.scales_with_parameters:
            return ()
        symbols = {symbol for entry in self.flux for symbol in entry.free_symbols}
        return tuple(sorted(symbols - set(self.gradient), key=str))


def linear_flux(weak_form, parameter_names):
    """The form's constant linear flux, or None when it has none."""
    if weak_form is None or getattr(weak_form, "has_source", False):
        return None
    variables = tuple(getattr(weak_form, "deformation_gradient", ()) or ())
    if not variables:
        return None
    flux_form = flux_form_from_energy(weak_form)
    dim, components = int(weak_form.dim), int(weak_form.n_field_components)
    gradient = tuple(sp.Symbol("lin_grad%d" % i) for i in range(components * dim))
    rest = {
        variable: sp.Integer(1 if weak_form.is_deformation_gradient and i // dim == i % dim else 0)
        for i, variable in enumerate(variables)
    }
    coefficients = [[sp.diff(entry, variable) for variable in variables] for entry in flux_form.flux]
    if any(sp.expand(c).free_symbols.intersection(variables) for row in coefficients for c in row):
        return None
    if any(sp.simplify(sp.expand(entry.xreplace(rest))) != 0 for entry in flux_form.flux):
        return None
    shifted = {variable: gradient[i] + rest[variable] for i, variable in enumerate(variables)}
    flux = tuple(sp.expand(entry.xreplace(shifted)) for entry in flux_form.flux)
    parameters = {
        symbol for entry in flux for symbol in entry.free_symbols if str(symbol) in set(parameter_names)
    }
    if any(entry.free_symbols - set(gradient) - parameters for entry in flux):
        return None
    t = sp.Dummy("t")
    scaled = {parameter: t * parameter for parameter in parameters}
    density = sp.expand(weak_form.energy_density.xreplace(shifted))
    work = sum((f * g for f, g in zip(flux, gradient)), sp.Integer(0)) / 2
    return LinearFlux(
        flux=flux,
        gradient=gradient,
        n_field_components=components,
        scales_with_parameters=bool(parameters)
        and all(sp.expand(entry.xreplace(scaled) - t * entry) == 0 for entry in flux),
        quadratic_energy=sp.expand(density - work) == 0,
    )


#: The geometry the kernel reads, by the names of its streams.
def _geometry_symbol(name, index):
    return sp.Symbol("%s%d" % (name, index))


def node_symbol(role, index):
    """The ``index``-th stream (node by node, then component) of a field."""
    return sp.Symbol("%s_node%d" % (role, index))


@dataclass(frozen=True)
class ElementProgram:
    """Straight-line arithmetic: ``(symbol, expression)`` steps, then the outputs.

    The inputs are `node_symbol`, the geometry streams and the material
    parameters.  The emitter binds them to storage and prints; it decides nothing.
    """

    steps: tuple
    outputs: tuple

    def reads(self):
        """The names its steps read."""
        return {str(symbol) for _symbol, expression in self.steps for symbol in expression.free_symbols}


@dataclass(frozen=True)
class AffineModeKernelPlan:
    """The exact affine kernel of one form on one element."""

    #: The block's name: it is the affine kernel of this element, whichever
    #: element of the family the header is written for.
    block_name: str
    element: AffineModePlan
    flux: LinearFlux
    #: The scale of the cached metric when the flux is a multiple of the gradient,
    #: None when the kernel reads the adjugate and the determinant.
    metric_scale: object
    #: The field the flux is taken of: a direction for the operator's product, the
    #: state for the gradient and the energy.
    field: str

    @property
    def reads_metric(self):
        return self.metric_scale is not None

    @property
    def n_streams(self):
        return len(self.element.nodes) * self.flux.n_field_components

    def element_vector(self):
        """One output per node and component: the 1-form, or the product."""
        duals = {}
        steps = [
            *self._geometry_steps(),
            *self._derivative_steps(self.field),
            *self._flux_steps(self.field, "r", duals),
        ]
        components = self.flux.n_field_components
        outputs = [None] * self.n_streams
        for component in range(components):
            name = _component_names("r", component)
            back, nodes = self.element.transposed(name)
            steps.extend((name(symbol), expression) for symbol, expression in back)
            for shape, expression in enumerate(nodes):
                outputs[shape * components + component] = expression
        return ElementProgram(tuple(steps), tuple(outputs))

    def energy(self):
        """The element energy at the state."""
        duals = {}
        steps = [
            *self._geometry_steps(),
            *self._derivative_steps("u"),
            *self._flux_steps("u", "ru", duals),
        ]
        return ElementProgram(tuple(steps), (self._work(duals, "u") / 2,))

    def energy_along_a_direction(self):
        """The three coefficients of the energy at ``u + alpha h``, in powers of alpha."""
        state, direction = {}, {}
        steps = [
            *self._geometry_steps(),
            *self._derivative_steps("u"),
            *self._derivative_steps("h"),
            *self._flux_steps("u", "ru", state),
            *self._flux_steps("h", "rh", direction),
        ]
        return ElementProgram(
            tuple(steps),
            (self._work(state, "u") / 2, self._work(state, "h"), self._work(direction, "h") / 2),
        )

    def diagonal(self, entries):
        """The nodes' own blocks of the element matrix, `entries` of each, node by node.

        The integrals of ``d_i(phi_a) d_j(phi_a)`` are numbers, and few of them differ: a
        node's block is a combination of the tangent's, pulled back once per element.
        """
        dim = self.element.dim
        pairs = [(i, j) for i in range(dim) for j in range(i, dim)]
        integrals = {pair: self.element.reference_matrix(*pair).diagonal() for pair in pairs}
        tangent, steps = _PULLED_BACK_TANGENT[self.reads_metric](self, entries)
        pulled_back = {
            ((i, j), entry): tangent[(i, j), entry] + (tangent[(j, i), entry] if i < j else 0)
            for i, j in pairs
            for entry in entries
        }
        named = {
            key: sp.Symbol("t%d%d_%d%d" % (key[0] + key[1])) if expression != 0 else expression
            for key, expression in pulled_back.items()
        }
        temporaries, reduced = sp.cse(list(pulled_back.values()), symbols=sp.numbered_symbols("t_t"))
        steps = [*steps, *temporaries, *((named[k], e) for k, e in zip(pulled_back, reduced) if e != 0)]
        outputs = [
            sp.Add(*(integrals[pair][node] * named[pair, entry] for pair in pairs))
            for node in range(len(self.element.nodes))
            for entry in entries
        ]
        temporaries, outputs = sp.cse(outputs, symbols=sp.numbered_symbols("d_t"))
        return ElementProgram((*steps, *temporaries), tuple(outputs))

    def lattice_weights(self):
        """An entry of a macro tetrahedron's matrix (`_entry`), or none where the element is no tetrahedron of
        constant gradients: the micro elements' share one pulled-back tangent, and the numbers are the integer sums
        of ``d_i(phi_a) d_j(phi_b)`` over the micro elements that have both nodes, in the lattice's axes.  A
        scalar field's tangent is symmetric: it reads only ``i <= j``, each the sum of the two.
        """
        return tuple(
            self._entry(sp.Rational(1, 6), folded=self.flux.n_field_components == 1)
            for _tetrahedron in range(int(str(self.element.element_type).upper() == "TET4"))
        )

    def pair_entry(self):
        """The block of a pair of nodes, from the integrals of the reference element (`reference_matrix`)."""
        return self._entry(sp.Integer(1), folded=False)

    def _entry(self, measure, folded):
        """``measure sum_ij a[i][j] T[i][j]`` for the pulled-back tangent ``T``, by rows of components: the
        symbols of ``a`` are ``a0`` and on, by rows, and with `folded` those below the diagonal are not read.
        """
        dim, components = self.element.dim, self.flux.n_field_components
        axes = tuple((i, j) for i in range(dim) for j in range(dim))
        a = {(i, j): _geometry_symbol("a", i * dim + j) if not folded or i <= j else sp.Integer(0) for i, j in axes}
        pairs = tuple((c, d) for c in range(components) for d in range(components))
        if self.reads_metric:
            scale, block = sp.symbols("metric_scale of_metric")
            metric = sp.Add(*(a[i, j] * _geometry_symbol("geom_metric", _metric_index(dim, i, j)) for i, j in axes))
            return ElementProgram(
                ((scale, measure * self.metric_scale / self.element.metric_measure), (block, scale * metric)),
                tuple(block if c == d else sp.Integer(0) for c, d in pairs),
            )
        half = {(j, e): sp.Symbol("half%d%d" % (j, e)) for j, e in axes}
        pulled = {(e, f): sp.Symbol("pulled%d%d" % (e, f)) for e, f in axes}
        weight = sp.Symbol("weight")
        steps = [
            *((_geometry_symbol("adj_value", k), _geometry_symbol("adj", k)) for k in range(dim * dim)),
            (weight, measure / _geometry_symbol("det", 0)),
            *(
                (symbol, sp.Add(*(a[i, j] * _adjugate_entry(dim, i, e) for i in range(dim))))
                for (j, e), symbol in half.items()
            ),
            *(
                (symbol, weight * sp.Add(*(half[j, e] * _adjugate_entry(dim, j, f) for j in range(dim))))
                for (e, f), symbol in pulled.items()
            ),
        ]
        outputs = [
            sp.Add(*(
                sp.diff(self.flux.flux[c * dim + e], self.flux.gradient[d * dim + f]) * pulled[e, f] for e, f in axes
            ))
            for c, d in pairs
        ]
        temporaries, outputs = sp.cse(outputs, symbols=sp.numbered_symbols("w_t"))
        return ElementProgram((*steps, *temporaries), tuple(outputs))

    def element_matrix(self):
        """The whole matrix: ``integral of d_i(phi_a) T[i, j] d_j(phi_b)`` for the tangent ``T`` of
        a pair of components.

        Returns the program of the tangents (``T[i, j]`` by axes, then by pair), that of the
        stiffness of one tensor (`tensor` symbols in, ``a * n + b`` out) and the pairs, ``c <= d``:
        the others are the transposes.
        """
        dim, components = self.element.dim, self.flux.n_field_components
        pairs = tuple((c, d) for c in range(components) for d in range(c, components))
        axes = [(i, j) for i in range(dim) for j in range(dim)]
        pulled_back, steps = _PULLED_BACK_TANGENT[self.reads_metric](self, pairs)
        temporaries, tangents = sp.cse(
            [pulled_back[axis, pair] for axis in axes for pair in pairs], symbols=sp.numbered_symbols("t_t")
        )
        # A scalar field's tensor is symmetric, and so is its matrix.
        of_axes = {
            (i, j): _geometry_symbol("tensor", min((i, j), (j, i))[0] * dim + max(i, j) if components == 1 else i * dim + j)
            for i, j in axes
        }
        integrals = {axis: self.element.reference_matrix(*axis) for axis in axes}
        n = len(self.element.nodes)
        entries = [
            sum((integrals[axis][a, b] * of_axes[axis] for axis in axes), sp.Integer(0)) for a in range(n) for b in range(n)
        ]
        # Integer multiples of one fraction share more than the fractions do.
        denominator = sp.ilcm(*(coefficient.q for integral in integrals.values() for coefficient in integral))
        scale = sp.Symbol("scale")
        scaled = {symbol: sp.Symbol("scaled_%s" % symbol) for symbol in set(of_axes.values())}
        reduced_steps, reduced = sp.cse(
            [sp.expand(entry * denominator).xreplace(scaled) for entry in entries], symbols=sp.numbered_symbols("k_t")
        )
        scaling = [(scale, sp.Rational(1, denominator)), *((v, scale * k) for k, v in sorted(scaled.items(), key=str))]
        return (
            ElementProgram((*steps, *temporaries), tuple(tangents)),
            ElementProgram((*scaling, *reduced_steps), tuple(reduced)),
            pairs,
        )

    def _work(self, duals, role):
        return sp.Add(*(
            dual * _component_names(role, component)(symbol) for (symbol, component), dual in duals.items()
        ))

    def _derivative_steps(self, role):
        components = self.flux.n_field_components
        for component in range(components):
            name = _component_names(role, component)
            values = [node_symbol(role, shape * components + component) for shape in range(len(self.element.nodes))]
            if self.element.adds_values:
                first = values[0]
                for shape, value in enumerate(values):
                    values[shape] = sp.Symbol("%s_less%d_%d" % (role, shape, component))
                    yield values[shape], LESS_FIRST(value, first)
            bound = dict(zip(self.element.nodes, values))
            bound.update((symbol, name(symbol)) for symbol, _expression in self.element.transform)
            for symbol, expression in self.element.transform:
                yield bound[symbol], expression.xreplace(bound)

    def _geometry_steps(self):
        return _GEOMETRY_STEPS[self.reads_metric](self)

    def _flux_steps(self, role, prefix, duals):
        """The dual of every reference derivative of a field; fills ``duals``."""
        steps, expressions = _FLUX_STEPS[self.reads_metric](self, role)
        temporaries, reduced = sp.cse(
            list(expressions.values()), symbols=sp.numbered_symbols("%s_t" % prefix)
        )
        for key in expressions:
            duals[key] = _component_names(prefix, key[1])(key[0])
        return [*steps, *temporaries, *zip(duals.values(), reduced)]


def _metric_tangent(plan, entries):
    """The tangent of a multiple of the gradient, pulled back: the metric, per component."""
    dim = plan.element.dim
    scale = sp.Symbol("metric_scale")
    steps = [(scale, plan.metric_scale / plan.element.metric_measure)]
    return {
        ((i, j), (c, d)): (
            scale * _geometry_symbol("geom_metric", _metric_index(dim, i, j)) if c == d else sp.Integer(0)
        )
        for i in range(dim)
        for j in range(dim)
        for c, d in entries
    }, steps


def _adjugate_tangent(plan, entries):
    """``adj C adj^T / det`` per pair of axes and of components."""
    dim, flux = plan.element.dim, plan.flux
    steps = [(_geometry_symbol("adj_value", i), _geometry_symbol("adj", i)) for i in range(dim * dim)]
    inverse = sp.Symbol("idet")
    steps.append((inverse, 1 / _geometry_symbol("det", 0)))
    bound = {parameter: sp.Symbol("%s_idet" % parameter) for parameter in flux.folded_parameters}
    steps.extend((symbol, parameter * inverse) for parameter, symbol in bound.items())
    weight = sp.Integer(1) if bound else inverse

    def entry(i, j, c, d):
        return sp.Add(*(
            _adjugate_entry(dim, i, e)
            * sp.diff(flux.flux[c * dim + e], flux.gradient[d * dim + f]).xreplace(bound)
            * _adjugate_entry(dim, j, f)
            for e in range(dim)
            for f in range(dim)
        ))

    return {
        ((i, j), (c, d)): weight * entry(i, j, c, d)
        for i in range(dim)
        for j in range(dim)
        for c, d in entries
    }, steps


_PULLED_BACK_TANGENT = {True: _metric_tangent, False: _adjugate_tangent}


def _component_names(prefix, component):
    """The names of a transform's symbols for one field and one component."""

    def name(symbol):
        return sp.Symbol("%s_%s_%d" % (prefix, symbol, component))

    return name


def _metric_index(dim, row, column):
    row, column = min(row, column), max(row, column)
    return row * dim - row * (row - 1) // 2 + column - row


def _metric_entry(dim, row, column):
    return sp.Symbol("fff%d" % _metric_index(dim, row, column))


def _metric_steps(plan):
    """The cached metric with the weight and the scale folded in."""
    dim = plan.element.dim
    scale = sp.Symbol("metric_scale")
    return [(scale, plan.metric_scale * plan.element.base_weight / plan.element.metric_measure)] + [
        (sp.Symbol("fff%d" % index), scale * _geometry_symbol("geom_metric", index))
        for index in range(dim * (dim + 1) // 2)
    ]


def _metric_flux(plan, role):
    """``factor * F : derivatives``, collected over the modes of a derivative.

    A derivative that serves two modes meets a sum of metric entries, which is
    one entry per element once it is formed.
    """
    dim = plan.element.dim
    coefficients = OrderedDict()
    for mode in plan.element.modes:
        for component in range(plan.flux.n_field_components):
            for row, dual in mode.derivatives:
                entry = coefficients.setdefault((dual, component), OrderedDict())
                for column, source in mode.derivatives:
                    entry.setdefault((source, plan.element.factor(mode)), []).append(
                        _metric_entry(dim, row, column)
                    )
    return [], {
        (dual, component): sp.Add(*(
            sp.Mul(factor, sp.Add(*entries) * _component_names(role, component)(source), evaluate=False)
            for (source, factor), entries in terms.items()
        ))
        for (dual, component), terms in coefficients.items()
    }


def _adjugate_entry(dim, axis, direction):
    return _geometry_symbol("adj_value", axis * dim + direction)


def _adjugate_steps(plan):
    """The adjugate, and the weights over the determinant, in the parameters if possible."""
    dim = plan.element.dim
    steps = [(_geometry_symbol("adj_value", i), _geometry_symbol("adj", i)) for i in range(dim * dim)]
    for factor in sorted(plan.element.factors):
        weight = sp.Symbol("weight%d" % factor)
        base = plan.element.base_weight / _geometry_symbol("det", 0) if factor == 1 else factor * sp.Symbol("weight1")
        steps.append((weight, base))
        steps.extend((_weighted(p, factor), weight * p) for p in plan.flux.folded_parameters)
    return steps


def _weighted(parameter, factor):
    return sp.Symbol("%s_w%d" % (parameter, factor))


def _adjugate_flux(plan, role):
    """The physical gradient of each mode, its flux, and the flux along the axes."""
    dim, components = plan.element.dim, plan.flux.n_field_components
    steps = []
    expressions = OrderedDict()
    for index, mode in enumerate(plan.element.modes):
        factor = plan.element.factor(mode)
        weight = sp.Integer(1) if plan.flux.scales_with_parameters else sp.Symbol("weight%d" % factor)
        bound = {p: _weighted(p, factor) for p in plan.flux.folded_parameters}
        for i, variable in enumerate(plan.flux.gradient):
            component, direction = divmod(i, dim)
            bound[variable] = sp.Symbol("%s_grad%d_%d" % (role, index, i))
            name = _component_names(role, component)
            steps.append((bound[variable], weight * sp.Add(*(
                name(source) * _adjugate_entry(dim, axis, direction) for axis, source in mode.derivatives
            ))))
        temporaries, reduced = sp.cse(
            [entry.xreplace(bound) for entry in plan.flux.flux],
            symbols=sp.numbered_symbols("%s_mode%d_t" % (role, index)),
        )
        flux = [sp.Symbol("%s_flux%d_%d" % (role, index, i)) for i in range(components * dim)]
        steps.extend([*temporaries, *zip(flux, reduced)])
        for component in range(components):
            for axis, dual in mode.derivatives:
                expressions.setdefault((dual, component), []).append(sp.Add(*(
                    flux[component * dim + direction] * _adjugate_entry(dim, axis, direction)
                    for direction in range(dim)
                )))
    return steps, OrderedDict((key, sp.Add(*terms)) for key, terms in expressions.items())


_GEOMETRY_STEPS = {True: _metric_steps, False: _adjugate_steps}
_FLUX_STEPS = {True: _metric_flux, False: _adjugate_flux}


def affine_mode_kernel_plan(form, local_prefix, element_type, parameter_names, reads_point_fields):
    """The plan of `form` on `element_type` in affine geometry, or None.

    None means the quadrature kernel: the element has no modes written down, or
    the form is not linear in the gradient with constant coefficients, or it
    integrates something else as well.
    """
    from codegen.framework.plans.form_emission import (
        FormOrder,
        form_order,
        publishes_objective_steps,
        writes_per_shape,
    )
    from codegen.framework.plans.form_transformations import energy_gradient_metric_scale

    weak_form = getattr(form, "weak_form", None)
    if weak_form is None or reads_point_fields:
        return None
    if not writes_per_shape(form) and not publishes_objective_steps(form):
        return None
    if not affine_mode_family_elements(local_prefix, weak_form.dim):
        return None
    element = affine_mode_element_plan(element_type)
    if element is None:
        return None
    flux = linear_flux(weak_form, parameter_names)
    if flux is None or (publishes_objective_steps(form) and not flux.quadratic_energy):
        return None
    return AffineModeKernelPlan(
        block_name="%s_%s_affine_%s_block" % (local_prefix, element.element_type.lower(), form.name),
        element=element,
        flux=flux,
        metric_scale=energy_gradient_metric_scale(weak_form),
        field="h" if form_order(form) is FormOrder.TWO else "u",
    )


def affine_mode_kernel_plans(*arguments):
    """That plan as a sequence, one or none: emission walks it."""
    return tuple(plan for plan in (affine_mode_kernel_plan(*arguments),) if plan is not None)
