"""Assembling an element matrix without probing for its columns.

A Jacobian-action form is linear in the direction it is applied to: its flux
carries the direction only through the symbols `u<c>_direction_grad_<e>`.  So
the matrix column belonging to one trial degree of freedom is what the flux
becomes when that direction is the corresponding basis function -- which is a
substitution, made once at generation time, and not something a kernel has to
discover at run time by applying the operator to a unit vector and keeping the
answer.

That distinction is the whole point.  Probing costs one apply per trial degree
of freedom -- thirty per element on TET10 -- and each of those applies repeats
all of the state work.

What this gives is one *entry*, not a loop shape.  SFEM's own
`tet4_linear_elasticity_crs_adj` is the reference for what to do with the
entries once you have them: 144 of them, no loops, no quadrature, and 178
temporaries shared across every one -- sharing that exists only because the
entries are eliminated together, and that a loop over trial functions cannot
reach across.  So on a lowest-order simplex the caller builds every entry and
eliminates once; quadrature belongs where the element actually wants it.

`emitters/energy_codegen._sfem_soa_direct_hessian_matrix_assembly_lines` is not
the worked example.  It assembles without probing, which is better than the
residual path does, but it does so with a quadrature loop on an element whose
gradients are constant.  OP 28 records the comparison.

Here rather than in the emitter because it is a statement about the form, not
about how the form is spelled: the emitters ask for the substituted flux and
print whatever comes back.
"""

import sympy as sp

from codegen.framework.plans.form_emission import (
    form_n_field_components,
    form_reads_current,
    form_reads_direction,
    writes_per_shape,
)
from codegen.framework.plans.quadrature_fields import quadrature_field_streams
from codegen.framework.plans.evaluation_strategy import (
    EvaluationStrategy,
    evaluation_strategy,
)


#: Do not `expand` the flux on the way to the entries.
#:
#: Measured on the Mooney-Rivlin Kelvin-Voigt Newmark viscous flux: substituting
#: and then eliminating gives 483 temporaries and 2,980 operations for all 144
#: entries of the TET4 matrix.  Taking `sp.expand` first, to read the tangent
#: off as coefficients, gives **56,715,906** operations before elimination even
#: starts, and takes minutes.  Same mathematics, four orders of magnitude apart.
#:
#: The tangent is also dense -- all 81 of its `[row][d][col][e]` entries are
#: non-zero for this material -- so there is no structural sparsity waiting to
#: pay the expansion back.  Substitute, then let `cse` find the sharing.


def direction_gradient_symbols(field_names, dim):
    """The symbols a Jacobian-action flux carries its direction in.

    Indexed `[component][axis]`, matching the order the flux was built in.
    """
    return tuple(
        tuple(sp.Symbol("%s_direction_grad_%d" % (name, axis)) for axis in range(dim))
        for name in field_names
    )


def direction_value_symbols(field_names):
    """The symbols a flux carries the direction's own value in.

    A form that contracts the direction's value as well as its gradient -- a
    mass term, a reaction term -- reads these.  They are substituted by the
    trial function's value, exactly as the gradients are by its gradient.
    """
    return tuple(sp.Symbol("%s_direction" % name) for name in field_names)


def trial_direction_substitution(
    field_names, dim, trial_component, trial_gradient, trial_value=None
):
    """Replace the direction by one trial basis function.

    `trial_gradient[axis]` is whatever the emitter calls the trial function's
    physical gradient, and `trial_value` its value -- names, because the shape
    they belong to is a run-time loop index and only their values differ between
    shapes.  Every component other than `trial_component` goes to zero, because
    a basis function for one field is zero in the others.

    `trial_value` is optional because one shape cannot supply it: a closed-form
    element folds its basis into the arithmetic and reads no shape table, so it
    has nowhere to get the value from and `closed_form_assembly_admits` refuses
    a form that needs one.  Left out, the value symbols are not substituted at
    all, and a flux that mentions one would reach C as an undeclared name --
    loud, rather than a silent zero.
    """
    substitution = {}
    for component, row in enumerate(direction_gradient_symbols(field_names, dim)):
        for axis, symbol in enumerate(row):
            substitution[symbol] = (
                trial_gradient[axis] if component == trial_component else sp.Integer(0)
            )
    if trial_value is not None:
        for component, symbol in enumerate(direction_value_symbols(field_names)):
            substitution[symbol] = (
                trial_value if component == trial_component else sp.Integer(0)
            )
    return substitution


def flux_is_linear_in_the_direction(expression, field_names, dim):
    """Whether one flux component really is linear in the direction.

    The substitution is only a column of the matrix if it is.  A Jacobian action
    is linear by construction, so this is a statement about the form having been
    built as one -- worth asserting somewhere cheap rather than assuming, since
    a non-linear flux would substitute perfectly happily and give a wrong
    matrix with no other symptom.
    """
    symbols = [s for row in direction_gradient_symbols(field_names, dim) for s in row]
    symbols.extend(direction_value_symbols(field_names))
    present = [s for s in symbols if s in expression.free_symbols]
    for symbol in present:
        first = sp.diff(expression, symbol)
        if any(s in first.free_symbols for s in symbols):
            return False
    return True


def assembles_in_closed_form(element_type):
    """Whether this element's matrix is built with no loops at all.

    The same rule that decides how a form is *applied* decides how it is
    assembled, and for the same reason: it is a property of the element.  A
    lowest-order simplex has constant basis gradients and one quadrature point,
    so every entry of its matrix is an expression in the adjugate, the
    determinant and the state -- which is exactly the shape of SFEM's
    hand-written `tet4_linear_elasticity_crs_adj`, 144 entries and 178 shared
    temporaries with not one loop in it.

    Asking `plans.evaluation_strategy` rather than answering here is the point.
    The strategy is one table, and an assembly that made its own decision would
    be free to disagree with the apply it has to match.  A tensor-product
    element assembles through sum factorization and a higher-order simplex
    through quadrature, because that is what those elements want; neither is a
    lesser case of this one.
    """
    return evaluation_strategy(element_type) is EvaluationStrategy.EXPANDED


#: How many `[row][column]` entries a closed-form element matrix may hold before
#: this plan declines it.  The cost of the closed form is that `cse` sees every
#: entry at once, which is what buys the sharing and also what makes it
#: superlinear: TET4 with three fields is 144 entries, 483 temporaries and 2,980
#: operations, and TET10 with three fields would be 900 entries.  Lowest-order
#: simplices are the only elements `assembles_in_closed_form` admits, so nothing
#: reaches this limit today; it is here so that the day something does, it
#: declines visibly rather than by running for an hour.
CLOSED_FORM_ENTRY_LIMIT = 400


def substituted_assembly_admits(
    *, matrix_formats, coefficients, dependencies, field_names, dim
):
    """Whether this form's matrix can be built from the substituted flux at all.

    The conditions all three assembly shapes share, and the reason they are
    asked here rather than in an emitter: an emitter that asked them itself
    would be emission deciding what to emit, and three emitters asking them
    separately could disagree.

    A matrix must be published at all, or there is nothing to assemble.  The
    form must have a direction to substitute for, and something for the test
    function to contract.  The flux must be *linear* in that direction:
    otherwise substituting a trial function is not a matrix column, and the
    failure has no other symptom than a plausible wrong number in the right
    place.
    """
    if not {"crs", "bsr"}.intersection(matrix_formats):
        return False
    if not dependencies.direction:
        return False
    if not (
        any(any(row) for row in dependencies.gradient_coefficients)
        or any(dependencies.value_coefficients)
    ):
        return False
    # Both contractions: a form that contracts only the test function's value -- a mass -- is
    # as much a matrix as one that contracts its gradient.
    return all(
        flux_is_linear_in_the_direction(sp.sympify(expression), field_names, dim)
        for coefficient in coefficients
        for expression in (*coefficient.gradient, coefficient.value)
        if expression is not None
    )


def closed_form_assembly_admits(
    *,
    element_type,
    tensor_product,
    dependencies,
    reference_gradients,
    n_entries,
    **shared
):
    """Whether this form on this element is assembled entry by entry, no loops.

    On top of what `substituted_assembly_admits` requires: the element must be
    one `assembles_in_closed_form` admits and must actually have constant
    reference gradients; and the matrix must be small enough to eliminate whole.

    Neither the test function's value nor the trial function's may be needed.
    This shape folds the basis into the arithmetic and reads no shape table, so
    it has the gradients as constants and the values nowhere -- the reference
    data a rule carries is its gradients, not its shape values.  A form that
    wants either falls back to the quadrature shape, which reads both from the
    table; that is a fallback rather than a refusal, so no element is left
    probing for want of this one.
    """
    if reference_gradients is None:
        return False
    if tensor_product:
        return False
    if not assembles_in_closed_form(element_type):
        return False
    if any(dependencies.value_coefficients) or dependencies.direction_value:
        return False
    if int(n_entries) > CLOSED_FORM_ENTRY_LIMIT:
        return False
    return substituted_assembly_admits(dependencies=dependencies, **shared)


def quadrature_assembly_admits(*, tensor_product, dependencies, **shared):
    """Whether this form is assembled a quadrature point at a time.

    The shape for a simplex the closed form does not admit -- a higher-order
    one, where enumerating every entry would be a 900-term elimination on TET10
    and where the basis is not constant anyway.  It asks nothing the shared test
    does not: the trial degree of freedom stays a run-time loop, so neither the
    entry count nor the element's reference gradients constrain it, and a test
    value is contracted like any other coefficient.
    """
    if tensor_product:
        return False
    return substituted_assembly_admits(dependencies=dependencies, **shared)


def sum_factorized_assembly_admits(*, tensor_product, dependencies, **shared):
    """Whether this form is assembled one column at a time, factorised.

    The shape for a tensor-product element, and the only one it may have.
    Contracting its test functions point by point is `p^6` work per column where
    the factorised contraction is `p^4`, so the quadrature shape above is not a
    fallback for this family -- it is the wrong complexity, on the elements
    where the exponent matters most.
    """
    if not tensor_product:
        return False
    return substituted_assembly_admits(dependencies=dependencies, **shared)


# ----------------------------------------------------------------------------- a block per element

#: The element matrix, in double, a device thread holds in its stack. PROTEUS_HEX64's (192 x 192,
#: 295 KB) is beyond what an AMD GPU gives a thread (128 KB) and what an H100 reserves for a launch;
#: its device assembly takes a block of threads per element (`block_assembly_admits`).
PER_THREAD_ELEMENT_MATRIX_BYTES = 96 * 1024


def direct_matrix_assembly_available(
    form,
    reference_inputs,
):
    if form.name != "apply" or form.weak_form is None:
        return False
    if len(reference_inputs) != 1 or reference_inputs[0].name != "grad_ref":
        return False
    # A state-dependent form used to be excluded here, which sent every
    # hyperelastic material down a fallback that recovered the element matrix one
    # column at a time by applying the operator to unit basis vectors: 24 applies
    # per HEX8 element, each recomputing the geometry, the deformation gradient
    # and the material tangent at every quadrature point and keeping one column
    # of the result.  The tangent of a hyperelastic operator at a state is a
    # perfectly ordinary expression -- it just needs the current deformation
    # gradient, which the kernel now takes the state to compute -- so the
    # fallback is gone and this is the only way an element matrix is formed.
    return True


def check_tangent_symmetry(material, trial):
    """Refuse a tangent that is not symmetric, at one pseudo-random point.

    The assembly relies on it twice -- D's lower triangle is a mirror and so is
    the element matrix's -- and an energy's second variation always has it, so
    a failure here is a material that reached this path without being one.
    """
    import random

    n = len(material)
    tangent = [[sp.diff(material[a], trial[b]) for b in range(n)] for a in range(n)]
    symbols = set()
    for row in tangent:
        for entry in row:
            symbols |= entry.free_symbols
    generator = random.Random(1234)
    point = {symbol: sp.Float(0.1 + 0.05 * generator.random()) for symbol in sorted(symbols, key=str)}
    for a in range(n):
        for b in range(a + 1, n):
            lower = complex(tangent[b][a].xreplace(point).evalf())
            upper = complex(tangent[a][b].xreplace(point).evalf())
            if abs(lower - upper) > 1e-9 * (1 + abs(upper)):
                raise ValueError(
                    "hessian assembly: the tangent is not symmetric (entry %d, %d: %r vs %r)"
                    % (a, b, upper, lower)
                )


def tensor_product_block_diagonal_admits(forms, point_tangents, reference_inputs, block_diagonal):
    """Whether the family's header carries the kernel of the symmetric diagonal blocks: the format is
    published, and a form whose point tangent is (`point_tangents`, one answer per form) has a matrix."""
    return bool(
        block_diagonal
        and any(
            admitted and direct_matrix_assembly_available(form, reference_inputs)
            for form, admitted in zip(forms, point_tangents)
        )
    )


def tensor_product_point_tangent_admits(form, dim, *, on_device, tensor_product):
    """Whether a device tensor-product element's tangent at one point is published for the assembly
    a block per element: a 3D vector energy.
    Every element of the family shares the header that holds it, so the element's size is not asked."""
    return bool(
        on_device
        and tensor_product
        and dim == 3
        and form_n_field_components(form, dim) == 3
    )


#: The largest apply point (common subexpressions of the linearised stress at a point,
#: `apply_point_temporaries`) the matrix-core apply is launched for. The point is evaluated with a
#: tile's accumulators live, so a heavy one spills. Measured against the generated kernel (both with
#: launch bounds): linear elasticity (7), Saint Venant-Kirchhoff (83) and Neo-Hookean Ogden (113) win
#: on MI300A (1.6-3.3x) and GH200 (1.3-3.8x); modified Mooney-Rivlin (367) loses on GH200 (0.61-1.0x)
#: and at order 2 on MI300A (0.65x), winning only at order 3 there (1.05-1.29x).
MATRIX_CORE_APPLY_MAX_POINT_TEMPORARIES = 200

_APPLY_POINT_TEMPORARIES = {}


def apply_point_temporaries(form, dim):
    """The common subexpressions of the apply's flux at a point: the linearised first Piola-Kirchhoff
    stress in the trial gradient, as the emitter forms the point (`<prefix>_apply_point`)."""
    weak_form = form.weak_form
    entry = _APPLY_POINT_TEMPORARIES.get(id(weak_form))
    if entry is None or entry[0] is not weak_form:
        trial = tuple(sp.symbols("trial_grad[%d]" % i) for i in range(weak_form.n_field_components * dim))
        replacements, _ = sp.cse(list(weak_form.linearized_first_piola(trial)))
        entry = (weak_form, len(replacements))
        _APPLY_POINT_TEMPORARIES[id(weak_form)] = entry
    return entry[1]


def matrix_core_apply_admits(form, dim, *, on_device, tensor_product):
    """Whether a device tensor-product element is applied on the FP64 matrix units
    (`sfem::tensor_product::matrix_core_apply`: AMD's matrix cores, a wavefront per 16 elements;
    NVIDIA's tensor cores, a warp per 8 elements), reading the material
    at a point through the published `<prefix>_apply_point`: the operator action (the form `apply`,
    which reads a direction and writes per shape) of a 3D scalar or vector form without
    integration-point fields. Every element of the family shares the header that holds the point,
    so the element's size is not asked."""
    return bool(
        on_device
        and tensor_product
        and dim == 3
        and form.name == "apply"
        and form_n_field_components(form, dim) in (1, 3)
        and form_reads_direction(form, default=True)
        and writes_per_shape(form)
        and not quadrature_field_streams(form)
    )


#: The orders the matrix-core apply is launched for (nodes a direction). At order 1 half of each
#: 16-point tile is padding and the element (8 nodes) a quarter of a 16-row output tile, so it is not
#: launched there. Measured against the generated kernel, MI300A: order 2 (1 M elements) linear
#: elasticity 3.3x affine and 5.8x isoparametric, the nonlinear materials 3.5-4.4x; order 3 (216 k
#: elements) Saint Venant-Kirchhoff 3.4x / 3.7x, modified Mooney-Rivlin 5.4x / 5.9x. GH200: linear
#: elasticity 1.3x / 3.9x, Saint Venant-Kirchhoff 3.4x isoparametric at order 2 and 2.1x / 2.3x at 3.
MATRIX_CORE_APPLY_SHAPE_1D = (3, 4)


def matrix_core_apply_launch_admits(
    form, dim, quadrature_rule, *, on_device, tensor_product, isoparametric, tensor_product_geometry
):
    """Whether an entry point of the apply launches the matrix-core kernel (double only):
    `matrix_core_apply_admits`, an element of `MATRIX_CORE_APPLY_SHAPE_1D` nodes a
    direction (`quadrature_rule`, a tensor-product rule), and, isoparametric, a geometry interpolated
    by the field's own tensor-product basis (the kernel differentiates the coordinates with the same
    reference gradient matrix)."""
    return bool(
        matrix_core_apply_admits(form, dim, on_device=on_device, tensor_product=tensor_product)
        and quadrature_rule.tensor_product_n_shape_1d in MATRIX_CORE_APPLY_SHAPE_1D
        and (tensor_product_geometry or not isoparametric)
        and apply_point_temporaries(form, dim) <= MATRIX_CORE_APPLY_MAX_POINT_TEMPORARIES
    )


def simplex_point_tangent_admits(*, on_device, tensor_product, reference_gradient_vectors):
    """Whether a device simplex's tangent at one point is published for the assemblies a thread per
    element and point (`sfem_cuda_CooperativeAssembly.cuh`)."""
    return bool(on_device and not tensor_product and reference_gradient_vectors)


def block_diagonal_admits(
    form,
    dim,
    n_qp,
    formats,
    *,
    on_device,
    tensor_product,
    tensor_product_geometry,
    reference_gradient_vectors,
    affine
):
    """Whether the device forms the element's symmetric diagonal blocks (`block_diag_sym`) with a
    kernel of their own, a thread per element and point and no element matrix, from the published
    point tangent. An element without one (an affine closed form) scatters them from its element
    matrix, which on HEX8 took linear elasticity 54 ms and the Prony materials 55 to 58 ms for 5.3 M
    dofs on a GH200, against 2.3 ms for Neo-Hookean with this kernel."""
    if "block_diag_sym" not in formats or affine:
        return False
    if tensor_product:
        return bool(
            tensor_product_point_tangent_admits(form, dim, on_device=on_device, tensor_product=True)
            and tensor_product_geometry
            and n_qp <= 128
        )
    return not tensor_product_geometry and simplex_point_tangent_admits(
        on_device=on_device, tensor_product=False, reference_gradient_vectors=reference_gradient_vectors
    )


def block_assembly_admits(
    form, dim, n_nodes, n_qp, formats, *, on_device, tensor_product, tensor_product_geometry, affine, projected
):
    """Whether the device assembles the element's BSR a block of threads per element, a thread per
    point (at most 128), rather than a thread per element holding the element matrix: where that
    matrix is beyond `PER_THREAD_ELEMENT_MATRIX_BYTES`, for a form that reads the state."""
    return bool(
        tensor_product_point_tangent_admits(form, dim, on_device=on_device, tensor_product=tensor_product)
        and form_reads_current(form, default=True)
        and tensor_product_geometry
        and not affine
        and not projected
        and tuple(formats) == ("bsr",)
        and n_qp <= 128
        and (form_n_field_components(form, dim) * n_nodes) ** 2 * 8 > PER_THREAD_ELEMENT_MATRIX_BYTES
    )
