"""Which form is being emitted, said as an order rather than as a name.

Both front ends already name their kernels the same way.  `add_energy` declares
``kernels=("objective", "gradient", "apply")`` and `add_residual` declares
``("gradient", "apply")``, and those names are the two formulations' words for
one sequence:

    objective   0-form   the energy, or a residual-based merit
    gradient    1-form   the gradient, or the negated residual
    apply       2-form   the Hessian action, or the Jacobian action

The emitters do not say it that way.  ``emitters/energy_codegen.py`` tests
``form.name == "objective"`` twenty times, ``"apply"`` eleven and
``"gradient"`` six, so the code reads as three special cases of a material
rather than three orders of one form.  While that is how it is written, the
energy and residual paths cannot converge: they would have to agree on strings
neither layer owns.

This is the vocabulary they can share.  It does not by itself remove the
branches -- an emitter asking ``form_order(form) is FormOrder.ZERO`` is still
asking -- but it makes the question one the form layer answers, which is the
precondition for answering it in a table instead.
"""

from dataclasses import dataclass, replace
from enum import Enum

from codegen.framework.forms.forms import FormOrder

#: What each kernel name is, as an order.  The names come from the material's
#: `add_energy` / `add_residual` call and are the only three the framework has.
FORM_ORDER_BY_KERNEL = {
    "objective": FormOrder.ZERO,
    "gradient": FormOrder.ONE,
    "apply": FormOrder.TWO,
}

#: The kernels whose body writes per integration point.  Not forms: a tensor
#: the material publishes at its integration points is evaluated and written
#: there and never integrated, so it has no order and is not in the table above.
#: Its body shape is `FormAccumulation.PER_POINT`, which is what emission keys on.
POINTWISE_OUTPUT_KERNELS = ("quadrature_output",)


def form_order(form):
    """The order of the form this kernel emits.

    Raises for a name the framework does not define, rather than guessing: a
    new kernel name is a change to the form algebra and should be declared
    here, not inferred from a string comparison somewhere in emission.
    """
    name = str(getattr(form, "name", form))
    try:
        return FORM_ORDER_BY_KERNEL[name]
    except KeyError:
        raise ValueError(
            "no form order for kernel '%s'; the framework defines %s"
            % (name, ", ".join(sorted(FORM_ORDER_BY_KERNEL)))
        )


def writes_per_shape(form):
    """Whether this form scatters to shape functions.

    A 0-form accumulates a single value over the element; a 1-form and a 2-form
    both write one contribution per shape function, and a quadrature output
    writes per point instead.  That is the distinction every
    ``form.name != "objective"`` in emission is actually making, and it is
    `form_accumulation`'s to answer.
    """
    return form_accumulation(form) is FormAccumulation.PER_SHAPE


def output_assignment(form):
    """How a form writes its result: accumulating, or replacing.

    A kernel that accumulates reads its output before writing it, which is both
    a `+=` in the body and a load per element in the traffic model, so the two
    have to agree.  They did not have to *by construction*: five sites in
    `emitters/energy_codegen.py` spelled this as the same ternary and a sixth
    spelled the traffic consequence separately.

    That is the shape `plans.layout.gather_shape_order` was lifted out of, and
    for the same reason -- a decision duplicated across emission sites is a
    decision that can disagree with itself, and four of those five gather
    copies had.
    """
    return "+=" if output_is_accumulated(form) else "="


def output_is_accumulated(form):
    """Whether the kernel reads its output before writing it."""
    return str(getattr(form, "output_mode", "")) == "accumulate"


@dataclass(frozen=True)
class MeshOutputShape:
    """What a mesh kernel writes, and how much of it there is per element.

    A 0-form accumulates one value over the element; a 1-form and a 2-form write
    one contribution per shape function per field component.  That is one fact,
    and it was asked as ``writes_per_shape(form)`` at seven sites in
    ``emitters/energy_codegen.py``, each deciding for itself how the answer is
    spelled: the C parameters, the staging buffer and its extents, the zero
    fill, the pointer array, the call argument and the stream names.  Nothing
    made the seven agree.

    Only the *structure* is here.  How C declares a pointer or opens a loop
    stays with emission; what this says is that a scalar output carries no
    element stride and has no extent inside the lane, and a per-shape one has
    both.

    The shape depends on the form alone -- not on the element -- which is why
    the stream *names* are a separate question below: the signature this shapes
    is the same whatever the node count.
    """

    #: The element stride the ABI carries, or ``""`` for a scalar output, which
    #: is indexed by element directly and has none.
    stride: str
    #: The name emission stages the block through.
    block: str
    #: The staging buffer's extents inside the lane, outermost first.  Empty for
    #: a scalar -- ``s_t bvalue[VS]`` against ``s_t bout_data[NS * NC][VS]``.
    extents: tuple
    #: Whether there is one contribution per shape function.  The scatter and
    #: the per-element accumulation are different operations rather than one
    #: operation at two sizes, so this stays readable by the sites that spell
    #: them.
    per_shape: bool


def mesh_output_shape(form):
    """That record, for one form."""
    return _MESH_OUTPUT_SHAPE[form_accumulation(form)]




def mesh_output_streams(form, n_field_components, n_nodes, component_name):
    """The streams the kernel writes, in ABI order.

    The names for the buffer ``mesh_output_shape`` shapes, and they answer the
    same question, so the two cannot disagree: a scalar output is one stream, a
    per-shape one is a stream per shape function per field component.

    They did not always.  This site used to ask a wider question -- a form
    lowered through an expression graph rather than a weak form was called
    scalar when that graph had a single output, whatever its order said -- while
    the six sites shaping the buffer and the parameters asked
    ``writes_per_shape``.  Nothing reconciled them.  Nothing had to, as it
    turned out: every form that reaches here carries a weak form, for which the
    wider question is the narrower one, so the second answer was never once
    computed and could only ever have diverged silently.

    ``component_name`` spells a field component's suffix, which is the caller's
    convention rather than this layer's.
    """
    accumulation = form_accumulation(form)
    if accumulation is FormAccumulation.PER_POINT:
        return ()
    if accumulation is FormAccumulation.SCALAR:
        return ("value",)
    return tuple(
        "out%s%d" % (component_name(d), node)
        for node in range(n_nodes)
        for d in range(n_field_components)
    )


class FormAccumulation(Enum):
    """What a form's body turns its integrand into.

    The companion to `FormContraction`, which says *how* the contraction is
    reached.  This says what there is to contract at all:

    A 0-form weights its energy density and adds it into one accumulator per
    element.  A 1-form and a 2-form form the loperand -- the flux pulled back
    through the geometry -- and contract it onto the test functions, which needs
    a buffer per component and writes one contribution per shape function.

    Two body shapes, and `writes_per_shape(form)` was the bare boolean eleven
    sites in `emitters/energy_codegen.py` re-asked to choose between them: the
    block signature, the per-point buffers, the accumulation itself, the
    diagnostics cost model.  Naming the set is what lets each of those map its
    shape rather than branch on the question.
    """

    #: One accumulator per element: the objective, or a residual-based merit.
    SCALAR = "scalar"

    #: One contribution per shape function per field component.
    PER_SHAPE = "per_shape"

    #: One tensor per integration point, written in place into an
    #: integration-point stream: no accumulation and no scatter.
    PER_POINT = "per_point"


def form_is_integrated(form):
    """Whether the body weights its integrand by the rule's weights.

    Every form does.  A quadrature output does not: it is the integrand's
    ingredient at a point, written there, and a weight it read would be a value
    nothing uses.
    """
    return form_accumulation(form) is not FormAccumulation.PER_POINT


def form_accumulation(form):
    """Which of the three body shapes this form has."""
    if str(getattr(form, "name", form)) in POINTWISE_OUTPUT_KERNELS:
        return FormAccumulation.PER_POINT
    if form_order(form) is FormOrder.ZERO:
        return FormAccumulation.SCALAR
    return FormAccumulation.PER_SHAPE


#: A per-point output writes its integration-point streams in place, so it has
#: no stride, no staging buffer and nothing to scatter: an empty `block`.
_MESH_OUTPUT_SHAPE = {
    FormAccumulation.PER_SHAPE: MeshOutputShape(
        stride="out_stride", block="bout_data", extents=("NS * NC",), per_shape=True
    ),
    FormAccumulation.SCALAR: MeshOutputShape(stride="", block="bvalue", extents=(), per_shape=False),
    FormAccumulation.PER_POINT: MeshOutputShape(stride="", block="", extents=(), per_shape=False),
}


class FormContraction(Enum):
    """How a form's integrand is contracted against the test functions."""

    #: The form carries a weak form: a strong flux is computed and contracted
    #: afterwards, which is what lets a tensor-product element sum-factorise it.
    DEFERRED_FLUX = "deferred_flux"

    #: The contraction is already done, pointwise, before emission sees it.
    POINTWISE = "pointwise"


def form_contraction(form):
    """Which contraction this form uses.

    Asked twenty-three times in the energy emitter as ``form.weak_form is
    None`` or ``is not None``, eight of them in one function.  It is a property
    of the form, and naming it is what lets the two paths be selected from a
    table rather than branched on.
    """
    return (
        FormContraction.POINTWISE
        if getattr(form, "weak_form", None) is None
        else FormContraction.DEFERRED_FLUX
    )


def form_reads_current(form, default):
    """Whether a form reads the current state, with a default for an unlowered one.

    These three predicates are pure questions about a form -- does it read the
    state, does it read a direction, which material constants does it name --
    and they were answered in `emitters/energy_codegen.py`, each carrying its
    own "a form that has not been lowered through a dependency set" fallback.

    That fallback is the part that is not `getattr`: what such a form reads is
    the caller's declaration rather than anything a dependency set knows, and
    saying so three times in emission is saying it in the wrong layer.
    """
    return _form_dependency(form, "current", default)


def state_parameter_names(form, names):
    """The names of parameters only the current state needs, blank where the form does not read it: the
    parameters stay, for the callers of every form are the same."""
    return tuple(names) if form_reads_current(form, default=True) else ("",) * len(names)


def form_reads_direction(form, default):
    """Whether a form reads a direction, with the same fallback."""
    return _form_dependency(form, "direction", default)


def form_material_parameter_names(form):
    """The material constants a form names, in order.

    An unlowered form names none: the fallback here is emptiness rather than a
    caller's declaration, because a parameter list cannot be guessed.
    """
    dependencies = getattr(form, "dependencies", None)
    if dependencies is None:
        return ()
    return tuple(str(parameter) for parameter in getattr(dependencies, "parameters", ()))


def _form_dependency(form, role, default):
    dependencies = getattr(form, "dependencies", None)
    if dependencies is None:
        return bool(default)
    return bool(getattr(dependencies, role, False))


#: The field roles a form's element API carries, by the names those kernels use
#: for them.  `plans/streams.MESH_FIELD_STREAMS` is the same axis at the mesh
#: boundary, where the roles are spelled `current`/`previous`/`direction`; the
#: element API spells the two it carries `u` and `h`.
ELEMENT_API_FIELD_ROLES = (("current", "u"), ("direction", "h"))


def element_api_field_roles(form):
    """Which field streams this form's element API carries, in ABI order.

    `plans/streams.live_field_roles` is this question for a mesh kernel, and its
    docstring says why it is one sequence rather than a pair of tests:
    "emission asks this as an unrolled loop ... the same pair written out
    wherever a buffer is declared, a gather is emitted, a scratch slot is taken
    or a stream argument is named".  Five sites in `emitters/energy_codegen.py`
    asked the current half and four the direction half, in exactly that shape.

    It is a separate function because the defaults differ.  A form that carries
    no lowered dependencies at all still has an element API, and the answer
    there is that the current state is present and the direction follows
    `has_direction` -- which is the form's own declaration rather than anything
    a dependency set knows.  That default is the whole of the difference, and
    stating it here is what stops it being restated at nine sites.
    """
    defaults = {"current": True, "direction": bool(getattr(form, "has_direction", False))}
    return tuple(
        (role, prefix)
        for role, prefix in ELEMENT_API_FIELD_ROLES
        if _form_dependency(form, role, defaults[role])
    )


def publishes_objective_steps(form):
    """Whether this form has a stepped objective kernel at all.

    Stepping evaluates the energy at several points along a line, so it exists
    only for a 0-form -- there is nothing to step in a gradient or a Hessian
    action -- and only for one carrying a weak form, because the stepping is
    done on the density before it is contracted.

    Both halves are already this layer's words: the body shape and the
    contraction.  The emitter asked `writes_per_shape(form) or form.weak_form is
    None` and returned an empty list, which is the same statement made where
    `plans/form_emission` cannot see it.
    """
    return (
        form_accumulation(form) is FormAccumulation.SCALAR
        and form_contraction(form) is FormContraction.DEFERRED_FLUX
        and getattr(form, "stepped", True)
    )


def at_the_state(form):
    """The forms whose body a stepped one hands a single step of zero to: its energy at the state, which
    reads no direction (`Op::value` asks for it that way).  None for a form without steps."""
    return (replace(form, stepped=False),) if publishes_objective_steps(form) else ()


class FormReduction(Enum):
    """Over what a 0-form's reduction to one scalar runs.

    Both formulations produce a 0-form, and below the form layer they differ in
    exactly one respect: what the sum runs over.

    ``ELEMENT_WISE`` is an energy or a recovered potential.  Each element
    contributes a number, the numbers are summed, and the total adds across
    operators -- which is what lets it be a term in the sum ``Function::value``
    accumulates.

    ``NODE_WISE`` is ``1/2 * ||R||^2``, for a system that is the gradient of
    nothing.  A node's residual is complete once every element touching it has
    contributed, so the square is taken per node, after the contraction and not
    over an element.  It needs no element kernel of its own: the 1-form already
    produces the contributions.

    It is not additive over operators -- ``1/2*||sum_op R_op||^2`` is not
    ``sum_op 1/2*||R_op||^2`` -- so it belongs to whoever holds the complete
    residual rather than to any one operator contributing part of it.  That is
    also why the two cannot be added: a system mixing them reduces node-wise
    throughout, because an energy and a squared residual norm are not terms of
    one sum.

    The names said ``element_sum`` and ``assembled_norm`` before, which put the
    emphasis on where the reduction finished rather than on what it ran over,
    and left "assembled" ambiguous between assembled-over-elements (which it
    was) and assembled-over-operators (which it was not, and which is the
    property that actually matters).
    """

    ELEMENT_WISE = "element_wise"
    NODE_WISE = "node_wise"


#: The reduction each 0-form role implies.  A table rather than a chain of
#: comparisons, so emission reads the answer instead of deciding it.
FORM_REDUCTION_BY_ROLE = {
    "energy": FormReduction.ELEMENT_WISE,
    "potential": FormReduction.ELEMENT_WISE,
    "merit": FormReduction.NODE_WISE,
}


def form_reduction(form):
    """How this 0-form reduces, from the role the form layer gave it.

    Raises for any other order: a 1-form and a 2-form scatter per shape and
    reduce nothing, so asking is a category error rather than a case to
    default.
    """
    # A lowered form states its own order; only a kernel name has to be looked
    # up in the table.  Both reach here, so prefer what the form already knows.
    order = getattr(form, "order", None)
    order = FormOrder(order) if order is not None else form_order(form)
    if order is not FormOrder.ZERO:
        raise ValueError(
            "only a 0-form has a reduction; %s is a %s"
            % (getattr(form, "name", form), order.name)
        )
    role = getattr(form, "role", None)
    role = getattr(role, "value", role)
    try:
        return FORM_REDUCTION_BY_ROLE[str(role)]
    except KeyError:
        raise ValueError(
            "no reduction defined for 0-form role '%s'; the framework defines %s"
            % (role, ", ".join(sorted(FORM_REDUCTION_BY_ROLE)))
        )


def objective_kernel_variants(form, emits_steps):
    """Which mesh kernels a form needs: the plain one, the stepped one, or both.

    A 0-form has two possible mesh kernels and only ever needs one of them.  The
    stepped kernel evaluates the form at `x + alpha * h` for a list of alphas,
    and the plain kernel evaluates it at `x`.  The second is the first with one
    alpha of zero: `x + 0 * h` is `x` exactly in IEEE arithmetic for any finite
    increment, and both then call the same block function.  So wherever the
    stepped kernel is emitted, the plain one is a duplicate of it.

    Emitting both is how `value` and `value_steps` came to disagree in the
    generated Op -- one zeroed its accumulator and the other did not -- which is
    the failure mode that having a single implementation removes.

    A 1-form and a 2-form scatter per shape and have no stepped variant, so they
    always take the plain kernel; so does a quadrature output, which is not
    evaluated along a search direction at all.
    """
    if form_accumulation(form) is not FormAccumulation.SCALAR:
        return ("plain",)
    if emits_steps and getattr(form, "weak_form", None) is not None:
        return ("steps",)
    # A 0-form with no lowered weak form has no stepped kernel to be a
    # duplicate of -- the stepped emitter cannot build one -- so the plain
    # kernel is the only one and must still be emitted.  Getting this wrong
    # deletes the kernel outright rather than replacing it.
    return ("plain",)


def form_n_field_components(form, dim):
    """How many components the field this form acts on has.

    The generated kernels call this `ND`, because for a displacement it equals
    the spatial dimension and every energy material the framework has is a
    displacement.  It is not the same number: it is the block size, the degrees
    of freedom per node, and a scalar field has one of them in any dimension.

    The lowered weak form knows it -- its flux has one row per component -- so
    the question is answered there when there is a weak form, and falls back to
    the spatial dimension when there is not, which is what every caller assumed
    unconditionally before.
    """
    weak_form = getattr(form, "weak_form", None)
    n_field_components = getattr(weak_form, "n_field_components", None)
    return dim if n_field_components is None else int(n_field_components)
