import re
from dataclasses import dataclass

import sympy as sp

from codegen.framework.emitters.kernel_prologue import (
    discard_unused,
    kernel_constant,
    kernel_local,
    resolve_dead_parameters,
    resolve_kernel_constants,
    retag_constants,
)
from codegen.framework.plans.conventions import (
    with_team_element_range,
    with_team_element_range_arguments,
    PREFIXES,
    abi_geometry_name,
    abi_mesh_fragment,
    restrict_prelude,
    sfem_scalar_type_fallback,
    sfem_scalar_type_prelude,
)

#: The staged-buffer and per-thread-scratch prefixes, from the one
#: table that owns them.  Spelling either here again is what made the
#: declaration and the use disagree six times over.
_BLOCK = PREFIXES["block"]
_BLOCK_FMT = _BLOCK + "%s"
_PACK_FMT = PREFIXES["pack"] + "%s"

from codegen.framework.emitters.runtime_typed_abi import (
    cast_arguments,
    parameter_name,
    runtime_typed_entry_point_lines,
)
from codegen.framework.emitters.tensor_product_kernels import (
    micro_kernel as _micro_kernel,
    micro_kernel_count as _micro_kernel_count,
    micro_kernel_template as _micro_kernel_template,
    width_factors as _width_factors,
    work_item_block_stride as _work_item_block_stride,
)
from codegen.framework.plans.flops import element_flops_plan
from codegen.framework.plans.residual_model import ResidualEmissionModel
from codegen.framework.plans.dependencies import (
    stepped_residual_dependencies,
    substituted_trial_quantities,
    contracted_gradient_components,
    live_gradient_directions,
    contracted_test_quantities,
    staged_test_quantities,
    live_test_coefficients,
    publishes_kernel,
    assembled_matrix_dependencies,
    jacobian_action_dependencies,
    residual_codegen_dependencies,
)
from codegen.framework.plans.generation import (
    MeshKernelPlan,
    local_kernel_plan_for,
    mesh_kernel_plan_for_element,
)
from codegen.framework.plans.matrix_formats import (
    CRSAssemblyPlan,
    packed_crs_passes,
    published_matrix_formats,
)
from codegen.framework.ir.kernel_ast import (
    AssignmentNode,
    BlockNode,
    BufferDeclNode,
    CallNode,
    FunctionDefNode,
    LoopKind,
    LoopNode,
    RawLinesNode,
    ScatterNode,
    expr_ref,
    iteration_range,
    iterator,
    pre_increment,
)
from codegen.framework.emitters.ast_printer import (
    CLikeKernelASTPrinter,
    element_loop_lines,
    mesh_loop_lines,
    work_item_scope_header_lines,
    render_kernel_ast_lines,
)
from codegen.framework.plans.diagnostics import (
    jacobian_action_diagnostic_cost,
    jacobian_block_diagnostic_cost,
    residual_diagnostic_cost,
)
from codegen.framework.plans.diagnostics import reference_data_traffic
from codegen.framework.plans.kernel_signature import (
    PACKED_MESH_CORE_ARGUMENTS,
    packed_mesh_ghost_reduce_arguments,
)
from codegen.framework.plans.layout import (
    component_major_index_decomposition,
    is_identity_order,
    _compatible_matrix_stream_indices,
    compatible_matrix_stream_fields,
    _field_element_type,
    _field_n_shape_by_name,
    _identity_order,
    is_tensor_product_family,
    _linear_index_offset,
    _mixed_field_shape_orders,
    gather_shape_order,
    _mixed_stream_shape_offsets,
    _mixed_tensor_product_field_stream_order,
    _mixed_triplet_stream_indices,
    _residual_parent_field_name,
    _single_field_shape_order,
    _stream_to_tensor_order,
    _tensor_product_coordinate_shape_order,
)
from codegen.framework.plans.generation import (
    DataStreamLayout,
    DataStreamRole,
)
from codegen.framework.plans.generation import LocalPhase, MeshPhase
from codegen.framework.plans.residual_structure import (
    published_local_kernel_files,
    published_mesh_operator_files,
    published_residual_forms,
    residual_step_dependent_phases,
    published_patch_merit_kernels,
    publishes_scalar_jacobian_action,
    published_jacobian_blocks,
    jacobian_block_plan,
    residual_local_phase_plans,
    residual_mesh_phase_plans,
)
from codegen.framework.plans.direct_assembly import (
    closed_form_assembly_admits,
    quadrature_assembly_admits,
    sum_factorized_assembly_admits,
    trial_direction_substitution,
)
from codegen.framework.plans.evaluation_strategy import (
    EvaluationStrategy,
    evaluation_strategy,
)
from codegen.framework.plans.geometry_variants import kernel_target, packed_kernel_forms
from codegen.framework.plans.streams import field_stream_layout
from codegen.framework.plans.geometry_quantities import (
    local_geometry_streams,
    mesh_geometry_argument_names,
    mesh_geometry_parameters,
    local_geometry_quantities,
    uses_geometry_values,
)
from codegen.framework.plans.streams import (
    STATE_FIELD_ROLES,
    element_matrix_stream_plan,
    live_field_roles,
    local_kernel_stream_plans,
    mesh_kernel_stream_plans,
)
from codegen.framework.plans.streams import field_stream_groups, field_stream_usage
from codegen.framework.forms.residual import (
    coupled_residual_weak_coefficients,
)
from codegen.framework.emitters.tensor_product_geometry import (
    isoparametric_adjugate_call_lines,
    geometry_kernels_header_source_for,
    streams_in_shape_order,
    tensor_product_cartesian_shape_order,
    tensor_product_gradient_isoparametric_geometry_lines,
)
from codegen.framework.emitters.tensor_product_kernels import tensor_product_kernels_header_source_for
from codegen.framework.fem.geometry import GeometryMode
from codegen.framework.targets import current_target, use_target
from codegen.framework.fem.reference import (
    sfem_mesh_reference_data,
    sfem_reference_data,
    sfem_simplex_grad_ref_name,
    sfem_simplex_field_reference_data,
    sfem_soa_element_specialization,
    sfem_tensor_product_field_reference_data,
    SfemReferenceData,
)
from codegen.framework.emitters.quadrature_codegen import (
    quadrature_reference_accessor,
    reference_header_files,
    reference_include_lines,
)
from codegen.framework.plans.reference_data import validate_reference_data_plan
from codegen.framework.plans.diagnostics import validate_diagnostics_plan_names
from codegen.framework.plans.reference_data import (
    mixed_reference_streams,
)
from codegen.framework.plans.evaluation_strategy import (
    quadrature_scope_lines,
)
from codegen.framework.plans.affine_element_kernel import (
    p1_simplex_metric_apply_plan,
)
from codegen.framework.plans.geometry_variants import geometry_variant_plan
from codegen.framework.plans.form_transformations import (
    constant_p1_simplex_reference_gradients,
    constant_p1_simplex_shape_values,
    constant_p1_simplex_weight,
    kernel_arithmetic,
    simplex_gradient_metric_transformation,
    symmetric_metric_component_count,
    symmetric_metric_component_index,
    symmetric_metric_storage_component_index,
)
from codegen.framework.symbolic.core import (
    KernelExpressions,
)
from codegen.framework.plans.scheduling import (
    _prune_dead_cse_intermediates,
)
from codegen.framework.emitters.artifacts import (
    GeneratedKernelFile,
)
from codegen.framework.emitters.cprinter import (
    c_group,
    c_product,
    c_sum,
    parameter_list_lines,
    _sfem_ccode,
    _sfem_math_header_source,
)
from codegen.framework.emitters.patch_merit_codegen import (
    patch_merit_argument_names,
    patch_merit_kernel_lines,
    patch_merit_kernel_parameters,
    patch_orientation_table_lines,
)
from codegen.framework.emitters.energy_codegen import (
    affine_geometry_stream_helper_lines,
    _sfem_soa_diagnostics_header,
    _sfem_packed_thread_scratch_header_source,
)
from codegen.framework.plans.scheduling import build_expression_graph
from codegen.framework.plans.scheduling import (
    build_jacobian_action_graph,
    build_residual_graph,
)


#: The geometry mode identifiers this emitter spells.  ``GeometryMode`` is
#: where they are defined and ``GeometryPlan`` is what carries the choice, so
#: the emitter takes the spelling from there rather than inventing its own.
#: Eighty-one literal AFFINE_MODE/ISOPARAMETRIC_MODE strings used to be written out
#: by hand, which meant the emitter could disagree with the plan and nothing
#: would say so.
AFFINE_MODE = GeometryMode.AFFINE.value
ISOPARAMETRIC_MODE = GeometryMode.ISOPARAMETRIC.value


def _template_scalar_axis():
    """Stands where ``precision_axis()`` stood, for a body emitted once.

    A body written in terms of ``s_t`` is the same text for every
    precision, so it is emitted once as a template and the entry point selects
    an instantiation.  The single entry keeps the surrounding loop intact while
    it stops being a loop over precisions.
    """
    return (("s_t", ""),)


def _runtime_typed_entry_point(function, params, arguments, body):
    """One `extern "C"` entry point over the template, typed at run time.

    Stands where `for scalar_type, suffix in precision_axis():` stood at ten
    sites in this emitter.  A body written in terms of `s_t` is the same text
    for every precision and is emitted once as a template; publishing a symbol
    per precision on top of it restated the whole parameter list a second time,
    and made the dispatch declare and switch over both.  The entry point now
    takes the scalar's width and selects the instantiation itself.

    `params` speak `s_t` and `g_t`; `arguments` are the call's argument names,
    matched to the parameters by name so each is cast back from `void *`.
    `body(scalar_type, arguments)` spells the call.
    """
    prepared = [param.replace("g_t", "geom_t") for param in params]

    # With matrix values of their own type (v_t) the body is told it too.
    def call(scalar_type, _positional, values_type=None):
        cast = cast_arguments(prepared, arguments, scalar_type, values_type)
        if values_type is None:
            return body(scalar_type, cast)
        return body(scalar_type, cast, values_type)

    return runtime_typed_entry_point_lines(function, prepared, call)


def _templated_entry_point_lines(function, params, body):
    """A mesh kernel whose parameters speak `s_t`, as a template and its entry point."""
    params = with_team_element_range(params, _target())
    implementation = "%s_tpl" % function
    return [
        "template <typename s_t>",
        "static int %s(" % implementation,
        *parameter_list_lines(params),
        ") {",
        *body,
        "}",
        "",
        *_runtime_typed_entry_point(
            function,
            params,
            [parameter_name(param) for param in params],
            lambda scalar_type, arguments: [
                "  return %s<%s>(%s);" % (implementation, scalar_type, ", ".join(arguments)),
            ],
        ),
    ]


def _assert_geometry_plans_agree(emission_plan):
    """Emission is subordinate to the geometry plans it is handed.

    The plan decides affine versus isoparametric; this emitter only spells the
    decision.  Checking here means a plan that changed its mind would stop
    generation rather than silently produce kernels named for a mode the plan
    no longer describes.
    """
    for geometry, expected in (
        (emission_plan.affine_geometry, GeometryMode.AFFINE),
        (emission_plan.isoparametric_geometry, GeometryMode.ISOPARAMETRIC),
    ):
        if geometry.mode is not expected:
            raise ValueError(
                "emission plan geometry disagrees with the emitter: expected %s, "
                "plan says %s" % (expected.value, geometry.mode.value)
            )
    return emission_plan.affine_geometry, emission_plan.isoparametric_geometry


def _target():
    """The target this emission prints for -- bound by the backend, not chosen here.

    Kept as a one-line indirection rather than replaced at all 57 call sites in
    this module: the name is what those call sites read, and pointing it at the
    L5 binding is the whole of the change.
    """
    return current_target()












def _single_field_element_alias_lines(n_shape, shape_order, indent, array_name="field_elements", pointer_type="idx_t"):
    if _identity_order(shape_order):
        return [], "elements"
    return [
        "%sconst %s *const RSTR %s[%d] = {%s};"
        % (
            indent,
            pointer_type,
            array_name,
            n_shape,
            ", ".join("elements[%d]" % shape for shape in shape_order),
        )
    ], array_name


def _coordinate_element_alias_lines(dim, n_shape, element_type, indent, pointer_type="idx_t"):
    return _single_field_element_alias_lines(
        n_shape,
        _tensor_product_coordinate_shape_order(dim, n_shape, element_type),
        indent,
        array_name="coordinate_elements",
        pointer_type=pointer_type,
    )


def _inline_qualifier():
    return _target().inline_qualifier()


def _function_qualifier():
    return _target().function_qualifier()


def _inline_definition_lines():
    return _target().inline_definition_lines()


def _vectorize_pragma():
    return _target().vectorize_pragma()


def _parallel_for_pragma(schedule=None):
    return _target().parallel_for_pragma(schedule)


def _mesh_loop_lines():
    """The pass over the mesh, opened by the bound target.

    The four sites that write this wrote the pragma and the `for` themselves,
    which on a device target produced a `None` line followed by a serial walk
    of every element inside what would have been a `__global__` kernel.  The
    pragma comes back as a tuple rather than a string for the same reason:
    a target without one contributes no line instead of a `None`.
    """
    target = _target()
    return (
        *target.parallel_element_loop_lines("static"),
        *mesh_loop_lines(target),
    )


def _parallel_region_lines():
    """The region a kernel opens to stage through thread scratch: nothing in a team
    body, whose block every thread of its caller's region runs."""
    pragma = _target().parallel_region_pragma()
    return () if pragma is None else (pragma,)


def _worksharing_for_lines(schedule=None):
    pragma = _target().worksharing_for_pragma(schedule)
    return () if pragma is None else (pragma,)


def _atomic_update_pragma():
    return _target().atomic_update_pragma()


def _math_header_source():
    """`kernel_math`, spelled for the bound target.

    The parameters are the target's answers rather than the CPU defaults the
    function carries, which is why a device generation was writing a header
    full of `SFEM_INLINE` under a `.cuh` name.
    """
    inline_qualifier = _target().inline_qualifier()
    return _sfem_math_header_source(
        _target().header_guard_suffix(),
        inline_qualifier,
        inline_qualifier == "SFEM_INLINE",
    )


def _diagnostics_header_source():
    """`kernel_diagnostics`, spelled for the bound target.

    Same reason as `_math_header_source`, plus one of its own: the dispatch
    reporter prints to `stderr`, which device code has no notion of, so it
    takes the target's *host* qualifier rather than its inline one.
    """
    inline_qualifier = _target().inline_qualifier()
    return "\n".join(
        _sfem_soa_diagnostics_header(
            _target().diagnostic_work_item(),
            _target().header_guard_suffix(),
            inline_qualifier,
            inline_qualifier == "SFEM_INLINE",
            host_qualifier=_target().host_function_qualifier(),
        )
    )


def _packed_thread_scratch_includes():
    """The include that goes with `_packed_thread_scratch_files`.

    Gated on the same answer, because emitting the header conditionally and
    including it unconditionally is how fourteen device operators came to name
    a file that was deliberately not written.
    """
    if not _target().loop_lowering_policy().parallel_element_loop:
        return ()
    return ('#include "%s"' % _header("packed_thread_scratch"),)


def _packed_thread_scratch_files():
    """The OpenMP thread-local scratch header, where the target has threads.

    It preallocates per-thread scratch with `#pragma omp parallel`, and what
    per-thread scratch means on a device is a design question rather than a
    spelling one -- `HardcodedPragmaRatchetTest` records it as such.  A target
    that runs no host parallel element loop gets no such header, rather than
    one full of pragmas it cannot honour.
    """
    if not _target().loop_lowering_policy().parallel_element_loop:
        return ()
    return (
        GeneratedKernelFile(
            _header("packed_thread_scratch"),
            _sfem_packed_thread_scratch_header_source(),
        ),
    )


def _header(stem):
    """What a generated header is called for the bound target.

    The residual emitter spelled `.hpp` in twenty-two places, which is correct
    for the only target it had ever run under and writes a file that collides
    by path with the CPU tree's under any other.
    """
    return _target().header_name(stem)


def _scatter_add_lines(lhs, rhs, indent="", pragma_indent=None):
    """One accumulation into a shared node, spelled by the bound target.

    The pragma and the `+=` are one decision, not two: a target with no atomic
    pragma does not want the pragma line dropped and the `+=` kept, it wants
    `atomicAdd`.  Writing them separately is what put a bare `None` in the line
    list on a device target, and would have put a racing `+=` there if the
    pragma had been an empty string instead.
    """
    return _target().scatter_add_lines(lhs, rhs, indent, pragma_indent)


def _wi():
    """The bound target's subscript for a staged buffer: `[lane]`, or `[0]`."""
    return _target().work_item_subscript()


#: How a block's contributions are scattered, keyed on whether the staged output
#: has a slot per work item.  A block is walked by a scatter loop of its own --
#: separate from the SIMD lane loop, because the writes collide -- and where a
#: work item *is* the element there is no block to walk: one contribution,
#: written where it is.
_SCATTER_SCOPE = {
    True: lambda indent: (
        "%sfor (int scatter = 0; scatter < ne; ++scatter) {" % indent,
    ),
    False: lambda indent: ("%s{" % indent,),
}

_SCATTER_ELEMENT = {True: "evb + scatter", False: "evb"}

_SCATTER_SLOT = {True: "[scatter]", False: ""}


def _scatter_element():
    """The element a scatter writes for: `evb + scatter`, or `evb` itself."""
    return _SCATTER_ELEMENT[bool(_wi_extent())]


def _scatter_slot():
    """That element's slot in the staged output: `[scatter]`, or nothing."""
    return _SCATTER_SLOT[bool(_wi_extent())]


#: How a stream container is read at this work item, keyed on the layout the
#: caller laid the streams out in.  Both spellings are `[lane]` where a work item
#: is a lane of a block, which is why one spelling served for both; where a work
#: item *is* the element they part company, because a pointer array is still an
#: array of pointers and a contiguous tile has lost its second dimension.
_STREAM_SUBSCRIPT = {
    "pointer": lambda: _ptr(),
    "contiguous": lambda: _wi(),
}


def _stream_slot(stream_layout="pointer"):
    return _STREAM_SUBSCRIPT[stream_layout]()


#: How a work-item-invariant row is reached, keyed on whether the row still has a
#: slot per work item.  Where it does -- a lane of a block, or a pointer array on
#: a device -- the row is an address, so it is named above the work-item loop and
#: the loop indexes the name.  Where the slot is gone the row has collapsed to the
#: value itself and there is nothing to name.
_HOISTED_ROW = {
    True: lambda qualifier, alias, expression, slot: (
        [BufferDeclNode(qualifier, alias, (), expr_ref(expression))],
        alias + slot,
    ),
    False: lambda qualifier, alias, expression, slot: ([], expression),
}


def _hoisted_row(alias, expression, slot, qualifier="const s_t *const RSTR"):
    """Name a row above the work-item loop, and say how to read it inside.

    The work-item loop is the vectorised inner loop, so an address that does not
    depend on the work item is the same address every iteration.  Returns the
    declarations to place above the loop and the expression to read inside it,
    so the caller has one body rather than one per target.
    """
    return _HOISTED_ROW[bool(slot)](qualifier, alias, expression, slot)


#: The line-based twin of `_HOISTED_ROW`, for the bodies that are still lines.
_HOISTED_ROW_LINES = {
    True: lambda qualifier, alias, expression, indent: (
        ["%s%s %s = %s;" % (indent, qualifier, alias, expression)],
        alias,
    ),
    False: lambda qualifier, alias, expression, indent: ([], expression),
}


def _hoisted_row_lines(qualifier, alias, expression, indent):
    """`_hoisted_row`, as lines, returning the base the loop reads."""
    return _HOISTED_ROW_LINES[bool(_wi())](qualifier, alias, expression, indent)


def _hoisted_value(alias, expression):
    """Name a work-item-invariant value above the work-item loop.

    Unconditional, unlike `_hoisted_row`: a value is a value on every target, so
    there is no shape to key on.  This is `grad_ref_x[q * NS + test]` and its
    kind -- one entry of a reference table, read once per test function rather
    than once per element of the block.
    """
    return (
        [BufferDeclNode("const s_t", alias, (), expr_ref(expression))],
        alias,
    )


def _ptr():
    """The subscript for a *pointer* at this work item: `[lane]`, or `[0]`.

    The twin of `_wi()`, and the distinction matters: `_wi()` indexes a staged
    buffer, which on a target whose work item is one element has no slot at all,
    while a pointer alias -- a `_q` slice into a per-point buffer, or an entry of
    a stream array -- is still a pointer there and is read at zero.
    """
    return "[%s]" % _work_item_index()


def _elem(block="evb"):
    """The element this work item holds: `evb + lane`, or `evb` itself."""
    return _target().element_index(block)


#: The one slot a kernel that holds a single element writes: `[0]` where the
#: target's buffers have a slot at all, and nothing where a work item *is* the
#: element and the staged buffer is the value.
_FIRST_SLOT = {True: "[0]", False: ""}


def _first_slot():
    return _FIRST_SLOT[bool(_target().work_item_extent())]


def _wi_extent():
    """The trailing extent of a staged buffer: `[VS]`, or nothing at all."""
    return _target().work_item_extent()


def _wi_parameters():
    """The work-item width, spelled as template parameters -- none where there is none."""
    return tuple("int %s" % name for name in _width_factors())


def _width_product(*factors):
    """A staged extent, with the work-item width as its last factor where there is one."""
    return c_product(*(factors + _width_factors()))


def _block_offset(outer):
    """`q * VS + lane`, or `q` alone where a work item is the element."""
    return _target().work_item_block_offset(outer)


#: The work-item count a micro-kernel call passes, where the micro-kernel takes
#: one.  The scalar rendering has no block of work items to count.
_MICRO_KERNEL_COUNT_ARGUMENT = {True: ("ne",), False: ()}


def _micro_kernel_arguments(arguments):
    """A micro-kernel's arguments, without the work-item count where it has none."""
    return _MICRO_KERNEL_COUNT_ARGUMENT[bool(_width_factors())] + tuple(arguments[1:])


def _width_constant_lines(vector_size, indent="  "):
    """The kernel's own width constant, where it has a width to declare."""
    return tuple(
        kernel_constant(name, vector_size, indent=indent) for name in _width_factors()
    )


def _offset(outer, stride):
    """A flat per-point, per-work-item offset; the `+ lane` term is the target's."""
    return _target().work_item_offset(outer, stride)


def _work_item_index():
    return _target().work_item_index()


def _work_item_loop_lines(indent):
    return _target().work_item_loop_lines(indent)


def _affine_adjugate_alias_lines(geometry_streams, indent):
    """The `badjugate` alias over a block's affine geometry streams, if it has one.

    Present exactly when `plans.geometry_quantities` put an adjugate in the
    sequence: a cached metric carries the adjugate's work and takes its place,
    and a form that reads no adjugate never asks for one.  Two sites re-derived
    that as `dependencies.uses_adjugate and not uses_cached_affine_metric` --
    with the roles already in hand from `local_geometry_streams` and thrown
    away on the line above.

    The extent comes from the sequence rather than from `dim * dim`, so it
    cannot disagree with the streams it aliases.
    """
    components = [name for name, role in geometry_streams if role == "adjugate"]
    if not components:
        return []
    return [
        "%sconst s_t *badjugate[%d];" % (indent, len(components)),
        "%sfor (int component = 0; component < %d; ++component) {"
        % (indent, len(components)),
        "%s  badjugate[component] = bageom_streams[component];" % indent,
        "%s}" % indent,
    ]


def _affine_geometry_stream_conversion_lines(streams, indent):
    streams = tuple(streams)
    n_streams = len(streams)
    return [
        "%sconst g_t *const affine_geometry_sources[%d] = {%s};"
        % (
            indent,
            n_streams,
            ", ".join(abi_geometry_name(stream) + " + evb" for stream in streams),
        ),
        "%ss_t baffine_geometry_data[%d]%s;"
        % (indent, n_streams, _wi_extent()),
        "%sconst s_t *bageom_streams[%d];"
        % (indent, n_streams),
    ] + _affine_geometry_stream_assignment_lines(indent, n_streams)


def _affine_geometry_stream_assignment_lines(indent, n_streams):
    """Convert each affine geometry stream, as a loop or as its one iteration.

    A loop that runs once is a loop a reader has to check the bounds of before
    seeing that it does not loop.  With a single stream -- a scalar problem's
    determinant, most often -- the body says the same thing in two lines.
    """
    def convert(index, extra):
        return [
            "%s%sbageom_streams[%s] = ageom_stream<%s>("
            % (indent, extra, index, ", ".join(("s_t", "g_t") + _width_factors())),
            "%s%s    %saffine_geometry_sources[%s], %s, std::is_same<g_t, s_t>());"
            % (
                indent,
                extra,
                _micro_kernel_count(),
                index,
                _target().staged_buffer_address("baffine_geometry_data[%s]" % index),
            ),
        ]

    if n_streams == 1:
        return convert("0", "")
    return (
        [
            "%sfor (int geometry_stream = 0; geometry_stream < %d; ++geometry_stream) {"
            % (indent, n_streams)
        ]
        + convert("geometry_stream", "  ")
        + ["%s}" % indent]
    )


def _uses_cached_affine_metric(gradient_metric):
    return (
        gradient_metric is not None
        and getattr(gradient_metric, "affine_geometry_storage", "")
        == "symmetric_metric_soa"
    )


def _direct_atomic_scatter_lines(pointer, node_expr, value_expr, indent):
    lines = [
        "%s{" % indent,
        "%s  for (int scatter = 0; scatter < ne; ++scatter) {" % indent,
        *_scatter_add_lines(
            "%s[%s]" % (pointer, node_expr % "scatter"),
            value_expr % "scatter",
            "%s    " % indent,
        ),
        "%s  }" % indent,
        "%s}" % indent,
    ]
    return lines


def _metric_component_load(component, scale, source=None):
    if source is None:
        source = "s_t(g_met%d[i])" % component
    if scale == "1":
        return source
    return "metric_factor * %s" % source


def _p1_simplex_metric_apply_lines(dim, indent):
    """The closed-form element contribution, printed from the plan.

    Both dimensions were written out by hand here.  The 2D lines already used
    the compact physical gradient; the 3D ones were a transcription of SFEM's
    `tet4_laplacian_apply_fff`, which contracts in the degrees of freedom
    instead and costs 47 operations where the gradient form costs 21.  The plan
    derives both, so the two dimensions stop being independently maintained and
    the cheaper form is the one that gets emitted.
    """
    plan = p1_simplex_metric_apply_plan(dim)
    lines = []
    for symbol, expression in plan.temporaries:
        lines.append(
            "%s  const s_t %s = %s;"
            % (indent, symbol, _sfem_ccode(expression))
        )
    for shape, expression in enumerate(plan.outputs):
        lines.append(
            "%s  const s_t e%d = %s;"
            % (indent, shape, _sfem_ccode(expression))
        )
    return lines


def _simplex_metric_scalar_affine_loop_lines(
    system,
    rule,
    input_name,
    input_stride,
    output_name,
    scale,
    indent,
    unit_stride,
    unit_scale,
    metric_layout="soa",
):
    if (
        system.dim == 3
        and rule.n_shape == 4
        and metric_layout == "aos"
        and unit_stride
        and unit_scale
    ):
        lines = [
            "",
            "%s%s" % (indent, _parallel_for_pragma("static").strip()),
            "%sfor (ptrdiff_t i = %s; i < %s; ++i) {" % ((indent,) + _target().mesh_element_bounds()),
            "%s  s_t element_vector[4];" % indent,
            "%s  s_t fff[6];" % indent,
            "%s  for (int k = 0; k < 6; ++k) {" % indent,
            "%s    fff[k] = s_t(g_met[i * 6 + k]);" % indent,
            "%s  }" % indent,
            "%s  const idx_t ev0 = elements[0][i];" % indent,
            "%s  const idx_t ev1 = elements[1][i];" % indent,
            "%s  const idx_t ev2 = elements[2][i];" % indent,
            "%s  const idx_t ev3 = elements[3][i];" % indent,
            "%s  const s_t u0 = %s[ev0];" % (indent, input_name),
            "%s  const s_t u1 = %s[ev1];" % (indent, input_name),
            "%s  const s_t u2 = %s[ev2];" % (indent, input_name),
            "%s  const s_t u3 = %s[ev3];" % (indent, input_name),
            "%s  const s_t x0 = fff[0] + fff[1] + fff[2];" % indent,
            "%s  const s_t x1 = fff[1] + fff[3] + fff[4];" % indent,
            "%s  const s_t x2 = fff[2] + fff[4] + fff[5];" % indent,
            "%s  const s_t x3 = fff[1] * u0;" % indent,
            "%s  const s_t x4 = fff[2] * u0;" % indent,
            "%s  const s_t x5 = fff[4] * u0;" % indent,
            "%s  element_vector[0] = u0 * x0 + u0 * x1 + u0 * x2 - u1 * x0 - u2 * x1 - u3 * x2;" % indent,
            "%s  element_vector[1] = -fff[0] * u0 + fff[0] * u1 + fff[1] * u2 + fff[2] * u3 - x3 - x4;" % indent,
            "%s  element_vector[2] = fff[1] * u1 - fff[3] * u0 + fff[3] * u2 + fff[4] * u3 - x3 - x5;" % indent,
            "%s  element_vector[3] = fff[2] * u1 + fff[4] * u2 - fff[5] * u0 + fff[5] * u3 - x4 - x5;" % indent,
            *(
                line
                for shape in range(4)
                for line in _scatter_add_lines(
                    "%s[ev%d]" % (output_name, shape),
                    "element_vector[%d]" % shape,
                    "%s    " % indent,
                )
            ),
            "%s}" % indent,
        ]
        return lines

    lines = [
        "",
        "%s%s" % (indent, _parallel_for_pragma("static").strip()),
        "%sfor (ptrdiff_t i = %s; i < %s; ++i) {" % ((indent,) + _target().mesh_element_bounds()),
    ]
    for shape in range(rule.n_shape):
        lines.append(
            "%s  const idx_t ev%d = elements[%d][i];" % (indent, shape, shape)
        )
    for shape in range(rule.n_shape):
        index = "ev%d" % shape if unit_stride else "ev%d * %s" % (shape, input_stride)
        lines.append(
            "%s  const s_t u%d = %s[%s];"
            % (indent, shape, input_name, index)
        )
    if not unit_scale and scale != "1":
        lines.append("%s  const s_t metric_factor = %s;" % (indent, scale))
    component_scale = "1" if unit_scale else scale
    metric_components = system.dim * (system.dim + 1) // 2
    for component in range(metric_components):
        if metric_layout == "aos":
            source = "s_t(g_met[i * %d + %d])" % (
                metric_components,
                component,
            )
        else:
            source = "s_t(g_met%d[i])" % component
        lines.append(
            "%s  const s_t fff%d = %s;"
            % (
                indent,
                component,
                _metric_component_load(component, component_scale, source),
            )
        )
    lines.extend(_p1_simplex_metric_apply_lines(system.dim, indent))
    for shape in range(rule.n_shape):
        index = "ev%d" % shape if unit_stride else "ev%d * out_stride" % shape
        lines.extend(
            [
                *_scatter_add_lines(
                    "%s[%s]" % (output_name, index),
                    "e%d" % shape,
                    "%s  " % indent,
                ),
            ]
        )
    lines.append("%s}" % indent)
    return lines


def _simplex_metric_scalar_affine_fast_path_body(
    system,
    rule,
    dependencies,
    gradient_metric,
):
    if not _uses_cached_affine_metric(gradient_metric):
        return None
    if len(system.fields) != 1 or rule.n_qp != 1:
        return None
    if system.dim not in (2, 3) or rule.n_shape != system.dim + 1:
        return None
    if dependencies.previous or dependencies.current == dependencies.direction:
        return None

    # Exactly one input role is live here: the guard above rejects a form with
    # a previous state, or with current and direction either both set or both
    # clear.  So the role is the one the plan reports, and its name, suffix and
    # stride are the three things these lines were deriving by hand.
    (role,) = live_field_roles(dependencies)
    if gradient_metric.stream_group_name != role.name:
        return None

    field = system.fields[0]
    input_name = "%s%s" % (field.name, role.suffix)
    input_stride = role.stride
    output_name = "%s_out" % field.name
    scale = _sfem_ccode(gradient_metric.scale)
    lines = []
    if scale == "1":
        lines.extend(
            [
                "  if (%s == 1 && out_stride == 1) {" % input_stride,
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "    ",
                    unit_stride=True,
                    unit_scale=True,
                    metric_layout="soa",
                ),
                "  } else {",
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "    ",
                    unit_stride=False,
                    unit_scale=True,
                    metric_layout="soa",
                ),
                "  }",
            ]
        )
    else:
        lines.extend(
            [
                "  if (%s == 1 && out_stride == 1) {" % input_stride,
                "    if ((%s) == s_t(1)) {" % scale,
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=True,
                    unit_scale=True,
                    metric_layout="soa",
                ),
                "    } else {",
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=True,
                    unit_scale=False,
                    metric_layout="soa",
                ),
                "    }",
                "  } else {",
                "    if ((%s) == s_t(1)) {" % scale,
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=False,
                    unit_scale=True,
                    metric_layout="soa",
                ),
                "    } else {",
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=False,
                    unit_scale=False,
                    metric_layout="soa",
                ),
                "    }",
                "  }",
            ]
        )
    return lines


def _simplex_metric_scalar_affine_aos_wrapper_lines(
    function,
    system,
    rule,
    dependencies,
    gradient_metric,
):
    field = system.fields[0]
    (role,) = live_field_roles(dependencies)
    input_name = "%s%s" % (field.name, role.suffix)
    input_stride = role.stride
    output_name = "%s_out" % field.name
    scale = _sfem_ccode(gradient_metric.scale)
    lines = []
    for scalar_type, suffix in _template_scalar_axis():
        params = [
            "const ptrdiff_t nelements",
            "const ptrdiff_t nnodes",
            "idx_t **const RSTR elements",
            "const geom_t *const RSTR g_met",
        ]
        params.extend(
            "const %s %s" % (scalar_type, parameter)
            for parameter in dependencies.parameters
        )
        # One pass over the live roles rather than a branch each.  The names
        # the branches spelled are the role's own: `current` carries an empty
        # suffix and `direction` carries "_direction", which is what
        # `live_field_roles` already reports, and the sequence is in ABI order.
        for role in live_field_roles(dependencies):
            params.append("const ptrdiff_t %s" % role.stride)
            params.extend(
                "const %s *const RSTR %s%s"
                % (scalar_type, field.name, role.suffix)
                for field in system.fields
            )
        params.append("const ptrdiff_t out_stride")
        params.extend(
            "%s *const RSTR %s_out" % (scalar_type, field.name)
            for field in system.fields
        )
        body = [
                discard_unused("nnodes", indent="  "),
                "  if (%s == 1 && out_stride == 1) {" % input_stride,
                "    if ((%s) == s_t(1)) {" % scale,
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=True,
                    unit_scale=True,
                    metric_layout="aos",
                ),
                "    } else {",
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=True,
                    unit_scale=False,
                    metric_layout="aos",
                ),
                "    }",
                "  } else {",
                "    if ((%s) == s_t(1)) {" % scale,
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=False,
                    unit_scale=True,
                    metric_layout="aos",
                ),
                "    } else {",
                *_simplex_metric_scalar_affine_loop_lines(
                    system,
                    rule,
                    input_name,
                    input_stride,
                    output_name,
                    scale,
                    "      ",
                    unit_stride=False,
                    unit_scale=False,
                    metric_layout="aos",
                ),
                "    }",
                "  }",
                "  return SFEM_SUCCESS;",
        ]
        lines.extend(_templated_entry_point_lines("%s_aos" % function, params, body))
        if len(dependencies.parameters) == 1 and scale == str(dependencies.parameters[0]):
            unit_params = [
                "const ptrdiff_t nelements",
                "const ptrdiff_t nnodes",
                "idx_t **const RSTR elements",
                "const geom_t *const RSTR g_met",
            ]
            for role in live_field_roles(dependencies):
                unit_params.extend(
                    "const %s *const RSTR %s%s"
                    % (scalar_type, field.name, role.suffix)
                    for field in system.fields
                )
            unit_params.extend(
                "%s *const RSTR %s_out" % (scalar_type, field.name)
                for field in system.fields
            )
            unit_body = [
                    discard_unused("nnodes", indent="  "),
                    *_simplex_metric_scalar_affine_loop_lines(
                        system,
                        rule,
                        input_name,
                        input_stride,
                        output_name,
                        scale,
                        "  ",
                        unit_stride=True,
                        unit_scale=True,
                        metric_layout="aos",
                    ),
                    "  return SFEM_SUCCESS;",
            ]
            lines.extend(
                _templated_entry_point_lines("%s_aos_unit" % function, unit_params, unit_body)
            )
    return lines


def _affine_mesh_public_wrapper_lines(
    function,
    impl,
    params,
    uses_cached_affine_metric,
    gradient_metric,
    dependencies,
    system,
    dim,
):
    lines = []
    call_args = ["nelements", "nnodes", "elements"]
    call_args.extend(
        mesh_geometry_argument_names(
            dependencies,
            dim,
            gradient_metric.metric_components
            if uses_cached_affine_metric
            else None,
        )
    )
    call_args.extend(map(str, dependencies.parameters))
    call_args.extend(_mesh_stream_arguments(dependencies, system.fields))
    call_args = with_team_element_range_arguments(call_args, _target())
    lines.extend(
        _runtime_typed_entry_point(
            function,
            params,
            call_args,
            lambda scalar_type, arguments: [
                "  return sfem::codegen::%s<%s, geom_t>(%s);"
                % (impl, scalar_type, ", ".join(arguments)),
            ],
        )
    )
    return lines


def _zero_block_output_lines(name, n_streams, indent):
    return [
        "%sfor (int stream = 0; stream < %d; ++stream) {" % (indent, n_streams),
        *_work_item_loop_lines("%s  " % indent),
        "%s    %s[stream]%s = s_t(0);" % (indent, name, _wi()),
        "%s  }" % indent,
        "%s}" % indent,
    ]


def _stream_pointer_array_lines(pointer_type, array_name, storage_name, n_streams, stream_order, indent):
    if tuple(stream_order) == tuple(range(n_streams)):
        return []

    return [
        "%s%sconst %s[%d] = {%s};"
        % (
            indent,
            pointer_type,
            array_name,
            n_streams,
            ", ".join("%s[%d]" % (storage_name, i) for i in stream_order),
        )
    ]


def _block_stream_argument(
    pointer_type,
    array_name,
    storage_name,
    n_streams,
    stream_order,
    indent,
    mutable,
):
    lines = _stream_pointer_array_lines(
        pointer_type,
        array_name,
        storage_name,
        n_streams,
        stream_order,
        indent,
    )
    if lines:
        return lines, array_name
    return [], storage_name


@dataclass(frozen=True)
class MeshBlockGatherLoop:
    shape_var: str
    shape_count: str
    lane_indent: str
    setup_lines: tuple = ()
    close_lines: tuple = ()
    element_index: str = None
    element_array: str = "elements"
    element_pointer_type: str = "idx_t"


@dataclass(frozen=True)
class MeshBlockScatterLoop:
    shape_var: str
    shape_count: str
    scatter_indent: str
    setup_lines: tuple = ()
    close_lines: tuple = ()
    element_index: str = None
    element_array: str = "elements"
    element_pointer_type: str = "idx_t"


def _mesh_block_gather_loop_lines(indent, loop, assignment_lines):
    element_index = loop.shape_var if loop.element_index is None else loop.element_index
    lines = [
        "%sfor (int %s = 0; %s < %s; ++%s) {"
        % (indent, loop.shape_var, loop.shape_var, loop.shape_count, loop.shape_var),
        "%s  const %s *const RSTR element_shape = %s[%s];"
        % (indent, loop.element_pointer_type, loop.element_array, element_index),
    ]
    lines.extend(loop.setup_lines)
    lines.extend(_work_item_loop_lines(loop.lane_indent))
    lines.append(
        "%s  const idx_t node = element_shape[%s];" % (loop.lane_indent, _elem())
    )
    lines.extend(assignment_lines)
    lines.append("%s}" % loop.lane_indent)
    lines.extend(loop.close_lines)
    lines.append("%s}" % indent)
    return lines


def _mesh_block_scatter_loop_lines(indent, loop, accumulation):
    element_index = loop.shape_var if loop.element_index is None else loop.element_index
    lines = [
        "%sfor (int %s = 0; %s < %s; ++%s) {"
        % (indent, loop.shape_var, loop.shape_var, loop.shape_count, loop.shape_var),
        "%s  const %s *const RSTR element_shape = %s[%s];"
        % (indent, loop.element_pointer_type, loop.element_array, element_index),
    ]
    lines.extend(loop.setup_lines)
    lines.extend(
        [
            *_SCATTER_SCOPE[bool(_wi_extent())](loop.scatter_indent),
            *_scatter_add_lines(
                accumulation[0], accumulation[1], "%s  " % loop.scatter_indent
            ),
            "%s}" % loop.scatter_indent,
        ]
    )
    lines.extend(loop.close_lines)
    lines.append("%s}" % indent)
    return lines


def _field_gather_lines(system, dependencies, indent, element_array="elements"):
    lines = []
    for role in live_field_roles(dependencies):
        lines.append(
            "%sconst s_t *const %s_components[NC] = {%s};"
            % (
                indent,
                role.name,
                ", ".join(
                    role.field_pointer(field.name) for field in system.fields
                ),
            )
        )

    if not lines:
        return lines

    assignment_lines = []
    # Every live role, not the state pair with direction written out after it.
    # The two produced the same line -- `live_field_roles` gives direction the
    # name and stride the hand-written branch spelled -- and the full sequence
    # is already in ABI order, so direction still lands last.
    for role in live_field_roles(dependencies):
        assignment_lines.append(
            "%s      b%s[stream]%s = %s_components[field][node * %s];"
            % (indent, role.name, _wi(), role.name, role.stride)
        )
    lines.extend(
        [
            "",
            *_mesh_block_gather_loop_lines(
                indent,
                MeshBlockGatherLoop(
                    shape_var="shape",
                    shape_count="NS",
                    element_array=element_array,
                    setup_lines=(
                        "%s  for (int field = 0; field < NC; ++field)" % indent
                        + " {",
                        "%s    const int stream = shape * NC + field;" % indent,
                    ),
                    close_lines=("%s  }" % indent,),
                    lane_indent="%s    " % indent,
                ),
                assignment_lines,
            ),
        ]
    )
    return lines


def _coordinate_gather_lines(dim, indent, element_array="elements", pointer_type="idx_t"):
    return [
        "%sconst geom_t *const coordinate_components[ND] = {%s};"
        % (indent, ", ".join("points[%d]" % d for d in range(dim))),
        *_mesh_block_gather_loop_lines(
            indent,
            MeshBlockGatherLoop(
                shape_var="shape",
                shape_count="NS",
                element_array=element_array,
                element_pointer_type=pointer_type,
                setup_lines=(
                    "%s  for (int d = 0; d < ND; ++d) {" % indent,
                )
                + tuple(
                    _hoisted_row_lines(
                        "s_t *const RSTR",
                        "bcoordinate_row",
                        "bcoordinates[shape * ND + d]",
                        "%s    " % indent,
                    )[0]
                ),
                close_lines=("%s  }" % indent,),
                lane_indent="%s    " % indent,
            ),
            [
                ('%s      %s' + _wi() + ' = coordinate_components[d][node];')
                % (
                    indent,
                    _hoisted_row_lines(
                        "s_t *const RSTR",
                        "bcoordinate_row",
                        "bcoordinates[shape * ND + d]",
                        "%s    " % indent,
                    )[1],
                )
            ],
        ),
    ]


def _field_atomic_scatter_lines(system, indent, element_array="elements"):
    return [
        "%ss_t *const output_components[NC] = {%s};"
        % (indent, ", ".join("%s_out" % field.name for field in system.fields)),
        *_mesh_block_scatter_loop_lines(
            indent,
                MeshBlockScatterLoop(
                    shape_var="shape",
                    shape_count="NS",
                    element_array=element_array,
                    setup_lines=(
                        "%s  for (int field = 0; field < NC; ++field) {" % indent,
                    "%s    const int stream = shape * NC + field;" % indent,
                    "%s    s_t *const RSTR out = output_components[field];" % indent,
                ),
                close_lines=("%s  }" % indent,),
                scatter_indent="%s    " % indent,
            ),
            (
                "out[element_shape[%s] * out_stride]" % _scatter_element(),
                "boutput[stream]%s" % _scatter_slot(),
            ),
        ),
    ]






@dataclass(frozen=True)
class MixedFieldGroup:
    name: str
    components: int
    field_indices: tuple
    shape_count: int
    offset: int


@dataclass(frozen=True)
class MixedFieldLayout:
    fields: tuple
    groups: tuple
    field_group_indices: tuple
    shape_counts: tuple
    offsets: tuple
    total_streams: int

    @classmethod
    def create(cls, system, cell_rule, field_element_types):
        fields = tuple(system.fields)
        group_entries = []
        group_index_by_name = {}
        field_group_indices = []
        for field_index, field in enumerate(fields):
            group_name = _residual_parent_field_name(field)
            try:
                group_index = group_index_by_name[group_name]
            except KeyError:
                group_index = len(group_entries)
                group_index_by_name[group_name] = group_index
                group_entries.append(
                    {
                        "name": group_name,
                        "components": int(getattr(field, "components", 1)),
                        "field_indices": [],
                    }
                )
            group_entries[group_index]["field_indices"].append(field_index)
            field_group_indices.append(group_index)

        group_shape_counts = tuple(
            _field_n_shape_by_name(entry["name"], cell_rule, field_element_types)
            for entry in group_entries
        )
        shape_counts = tuple(
            group_shape_counts[group_index]
            for group_index in field_group_indices
        )
        offsets = []
        offset = 0
        for n_shape in shape_counts:
            offsets.append(offset)
            offset += n_shape
        groups = []
        group_offsets = [None] * len(group_entries)
        for field_index, group_index in enumerate(field_group_indices):
            if group_offsets[group_index] is None:
                group_offsets[group_index] = offsets[field_index]
        for entry, n_shape, group_offset in zip(group_entries, group_shape_counts, group_offsets):
            groups.append(
                MixedFieldGroup(
                    entry["name"],
                    entry["components"],
                    tuple(entry["field_indices"]),
                    n_shape,
                    group_offset,
                )
            )
        return cls(
            fields,
            tuple(groups),
            tuple(field_group_indices),
            shape_counts,
            tuple(offsets),
            offset,
        )

    @property
    def n_reference_fields(self):
        return len(self.groups)

    def n_shape(self, field_index):
        return self.shape_counts[field_index]

    def offset(self, field_index):
        return self.offsets[field_index]

    def reference_index(self, field_index):
        return self.field_group_indices[field_index]

    def group(self, group_index):
        return self.groups[group_index]

    def group_for_field(self, field_index):
        return self.groups[self.reference_index(field_index)]

    def stream_index(self, field_index, local_shape):
        return self.offsets[field_index] + local_shape

    def n_shape_constant(self, field):
        return "%s_NS" % _residual_parent_field_name(field).upper()

    def n_shape_1d_constant(self, field):
        return "%s_NS1" % _residual_parent_field_name(field).upper()


@dataclass(frozen=True)
class DependencyStreamGroup:
    name: str
    symbol_suffix: str
    pointer_suffix: str
    stride: str
    uses_value: bool
    uses_gradient: bool


# How each planned stream group is spelled in the generated C.  This is the only
# part of stream handling that belongs to emission: which groups exist, and what
# each carries, is decided in plans.streams from the form's dependencies.
_STREAM_GROUP_SYNTAX = {
    "current": ("", "_data", "current_stride"),
    "previous": ("_old", "_old_data", "previous_stride"),
    "direction": ("_direction", "_direction_data", "direction_stride"),
}


def _dependency_stream_groups(dependencies, *, mesh=False):
    return tuple(
        _spell_stream_group(group, mesh=mesh)
        for group in field_stream_groups(dependencies)
    )


def _spell_stream_group(group, *, mesh):
    symbol_suffix, pointer_suffix, stride = _STREAM_GROUP_SYNTAX[group.name]
    return DependencyStreamGroup(
        group.name,
        symbol_suffix,
        pointer_suffix if mesh else "",
        stride,
        group.uses_value,
        group.uses_gradient,
    )


def _dependency_stream_group_by_name(dependencies, name):
    name = str(name)
    for group in _dependency_stream_groups(dependencies):
        if group.name == name:
            return group
    raise ValueError("dependency stream group '%s' is not active" % name)


def _indexed_stream_initializer(name, count):
    return ", ".join("%s[%d]" % (name, i) for i in range(count))


def _indexed_stream_range_initializer(name, begin, count):
    return ", ".join("%s[%d]" % (name, begin + i) for i in range(count))


def _field_stream_initializer(layout, field_index, array_name):
    return ", ".join(
        "%s[%d]" % (array_name, layout.stream_index(field_index, s))
        for s in range(layout.n_shape(field_index))
    )


def _mixed_local_reference_params(cell_rule, n_fields, dim, dependencies, basis_family=None):
    """The reference buffers this kernel declares, spelled from the plan."""
    return [
        "const s_t *const RSTR %s%s"
        % (stream.name, "[%d]" % stream.extent if stream.extent else "")
        for stream in mixed_reference_streams(
            dependencies,
            is_tensor_product_family(basis_family),
            n_fields,
            dim,
        )
    ]


def _mixed_reference_pointer_lines(
    system,
    cell_rule,
    dependencies,
    indent,
    field_element_types=None,
    basis_family=None,
):
    dim = system.dim
    field_element_types = {} if field_element_types is None else field_element_types
    layout = MixedFieldLayout.create(system, cell_rule, field_element_types)
    lines = []
    if is_tensor_product_family(basis_family):
        lines.append(
            "%sconst s_t *const field_shape_1d[NC] = {%s};"
            % (
                indent,
                ", ".join(
                    quadrature_reference_accessor(
                        cell_rule,
                        "%s_shape_1d"
                        % _tensor_reference_prefix(
                            _field_element_type(group.name, cell_rule, field_element_types)
                        ),
                    )
                    for group in layout.groups
                ),
            )
        )
        if dependencies.uses_reference_gradients:
            lines.append(
                "%sconst s_t *const field_grad_1d[NC] = {%s};"
                % (
                    indent,
                    ", ".join(
                        quadrature_reference_accessor(
                            cell_rule,
                            "%s_grad_1d"
                            % _tensor_reference_prefix(
                                _field_element_type(group.name, cell_rule, field_element_types)
                            ),
                        )
                        for group in layout.groups
                    ),
                )
            )
        return lines

    lines.append(
        "%sconst s_t *const field_shape[NC] = {%s};"
        % (
            indent,
            ", ".join(
                quadrature_reference_accessor(
                    cell_rule,
                    "%s_shape"
                    % _simplex_reference_prefix(
                        _field_element_type(group.name, cell_rule, field_element_types)
                    ),
                )
                for group in layout.groups
            ),
        )
    )
    if dependencies.uses_reference_gradients:
        grad_refs = []
        for group in layout.groups:
            for d in range(dim):
                reference_prefix = _simplex_reference_prefix(
                    _field_element_type(group.name, cell_rule, field_element_types)
                )
                grad_refs.append(
                    quadrature_reference_accessor(
                        cell_rule,
                        sfem_simplex_grad_ref_name(
                            "%s_grad_ref" % reference_prefix,
                            d,
                        ),
                    )
                )
        lines.append(
            "%sconst s_t *const fgref[NC * ND] = {%s};"
            % (indent, ", ".join(grad_refs))
        )
    return lines


def _mixed_reference_call_args(cell_rule, dependencies, basis_family=None):
    """The matching call arguments -- same plan, so they cannot disagree.

    The buffers a caller passes through by name, and the quadrature weights it
    reaches through the generated reference-data struct, are the same sequence
    the signature declares.
    """
    return [
        quadrature_reference_accessor(cell_rule, stream.name)
        if stream.from_reference_data
        else stream.name
        for stream in mixed_reference_streams(
            dependencies,
            is_tensor_product_family(basis_family),
            n_fields=0,
            dim=0,
        )
    ]


def _mesh_reference_name(geometry_mode, name):
    return "%s_%s" % (geometry_mode, name)


def _mixed_mesh_dependency_params(layout, dependencies):
    params = []
    for group in _dependency_stream_groups(dependencies, mesh=True):
        params.append("const ptrdiff_t %s" % group.stride)
        for field_group in layout.groups:
            if field_group.components == 1:
                params.append(
                    "const s_t *const RSTR %s%s"
                    % (field_group.name, group.pointer_suffix)
                )
            else:
                params.append(
                    "const s_t *const RSTR %s%s[%d]"
                    % (field_group.name, group.pointer_suffix, field_group.components)
                )
    return params


def _mixed_mesh_dependency_call_args(layout, dependencies):
    args = []
    for group in _dependency_stream_groups(dependencies, mesh=True):
        args.append(group.stride)
        args.extend(
            "%s%s" % (field_group.name, group.pointer_suffix)
            for field_group in layout.groups
        )
    return args


def _mixed_mesh_field_pointer(field, group):
    name = _residual_parent_field_name(field)
    if int(getattr(field, "components", 1)) == 1:
        return "%s%s" % (name, group.pointer_suffix)
    return "%s%s[%d]" % (name, group.pointer_suffix, int(getattr(field, "component", 0)))


def _mixed_mesh_output_pointer(field):
    name = _residual_parent_field_name(field)
    if int(getattr(field, "components", 1)) == 1:
        return "%s_out" % name
    return "%s_out[%d]" % (name, int(getattr(field, "component", 0)))






def _mixed_field_element_alias_lines(
    layout,
    cell_rule,
    field_element_types,
    basis_family,
    indent,
):
    shape_orders = _mixed_field_shape_orders(
        layout,
        cell_rule,
        field_element_types,
        basis_family,
    )
    lines = []
    arrays = []
    for field_index, shape_order in enumerate(shape_orders):
        if _identity_order(shape_order):
            arrays.append("elements")
            continue
        array_name = "field_%d_elements" % field_index
        lines.append(
            "%sconst idx_t *const RSTR %s[%d] = {%s};"
            % (
                indent,
                array_name,
                layout.n_shape(field_index),
                ", ".join("elements[%d]" % shape for shape in shape_order),
            )
        )
        arrays.append(array_name)
    return lines, tuple(arrays)


def _mixed_block_stream_pointer_lines(
    layout,
    dependencies,
    indent,
    cell_rule,
    field_element_types,
    basis_family,
    force_contiguous=False,
):
    if force_contiguous:
        args = {
            group.name: _BLOCK_FMT % group.name
            for group in _dependency_stream_groups(dependencies)
        }
        args["output"] = "boutput"
        return [], args

    field_stream_order = _mixed_tensor_product_field_stream_order(
        layout,
        cell_rule,
        field_element_types,
        basis_family,
    )
    lines = []
    args = {}
    for group in _dependency_stream_groups(dependencies):
        group_lines, group_arg = _block_stream_argument(
            "const s_t *",
            "b%s_streams" % group.name,
            _BLOCK_FMT % group.name,
            layout.total_streams,
            field_stream_order,
            indent,
            mutable=False,
        )
        lines.extend(group_lines)
        args[group.name] = group_arg
    output_lines, output_arg = _block_stream_argument(
        "s_t *",
        "boutput_streams",
        "boutput",
        layout.total_streams,
        field_stream_order,
        indent,
        mutable=True,
    )
    lines.extend(output_lines)
    args["output"] = output_arg
    return lines, args


def _single_field_block_stream_arguments(
    dependencies,
    n_streams,
    field_stream_order,
    indent,
    force_contiguous=False,
):
    if force_contiguous:
        args = {
            group.name: _BLOCK_FMT % group.name
            for group in _dependency_stream_groups(dependencies)
        }
        args["output"] = "boutput"
        return [], args

    lines = []
    args = {}
    for group in _dependency_stream_groups(dependencies):
        group_lines, group_arg = _block_stream_argument(
            "const s_t *",
            "b%s_streams" % group.name,
            _BLOCK_FMT % group.name,
            n_streams,
            field_stream_order,
            indent,
            mutable=False,
        )
        lines.extend(group_lines)
        args[group.name] = group_arg
    output_lines, output_arg = _block_stream_argument(
        "s_t *",
        "boutput_streams",
        "boutput",
        n_streams,
        field_stream_order,
        indent,
        mutable=True,
    )
    lines.extend(output_lines)
    args["output"] = output_arg
    return lines, args


def _mixed_field_gather_lines(system, layout, dependencies, indent, field_element_arrays=None):
    lines = []
    dependency_groups = tuple(_dependency_stream_groups(dependencies, mesh=True))
    if field_element_arrays is None:
        field_element_arrays = tuple("elements" for _ in system.fields)
    for field_index, field in enumerate(system.fields):
        n_shape = layout.n_shape(field_index)
        offset = layout.offset(field_index)
        field_lines = []
        for group in dependency_groups:
            field_lines.append(
                ("%s" + _BLOCK + '%s[stream]' + _wi() + ' = %s[node * %s];')
                % (
                    indent + "    ",
                    group.name,
                    _mixed_mesh_field_pointer(field, group),
                    group.stride,
                )
            )
        if not field_lines:
            continue
        lines.extend(
            _mesh_block_gather_loop_lines(
                indent,
                MeshBlockGatherLoop(
                    shape_var="local_shape",
                    shape_count=str(n_shape),
                    element_array=field_element_arrays[field_index],
                    setup_lines=(
                        "%s  const int stream = %d + local_shape;" % (indent, offset),
                    ),
                    lane_indent="%s  " % indent,
                ),
                field_lines,
            )
        )
    return lines


def _mixed_field_atomic_scatter_lines(system, layout, indent, field_element_arrays=None):
    lines = []
    if field_element_arrays is None:
        field_element_arrays = tuple("elements" for _ in system.fields)
    for field_index, field in enumerate(system.fields):
        n_shape = layout.n_shape(field_index)
        offset = layout.offset(field_index)
        lines.extend(
            [
                "%s{" % indent,
                "%s  s_t *const RSTR out = %s;"
                % (indent, _mixed_mesh_output_pointer(field)),
                *_mesh_block_scatter_loop_lines(
                    "%s  " % indent,
                    MeshBlockScatterLoop(
                        shape_var="local_shape",
                        shape_count=str(n_shape),
                        element_array=field_element_arrays[field_index],
                        setup_lines=(
                            "%s    const int stream = %d + local_shape;"
                            % (indent, offset),
                        ),
                        scatter_indent="%s    " % indent,
                    ),
                    (
                "out[element_shape[%s] * out_stride]" % _scatter_element(),
                "boutput[stream]%s" % _scatter_slot(),
            ),
                ),
                "%s}" % indent,
            ]
        )
    return lines








def _is_zero(expression):
    expression = sp.sympify(expression)
    return expression == 0 or expression.is_zero is True




def generate_coupled_residual_sfem_files(
    system,
    *,
    prefix,
    emission_plan,
    residual_coeffs=None,
    action_coeffs=None,
    local_prefix=None,
    local_name=None,
    operator_prefix=None,
    operator_name=None,
    reference_data_plan=None,
    diagnostics_plan=None,
    matrix_format_plan=None,
    unit_name="",
    mixes_energy_and_residual=False,
):
    if not isinstance(system, ResidualEmissionModel):
        raise TypeError(
            "residual emission takes a ResidualEmissionModel built from a lowered "
            "FormCollection, not a %s" % type(system).__name__
        )
    if emission_plan is None:
        raise ValueError("residual code generation requires an ElementEmissionPlan")
    element_type = emission_plan.element_type
    specialization = emission_plan.isoparametric_specialization
    affine_specialization = emission_plan.affine_specialization
    if system.dim != specialization.dim:
        raise ValueError("residual system dimension does not match element dimension")
    if affine_specialization.dim != specialization.dim:
        raise ValueError("affine and isoparametric residual specializations must have the same dimension")
    if affine_specialization.n_shape != specialization.n_shape:
        raise ValueError("affine and isoparametric residual specializations must have the same shape count")
    if residual_coeffs is None:
        residual_coeffs = coupled_residual_weak_coefficients(system, False)
    if action_coeffs is None:
        action_coeffs = coupled_residual_weak_coefficients(system, True)
    _assert_geometry_plans_agree(emission_plan)
    family = emission_plan.basis_family
    geometry_family = emission_plan.geometry_family
    # Which files exist and what they are called is a structural decision, so
    # both names come from the plan rather than being rebuilt here.
    local_kernel = local_kernel_plan_for(prefix, system.dim, family)
    mesh_kernel = mesh_kernel_plan_for_element(prefix, element_type)
    local_prefix = local_kernel.name if local_prefix is None else str(local_prefix)
    element_prefix = mesh_kernel.name if operator_prefix is None else str(operator_prefix)
    validate_reference_data_plan(
        reference_data_plan,
        element_prefix,
        affine_specialization.quadrature_rule,
        specialization.quadrature_rule,
        family,
    )
    expected_diagnostics = [
        "%s_residual_esoa" % element_prefix,
    ]
    expected_diagnostics.extend(
        "%s_%s" % (element_prefix, jacobian_block_plan(block).name)
        for block in published_jacobian_blocks(
            system,
            residual_codegen_dependencies(
                system,
                action_coeffs,
                system.jacobian_action_dependencies(),
            ),
        )
    )
    expected_diagnostics.append("%s_jacobian_action_esoa" % element_prefix)
    validate_diagnostics_plan_names(diagnostics_plan, expected_diagnostics)
    local_name = local_kernel.header if local_name is None else str(local_name)
    operator_name = mesh_kernel.source if operator_name is None else str(operator_name)
    # Whether there is an element-local kernel to put in a header at all.  A
    # unit that publishes no form and assembles no matrix has none, and an
    # empty header is not the answer: the backend contract checks the header it
    # is handed is a real templated kernel.
    published_here = _published_forms(
        {
            "residual": residual_codegen_dependencies(
                system, residual_coeffs, system.residual_dependencies()
            ),
            "jacobian_action": residual_codegen_dependencies(
                system, action_coeffs, system.jacobian_action_dependencies()
            ),
        },
        unit_name,
        mixes_energy_and_residual,
    )
    local_files = published_local_kernel_files(published_here, unit_name)
    operator_files = published_mesh_operator_files(
        published_here,
        published_patch_merit_kernels(
            specialization.quadrature_rule,
            unit_name,
            has_parallel_region=_target().parallel_region_pragma() is not None,
        ),
    )
    local_source = _local_header(
        system,
        local_prefix,
        specialization,
        residual_coeffs,
        action_coeffs,
        basis_family=family,
        matrix_format_plan=matrix_format_plan,
        matrix_block=_ElementMatrixBlock(
            *_compatible_matrix_field_indices_from_prefix(prefix, system, element_type)
        ),
        unit_name=unit_name,
        mixes_energy_and_residual=mixes_energy_and_residual,
    )
    operator_source = _operator_source(
        system,
        element_prefix,
        local_prefix,
        specialization,
        affine_specialization,
        local_name,
        residual_coeffs,
        action_coeffs,
        basis_family=family,
        geometry_family=geometry_family,
        matrix_format_plan=matrix_format_plan,
        emit_diagnostics=diagnostics_plan is not None,
        unit_name=unit_name,
        mixes_energy_and_residual=mixes_energy_and_residual,
        local_files=local_files,
    )
    diagnostics_name = _header("kernel_diagnostics")
    # A unit with neither a local kernel nor a mesh operator publishes nothing
    # for this element, so it contributes no files at all -- not even the shared
    # headers, which every other unit brings anyway.  Returning them alone would
    # leave the backend inspecting a translation unit that does not exist.
    if not local_files and not operator_files:
        return ()
    return (
        GeneratedKernelFile(_header("kernel_math"), _math_header_source()),
        GeneratedKernelFile(
            _header("tensor_product_kernels"),
            tensor_product_kernels_header_source_for(_target()),
        ),
        GeneratedKernelFile(
            _header("geometry_kernels"),
            geometry_kernels_header_source_for(_target()),
        ),
        GeneratedKernelFile(
            diagnostics_name,
            _diagnostics_header_source(),
        ),
        *_packed_thread_scratch_files(),
        *(
            GeneratedKernelFile(local_name, local_source)
            for _local in local_files
        ),
        *(
            GeneratedKernelFile(operator_name, operator_source)
            for _operator in operator_files
        ),
    ) + _reference_header_files(
        (affine_specialization.quadrature_rule, specialization.quadrature_rule),
        sfem_mesh_reference_data,
    )




def generate_mixed_residual_sfem_files(
    system,
    *,
    prefix,
    compatible_element,
    emission_plan,
    residual_coeffs=None,
    action_coeffs=None,
    field_element_types=None,
    local_prefix=None,
    local_name=None,
    operator_prefix=None,
    operator_name=None,
    reference_data_plan=None,
    diagnostics_plan=None,
):
    if not isinstance(system, ResidualEmissionModel):
        raise TypeError(
            "mixed residual emission takes a ResidualEmissionModel built from a "
            "lowered FormCollection, not a %s" % type(system).__name__
        )
    if emission_plan is None:
        raise ValueError("mixed residual code generation requires an ElementEmissionPlan")
    cell_specialization = emission_plan.isoparametric_specialization
    affine_specialization = emission_plan.affine_specialization
    if system.dim != cell_specialization.dim:
        raise ValueError("residual system dimension does not match element dimension")
    field_element_types = dict(field_element_types or ())
    missing_fields = tuple(
        field_name
        for field_name in dict.fromkeys(
            _residual_parent_field_name(field) for field in system.fields
        )
        if field_name not in field_element_types
    )
    if missing_fields:
        raise ValueError(
            "mixed residual code generation requires element types for field(s): %s"
            % ", ".join(missing_fields)
        )
    if residual_coeffs is None:
        residual_coeffs = coupled_residual_weak_coefficients(system, False)
    if action_coeffs is None:
        action_coeffs = coupled_residual_weak_coefficients(system, True)
    _assert_geometry_plans_agree(emission_plan)
    family = emission_plan.basis_family
    geometry_family = emission_plan.geometry_family
    validate_reference_data_plan(
        reference_data_plan,
        prefix,
        affine_specialization.quadrature_rule,
        cell_specialization.quadrature_rule,
        family,
    )
    # As in the coupled path, the names come from the plan.  The mixed path adds
    # a "_mixed" suffix and labels the operator with the compatible element pair;
    # it deliberately does not apply the coupled path's idempotence rule, because
    # a Taylor-Hood label is never already present in the prefix.
    local_kernel = local_kernel_plan_for(prefix, system.dim, family, suffix="_mixed")
    mesh_kernel = MeshKernelPlan(prefix=prefix, element_label=compatible_element.name)
    local_prefix = local_kernel.name if local_prefix is None else str(local_prefix)
    element_prefix = mesh_kernel.name if operator_prefix is None else str(operator_prefix)
    validate_diagnostics_plan_names(
        diagnostics_plan,
        (
            "%s_residual_esoa" % element_prefix,
            "%s_jacobian_action_esoa" % element_prefix,
        ),
    )
    local_name = local_kernel.header if local_name is None else str(local_name)
    operator_name = mesh_kernel.source if operator_name is None else str(operator_name)
    local_source = _mixed_local_header(
        system,
        local_prefix,
        cell_specialization,
        field_element_types,
        residual_coeffs,
        action_coeffs,
        basis_family=family,
    )
    operator_source = _mixed_operator_source(
        system,
        prefix,
        local_prefix,
        local_name,
        cell_specialization,
        compatible_element,
        field_element_types,
        residual_coeffs,
        action_coeffs,
        basis_family=family,
        geometry_family=geometry_family,
    )
    return (
        GeneratedKernelFile(_header("kernel_math"), _math_header_source()),
        GeneratedKernelFile(
            _header("tensor_product_kernels"),
            tensor_product_kernels_header_source_for(_target()),
        ),
        GeneratedKernelFile(
            _header("geometry_kernels"),
            geometry_kernels_header_source_for(_target()),
        ),
        GeneratedKernelFile(
            _header("kernel_diagnostics"),
            _diagnostics_header_source(),
        ),
        *_packed_thread_scratch_files(),
        GeneratedKernelFile(local_name, local_source),
        GeneratedKernelFile(operator_name, operator_source),
    ) + _reference_header_files(
        # `_mixed_operator_source` prints both geometry modes from the cell rule,
        # so the cell rule is the only one whose tables this source reads.
        (cell_specialization.quadrature_rule,),
        lambda rule: _mixed_reference_data(rule, system, field_element_types, family),
    )


@dataclass(frozen=True)
class _ElementMatrixBlock:
    """Which fields this matrix has rows and columns for, and where they land.

    A coupled system publishes one matrix per Jacobian block as well as the
    whole square, and a block is not a smaller version of the square: its rows
    are one field's, its columns another's, and its stride is its own.  Stating
    that once here is what lets the three assembly shapes write their entries
    without any of them knowing whether it is assembling a block or everything.
    """

    row_fields: tuple
    column_fields: tuple

    @property
    def columns(self):
        """The matrix's row stride, in shape functions."""
        return "%d * NS" % len(self.column_fields)

    @property
    def entries(self):
        return "%d * NS * %s" % (len(self.row_fields), self.columns)

    def entry(self, row_field, column_field, test, trial):
        """Where the `(test, trial)` entry of one field pair lives."""
        return "element_matrix[(%d * NS + %s) * %s + %d * NS + %s]" % (
            self.row_fields.index(row_field),
            test,
            self.columns,
            self.column_fields.index(column_field),
            trial,
        )

    def row(self, row_field, test):
        """The matrix row one test degree of freedom writes."""
        return "(%d * NS + %s) * %s" % (
            self.row_fields.index(row_field), test, self.columns
        )

    def column(self, column_field, trial):
        """The matrix column one trial degree of freedom fills."""
        return "%d * NS + %s" % (self.column_fields.index(column_field), trial)


def _whole_square_block(system, n_shape):
    """The block a matrix over every field is: all of them, both ways."""
    fields = tuple(range(len(system.fields)))
    return _ElementMatrixBlock(row_fields=fields, column_fields=fields)


@dataclass(frozen=True)
class _ElementMatrixKernel:
    """One element-matrix kernel of a local header.

    Asked for by both the header that defines it and the operator source that
    calls it, so the two cannot disagree about whether there is one, what it is
    called, or which shape it was built in.
    """

    name: str
    strategy: EvaluationStrategy
    specialization: object
    block: _ElementMatrixBlock
    reference_gradients: tuple = ()


def _element_matrix_kernels(
    system,
    local_prefix,
    specialization,
    action_coeffs,
    action_dependencies,
    matrix_format_plan,
    block,
    basis_family=None,
    mixed=False,
):
    """Every element-matrix kernel this local header defines, by strategy.

    A simplex header serves more than one element -- TET4 and TET10 share one --
    and they do not assemble the same way, so it can define more than one.

    The closed-form kernel is the constant-P1 specialisation of the header, the
    same specialisation the apply already has and reached the same way, so a
    TET4 and a TET10 run both name the TET4 kernel and the file comes out
    identical for either.  The quadrature kernel is generic: its trial and test
    shapes are run-time loops over `NS` and its points a loop over `NQ`, both
    template parameters, so one body serves every simplex of its dimension.

    Which of them a given *operator* calls is a second question, answered at the
    call site by `plans.evaluation_strategy` of its own element.  Whether either
    exists at all is `plans.direct_assembly`'s answer, asked once and read here.
    This spells the kernels; it does not decide them.
    """
    if mixed:
        return {}
    shared = dict(
        tensor_product=is_tensor_product_family(basis_family),
        matrix_formats=published_matrix_formats(matrix_format_plan),
        coefficients=action_coeffs,
        dependencies=action_dependencies,
        field_names=tuple(field.name for field in system.fields),
        dim=system.dim,
    )
    kernels = {}

    # Asked and read, not guarded.  The constant-P1 specialisation may not
    # exist, and every step below answers for a missing one rather than making
    # the same decision a second time: no rule means no reference gradients, and
    # no reference gradients is the first thing the plan's test refuses.
    closed_form_prefix, closed_form_specialization = (
        _constant_p1_affine_specialized_local(local_prefix, specialization)
        or (None, None)
    )
    closed_form_rule = getattr(closed_form_specialization, "quadrature_rule", None)
    reference_gradients = constant_p1_simplex_reference_gradients(closed_form_rule)
    closed_form_admitted = closed_form_assembly_admits(
        element_type=getattr(closed_form_rule, "element_type", None),
        reference_gradients=reference_gradients,
        n_entries=len(block.row_fields)
        * len(block.column_fields)
        * int(getattr(closed_form_rule, "n_shape", 0)) ** 2,
        **shared
    )
    if closed_form_admitted:
        kernels[EvaluationStrategy.EXPANDED] = _ElementMatrixKernel(
            name="%s_hessian_block" % closed_form_prefix,
            strategy=EvaluationStrategy.EXPANDED,
            specialization=closed_form_specialization,
            block=block,
            reference_gradients=reference_gradients,
        )

    for strategy, admits in (
        (EvaluationStrategy.QUADRATURE, quadrature_assembly_admits),
        (EvaluationStrategy.SUM_FACTORIZED, sum_factorized_assembly_admits),
    ):
        # A header is one family, so at most one of these answers yes; both are
        # asked because which one it is belongs to the plan.
        if admits(**shared):
            kernels[strategy] = _ElementMatrixKernel(
                name="%s_hessian_block" % local_prefix,
                strategy=strategy,
                specialization=specialization,
                block=block,
            )
    return kernels


def _element_matrix_functions(*arguments, **keywords):
    """The element-matrix kernels, emitted for a work item of one element.

    The same binding the assembly mesh loop is emitted under, for the same
    reason and so that the two agree by construction: a kernel declared with a
    width and called without one does not compile, which is how the pair was
    found.
    """
    with use_target(_target().holding_one_element()):
        return _holding_one_element_matrix_functions(*arguments, **keywords)


def _holding_one_element_matrix_functions(
    system,
    local_prefix,
    specialization,
    action_coeffs,
    action_dependencies,
    matrix_format_plan,
    block,
    basis_family=None,
    mixed=False,
):
    """The lines defining them, in a fixed order, or none if there are none."""
    kernels = _element_matrix_kernels(
        system,
        local_prefix,
        specialization,
        action_coeffs,
        action_dependencies,
        matrix_format_plan,
        block,
        basis_family=basis_family,
        mixed=mixed,
    )
    lines = []
    for strategy in (
        EvaluationStrategy.EXPANDED,
        EvaluationStrategy.QUADRATURE,
        EvaluationStrategy.SUM_FACTORIZED,
    ):
        kernel = kernels.get(strategy)
        if kernel is None:
            continue
        lines.append("")
        lines.extend(
            _element_matrix_function(
                system,
                kernel,
                action_coeffs,
                action_dependencies,
            )
        )
    return lines


def _local_header(
    system,
    local_prefix,
    specialization,
    residual_coeffs,
    action_coeffs,
    basis_family=None,
    field_element_types=None,
    matrix_format_plan=None,
    matrix_block=None,
    unit_name="",
    mixes_energy_and_residual=False,
):
    """The element-local header for one kernel.

    One generator serves both the equal-order and the mixed-order paths.  They
    differ in exactly two ways, and both are parameters rather than a second
    copy of the file:

      * a mixed-order kernel emits its local functions through
        ``_mixed_local_function``, which takes the per-field element types,
        because its fields do not share a shape count;

      * the constant-P1 affine specialisation applies only to the equal-order
        path.  It is a specialisation of a uniform simplex kernel and has no
        mixed-order counterpart.

    Everything else -- the include guard, the dependency pruning, the four
    residual and action functions in their block and contiguous forms, the
    namespace scaffolding -- was duplicated line for line.
    """
    mixed = field_element_types is not None

    def emit_local(name, spec, coeffs, dependencies, specialized=False, **kwargs):
        if mixed:
            return _mixed_local_function(
                system,
                name,
                spec,
                field_element_types,
                coeffs,
                dependencies=dependencies,
                basis_family=basis_family,
                **kwargs
            )
        return _local_function(
            system,
            name,
            spec,
            coeffs,
            dependencies=dependencies,
            local_prefix=local_prefix,
            basis_family=basis_family,
            allow_simplex_gradient_metric=specialized,
            constant_p1_gradient_expansion=specialized,
            **kwargs
        )

    rule = specialization.quadrature_rule
    residual_dependencies = residual_codegen_dependencies(
        system,
        residual_coeffs,
        system.residual_dependencies(),
    )
    action_dependencies = residual_codegen_dependencies(
        system,
        action_coeffs,
        system.jacobian_action_dependencies(),
    )
    guard = ("%s_LOCAL_HPP" % local_prefix).upper()
    lines = [
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        "#include <math.h>",
        *sfem_scalar_type_prelude(),
        '#include "%s"' % _header("kernel_math"),
        '#include "%s"' % _header("tensor_product_kernels"),
        "",
        *_inline_definition_lines(),
        *restrict_prelude(""),
        *sfem_scalar_type_fallback(),
        "",
        "namespace sfem {",
        "namespace codegen {",
        "",
    ]
    # A form that contracts nothing has no block: see
    # `plans.dependencies.publishes_kernel`.  `_published_forms` is what the
    # operator source walks, and the header agrees with it by construction.
    published = _published_forms(
        {"residual": residual_dependencies, "jacobian_action": action_dependencies},
        unit_name,
        mixes_energy_and_residual,
    )
    for _residual in [form for form in published if form == "residual"]:
        lines.extend(
            emit_local(
                "%s_residual_block" % local_prefix,
                specialization,
                residual_coeffs,
                dependencies=residual_dependencies,
                specialized=False,
            )
        )
        lines.append("")
        lines.extend(
            emit_local(
                "%s_residual_block_contiguous" % local_prefix,
                specialization,
                residual_coeffs,
                dependencies=residual_dependencies,
                specialized=False,
                stream_layout="contiguous",
            )
        )
        lines.append("")
    specialized = (
        None if mixed else _constant_p1_affine_specialized_local(
            local_prefix,
            specialization,
        )
    )
    specialized_prefix = specialized[0] if specialized is not None else None
    specialized_specialization = specialized[1] if specialized is not None else None
    for _specialized_residual in [
        prefix_ for prefix_ in ([specialized_prefix] if specialized_prefix else [])
        for form in published if form == "residual"
    ]:
        lines.extend(
            emit_local(
                "%s_residual_block" % specialized_prefix,
                specialized_specialization,
                residual_coeffs,
                dependencies=residual_dependencies,
                specialized=True,
            )
        )
        lines.append("")
        lines.extend(
            emit_local(
                "%s_residual_block_contiguous" % specialized_prefix,
                specialized_specialization,
                residual_coeffs,
                dependencies=residual_dependencies,
                specialized=True,
                stream_layout="contiguous",
            )
        )
        lines.append("")
    for _action in [form for form in published if form == "jacobian_action"]:
        lines.extend(
            emit_local(
                "%s_jacobian_action_block" % local_prefix,
                specialization,
                action_coeffs,
                dependencies=action_dependencies,
                specialized=False,
            )
        )
        lines.append("")
        lines.extend(
            emit_local(
                "%s_jacobian_action_block_contiguous" % local_prefix,
                specialization,
                action_coeffs,
                dependencies=action_dependencies,
                specialized=False,
                stream_layout="contiguous",
            )
        )
    for _specialized_action in [
        prefix_ for prefix_ in ([specialized_prefix] if specialized_prefix else [])
        for form in published if form == "jacobian_action"
    ]:
        lines.append("")
        lines.extend(
            emit_local(
                "%s_jacobian_action_block" % specialized_prefix,
                specialized_specialization,
                action_coeffs,
                dependencies=action_dependencies,
                specialized=True,
            )
        )
        lines.append("")
        lines.extend(
            emit_local(
                "%s_jacobian_action_block_contiguous" % specialized_prefix,
                specialized_specialization,
                action_coeffs,
                dependencies=action_dependencies,
                specialized=True,
                stream_layout="contiguous",
            )
        )
    lines.extend(
        _element_matrix_functions(
            system,
            local_prefix,
            specialization,
            action_coeffs,
            action_dependencies,
            matrix_format_plan,
            matrix_block or _whole_square_block(system, rule.n_shape),
            basis_family=basis_family,
            mixed=mixed,
        )
    )
    lines.extend(
        ["", "} // namespace codegen", "} // namespace sfem", "", "#endif", ""]
    )
    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _constant_p1_affine_specialized_local(local_prefix, specialization):
    """The constant-P1 specialisation, for the element that *is* one.

    A higher-order simplex used to get one synthesised for it: generating TET10
    also published a `_tet4_` kernel into the shared simplex header, built from
    `sfem_soa_element_specialization("TET4")` -- TET4's *default* rule, not the
    rule this material uses for TET4.

    The companion is not dead code -- the shared header has to come out identical
    from every element that writes it, so a higher-order simplex must publish the
    family's P1 kernel too.  What was wrong is the rule it used: a material whose
    TET4 integration case is richer than the default -- `two_phase_flow`, at six
    points -- had TET4 publish the quadrature shape while TET10 published the
    closed-form shape under one name, and the merge refused it with `conflicting
    generated source for d3/two_phase_flow_d3_simplex_local.hpp`.  Materials
    whose TET4 rule happens to be the default agreed by coincidence, which is why
    it took adding TET10 to `two_phase_flow` to find this.

    `specialization.companion` is what fixes it: the same integration case, at
    the P1 element's order for it.
    """
    rule = specialization.quadrature_rule
    specialized_prefix = _constant_p1_affine_specialized_local_prefix(
        local_prefix,
        rule,
    )
    if specialized_prefix is not None:
        return specialized_prefix, specialization

    if rule is None or not str(local_prefix).endswith("_simplex"):
        return None

    element_type = _SIMPLEX_P1_ELEMENT.get(int(getattr(rule, "dim", 0)))
    if element_type is None:
        return None

    p1_specialization = specialization.companion(element_type)
    p1_prefix = _constant_p1_affine_specialized_local_prefix(
        local_prefix,
        p1_specialization.quadrature_rule,
    )
    if p1_prefix is None:
        return None
    return p1_prefix, p1_specialization


#: The constant-P1 member of the simplex family, per spatial dimension.
_SIMPLEX_P1_ELEMENT = {2: "TRI3", 3: "TET4"}


def _constant_p1_affine_specialized_local_prefix(local_prefix, rule):
    if rule is None:
        return None
    if constant_p1_simplex_reference_gradients(rule) is None:
        return None
    element_type = str(getattr(rule, "element_type", "")).lower()
    if element_type not in ("tri3", "tet4"):
        return None
    return "%s_%s" % (local_prefix, element_type)


def _mixed_local_header(
    system,
    local_prefix,
    specialization,
    field_element_types,
    residual_coeffs,
    action_coeffs,
    basis_family=None,
):
    """The mixed-order element-local header.

    A configuration of ``_local_header``, not a second implementation: the two
    were duplicated line for line apart from which local-function generator they
    call and the equal-order-only constant-P1 specialisation.
    """
    return _local_header(
        system,
        local_prefix,
        specialization,
        residual_coeffs,
        action_coeffs,
        basis_family=basis_family,
        field_element_types=field_element_types,
    )


def _mixed_local_function(
    system,
    function_name,
    specialization,
    field_element_types,
    coefficients,
    dependencies,
    basis_family=None,
    stream_layout="pointer",
):
    rule = specialization.quadrature_rule
    dim = system.dim
    layout = MixedFieldLayout.create(system, rule, field_element_types)
    params = list(_local_kernel_count_params(False)) + [
        "const s_t *const RSTR determinant",
    ]
    params.extend(
        "const s_t *const RSTR %s[%d]"
        % (quantity.name, quantity.components)
        for quantity in local_geometry_quantities(dependencies, dim)
        if quantity.is_indexed
    )
    params.extend(_mixed_local_reference_params(rule, layout.n_reference_fields, dim, dependencies, basis_family))
    params.extend(
        _mixed_stream_declaration(role.name, layout.total_streams, stream_layout)
        for role in live_field_roles(dependencies)
    )
    params.extend(
        "const s_t %s" % parameter for parameter in dependencies.parameters
    )
    params.append(
        _mixed_stream_declaration(
            "output", layout.total_streams, stream_layout, mutable=True
        )
    )
    template_params = [
        "typename s_t",
        "int NQ",
        "int CELL_NS",
        *_wi_parameters(),
    ]
    lines = [
        "template <%s>" % ", ".join(template_params),
        "%s void %s(" % (_function_qualifier(), function_name),
    ]
    for index, param in enumerate(params):
        lines.append("    %s%s" % (param, "," if index + 1 < len(params) else ""))
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NC", layout.n_reference_fields, indent="  "),
            kernel_constant("N_FIELD_STREAMS", layout.total_streams, indent="  "),
        ]
    )
    lines.extend(
        kernel_constant("%s_NS" % group.name.upper(), group.shape_count)
        for group in layout.groups
    )
    if is_tensor_product_family(basis_family):
        lines.extend(
            _mixed_tensor_local_body(
                system,
                layout,
                coefficients,
                dependencies,
                stream_layout=stream_layout,
            )
        )
    else:
        lines.extend(
            _mixed_simplex_local_body(
                system,
                layout,
                coefficients,
                dependencies,
                stream_layout=stream_layout,
            )
        )
    lines.append("}")
    return lines


def _mixed_simplex_local_body(system, layout, coefficients, dependencies,
                              stream_layout="pointer"):
    dim = system.dim
    lines = [
        "  for (int q = 0; q < NQ; ++q) {",
        *_work_item_loop_lines("    "),
        "      const ptrdiff_t goff = %s;" % _offset("q", "geometry_stride"),
        "      const s_t det = determinant[goff];",
    ]
    lines.extend(
        "      const s_t adj%d = adjugate[%d][goff];" % (i, i)
        for i in _adjugate_components(dependencies, dim)
    )
    lines.extend(
        _mixed_local_field_evaluation_lines(
            system,
            layout,
            dependencies,
            "      ",
            unroll=True,
            stream_layout=stream_layout,
        )
    )
    lines.extend(
        _coefficient_evaluation_lines(
            system,
            coefficients,
            "      ",
            "q_weight[q]",
            dependencies,
        )
    )
    for row, field in enumerate(system.fields):
        offset = layout.offset(row)
        n_shape_name = layout.n_shape_constant(field)
        reference_index = layout.reference_index(row)
        for test in range(layout.n_shape(row)):
            # One declaration per live coefficient, in the order the plan lists
            # them.  The value and the gradient were an `if` and a `continue`
            # saying, twice, what the sequence says once.
            lines.extend(
                _MIXED_TEST_DECLARATION[kind](
                    axis, field.name, test, reference_index, n_shape_name, dim
                )
                for kind, axis, _name in live_test_coefficients(
                    dependencies, row, dim
                )
            )
            terms = [
                "%s * %s"
                % (name, _MIXED_TEST_FACTOR[kind](axis, field.name, test))
                for kind, axis, name in live_test_coefficients(dependencies, row, dim)
            ]
            if terms:
                lines.append(
                    ('      output[%d]' + _stream_slot(stream_layout)
                     + ' += q_weight[q] * det * (%s);')
                    % (offset + test, " + ".join(terms))
                )
    lines.extend(["    }", "  }"])
    return lines


def _mixed_tensor_local_body(system, layout, coefficients, dependencies, stream_layout="pointer"):
    dim = system.dim
    groups = _dependency_stream_groups(dependencies)
    # One predicate, not two.  uses_determinant already contains uses_adjugate,
    # so "uses_determinant or uses_adjugate" restated it rather than widening
    # it; the offset and the determinant are needed under exactly the same
    # condition.  plans.geometry_quantities owns the derivation now, which is
    # what made the redundancy visible.
    uses_determinant = uses_geometry_offset = uses_geometry_values(dependencies)

    lines = [
        kernel_constant("NQ1", "integer_root(NQ, ND)", indent="  "),
        "  static_assert(ipow(NQ1, ND) == NQ, \"NQ must be tensor-product compatible\");",
    ]
    if uses_determinant:
        lines.append(discard_unused("determinant"))
    for group in layout.groups:
        shape_name = "%s_NS" % group.name.upper()
        shape_1d_name = "%s_NS1" % group.name.upper()
        lines.extend(
            [
                kernel_constant(shape_1d_name, "integer_root(%s, ND)" % shape_name),
                "  static_assert(ipow(%s, ND) == %s, \"%s must be tensor-product compatible\");"
                % (shape_1d_name, shape_name, shape_name),
            ]
        )
    if not dependencies.uses_test_coefficients:
        return lines
    # One fact -- whether the streams arrive contiguous -- decided once and
    # spelled into four helper names, rather than asked four times.
    contiguous_suffix = _STREAM_HELPER_SUFFIX[field_stream_layout(stream_layout)]
    # The scalar suffix goes outside the contiguous one -- the rendered name is
    # `tensor_evaluate_contiguous_scalar` -- so the target's choice wraps the
    # stream layout's rather than competing with it.
    tensor_evaluate_name = _micro_kernel("tensor_evaluate" + contiguous_suffix)
    tensor_evaluate_value_name = _micro_kernel(
        "tensor_evaluate_value" + contiguous_suffix
    )

    for field_index, field in enumerate(system.fields):
        reference_index = layout.reference_index(field_index)
        shape_name = layout.n_shape_constant(field)
        for group in groups:
            # Per field: a sum-factorised sweep for a gradient the block never
            # reads is the most expensive form this waste takes.
            read = field_stream_usage(dependencies, field, group.name)
            if not read.is_read:
                continue
            if read.uses_value or read.uses_gradient:
                lines.append(
                    "  s_t %s_%s_value[%s];"
                    % (group.name, field.name, _width_product("NQ"))
                )
            if read.uses_gradient:
                lines.append(
                    "  s_t %s_%s_grad_ref[%s];"
                    % (group.name, field.name, _width_product("NQ", "ND"))
                )
            stream_arg, declaration = _FIELD_STREAM_ARGUMENT[
                field_stream_layout(stream_layout)
            ](layout, field_index, field, group, shape_name)
            lines.extend(declaration)
            if read.uses_gradient:
                lines.extend(
                    [
                        "  %s%s("
                        % (
                            tensor_evaluate_name,
                            _micro_kernel_template("ND", 1, shape=shape_name),
                        ),
                        "      %sfield_shape_1d[%d], field_grad_1d[%d], %s, %s_%s_value, %s_%s_grad_ref);"
                        % (
                            _micro_kernel_count(),
                            reference_index,
                            reference_index,
                            stream_arg,
                            group.name,
                            field.name,
                            group.name,
                            field.name,
                        ),
                    ]
                )
            elif read.uses_value:
                lines.extend(
                    [
                        "  %s%s("
                        % (
                            tensor_evaluate_value_name,
                            _micro_kernel_template("ND", 1, shape=shape_name),
                        ),
                        "      %sfield_shape_1d[%d], %s, %s_%s_value);"
                        % (
                            _micro_kernel_count(),
                            reference_index,
                            stream_arg,
                            group.name,
                            field.name,
                        ),
                    ]
                )

    for row, field in enumerate(system.fields):
        for quantity in staged_test_quantities(dependencies):
            suffix, extent = _STAGED_COEFFICIENT_BUFFER[quantity]
            lines.append("  s_t %s_%s[%s];" % (field.name, suffix, extent()))

    lines.extend(["  for (int q = 0; q < NQ; ++q) {"])
    if dim == 2:
        lines.extend(
            [
                "    const int qx = q % NQ1;",
                "    const int qy = q / NQ1;",
                "    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];",
            ]
        )
    else:
        lines.extend(
            [
                "    const int qx = q % NQ1;",
                "    const int qy = (q / NQ1) % NQ1;",
                "    const int qz = q / (NQ1 * NQ1);",
                "    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];",
            ]
        )
    # Every buffer this loop touches is indexed by the quadrature point and the
    # lane, and only the lane moves inside it, so the point's slice is named
    # once out here and the loop reads and writes through it.
    hoisted = []
    body = []
    if uses_determinant:
        hoisted.append(
            kernel_local(
                "det_q",
                "determinant + q * geometry_stride",
                "const s_t *const RSTR",
                indent="    ",
            )
        )
    hoisted.extend(
        "    const s_t *const RSTR adj_q%d = adjugate[%d] + q * geometry_stride;" % (i, i)
        for i in _adjugate_components(dependencies, dim)
    )
    if uses_determinant:
        body.append(kernel_local("det", "det_q" + _ptr(), "const s_t", indent="      "))
    body.extend(
        ('      const s_t adj%d = adj_q%d' + _ptr() + ';') % (i, i)
        for i in _adjugate_components(dependencies, dim)
    )
    for field_index, field in enumerate(system.fields):
        for group in groups:
            read = field_stream_usage(dependencies, field, group.name)
            if read.uses_value:
                hoisted.append(
                    "    const s_t *const RSTR %s_%s_value_q = &%s_%s_value[%s];"
                    % (
                        group.name,
                        field.name,
                        group.name,
                        field.name,
                        _width_product("q"),
                    )
                )
                body.append(
                    ('      const s_t %s%s = %s_%s_value_q' + _ptr() + ';')
                    % (field.name, group.symbol_suffix, group.name, field.name)
                )
            if read.uses_gradient:
                for k in range(dim):
                    hoisted.append(
                        "    const s_t *const RSTR %s_%s_grad_ref_q%d = &%s_%s_grad_ref[%s];"
                        % (
                            group.name,
                            field.name,
                            k,
                            group.name,
                            field.name,
                            _width_product(c_group(c_sum(c_product("q", "ND"), k))),
                        )
                    )
                    body.append(
                        ('      const s_t %s%s_grad_%d_ref = %s_%s_grad_ref_q%d' + _ptr() + ';')
                        % (field.name, group.symbol_suffix, k, group.name, field.name, k)
                    )
                body.extend(
                    _physical_gradient_lines(field.name + group.symbol_suffix, dim, read.gradient_components, "      ")
                )
    for row, field in enumerate(system.fields):
        hoisted.append(
            "    s_t *const RSTR %s_value_coeff_q = &%s_value_coeff[%s];"
            % (field.name, field.name, _width_product("q"))
        )
        hoisted.extend(
            "    s_t *const RSTR %s_grad_coeff_ref_q%d = &%s_grad_coeff_ref[%s];"
            % (
                field.name,
                k,
                field.name,
                _width_product(c_group(c_sum(c_product("q", "ND"), k))),
            )
            for k in contracted_gradient_components(dependencies, dim)
        )
    lines.extend(hoisted)
    lines.extend(
        [
            *_work_item_loop_lines("    "),
        ]
    )
    lines.extend(body)
    lines.extend(
        _coefficient_evaluation_lines(
            system,
            coefficients,
            "      ",
            "qw",
            dependencies,
        )
    )
    for row, field in enumerate(system.fields):
        value = _VALUE_COEFFICIENT_TERM[
            bool(dependencies.value_coefficients[row])
        ](row, None)
        lines.append(
            ('      %s_value_coeff_q' + _ptr() + ' = %s;') % (field.name, value)
        )
        for k in contracted_gradient_components(dependencies, dim):
            terms = [
                "adj%d * grad_coeff%d_%d" % (k * dim + d, row, d)
                for d in range(dim)
                if dependencies.gradient_coefficients[row][d]
            ]
            value = "qw * (%s)" % " + ".join(terms) if terms else "s_t(0)"
            lines.append(
                ('      %s_grad_coeff_ref_q%d' + _ptr() + ' = %s;') % (field.name, k, value)
            )
    lines.extend(["    }", "  }"])
    for row, field in enumerate(system.fields):
        shape_name = layout.n_shape_constant(field)
        offset = layout.offset(row)
        reference_index = layout.reference_index(row)
        output_arg, declaration = _OUTPUT_STREAM_ARGUMENT[
            field_stream_layout(stream_layout)
        ](layout, row, field, offset, shape_name)
        lines.extend(declaration)
        stem, argument_format = _TENSOR_INTEGRATE_CALL_BY_QUANTITIES[
            staged_test_quantities(dependencies)
        ]
        lines.extend(
            [
                "  %s%s("
                % (
                    _micro_kernel(stem + contiguous_suffix),
                    _micro_kernel_template("ND", 1, shape=shape_name),
                ),
                argument_format
                % {
                    "ne": _micro_kernel_count(),
                    "i": reference_index,
                    "f": field.name,
                    "out": output_arg,
                },
            ]
        )
    return lines


def _mixed_local_field_evaluation_lines(
    system,
    layout,
    dependencies,
    indent,
    *,
    unroll=False,
    stream_layout="pointer",
):
    dim = system.dim
    lines = []
    groups = _dependency_stream_groups(dependencies)
    for field_index, field in enumerate(system.fields):
        n_shape_name = layout.n_shape_constant(field)
        offset = layout.offset(field_index)
        reference_index = layout.reference_index(field_index)
        for group in groups:
            # Per field, not per system: see `plans.streams.field_stream_usage`.
            read = field_stream_usage(dependencies, field, group.name)
            if not read.is_read:
                continue
            if read.uses_value:
                lines.append("%ss_t %s%s = s_t(0);" % (indent, field.name, group.symbol_suffix))
            if read.uses_gradient:
                for d in range(dim):
                    lines.append(
                        "%ss_t %s%s_grad_%d_ref = s_t(0);"
                        % (indent, field.name, group.symbol_suffix, d)
                    )
            if unroll:
                for trial in range(layout.n_shape(field_index)):
                    coeff_name = "coeff_%s_%s_%d" % (group.name, field.name, trial)
                    lines.append(
                        ('%sconst s_t %s = %s[%d]'
                         + _stream_slot(stream_layout) + ';')
                        % (indent, coeff_name, group.name, offset + trial)
                    )
                    if read.uses_value:
                        lines.append(
                            "%s%s%s += %s * field_shape[%d][%s];"
                            % (
                                indent,
                                field.name,
                                group.symbol_suffix,
                                coeff_name,
                                reference_index,
                                c_sum(c_product("q", n_shape_name), trial),
                            )
                        )
                    if read.uses_gradient:
                        for d in range(dim):
                            lines.append(
                                "%s%s%s_grad_%d_ref += %s * fgref[%s][%s];"
                                % (
                                    indent,
                                    field.name,
                                    group.symbol_suffix,
                                    d,
                                    coeff_name,
                                    c_sum(c_product(reference_index, "ND"), d),
                                    c_sum(c_product("q", n_shape_name), trial),
                                )
                            )
            else:
                lines.append("%sfor (int trial = 0; trial < %s; ++trial) {" % (indent, n_shape_name))
                lines.append(
                    ('%s  const s_t coeff = %s[%d + trial]'
                     + _stream_slot(stream_layout) + ';')
                    % (indent, group.name, offset)
                )
                if read.uses_value:
                    lines.append(
                        "%s  %s%s += coeff * field_shape[%d][q * %s + trial];"
                        % (indent, field.name, group.symbol_suffix, reference_index, n_shape_name)
                    )
                if read.uses_gradient:
                    for d in range(dim):
                        lines.append(
                            "%s  %s%s_grad_%d_ref += coeff * fgref[%s][q * %s + trial];"
                            % (
                                indent,
                                field.name,
                                group.symbol_suffix,
                                d,
                                c_sum(c_product(reference_index, "ND"), d),
                                n_shape_name,
                            )
                        )
                lines.append("%s}" % indent)
            if read.uses_gradient:
                lines.extend(
                    _physical_gradient_lines(field.name + group.symbol_suffix, dim, read.gradient_components, indent)
                )
    return lines


def _declare_mesh_stream(stream):
    """Spell one mesh-boundary stream as a C parameter declaration."""
    if stream.source == "stride":
        return "const ptrdiff_t %s" % stream.name
    if stream.role is DataStreamRole.OUTPUT:
        return "s_t *const RSTR %s" % stream.name
    return "const s_t *const RSTR %s" % stream.name


def _mesh_stream_parameters(dependencies, fields, output=True):
    """The mesh kernel's field parameters, from the plan that decides them."""
    return [
        _declare_mesh_stream(stream)
        for stream in mesh_kernel_stream_plans(dependencies, fields, output)
    ]


def _mesh_stream_arguments(dependencies, fields, output=True):
    """The matching call arguments -- same plan, so they cannot disagree."""
    return [
        stream.name
        for stream in mesh_kernel_stream_plans(dependencies, fields, output)
    ]


def _block_stream_plans(
    dependencies, dim, n_fields, tensor_product, gradient_metric=None,
    needs_reference_basis=True,
):
    """The streams a block call site hands its local kernel, in the plan's order.

    This is the same plan that decides the local kernel's signature.  Four call
    sites were each rebuilding its geometry-and-reference prefix by hand --
    metric or determinant, adjugate when the form needs one, one-dimensional or
    simplex reference basis -- in four near-identical copies that nothing held
    to the signature they were calling.

    ``needs_reference_basis`` is the one answer that has to travel: a closed-form
    kernel declares none of the reference streams, so a call site left at the
    default would hand it three arguments the signature no longer has.
    """
    return local_kernel_stream_plans(
        dependencies,
        needs_reference_basis=needs_reference_basis,
        dim=dim,
        n_fields=n_fields,
        tensor_product=tensor_product,
        uses_gradient_metric=gradient_metric is not None,
        metric_components=symmetric_metric_component_count(dim),
        grad_ref_name=lambda d: sfem_simplex_grad_ref_name("grad_ref", d),
    )


def _block_call_argument(stream, mode, names=None):
    """Spell one of those streams as a block call site names it.

    Reference data is addressed through the mesh's reference tables and
    material parameters by their own name; everything else is a block-local
    buffer and carries the ``b`` prefix those buffers use.  ``names``
    overrides the sites that pass something else -- a stream pointer array, an
    offset into a shared output, a geometry stream read out of the affine
    bundle, or the quadrature weights a cached affine metric carries with it.

    A name given by the site wins over every default, including for reference
    data, because the override is the site saying where its copy of that stream
    actually lives.
    """
    if names and stream.name in names:
        return names[stream.name]
    if stream.role is DataStreamRole.REFERENCE:
        return _mesh_reference_name(mode, stream.name)
    if stream.role is DataStreamRole.MATERIAL_PARAMETER:
        return str(stream.name)
    return _BLOCK_FMT % stream.name


def _affine_block_names(geometry_stream_indices, uses_cached_affine_metric, names=None):
    """What an affine block call site calls the streams it spells differently.

    The determinant arrives inside the affine geometry bundle rather than as
    its own buffer, and a cached affine metric carries the quadrature weights
    with it instead of reading the mesh's reference table.  Both are questions
    of where this site keeps the stream, not of which streams there are.

    A gradient-metric kernel is handed the metric in place of the determinant,
    and its affine bundle then carries no determinant to index.  The plan emits
    no determinant stream in that case either, so the two agree: an override is
    offered only for a stream that is actually there.
    """
    spelled = dict(names or {})
    if "det0" in geometry_stream_indices:
        spelled["determinant"] = (
            "bageom_streams[%d]"
            % geometry_stream_indices["det0"]
        )
    if uses_cached_affine_metric:
        spelled["q_weight"] = "cached_affine_metric_q_weight"
    return spelled


def _adjugate_components(dependencies, dim):
    """The adjugate component indices this kernel reads, from the plan.

    Empty when the form needs no adjugate, which is what the five
    ``if dependencies.uses_adjugate:`` sites each decided for themselves.
    Iterating the plan's quantities says the same thing once, and says it in
    terms of a component count the plan owns rather than ``dim * dim`` spelled
    at each site.
    """
    return [
        index
        for quantity in local_geometry_quantities(dependencies, dim)
        if quantity.name == "adjugate"
        for index in range(quantity.components)
    ]


def _geometry_buffer_arguments(dependencies, dim, names):
    """The geometry buffers this kernel hands on, in the plan's order.

    ``names`` maps a quantity to what this site calls it.  A quantity the plan
    does not list contributes nothing, which is what the ``if
    dependencies.uses_adjugate:`` guard around a single append was saying.
    """
    return [
        names[quantity.name]
        for quantity in local_geometry_quantities(dependencies, dim)
        if quantity.name in names
    ]


def _mixed_stream_declaration(name, total_streams, stream_layout, mutable=False):
    """How C declares one of a mixed local kernel's stream parameters.

    Which streams exist is the plan's decision; whether each arrives as a
    contiguous tile or an array of pointers is how the caller laid them out,
    and either way this is the one place that writes the declaration down.  It
    was written out seven times, once per role and once for the output, with
    the layout choice repeated inside each.
    """
    qualifier = "s_t" if mutable else "const s_t"
    return _STREAM_PARAMETER[field_stream_layout(stream_layout)](
        qualifier, name, total_streams
    )


def _stream_call_arguments(streams, spell):
    """A local kernel's call arguments, in the plan's order.

    The signature comes from ``local_kernel_stream_plans``; so does the call.
    They used to be two branch chains testing the same conditions -- whether a
    metric replaces the determinant, whether the adjugate is needed, which
    field streams are live -- written out twice and free to drift.  The plan
    decides what is passed and in what order; ``spell`` says what the caller
    calls each one, which is the only part that differs between call sites and
    the only part that is emission's job.
    """
    return [spell(stream) for stream in streams]


#: Layouts that settle a declaration on their own, before the role is
#: consulted.  A table rather than a chain of `if stream.layout is ...`: which
#: layouts exist is the plan's business, and each new one was another branch in
#: emission choosing what to print.
#:
#:   AOS    a contiguous tile, indexed `[item][lane]` directly
#:   DENSE  one flat array the kernel addresses itself, with nothing per degree
#:          of freedom at the boundary to describe
_LAYOUT_DECLARATIONS = {
    DataStreamLayout.AOS: lambda qualifier, stream: "%s %s[%d * NS]%s"
    % (qualifier, stream.name, stream.components, _wi_extent()),
    DataStreamLayout.DENSE: lambda qualifier, stream: "%s *const RSTR %s"
    % (qualifier, stream.name),
}


def _declare_stream(stream):
    """Spell one ``DataStreamPlan`` as a C parameter declaration.

    The plan says what the stream is -- its role, layout, how many components
    and items it carries.  This says how C writes that down, which is the only
    part of it that belongs in the emission layer.
    """
    mutable = stream.role is DataStreamRole.OUTPUT
    qualifier = "s_t" if mutable else "const s_t"

    spelling = _LAYOUT_DECLARATIONS.get(stream.layout)
    if spelling is not None:
        return spelling(qualifier, stream)
    if stream.role in (DataStreamRole.FIELD, DataStreamRole.DIRECTION, DataStreamRole.OUTPUT):
        return "%s *const RSTR %s[%d * NS]" % (
            qualifier,
            stream.name,
            stream.components,
        )
    if stream.role is DataStreamRole.MATERIAL_PARAMETER:
        return "const s_t %s" % stream.name
    if stream.n_items > 1:
        return "const s_t *const RSTR %s[%d]" % (
            stream.name,
            stream.n_items,
        )
    return "const s_t *const RSTR %s" % stream.name


def _local_function(
    system,
    function_name,
    specialization,
    coefficients,
    dependencies,
    local_prefix,
    basis_family=None,
    allow_simplex_gradient_metric=True,
    constant_p1_gradient_expansion=True,
    stream_layout="pointer",
):
    rule = specialization.quadrature_rule
    dim = system.dim
    n_fields = len(system.fields)
    tensor_product = is_tensor_product_family(basis_family)
    gradient_metric = (
        None
        if tensor_product or not allow_simplex_gradient_metric
        else simplex_gradient_metric_transformation(system.fields, rule, coefficients, dependencies)
    )
    # Which streams cross this kernel's boundary is a planning decision; this
    # function only spells the declarations.  The order is the kernel's ABI.
    # What the body will read decides what crosses the boundary.  Both
    # questions are the plan's, and both were left at their defaults here: the
    # shape table went to every kernel whether or not the form contracts a test
    # value, and the reference gradients went to the constant-P1 expansion that
    # emits them as literals.
    folds_gradients = not tensor_product and _folds_reference_gradients(
        system,
        rule,
        coefficients,
        dependencies,
        gradient_metric,
        constant_p1_gradient_expansion,
    )
    # The whole reference basis, not the gradients alone: a closed-form body
    # folds the shape values and the weight too, so `shape`, `grad_ref` and
    # `q_weight` are three dead parameters at every call site.  Distinct from
    # `folds_gradients` because the gradient-metric kernel of a rule with several
    # points folds only the gradients -- the basis is contracted into the metric
    # before it is called, and the weights still cross the boundary.
    folds_basis = (
        not tensor_product
        and constant_p1_gradient_expansion
        and _uses_constant_p1_expansion(rule)
    )
    params = list(_local_kernel_count_params(folds_basis))
    params.extend(
        _declare_stream(stream)
        for stream in local_kernel_stream_plans(
            dependencies,
            dim=dim,
            n_fields=n_fields,
            tensor_product=tensor_product,
            uses_gradient_metric=gradient_metric is not None,
            metric_components=symmetric_metric_component_count(dim),
            stream_layout=stream_layout,
            grad_ref_name=lambda d: sfem_simplex_grad_ref_name("grad_ref", d),
            needs_reference_basis=not folds_basis,
            needs_reference_gradients=not folds_gradients,
        )
    )
    template_params = [
        "typename s_t",
        "int NQ",
        "int NS",
        *_wi_parameters(),
    ]
    body = [
        BufferDeclNode("static constexpr int", "ND", (), expr_ref(str(dim))),
        BufferDeclNode(
            "static constexpr int", "NC", (), expr_ref(str(n_fields))
        ),
    ]
    if tensor_product:
        body.extend(
            _tensor_local_body(
                system,
                local_prefix,
                coefficients,
                dependencies,
                stream_layout=stream_layout,
            )
        )
    else:
        body.extend(
            _simplex_local_body(
                system,
                rule,
                coefficients,
                dependencies,
                gradient_metric,
                allow_gradient_metric=allow_simplex_gradient_metric,
                constant_p1_gradient_expansion=constant_p1_gradient_expansion,
                stream_layout=stream_layout,
            )
        )

    # The whole kernel is one tree now: signature and body together, with the
    # qualifier coming from the target at print time rather than from a string
    # this function concatenates.  Bodies that have not migrated ride along as
    # RawLinesNode, which a ratchet counts.
    return _print_kernel_function(
        FunctionDefNode(
            function_name,
            params=tuple(params),
            body=tuple(body),
            qualifier=_function_qualifier(),
            template_params=tuple(template_params),
        )
    )


def _counted_loop_node(name, count, body):
    """A loop over a fixed count -- the entries of a square, not a shape."""
    index = iterator(name, "int")
    return LoopNode(
        LoopKind.SCATTER,
        index,
        iteration_range(0, expr_ref(str(count))),
        pre_increment(index),
        body=tuple(body),
    )




#: How a tensor-product element's shape and quadrature indices decompose into
#: their one-dimensional factors.  `q` is `qx + NQ1 * (qy + NQ1 * qz)` and a
#: shape `sx + NS1 * (sy + NS1 * sz)`, which is the order
#: `tensor_product_kernels.hpp` builds and reads them in; the table states it
#: once instead of at each of the sites that has to take one apart.
#: `{index}` is the flat index and `{extent}` its per-dimension count, so the
#: two callers -- the quadrature point and the trial shape -- read one table.
_TENSOR_INDEX_DECOMPOSITION = {
    2: ("{index} % {extent}", "{index} / {extent}"),
    3: (
        "{index} % {extent}",
        "({index} / {extent}) % {extent}",
        "{index} / ({extent} * {extent})",
    ),
}


def _tensor_index_nodes(name, extent, dim):
    """`name_x`, `name_y`, `name_z` from a flat `name`, for this dimension."""
    return [
        BufferDeclNode(
            "const int",
            "%s_%s" % (name, letter),
            (),
            expr_ref(
                _TENSOR_INDEX_DECOMPOSITION[dim][axis].format(
                    index=name, extent="%s1" % extent
                )
            ),
        )
        for axis, letter in enumerate(_TENSOR_AXES[:dim])
    ]


#: The trial function's own value as a direction, where the flux contracts it.
_TRIAL_VALUE_DIRECTION = {False: [], True: [("value", None)]}

#: What one direction substitutes for the trial function's value: one when it
#: *is* that direction, zero when the flux reads a value it is not varying, and
#: nothing at all where the flux reads no value.
_TRIAL_VALUE_SUBSTITUTION = {
    (False, False): None,
    (False, True): sp.Integer(0),
    (True, True): sp.Integer(1),
    (True, False): sp.Integer(1),
}


def _trial_directions(dependencies, dim, contracts_value):
    """The trial degrees of freedom one column field carries, as directions.

    A trial basis function enters the flux through its gradient -- one direction
    per live axis -- and, where the flux contracts it, through its value as
    well.  Each is a unit direction the flux is linear in, so substituting it
    gives that column of the tangent rather than the whole column of the matrix.
    """
    return tuple(
        [("grad", axis) for axis in live_gradient_directions(dependencies, dim)]
        + _TRIAL_VALUE_DIRECTION[bool(contracts_value)]
    )


#: A unit direction's components, by whether this is the one being varied.
_UNIT_DIRECTION = {False: sp.Integer(0), True: sp.Integer(1)}

#: Which half of a coefficient a tangent target names.
_COEFFICIENT_COMPONENT = {
    False: lambda coefficient, index: coefficient.gradient[index],
    True: lambda coefficient, index: coefficient.value,
}


def _tangent_targets_for_row(row, dependencies, dim):
    """One row field's coefficients: what each is called and where it lives.

    The name carries the row and the component; the index says which entry of
    the coefficient record holds it, so the staging reads the expression and
    the contraction writes the coefficient without either spelling the other's
    layout.
    """
    return tuple(
        [("value%d" % row, "value_coeff%d" % row, 0)]
        * bool(dependencies.value_coefficients[row])
        + [
            ("grad%d_%d" % (row, d), "grad_coeff%d_%d" % (row, d), d)
            for d in range(dim)
            if dependencies.gradient_coefficients[row][d]
        ]
    )


def _tangent_entry_name(column_field, kind, axis, target):
    """What one entry of the staged tangent is called.

    Indexed by the trial degree of freedom it differentiates -- the column
    field and which of its quantities -- and by the coefficient it contributes
    to.  Spelled in one place because the staging writes it and the trial loop
    reads it.
    """
    trial = "d%d" % column_field if axis is None else "d%d_%d" % (column_field, axis)
    return "tangent_%s_%s_%s" % (kind, trial, target)


def _tangent_targets_for_column(block, dependencies, dim):
    """The coefficients one column pass builds, and what each is called.

    The same sequence `_tangent_evaluation_nodes` named its entries after, so
    the staging and the contraction agree on which entry feeds which
    coefficient without either of them saying it twice.
    """
    return tuple(
        (suffix, coefficient)
        for row in block.row_fields
        for suffix, coefficient, _index in _tangent_targets_for_row(
            row, dependencies, dim
        )
    )


def _tangent_evaluation_nodes(system, coefficients, block, dependencies, dim, contracts_value):
    """The tangent itself, eliminated once for every column and every direction.

    The flux is linear in the direction, so the column belonging to one trial
    degree of freedom is the flux with that basis function substituted -- and
    the coefficient of each of the basis function's own quantities is the
    tangent.  Substituting the *symbol* `trial_grad<e>`, as this used to, leaves
    the tangent inside the loop over trial functions: measured on Mooney-Rivlin
    Kelvin-Voigt in 3D, 188 temporaries and 2,358 operations that do not depend
    on the trial function at all, recomputed once per trial function and
    emitted again for each of the three column fields.

    Substituting a unit direction instead gives the same tangent as an
    expression that can be hoisted.  It is not the expansion
    `plans/direct_assembly` measured at 56.7 million operations and rejected:
    nothing is expanded, the substitution just puts a one and some zeros where
    a symbol was, which is why it comes out *cheaper* -- 444 temporaries and
    2,221 operations for all 81 entries, against 437 and 2,358 for the 27
    coefficients it replaces, and 3.7 seconds of sympy against 6.7.
    """
    entries = []
    for column_field in block.column_fields:
        for kind, axis in _trial_directions(dependencies, dim, contracts_value):
            column = _trial_substituted_coefficients(
                system,
                coefficients,
                column_field,
                [_UNIT_DIRECTION[(kind, axis) == ("grad", d)] for d in range(dim)],
                _TRIAL_VALUE_SUBSTITUTION[(kind == "value", bool(contracts_value))],
            )
            entries.extend(
                (
                    _tangent_entry_name(column_field, kind, axis, suffix),
                    _COEFFICIENT_COMPONENT[suffix.startswith("value")](
                        column[row], index
                    ),
                )
                for row in block.row_fields
                for suffix, _coefficient, index in _tangent_targets_for_row(
                    row, dependencies, dim
                )
            )
    targets = tuple(name for name, _ in entries)
    expressions = [expression for _, expression in entries]
    if not expressions:
        return [], ()
    temporaries, reduced = sp.cse(
        [kernel_arithmetic(expression) for expression in expressions],
        symbols=sp.numbered_symbols("tangent_tmp"),
    )
    temporaries = _prune_dead_cse_intermediates(temporaries, reduced)
    nodes = [
        BufferDeclNode(
            "const s_t", str(symbol), (), expr_ref(_sfem_ccode(expression))
        )
        for symbol, expression in temporaries
    ]
    nodes.extend(
        BufferDeclNode("const s_t", target, (), expr_ref(_sfem_ccode(expression)))
        for target, expression in zip(targets, reduced)
    )
    return nodes, tuple(targets)


def _tensor_element_matrix_nodes(system, coefficients, dependencies, block):
    """Every entry of the element matrix, one column at a time, factorised.

    The shape for a tensor-product element, and the reason it is not either of
    the other two is complexity.  Contracting the test functions point by point
    is `NQ * NS` work per column, which is `p^6` for a degree-`p` element;
    `tensor_integrate` is the same contraction taken one dimension at a time, at
    `p^4`, and it is the routine the matrix-free apply on this element already
    calls.  The state is evaluated the same way, once, by `tensor_evaluate` --
    also the apply's routine.  Reproducing either by other means here would be a
    second implementation of the element's evaluation strategy.

    Still not probing, and here the difference is largest.  Probing calls the
    operator once per column, so the state evaluation -- itself a sum
    factorisation over every quadrature point -- is repeated for all twenty-four
    columns of a HEX8 block and all but one value of each is discarded.  This
    evaluates the state once and the *flux* per column, with the direction taken
    to be the trial basis function: `plans.direct_assembly`'s substitution, made
    at generation time.

    A trial basis function needs no contraction of its own.  It is a product of
    one-dimensional factors, so its reference gradient is that product with one
    factor differentiated -- `_basis_gradient_nodes` spells it -- and evaluating
    it through `tensor_evaluate` on a unit vector, which is what probing does,
    is `p^4` work to recover something already in closed form.

    One element per call.  The column pointers are bound into `element_matrix`
    with no work-item index, so `ne` must be 1, which is what the mesh loop
    passes.
    """
    dim = system.dim
    n_fields = len(system.fields)
    assembled = assembled_matrix_dependencies(dependencies)
    templates = ("s_t", "NQ", "NS") + _width_factors() + ("ND", "NC")
    quantities = contracted_test_quantities(dependencies)
    uses_determinant = uses_geometry_values(dependencies)

    nodes = [
        _counted_loop_node(
            "entry",
            block.entries,
            [AssignmentNode(expr_ref("element_matrix[entry]"), expr_ref("s_t(0)"))],
        )
    ]

    # The state at every quadrature point, once, through the apply's own
    # routine.  Probing paid for this per column.
    for group in _dependency_stream_groups(assembled):
        uses_gradient = getattr(assembled, "%s_gradient" % group.name)
        nodes.append(
            BufferDeclNode("s_t", "%s_value" % group.name, (_width_product("NC", "NQ"),))
        )
        if uses_gradient:
            nodes.append(
                BufferDeclNode(
                    "s_t", "%s_grad_ref" % group.name, (_width_product("NC", "NQ", "ND"),)
                )
            )
            nodes.append(
                CallNode(
                    _micro_kernel("tensor_evaluate_contiguous"),
                    _micro_kernel_arguments(
                        ("ne", "shape_1d", "grad_1d", group.name,
                         "%s_value" % group.name, "%s_grad_ref" % group.name)
                    ),
                    templates,
                    wrap_arguments=True,
                )
            )
        else:
            nodes.append(
                CallNode(
                    _micro_kernel("tensor_evaluate_value_contiguous"),
                    _micro_kernel_arguments(
                        ("ne", "shape_1d", group.name, "%s_value" % group.name)
                    ),
                    templates,
                    wrap_arguments=True,
                )
            )

    # One set per column pass.  The three passes used to take turns through one
    # buffer, which is what forced a quadrature loop each; sharing the loop means
    # all of them are written before any is integrated.
    nodes.extend(
        BufferDeclNode(
            "s_t",
            column_coefficient("value_coeff", column),
            (_width_product("NC", "NQ"),),
        )
        for column in range(len(block.column_fields))
    )
    nodes.extend(
        BufferDeclNode(
            "s_t",
            column_coefficient("grad_coeff_ref", column),
            (_width_product("NC", "NQ", "ND"),),
        )
        for column in range(len(block.column_fields))
        for quantity in quantities
        if quantity == "gradient"
    )
    nodes.extend(
        [
            BufferDeclNode(
                "static constexpr int", "NQ1", (), expr_ref("integer_root(NQ, ND)")
            ),
            BufferDeclNode(
                "static constexpr int", "NS1", (), expr_ref("integer_root(NS, ND)")
            ),
            # Where this column lands.  `tensor_integrate` accumulates through a
            # stream per degree of freedom, so pointing those streams straight
            # into the matrix writes the column without a scratch vector and a
            # copy after it.
            BufferDeclNode("s_t *", "column", ("NC * NS",)),
        ]
    )

    entry_point, arguments = _TENSOR_INTEGRATE_BY_QUANTITIES[quantities]
    arguments = _micro_kernel_arguments(arguments)
    # The trial function's value, where the flux contracts it: on this element
    # it is the product of the one-dimensional factors, as its gradient is.
    trial_value_nodes = [
        BufferDeclNode(
            "const s_t",
            "trial_value",
            (),
            expr_ref(
                " * ".join(
                    "shape_1d[q_%s * NS1 + trial_%s]" % (letter, letter)
                    for letter in _TENSOR_AXES[:dim]
                )
            ),
        )
        for quantity in substituted_trial_quantities(dependencies)
        if quantity == "value"
    ]
    # The tangent, staged once for every quadrature point.
    #
    # It is what the flux becomes when the direction is a trial basis function,
    # and it does not depend on *which* trial function that is -- so it belongs
    # outside the loop over them and outside the unrolled column fields, both
    # of which it used to sit inside.
    tangent_nodes, tangent_targets = _tangent_evaluation_nodes(
        system, coefficients, block, dependencies, dim, bool(trial_value_nodes)
    )
    if tangent_targets:
        nodes.extend(
            [
                BufferDeclNode(
                    "static constexpr int",
                    "N_TANGENT",
                    (),
                    expr_ref("%d" % len(tangent_targets)),
                ),
                BufferDeclNode("s_t", "tangent", (_width_product("N_TANGENT", "NQ"),)),
            ]
        )
        staging_quadrature_body = []
        staging_lane_body = []
        staging_hoists, staging_aliases = _tensor_field_alias_nodes(system, assembled)
        # Only the geometry the staged state and tangent read: a constant material tangent
        # (linear Kelvin-Voigt) reads none of it, and an unused load does not compile.
        staged_text = " ".join(repr(node) for node in (*staging_aliases, *tangent_nodes))

        def staged_reads(name):
            return re.search(r"\b%s\b" % name, staged_text) is not None

        if uses_determinant and staged_reads("det"):
            staging_quadrature_body.append(
                BufferDeclNode(
                    "const s_t *const RSTR", "det_q", (),
                    expr_ref("determinant + q * geometry_stride"),
                )
            )
            staging_lane_body.append(
                BufferDeclNode("const s_t", "det", (), expr_ref('det_q' + _ptr()))
            )
        for i in _adjugate_components(dependencies, dim):
            if not staged_reads("adj%d" % i):
                continue
            staging_quadrature_body.append(
                BufferDeclNode(
                    "const s_t *const RSTR", "adj_q%d" % i, (),
                    expr_ref("adjugate[%d] + q * geometry_stride" % i),
                )
            )
            staging_lane_body.append(
                BufferDeclNode(
                    "const s_t", "adj%d" % i, (), expr_ref(('adj_q%d' + _ptr()) % i)
                )
            )
        staging_quadrature_body.extend(staging_hoists)
        staging_lane_body.extend(staging_aliases)
        staging_lane_body.extend(tangent_nodes)
        for index, target in enumerate(tangent_targets):
            staging_quadrature_body.append(
                BufferDeclNode(
                    "s_t *const RSTR", "%s_q" % target, (),
                    expr_ref(
                        "&tangent[%s]"
                        % _width_product(
                            c_group(c_sum(c_product("%d" % index, "NQ"), "q"))
                        )
                    ),
                )
            )
            staging_lane_body.append(
                AssignmentNode(
                    expr_ref(('%s_q' % target) + _ptr()), expr_ref(target)
                )
            )
        staging_quadrature_body.append(_work_item_loop_node(staging_lane_body))
        staging_quadrature = iterator("q", "int")
        nodes.append(
            LoopNode(
                LoopKind.QUADRATURE,
                staging_quadrature,
                iteration_range(0, expr_ref("NQ", "quadrature_count")),
                pre_increment(staging_quadrature),
                body=tuple(staging_quadrature_body),
            )
        )
    tangent_index = {target: index for index, target in enumerate(tangent_targets)}

    # One trial loop for all the column fields, not one loop each.  The preamble
    # -- the tensor indices, the quadrature weight, the adjugate offsets, the
    # trial function's reference gradient and its physical gradient with three
    # divisions by the determinant -- does not depend on which column is being
    # built, and a loop per column recomputed every bit of it.  That is
    # ISSUES.md item 7: "a big chunk of the block is also not depending on the
    # trial function".
    #
    # What has to stay per column is the coefficient each pass contracts into,
    # because all of them are now written during one quadrature loop and read by
    # the integrations after it; `column_coefficient` carries that.
    quadrature_body = list(_tensor_index_nodes("q", "NQ", dim))
    quadrature_body.append(
        BufferDeclNode(
            "const s_t",
            "qw",
            (),
            expr_ref(
                " * ".join(
                    "q_weight_1d[q_%s]" % letter
                    for letter in _TENSOR_AXES[:dim]
                )
            ),
        )
    )
    lane_body = []
    if uses_determinant:
        quadrature_body.append(
            BufferDeclNode(
                "const s_t *const RSTR", "det_q", (),
                expr_ref("determinant + q * geometry_stride"),
            )
        )
        lane_body.append(
            BufferDeclNode("const s_t", "det", (), expr_ref('det_q' + _ptr()))
        )
    for i in _adjugate_components(dependencies, dim):
        quadrature_body.append(
            BufferDeclNode(
                "const s_t *const RSTR", "adj_q%d" % i, (),
                expr_ref("adjugate[%d] + q * geometry_stride" % i),
            )
        )
        lane_body.append(
            BufferDeclNode(
                "const s_t", "adj%d" % i, (), expr_ref(('adj_q%d' + _ptr()) % i)
            )
        )
    # No state here any more: this loop contracts the staged tangent with
    # the trial function, and the tangent is all the state it needs.
    #
    # The reference half is the product of one-dimensional factors at this
    # point and this trial function -- both outer -- so it is named at
    # quadrature scope and the vectorised loop only pushes it forward.
    trial_reference, trial_physical = _basis_gradient_split_nodes(
        "trial_grad",
        "trial",
        dim,
        directions=tuple(live_gradient_directions(dependencies, dim)),
        tensor_product=True,
    )
    quadrature_body.extend(trial_reference)
    lane_body.extend(trial_physical)
    lane_body.extend(trial_value_nodes)
    directions = _trial_directions(dependencies, dim, bool(trial_value_nodes))
    for column, trial_component in enumerate(block.column_fields):
        for target_suffix, wanted in _tangent_targets_for_column(
            block, dependencies, dim
        ):
            terms = []
            for kind, axis in directions:
                name = _tangent_entry_name(trial_component, kind, axis, target_suffix)
                if name not in tangent_index:
                    continue
                quantity = "trial_value" if kind == "value" else "trial_grad%d" % axis
                quadrature_body.append(
                    BufferDeclNode(
                        "const s_t *const RSTR", "%s_q" % name, (),
                        expr_ref(
                            "&tangent[%s]"
                            % _width_product(
                                c_group(
                                    c_sum(
                                        c_product("%d" % tangent_index[name], "NQ"), "q"
                                    )
                                )
                            )
                        ),
                    )
                )
                terms.append("%s * %s" % (quantity, ('%s_q' % name) + _ptr()))
            lane_body.append(
                BufferDeclNode(
                    "const s_t",
                    column_coefficient(wanted, column),
                    (),
                    expr_ref(" + ".join(terms) if terms else "s_t(0)"),
                )
            )
        for row in block.row_fields:
            value = _VALUE_COEFFICIENT_TERM[
                bool(dependencies.value_coefficients[row])
            ](row, column)
            value_pointer = column_coefficient("value_coeff_q%d" % row, column)
            quadrature_body.append(
                BufferDeclNode(
                    "s_t *const RSTR", value_pointer, (),
                    expr_ref(
                        "&%s[%s]"
                        % (
                            column_coefficient("value_coeff", column),
                            _width_product(
                                c_group(c_sum(c_product(row, "NQ"), "q"))
                            ),
                        )
                    ),
                )
            )
            lane_body.append(
                AssignmentNode(expr_ref(value_pointer + _ptr()), expr_ref(value))
            )
            for k in contracted_gradient_components(dependencies, dim):
                terms = [
                    "adj%d * %s"
                    % (
                        k * dim + d,
                        column_coefficient("grad_coeff%d_%d" % (row, d), column),
                    )
                    for d in range(dim)
                    if dependencies.gradient_coefficients[row][d]
                ]
                value = "qw * (%s)" % " + ".join(terms) if terms else "s_t(0)"
                gradient_pointer = column_coefficient(
                    "grad_coeff_ref_q%d_%d" % (row, k), column
                )
                quadrature_body.append(
                    BufferDeclNode(
                        "s_t *const RSTR", gradient_pointer, (),
                        expr_ref(
                            "&%s[%s]"
                            % (
                                column_coefficient("grad_coeff_ref", column),
                                _width_product(
                                    c_group(
                                        c_sum(
                                            c_product(
                                                c_group(
                                                    c_sum(c_product(row, "NQ"), "q")
                                                ),
                                                "ND",
                                            ),
                                            k,
                                        )
                                    )
                                ),
                            )
                        ),
                    )
                )
                lane_body.append(
                    AssignmentNode(
                        expr_ref(gradient_pointer + _ptr()), expr_ref(value)
                    )
                )
    quadrature_body.append(_work_item_loop_node(lane_body))

    trial_body = list(_tensor_index_nodes("trial", "NS", dim))
    quadrature = iterator("q", "int")
    trial_body.append(
        LoopNode(
            LoopKind.QUADRATURE,
            quadrature,
            iteration_range(0, expr_ref("NQ", "quadrature_count")),
            pre_increment(quadrature),
            body=tuple(quadrature_body),
        )
    )
    for column, trial_component in enumerate(block.column_fields):
        trial_body.append(
            _shape_loop_node(
                "out_shape",
                [
                    AssignmentNode(
                        expr_ref("column[out_shape * NC + %d]" % row),
                        expr_ref(
                            "&%s"
                            % block.entry(row, trial_component, "out_shape", "trial")
                        ),
                    )
                    for row in block.row_fields
                ],
            )
        )
        trial_body.append(
            CallNode(
                _micro_kernel(entry_point % ""),
                tuple(
                    _integrate_argument(argument, column) for argument in arguments
                ),
                templates,
                wrap_arguments=True,
            )
        )
    nodes.append(_shape_loop_node("trial", trial_body))
    return tuple(nodes)


def _quadrature_element_matrix_nodes(system, coefficients, dependencies, block):
    """Every entry of the element matrix, a quadrature point at a time.

    The shape for an element that does not evaluate in closed form.  The state
    and the geometry are read once per quadrature point, as every kernel of this
    family does; what loops is the trial degree of freedom, because the element
    has more of them than is worth spelling -- ten shape functions on TET10,
    where the closed form would be a 900-entry elimination.

    Still not probing, and the difference is what is inside the loop.  Probing
    calls the *operator* once per column, so the geometry, the state gather and
    the whole test contraction are repeated inside every one of those calls and
    all but one value of each is thrown away.  This evaluates the *flux* with
    the direction taken to be the trial basis function -- `plans.direct_assembly`'s
    substitution, made at generation time -- with the state and the geometry
    already in hand.

    The trial component is unrolled and the trial shape is not.  Unrolling the
    component is what lets the substitution put a literal zero where the basis
    function has no gradient, which is two thirds of the direction on a
    three-field system; keeping it would need a run-time array for the flux to
    index instead, and every term would survive into the arithmetic.  The shape
    stays a loop because that is what keeps the body independent of the element:
    `NS` and `NQ` are template parameters, so one body serves every simplex of
    its dimension, which is what lets TET4 and TET10 share a header.

    One element per call.  The entries carry no work-item index, so `ne` must be
    1, which is what the mesh loop passes.  Blocking the assembly over elements
    would mean giving the matrix a lane index and the scatter that reads it a
    stride.
    """
    dim = system.dim
    n_fields = len(system.fields)
    assembled = assembled_matrix_dependencies(dependencies)
    usage = _simplex_field_usage(system, assembled)
    directions = tuple(live_gradient_directions(dependencies, dim))

    body = [
        _counted_loop_node(
            "entry",
            block.entries,
            [AssignmentNode(expr_ref("element_matrix[entry]"), expr_ref("s_t(0)"))],
        )
    ]
    body.extend(_simplex_state_staging_nodes(system, assembled, usage))
    body.extend(
        BufferDeclNode("s_t", "%s_values" % name, _width_factors())
        for row in range(n_fields)
        for _kind, _axis, name in live_test_coefficients(dependencies, row, dim)
    )

    # A flux may contract the direction's value as well as its gradient.  Where
    # the shape table is in hand the trial function's value is one lookup, so
    # the substitution covers it; `substituted_trial_quantities` is the plan's
    # sequence and this walks it.
    trial_value_nodes = [
        BufferDeclNode(
            "const s_t", "trial_value", (), expr_ref("shape[q * NS + trial]")
        )
        for quantity in substituted_trial_quantities(dependencies)
        if quantity == "value"
    ]
    # The tangent, once per quadrature point rather than once per trial
    # function and column field.  It is the flux with a trial degree of freedom
    # substituted for the direction, and which trial function that is does not
    # reach it -- so the state transform and the material both belong out here,
    # where they used to sit inside the loop over trial functions and be
    # emitted again for every column field.
    tangent_nodes, tangent_targets = _tangent_evaluation_nodes(
        system, coefficients, block, dependencies, dim, bool(trial_value_nodes)
    )
    tangent_index = {target: index for index, target in enumerate(tangent_targets)}
    tangent_staging = []
    if tangent_targets:
        body.append(
            BufferDeclNode("s_t", "tangent", ("%d" % len(tangent_targets),) + _width_factors())
        )
        staging_lane_body = list(_simplex_state_transform_nodes(system, assembled, usage))
        staging_lane_body.extend(tangent_nodes)
        staging_lane_body.extend(
            AssignmentNode(
                expr_ref(('tangent[%d]' % index) + _wi()), expr_ref(target)
            )
            for target, index in tangent_index.items()
        )
        tangent_staging.append(_work_item_loop_node(staging_lane_body))

    # The trial function's reference gradient, named once for the whole trial
    # loop: it depends on the point and the trial function, not on which column
    # field is being built, so one declaration serves every component -- and a
    # declaration per component would be a redefinition in the same scope.
    trial_reference, trial_physical = _basis_gradient_split_nodes(
        "trial_grad", "trial", dim, directions=directions
    )
    trial_body = list(trial_reference)
    for trial_component in block.column_fields:
        # The geometry, because the trial function's gradient is pushed forward
        # here.  It used to arrive with the state transform, which has moved
        # out to the staging pass above.
        material = list(_geometry_value_nodes(dependencies, dim))
        material.extend(trial_physical)
        material.extend(trial_value_nodes)
        for target_suffix, wanted in _tangent_targets_for_column(
            block, dependencies, dim
        ):
            terms = []
            for kind, axis in _trial_directions(
                dependencies, dim, bool(trial_value_nodes)
            ):
                name = _tangent_entry_name(trial_component, kind, axis, target_suffix)
                if name not in tangent_index:
                    continue
                quantity = "trial_value" if kind == "value" else "trial_grad%d" % axis
                terms.append(
                    "%s * %s"
                    % (quantity, ('tangent[%d]' % tangent_index[name]) + _wi())
                )
            material.append(
                BufferDeclNode(
                    "const s_t",
                    wanted,
                    (),
                    expr_ref(" + ".join(terms) if terms else "s_t(0)"),
                )
            )
        material.extend(
            AssignmentNode(expr_ref(('%s_values' + _wi()) % name), expr_ref(name))
            for row in range(n_fields)
            for _kind, _axis, name in live_test_coefficients(dependencies, row, dim)
        )
        trial_body.append(_work_item_loop_node(material))

        test_reference, test_physical = _basis_gradient_split_nodes(
            "test_grad", "test", dim, directions=directions
        )
        test_body = list(_geometry_value_nodes(dependencies, dim))
        test_body.extend(_test_value_nodes(dependencies))
        test_body.extend(test_physical)
        for row in block.row_fields:
            terms = [
                ('%s_values' + _wi() + ' * %s') % (name, _LOCAL_TEST_FACTOR[kind](axis))
                for kind, axis, name in live_test_coefficients(dependencies, row, dim)
            ]
            if not terms:
                continue
            test_body.append(
                ScatterNode(
                    expr_ref(block.entry(row, trial_component, "test", "trial")),
                    expr_ref("q_weight[q] * det * (%s)" % " + ".join(terms)),
                    "+=",
                )
            )
        trial_body.append(
            _shape_loop_node(
                "test", test_reference + [_work_item_loop_node(test_body)]
            )
        )

    quadrature_body = list(
        _simplex_state_gather_nodes(system, assembled, usage, "contiguous")
    )
    quadrature_body.extend(tangent_staging)
    quadrature_body.append(_shape_loop_node("trial", trial_body))
    quadrature = iterator("q", "int")
    body.append(
        LoopNode(
            LoopKind.QUADRATURE,
            quadrature,
            iteration_range(0, expr_ref("NQ", "quadrature_count")),
            pre_increment(quadrature),
            body=tuple(quadrature_body),
        )
    )
    return tuple(body)


def _closed_form_element_matrix_nodes(
    system,
    rule,
    coefficients,
    dependencies,
    reference_gradients,
    block,
):
    """Every entry of the element matrix, eliminated together, with no loops.

    The shape is SFEM's own `tet4_linear_elasticity_crs_adj`: 144 entries, 178
    temporaries shared across all of them, and not one loop.  That sharing is
    the reason for the shape.  A loop over trial functions can only eliminate
    within one column, so it re-derives for every column what the columns have
    in common -- and on a constant-basis element they have almost everything in
    common, because the geometry and the state are the same for the whole
    element.

    Each column is the flux with the direction taken to be that trial basis
    function.  That substitution is `plans.direct_assembly`, and it is why this
    needs no probing: the column is known at generation time, not discovered at
    run time by applying the operator to a unit vector.
    """
    dim = system.dim
    n_fields = len(system.fields)
    n_shape = int(rule.n_shape)
    assembled = assembled_matrix_dependencies(dependencies)
    directions = tuple(live_gradient_directions(dependencies, dim))
    # In the order the scatter reads them: position is the matrix row or column,
    # value is the kernel stream it belongs to.
    row_streams = _compatible_matrix_stream_indices(
        block.row_fields, n_shape, n_fields
    )
    column_streams = _compatible_matrix_stream_indices(
        block.column_fields, n_shape, n_fields
    )

    body = list(_geometry_value_nodes(assembled, dim))
    body.extend(
        _constant_p1_state_gradient_nodes(
            system, assembled, reference_gradients, "contiguous"
        )
    )
    # Test and trial run over the same space, so one gradient per shape serves
    # both -- the hand-written kernel does the same.
    for shape in range(n_shape):
        body.extend(
            _basis_gradient_nodes(
                "basis%d_grad" % shape,
                shape,
                dim,
                reference_gradients=reference_gradients,
                directions=directions,
            )
        )

    weight = sp.nsimplify(rule.weights[0])
    measure = weight * sp.Symbol("det")
    entries = []
    targets = []
    for trial_local, trial_stream in enumerate(column_streams):
        trial_shape, trial_component = divmod(int(trial_stream), n_fields)
        column = _trial_substituted_coefficients(
            system,
            coefficients,
            trial_component,
            [sp.Symbol("basis%d_grad%d" % (trial_shape, d)) for d in range(dim)],
        )
        for test_local, test_stream in enumerate(row_streams):
            test_shape, row = divmod(int(test_stream), n_fields)
            entry = sum(
                (
                    column[row].gradient[d]
                    * sp.Symbol("basis%d_grad%d" % (test_shape, d))
                    for d in directions
                    if dependencies.gradient_coefficients[row][d]
                ),
                sp.S.Zero,
            )
            entries.append(measure * entry)
            targets.append(test_local * len(column_streams) + trial_local)

    # One elimination over the whole matrix.  Doing it per column would give
    # each column its own temporaries and share nothing between them, which is
    # the loop shape written out flat rather than the closed form.
    temporaries, reduced = sp.cse(
        [kernel_arithmetic(entry) for entry in entries],
        symbols=sp.numbered_symbols("element_matrix_tmp"),
    )
    temporaries = _prune_dead_cse_intermediates(temporaries, reduced)
    body.extend(
        BufferDeclNode("const s_t", str(symbol), (), expr_ref(_sfem_ccode(expression)))
        for symbol, expression in temporaries
    )
    body.extend(
        ScatterNode(
            expr_ref("element_matrix[%d]" % target),
            expr_ref(_sfem_ccode(expression)),
            "=",
        )
        for target, expression in zip(targets, reduced)
    )

    return (
        # `plans.evaluation_strategy` says this element evaluates in closed
        # form, so there is no quadrature loop for the geometry offset to be
        # indexed by -- only the point itself.
        BufferDeclNode("const int", "q", (), expr_ref("0")),
        _work_item_loop_node(tuple(body)),
    )


@dataclass(frozen=True)
class _ElementMatrixShape:
    """What one assembly shape needs at its boundary and how its body is built.

    A table rather than a branch on the strategy: which shapes exist is
    `plans.evaluation_strategy`'s business, and each one that arrived would
    otherwise be another `if` in emission.

    The two boundary flags are what shows at the call site.  A closed-form
    element has its basis gradients and its weight folded into the arithmetic
    and takes no reference tables at all; a quadrature one reads the
    per-point tables; a sum-factorised one reads the one-dimensional factors
    instead, which is what `tensor_product` selects.
    """

    needs_reference_basis: bool
    tensor_product: bool
    build_body: object


_ELEMENT_MATRIX_SHAPES = {
    EvaluationStrategy.EXPANDED: _ElementMatrixShape(
        needs_reference_basis=False,
        tensor_product=False,
        build_body=lambda system, kernel, coefficients, dependencies: (
            _closed_form_element_matrix_nodes(
                system,
                kernel.specialization.quadrature_rule,
                coefficients,
                dependencies,
                kernel.reference_gradients,
                kernel.block,
            )
        ),
    ),
    EvaluationStrategy.QUADRATURE: _ElementMatrixShape(
        needs_reference_basis=True,
        tensor_product=False,
        build_body=lambda system, kernel, coefficients, dependencies: (
            _quadrature_element_matrix_nodes(
                system, coefficients, dependencies, kernel.block
            )
        ),
    ),
    EvaluationStrategy.SUM_FACTORIZED: _ElementMatrixShape(
        needs_reference_basis=True,
        tensor_product=True,
        build_body=lambda system, kernel, coefficients, dependencies: (
            _tensor_element_matrix_nodes(
                system, coefficients, dependencies, kernel.block
            )
        ),
    ),
}


def _reads_shape_values(dependencies):
    """Whether an element-matrix kernel reads the shape *values* at all.

    It does where the form contracts a test function's value or substitutes a
    trial function's, and those are the plan's two sequences.  A form that reads
    neither -- a flux contracting only gradients, which is most of them -- would
    otherwise take a table it never touches, which `test_kernels_are_lean`
    counts and which it caught here.
    """
    return (
        "value" in contracted_test_quantities(dependencies)
        or "value" in substituted_trial_quantities(dependencies)
    )


def _element_matrix_function(system, kernel, coefficients, dependencies):
    """One element-matrix kernel, signature and body.

    Built the way `_local_function` builds an apply, and for the same reason:
    the streams that cross the boundary are `local_kernel_stream_plans`'s
    answer, so the call site and the signature read one plan.  One thing always
    differs -- the output is the element matrix rather than a stream per degree
    of freedom -- and the rest differs by shape, which `_ELEMENT_MATRIX_SHAPES`
    states.
    """
    dim = system.dim
    n_fields = len(system.fields)
    shape = _ELEMENT_MATRIX_SHAPES[kernel.strategy]
    params = list(_local_kernel_count_params(False))
    params.extend(
        _declare_stream(stream)
        for stream in local_kernel_stream_plans(
            assembled_matrix_dependencies(dependencies),
            dim=dim,
            n_fields=n_fields,
            tensor_product=shape.tensor_product,
            uses_gradient_metric=False,
            metric_components=symmetric_metric_component_count(dim),
            stream_layout="contiguous",
            grad_ref_name=lambda d: sfem_simplex_grad_ref_name("grad_ref", d),
            needs_reference_basis=shape.needs_reference_basis,
            reads_shape_values=_reads_shape_values(dependencies),
            output=element_matrix_stream_plan(),
        )
    )
    body = [
        BufferDeclNode("static constexpr int", "ND", (), expr_ref(str(dim))),
        BufferDeclNode("static constexpr int", "NC", (), expr_ref(str(n_fields))),
    ]
    body.extend(shape.build_body(system, kernel, coefficients, dependencies))
    return _print_kernel_function(
        FunctionDefNode(
            kernel.name,
            params=tuple(params),
            body=tuple(body),
            qualifier=_function_qualifier(),
            template_params=("typename s_t", "int NQ", "int NS") + _wi_parameters(),
        )
    )


def _print_kernel_function(node):
    """Render one ``FunctionDefNode``, with the target's vectorize pragma."""
    target = _target()
    policy = target.loop_lowering_policy()
    pragma = target.vectorize_pragma() if policy.vectorize_lane_loop else None
    return retag_constants(
        render_kernel_ast_lines(
            node.name,
            (node,),
            printer=CLikeKernelASTPrinter(vectorize_pragma=pragma or ""),
        )
    )


def _simplex_field_usage(system, dependencies):
    """What each field contributes to each live role.

    See `plans.streams.field_stream_usage`: asking the system-wide question
    instead staged, interpolated and transformed quantities the form never
    reads.
    """
    return {
        (field.name, group.name): field_stream_usage(dependencies, field, group.name)
        for field in system.fields
        for group in _dependency_stream_groups(dependencies)
    }


def _simplex_state_staging_nodes(system, dependencies, usage):
    """Staging buffers, one per quantity accumulated across trial functions."""
    dim = system.dim
    nodes = []
    for field in system.fields:
        for group in _dependency_stream_groups(dependencies):
            stem = field.name + group.symbol_suffix
            read = usage[(field.name, group.name)]
            if read.uses_value:
                nodes.append(
                    BufferDeclNode("s_t", "%s_values" % stem, _width_factors())
                )
            if read.uses_gradient:
                nodes.extend(
                    BufferDeclNode(
                        "s_t", "%s_grad_%d_ref_values" % (stem, d), _width_factors()
                    )
                    for d in range(dim)
                )
    return nodes


def _simplex_state_gather_nodes(system, dependencies, usage,
                                stream_layout="pointer"):
    """Zero the staging buffers, then accumulate over trial functions."""
    dim = system.dim
    nodes = []
    for field_index, field in enumerate(system.fields):
        for group in _dependency_stream_groups(dependencies):
            stem = field.name + group.symbol_suffix
            read = usage[(field.name, group.name)]
            if not read.is_read:
                continue
            # One lane loop for every accumulator this field needs, not one
            # loop each: the lane loop is the vectorised inner loop, so a
            # loop per component emitted a `#pragma omp simd` region per
            # component for stores that belong together.
            zeroed = []
            if read.uses_value:
                zeroed.append(('%s_values' + _wi()) % stem)
            if read.uses_gradient:
                zeroed.extend(
                    ('%s_grad_%d_ref_values' + _wi()) % (stem, d) for d in range(dim)
                )
            nodes.append(
                _work_item_loop_node(
                    [
                        AssignmentNode(expr_ref(target), expr_ref("s_t(0)"))
                        for target in zeroed
                    ]
                )
            )
            # The trial function's coefficients are a row of the stream and its
            # basis is an entry of a table: one address and one value per trial
            # function, both of them the same for every element of the block.
            # They are named between the trial loop and the work-item loop, so
            # the vectorised loop holds the accumulation and nothing else.
            hoisted, coeff = _hoisted_row(
                "coeff_stream",
                ('%s[%s]')
                % (group.name, c_sum(c_product("trial", "NC"), field_index)),
                _stream_slot(stream_layout),
            )
            trial_body = []
            if read.uses_value:
                shape_nodes, trial_shape = _hoisted_value(
                    "trial_shape", "shape[q * NS + trial]"
                )
                hoisted.extend(shape_nodes)
                trial_body.append(
                    ScatterNode(
                        expr_ref(('%s_values' + _wi()) % stem),
                        expr_ref("%s * %s" % (coeff, trial_shape)),
                        "+=",
                    )
                )
            if read.uses_gradient:
                for d in range(dim):
                    gradient_nodes, trial_gradient = _hoisted_value(
                        "trial_grad_%d_ref" % d,
                        "%s[q * NS + trial]"
                        % sfem_simplex_grad_ref_name("grad_ref", d),
                    )
                    hoisted.extend(gradient_nodes)
                    trial_body.append(
                        ScatterNode(
                            expr_ref(('%s_grad_%d_ref_values' + _wi()) % (stem, d)),
                            expr_ref("%s * %s" % (coeff, trial_gradient)),
                            "+=",
                        )
                    )
            nodes.append(
                _shape_loop_node(
                    "trial", hoisted + [_work_item_loop_node(trial_body)]
                )
            )
    return nodes


def _stepped_reference_source(stem, staged, direction_stem, stepped):
    """Where a staged reference quantity is read from, per trial step.

    The plain body reads what the trial-function loop accumulated.  A sampled
    body reads the same thing plus `alpha` times the direction's, which is the
    whole of the affine identity `grad(x + alpha h) = grad x + alpha grad h`
    spelled at the one place the state enters the arithmetic.

    Combining in *reference* space rather than after the geometric map is
    deliberate.  Both are correct, because the map is linear; doing it here
    means the direction needs no physical gradient of its own, so a sampled
    kernel stages one extra reference quantity per component and not one extra
    transform.
    """
    if not stepped:
        return staged
    return "%s + alpha * %s" % (staged, staged.replace(stem, direction_stem, 1))


def _simplex_state_transform_nodes(system, dependencies, usage, stepped=False):
    """Read the staged values back and take them to the physical element."""
    dim = system.dim
    transform_values = []
    for field in system.fields:
        for group in _dependency_stream_groups(dependencies):
            stem = field.name + group.symbol_suffix
            read = usage[(field.name, group.name)]
            # A sampled body folds the direction into the current state, so the
            # direction has no physical gradient of its own and nothing reads
            # one.  Transforming it anyway would be `dim` dead divisions per
            # component per quadrature point.
            if stepped and group.name == "direction":
                continue
            direction_stem = field.name + _STREAM_GROUP_SYNTAX["direction"][0]
            combine = stepped and group.name == "current"
            if read.uses_value:
                transform_values.append(
                    BufferDeclNode(
                        "const s_t", stem, (),
                        expr_ref(_stepped_reference_source(
                            stem,
                            ('%s_values' + _wi()) % stem,
                            direction_stem,
                            combine,
                        )),
                    )
                )
            if read.uses_gradient:
                transform_values.extend(
                    BufferDeclNode(
                        "const s_t",
                        "%s_grad_%d_ref" % (stem, d),
                        (),
                        expr_ref(_stepped_reference_source(
                            stem,
                            ('%s_grad_%d_ref_values' + _wi()) % (stem, d),
                            direction_stem,
                            combine,
                        )),
                    )
                    for d in range(dim)
                )
                transform_values.extend(
                    _physical_gradient_nodes(stem, dim, read.gradient_components)
                )

    # The geometry is prepended only when something reads it, and the phase
    # is dropped entirely when it has no content: an empty lane scope holding
    # nothing but an offset and a determinant is a scope for nothing.
    return (
        tuple(_geometry_value_nodes(dependencies, dim)) + tuple(transform_values)
        if transform_values
        else ()
    )


#: What a local kernel takes before its streams, from two independent facts: how
#: many elements it holds, and whether it evaluates in closed form.
#:
#: A kernel that holds one element counts nothing -- `ne` was read only by the
#: work-item loop it no longer opens.  A stride *between quadrature points* is
#: meaningless where there is one point: every caller passed either a literal zero
#: or a stride that multiplied an index of zero.
_LOCAL_KERNEL_COUNT = {True: ("const int ne",), False: ()}
_LOCAL_KERNEL_STRIDE = {True: (), False: ("const ptrdiff_t geometry_stride",)}


def _local_kernel_count_params(folds_basis):
    return (
        _LOCAL_KERNEL_COUNT[bool(_width_factors())]
        + _LOCAL_KERNEL_STRIDE[bool(folds_basis)]
    )


#: The arguments that match it, for a call site that names its own.
_LOCAL_KERNEL_COUNT_ARG = {True: lambda count: [count], False: lambda count: []}
_LOCAL_KERNEL_STRIDE_ARG = {True: lambda stride: [], False: lambda stride: [stride]}


def _local_kernel_count_args(folds_basis, count, stride):
    return (
        _LOCAL_KERNEL_COUNT_ARG[bool(_width_factors())](count)
        + _LOCAL_KERNEL_STRIDE_ARG[bool(folds_basis)](stride)
    )


def _folds_reference_gradients(system, rule, coefficients, dependencies,
                               gradient_metric, constant_p1_gradient_expansion):
    """Whether the body about to be built reads no reference gradient tables.

    Two bodies do not: a gradient-metric kernel, which has the basis contracted
    into the metric before it is called, and the constant-P1 expansion, whose
    reference gradients are the same number at every quadrature point and are
    emitted as literals.

    Asked here rather than inferred twice.  `_simplex_local_body` selects the
    body and `_local_function` builds the signature, and if they disagree the
    kernel names a table it never reads -- which is what
    `test_kernels_are_lean` counts, and what it caught.
    """
    if gradient_metric is not None:
        return True
    if not constant_p1_gradient_expansion:
        return False
    return _uses_constant_p1_expansion(rule)


def _simplex_local_body(
    system,
    rule,
    coefficients,
    dependencies,
    gradient_metric=None,
    allow_gradient_metric=True,
    constant_p1_gradient_expansion=True,
    stepped=False,
    stream_layout="pointer",
):
    if gradient_metric is None and allow_gradient_metric:
        gradient_metric = simplex_gradient_metric_transformation(system.fields, rule, coefficients, dependencies)
    if gradient_metric is not None:
        return (
            _simplex_gradient_metric_body(
                system, rule, dependencies, gradient_metric, stream_layout
            ),
        )
    if constant_p1_gradient_expansion and _uses_constant_p1_expansion(rule):
        return (
            _constant_p1_expanded_body(
                system,
                rule,
                coefficients,
                dependencies,
                stream_layout,
                stepped,
            ),
        )

    dim = system.dim
    usage = _simplex_field_usage(system, dependencies)

    staging = list(_simplex_state_staging_nodes(system, dependencies, usage))
    staging.extend(
        BufferDeclNode("s_t", "%s_values" % name, _width_factors())
        for row in range(len(system.fields))
        for _kind, _axis, name in live_test_coefficients(dependencies, row, dim)
    )
    gather = _simplex_state_gather_nodes(system, dependencies, usage, stream_layout)
    transform = _simplex_state_transform_nodes(system, dependencies, usage, stepped)

    # EVALUATE_MATERIAL: the constitutive evaluation, staged for the contraction.
    material = []
    material.extend(
        _coefficient_evaluation_nodes(system, coefficients, dependencies)
    )
    material.extend(
        AssignmentNode(
            expr_ref(('%s_values' + _wi()) % name),
            expr_ref(name),
        )
        for row in range(len(system.fields))
        for _kind, _axis, name in live_test_coefficients(dependencies, row, dim)
    )

    # Contract the staged coefficients against each test function.  The test
    # function's own basis is a table entry per test function -- the same value
    # for every element of the block -- so it is named between the test loop and
    # the work-item loop, and the vectorised loop reads a scalar instead of
    # computing `q * NS + test` again per element.
    # `_basis_gradient_split_nodes` owns the push-forward and the three reference
    # spellings, so this reads the one answer instead of naming the table itself:
    # the reference half is hoisted, the contraction with the adjugate stays in
    # the loop.
    test_reference, test_physical = _basis_gradient_split_nodes(
        "test_grad",
        "test",
        dim,
        directions=tuple(live_gradient_directions(dependencies, dim)),
    )
    hoisted_test = list(test_reference)
    test_body = list(_geometry_value_nodes(dependencies, dim))
    value_nodes, test_value_nodes = _hoisted_test_value_nodes(dependencies)
    hoisted_test.extend(value_nodes)
    test_body.extend(test_value_nodes)
    test_body.extend(test_physical)
    for row in range(len(system.fields)):
        terms = [
            ('%s_values' + _wi() + ' * %s') % (name, _LOCAL_TEST_FACTOR[kind](axis))
            for kind, axis, name in live_test_coefficients(dependencies, row, dim)
        ]
        if terms:
            # A sampled body owns `nsteps` element residuals rather than
            # one, so the stream index carries the step.  The streams stay in
            # the same order within a step, so a caller that wants step `k`
            # reads the same slice it always did, offset by `k * NC * NS`.
            stream = c_sum(c_product("test", "NC"), row)
            if stepped:
                stream = c_sum(c_product("step", "NC * NS"), stream)
            # The row this test function accumulates into, named above the lane
            # loop: `test` and `step` are both outer, so the address is the same
            # for every element of the block.
            output_rows, output_row = _hoisted_row(
                "output_row%d" % row,
                "output[%s]" % stream,
                _stream_slot(stream_layout),
                qualifier="s_t *const RSTR",
            )
            hoisted_test.extend(output_rows)
            test_body.append(
                ScatterNode(
                    expr_ref(output_row),
                    expr_ref("q_weight[q] * det * (%s)" % " + ".join(terms)),
                    "+=",
                )
            )

    # Which phases a local kernel runs, and in what order, is the plan's
    # decision.  This supplies the nodes for each and lets the plan sequence
    # them.
    sections = {
        LocalPhase.EVALUATE_TRIAL: (_QUADRATURE_SCOPE, tuple(staging) + tuple(gather)),
        LocalPhase.TRANSFORM_REFERENCE: (_LANE_SCOPE, tuple(transform)),
        LocalPhase.EVALUATE_MATERIAL: (_LANE_SCOPE, tuple(material)),
        LocalPhase.CONTRACT_TEST: (
            _QUADRATURE_SCOPE,
            (
                _shape_loop_node(
                    "test", hoisted_test + [_work_item_loop_node(test_body)]
                ),
            ),
        ),
    }
    quadrature = iterator("q", "int")
    return (
        LoopNode(
            LoopKind.QUADRATURE,
            quadrature,
            iteration_range(0, expr_ref("NQ", "quadrature_count")),
            pre_increment(quadrature),
            body=_assemble_local_phases(sections, stepped),
        ),
    )


class _SubstitutedCoefficient:
    """One coefficient with the direction replaced by a trial basis function.

    `_coefficient_evaluation_nodes` reads only `.value` and `.gradient`, so this
    is all the shape it needs.
    """

    __slots__ = ("value", "gradient")

    def __init__(self, value, gradient):
        self.value = value
        self.gradient = tuple(gradient)


def _trial_substituted_coefficients(
    system, coefficients, trial_component, trial_gradient, trial_value=None
):
    """`coefficients` with the direction taken to be one trial basis function.

    The flux is linear in the direction, so this *is* that trial degree of
    freedom's column -- which is why the matrix needs no probing.  See
    `plans/direct_assembly.py` for the substitution and the check that the
    linearity actually holds.

    `trial_value` is the name the caller gives the trial function's own value,
    for a flux that contracts it as well as its gradient.  A closed-form element
    has none to give and passes nothing.
    """
    field_names = tuple(field.name for field in system.fields)
    substitution = trial_direction_substitution(
        field_names, system.dim, trial_component, trial_gradient, trial_value
    )
    return tuple(
        _SubstitutedCoefficient(
            coefficient.value.subs(substitution),
            [component.subs(substitution) for component in coefficient.gradient],
        )
        for coefficient in coefficients
    )


#: The axis letters a tensor-product element's one-dimensional factors are
#: indexed by, in the order the shape and quadrature indices decompose.
_TENSOR_AXES = ("x", "y", "z")


#: Which of the three reference spellings a basis function has, from the two
#: facts that decide it: whether the element is a tensor product, and whether its
#: reference gradients are constants this emitter already holds.  A table rather
#: than a chain of tests, because `plans.evaluation_strategy` is what names the
#: three and emission only spells the one it is handed.
_BASIS_GRADIENT_SPELLING = {
    (True, True): "sum_factorized",
    (True, False): "sum_factorized",
    (False, True): "quadrature",
    (False, False): "expanded",
}


def _sum_factorized_reference_nodes(name, shape_index, dim):
    """A tensor-product basis function's reference gradient needs no contraction.

    Differentiating a product of one-dimensional factors replaces exactly one of
    them by its derivative.
    """
    return [
        BufferDeclNode(
            "const s_t",
            "%s_ref%d" % (name, k),
            (),
            expr_ref(
                " * ".join(
                    "%s_1d[q_%s * NS1 + %s_%s]"
                    % ("grad" if axis == k else "shape", letter, shape_index, letter)
                    for axis, letter in enumerate(_TENSOR_AXES[:dim])
                )
            ),
        )
        for k in range(dim)
    ]


def _quadrature_reference_nodes(name, shape_index, dim):
    """The table entry for this shape function at this point.

    A value, and not the work item's, so it is named once and the contraction
    reads the name.
    """
    return [
        BufferDeclNode(
            "const s_t",
            "%s_ref%d" % (name, k),
            (),
            expr_ref(
                "%s[q * NS + %s]"
                % (sfem_simplex_grad_ref_name("grad_ref", k), shape_index)
            ),
        )
        for k in range(dim)
    ]


#: How many components the reference half declares: all of them where a gradient
#: is pushed forward, and none where none is.
_BASIS_REFERENCE_EXTENT = {True: lambda dim: dim, False: lambda dim: 0}


_BASIS_REFERENCE_NODES = {
    "sum_factorized": _sum_factorized_reference_nodes,
    "quadrature": _quadrature_reference_nodes,
    #: Constants folded into the arithmetic: no table, so nothing to name.
    "expanded": lambda name, shape_index, dim: [],
}


def _named_reference_gradient(name, shape_index, dim, d, reference_gradients):
    """The push-forward of a reference gradient this emitter has named."""
    return " + ".join(
        "%s_ref%d * adj%d" % (name, k, k * dim + d) for k in range(dim)
    )


def _folded_reference_gradient(name, shape_index, dim, d, reference_gradients):
    """The same push-forward with the reference gradients folded in as rationals."""
    terms = []
    for k in range(dim):
        factor = _reference_gradient_expr(reference_gradients, shape_index, k)
        if factor == 0:
            continue
        terms.append(_scaled_cpp_term(factor, "adj%d" % (k * dim + d)))
    return _sum_cpp_terms(terms)


_BASIS_PHYSICAL_GRADIENT = {
    "sum_factorized": _named_reference_gradient,
    "quadrature": _named_reference_gradient,
    "expanded": _folded_reference_gradient,
}


def _basis_gradient_nodes(
    name,
    shape_index,
    dim,
    reference_gradients=None,
    directions=None,
    tensor_product=False,
):
    """One basis function's physical gradient, in whichever form its element has.

    The same push-forward the test functions get, with the shape index left as
    whatever loop variable the caller is standing in -- `test` for the
    contraction, `trial` for the column being built.

    Three spellings of the reference gradient, and which one applies is the
    element's answer rather than this function's -- it is
    `plans.evaluation_strategy`'s three families, one each:

      EXPANDED        `reference_gradients` are constants, folded into the
                      arithmetic, and no table is read at all
      QUADRATURE      looked up at the quadrature point, `[q * NS + shape]`
      SUM_FACTORIZED  the product of one-dimensional factors, which is what a
                      tensor-product basis function *is*; the caller decomposes
                      the quadrature and shape indices and this reads them

    One owner for all three.  The constant spelling used to be written out again
    inside `_constant_p1_gradient_expanded_body`, where nothing held the two to
    the same chain rule.

    Returned in one list for the callers that place the whole thing at one depth.
    `_basis_gradient_split_nodes` is the same computation with the reference half
    handed back separately, for a caller that hoists it above the work-item loop.
    """
    reference, physical = _basis_gradient_split_nodes(
        name, shape_index, dim, reference_gradients, directions, tensor_product
    )
    return reference + physical


def _basis_gradient_split_nodes(
    name,
    shape_index,
    dim,
    reference_gradients=None,
    directions=None,
    tensor_product=False,
):
    """The same nodes, split into the reference half and the physical half.

    The reference half depends on the quadrature point and the shape function and
    not on the work item, so it belongs above the vectorised loop; the physical
    half contracts it with the adjugate, which is the work item's.  Splitting
    them is what lets a caller standing in a shape loop hoist the first and keep
    the second inside.
    """
    spelling = _BASIS_GRADIENT_SPELLING[
        (bool(tensor_product), reference_gradients is None)
    ]
    pushed = tuple(range(dim)) if directions is None else tuple(directions)
    # A form that pushes no gradient forward names no reference gradient either:
    # `body_force` contracts a test *value*, so its kernel is handed no table and
    # declaring a read of one would name a parameter it does not have.
    reference = list(
        _BASIS_REFERENCE_NODES[spelling](
            name, shape_index, _BASIS_REFERENCE_EXTENT[bool(pushed)](dim)
        )
    )
    nodes = []
    for d in pushed:
        gradient = _BASIS_PHYSICAL_GRADIENT[spelling](
            name, shape_index, dim, d, reference_gradients
        )
        nodes.append(
            BufferDeclNode(
                "const s_t", "%s%d" % (name, d), (), expr_ref("(%s) / det" % gradient)
            )
        )
    return reference, nodes


def _uses_constant_p1_expansion(rule):
    """Whether this rule's element evaluates in closed form.

    One question, about the element: `plans.evaluation_strategy` says a
    lowest-order simplex is EXPANDED, and `constant_p1_simplex_shape_values`
    answers whether this particular rule is the one-point rule that makes the
    basis constant.

    It used to ask five more, all about the *form* -- no value coefficients, no
    field values, test gradients present, trial gradients present -- because the
    body could only fold the reference gradients and a form reading anything else
    had to fall back.  The body folds the shape values and the weight as well
    now, so the strategy is the element's alone, which is what the plan says it
    is.  Those five refusals were why every TET4 kernel of a material that reads
    a field value carried the quadrature body and its tables.
    """
    return constant_p1_simplex_shape_values(rule) is not None


def _reference_gradient_expr(reference_gradients, shape, component):
    return sp.sympify(reference_gradients[int(shape)][int(component)])


def _constant_reference_gradient_sum(reference_gradients, n_shape, dim, expr_for_term):
    terms = []
    for shape in range(n_shape):
        factor = _reference_gradient_expr(reference_gradients, shape, dim)
        if factor == 0:
            continue
        terms.append(_scaled_cpp_term(factor, expr_for_term(shape)))
    return _sum_cpp_terms(terms)


def _constant_p1_state_gradient_nodes(system, dependencies, reference_gradients,
                                      stream_layout="pointer"):
    """The element's state gradients, on an element whose basis is constant.

    Every live role of every field, contracted against the constant reference
    gradients and pushed forward: `u0_grad_0`, `u0_old_grad_0` and the rest,
    named exactly as the lowered form's symbols are, which is what lets a
    coefficient expression be printed against them without translation.

    Shared by the expanded apply and the closed-form element matrix.  They
    stand in different scopes and write different outputs, but the state is the
    same state and is read the same way, so it is read in one place.
    """
    dim = system.dim
    n_fields = len(system.fields)
    groups = _dependency_stream_groups(dependencies)

    # Asked once, up front, rather than inside the loop: the answer is a
    # property of the plan and the field, not of where emission happens to be.
    # Keep the usage record rather than collapsing it to its `uses_gradient`
    # flag: the physical gradient below wants the directions, not the `any()`.
    field_reads = {
        (field.name, group.name): field_stream_usage(
            dependencies, field, group.name
        )
        for field in system.fields
        for group in groups
    }
    nodes = []
    for field_index, field in enumerate(system.fields):
        for group in groups:
            read = field_reads[(field.name, group.name)]
            if not read.uses_gradient:
                continue
            stem = field.name + group.symbol_suffix
            for d in range(dim):
                value = _constant_reference_gradient_sum(
                    reference_gradients,
                    dim + 1,
                    d,
                    lambda shape, group=group, field_index=field_index: (
                        '%s[%d]' + _stream_slot(stream_layout)
                    )
                    % (group.name, shape * n_fields + field_index),
                )
                nodes.append(
                    BufferDeclNode(
                        "const s_t",
                        "%s_grad_%d_ref" % (stem, d),
                        (),
                        expr_ref(value),
                    )
                )
            nodes.extend(_physical_gradient_nodes(stem, dim, read.gradient_components))
    return nodes


def _constant_p1_state_value_nodes(system, dependencies, shape_values,
                                   stream_layout="pointer"):
    """The element's state *values*, on an element whose basis is constant.

    The twin of `_constant_p1_state_gradient_nodes`, and the piece that was
    missing: a form reading a field's value -- a viscoelastic material reads the
    current and the previous state, a body force contracts a test value against
    a source -- went to the general body, which accumulates over trial functions
    with `shape[q * NS + trial]` out of a table.  On a one-point rule over a
    constant basis those shape values are constants, so the accumulation is a
    folded sum and there is no table and no trial loop.

    The symbol is the stem itself, which is what the lowered form's coefficient
    expressions are printed against -- the same naming
    `_simplex_state_transform_nodes` gives the staged version.
    """
    n_fields = len(system.fields)
    groups = _dependency_stream_groups(dependencies)
    nodes = []
    for field_index, field in enumerate(system.fields):
        for group in groups:
            read = field_stream_usage(dependencies, field, group.name)
            if not read.uses_value:
                continue
            stem = field.name + group.symbol_suffix
            terms = [
                _scaled_cpp_term(
                    shape_values[shape],
                    ('%s[%d]' + _stream_slot(stream_layout))
                    % (group.name, shape * n_fields + field_index),
                )
                for shape in range(len(shape_values))
                if shape_values[shape] != 0
            ]
            nodes.append(
                BufferDeclNode(
                    "const s_t", stem, (), expr_ref(_sum_cpp_terms(terms))
                )
            )
    return nodes


def _constant_p1_expanded_body(system, rule, coefficients, dependencies,
                               stream_layout="pointer", stepped=False):
    """The constant-P1 kernel, with every constant of its rule folded in.

    `plans.evaluation_strategy` calls this element's strategy EXPANDED: *no
    quadrature loop and no per-point data at all*.  Three constants stand behind
    that, and this body now folds all three rather than the gradients alone --
    the reference gradients, the shape values and the single quadrature weight,
    from `constant_p1_simplex_reference_gradients`,
    `constant_p1_simplex_shape_values` and `constant_p1_simplex_weight`.  What it
    used to leave behind was `q_weight[q]` in the measure and, for any form that
    reads a field's value or contracts a test value, the whole general body with
    its `shape[q * NS + trial]` table and its trial loop.

    So the reach widened with the folding.  The body was taken only by a form
    that contracts test gradients and nothing else; every other form on a TET4
    fell back to the quadrature body, which is why a `_tet4_` kernel was a
    verbatim copy of the generic one under a different name.

    The test functions are unrolled, because that is what lets their values and
    gradients be constants at all, and the scatter is written per test.
    """
    dim = system.dim
    n_fields = len(system.fields)
    reference_gradients = constant_p1_simplex_reference_gradients(rule)
    shape_values = constant_p1_simplex_shape_values(rule)
    weight = constant_p1_simplex_weight(rule)
    n_shape = len(shape_values)

    # The offset is the work item's alone: one point, so there is no point to
    # stride by, and `q` is not in scope because there is no loop to open it.
    body = list(
        _geometry_value_nodes(dependencies, dim, offset=_work_item_index())
    )
    body.extend(
        _constant_p1_state_value_nodes(
            system, dependencies, shape_values, stream_layout
        )
    )
    body.extend(
        _constant_p1_state_gradient_nodes(
            system, dependencies, reference_gradients, stream_layout
        )
    )
    body.extend(_coefficient_evaluation_nodes(system, coefficients, dependencies))

    # No staging between the coefficients and the contraction.  The quadrature
    # body stages them because the two stand in different loops; here everything
    # is in one work-item scope, so each test function multiplies the coefficient
    # `_coefficient_evaluation_nodes` already named and a `%s_value = %s` alias
    # would be a name for a name.
    directions = tuple(live_gradient_directions(dependencies, dim))
    for test in range(n_shape):
        body.extend(
            _basis_gradient_nodes(
                "test%d_grad" % test,
                test,
                dim,
                reference_gradients=reference_gradients,
                directions=directions,
            )
        )

    # `det` times the rule's one weight, folded: the measure is a constant of
    # the element up to the determinant it cannot know.
    measure = _scaled_cpp_term(weight, "det")
    for test in range(n_shape):
        for row in range(n_fields):
            terms = [
                _CONSTANT_P1_TEST_FACTOR[kind](name, axis, test, shape_values)
                for kind, axis, name in live_test_coefficients(dependencies, row, dim)
            ]
            if terms:
                stream = test * n_fields + row
                body.append(
                    ScatterNode(
                        expr_ref(
                            ('output[%d]' + _stream_slot(stream_layout)) % stream
                        ),
                        expr_ref(
                            "%s * (%s)" % (measure, _sum_cpp_terms(terms))
                        ),
                        "+=",
                    )
                )

    return _expanded_lane_kernel_node(body)


def _expanded_lane_kernel_node(lane_body, name="constant_p1_expanded_body"):
    """The closed-form body's scope: the work items, and no quadrature loop.

    The sibling of `_quadrature_lane_kernel_node`, and the shape
    `plans.evaluation_strategy` asks for -- one point, folded, so there is
    nothing to loop over.  A named node rather than a bare call so the body is
    still one slice that `tests/test_kernel_ast_slice.py` can reach and hold to
    being nodes.
    """
    return _work_item_loop_node(lane_body)


#: What a coefficient of each kind multiplies in the expanded body: the test
#: function's gradient, which is a folded constant pushed through the geometry,
#: or its value, which is a constant of the rule and needs no name at all.
_CONSTANT_P1_TEST_FACTOR = {
    "value": lambda coefficient, axis, test, shape_values: _scaled_cpp_term(
        shape_values[test], coefficient
    ),
    "gradient": lambda coefficient, axis, test, shape_values: "%s * test%d_grad%d"
    % (coefficient, test, axis),
}


#: Where a local phase's statements sit.  A phase is either emitted at
#: quadrature scope or inside the work-item loop; nothing else is needed to
#: place the four phases a residual kernel runs.
_QUADRATURE_SCOPE = "quadrature"
_LANE_SCOPE = "lane"


def _assemble_mesh_phases(sections):
    """Order a mesh operator's phases the way the plan says.

    ``residual_mesh_phase_plans`` states the sequence: gather the element's
    fields, prepare its geometry, call the local kernel, scatter the result.
    This walks that order and asks ``sections`` for the lines of each.

    Unlike the local phases these are still lines rather than nodes, and the
    computations that feed them stay interleaved where they were -- several
    cross phase boundaries, and untangling that is a separate change from
    deciding the order.  What this fixes is that the order was previously
    implicit in the sequence of ``lines.extend`` calls, so nothing stated it
    and nothing could vary it.
    """
    ordered = []
    for phase_plan in residual_mesh_phase_plans(()):
        ordered.extend(sections.get(phase_plan.phase, ()))
    return ordered


def _hoisted_test_value_nodes(dependencies):
    """The test function's value, named above the lane loop where it is read.

    The twin of `_test_value_nodes`, which declared `test_value` inside the
    work-item loop; the shape table does not depend on the work item, so the
    declaration moves out and the loop keeps the name.
    """
    nodes = []
    for quantity in contracted_test_quantities(dependencies):
        if quantity == "value":
            declarations, _ = _hoisted_value("test_value", "shape[q * NS + test]")
            nodes.extend(declarations)
    return nodes, []


def _test_value_nodes(dependencies):
    """The test function's value, when the form contracts one.

    `value_coefficients` already records that per row, and it was simply not
    consulted at the declaration, so a form contracting only test gradients
    still opened its contraction with a shape lookup it never read.

    Returned as nodes rather than answered as a boolean for the same reason
    `_geometry_value_nodes` is: a branch in emission that tests the plan is
    emission deciding what to emit, and handing back a possibly-empty list
    leaves the decision where it belongs.
    """
    nodes = []
    for quantity in contracted_test_quantities(dependencies):
        if quantity == "value":
            nodes.append(
                BufferDeclNode(
                    "const s_t", "test_value", (), expr_ref("shape[q * NS + test]")
                )
            )
    return nodes


#: The forms a coupled residual unit emits, in the order it has always emitted
#: them.
def _published_forms(form_dependencies, unit_name="", mixes_energy_and_residual=False):
    """Those of `RESIDUAL_FORMS` this unit publishes, from the plan.

    The sequence is `plans.residual_structure.published_residual_forms`; this is
    the emitter walking it.  A form absent from it is neither emitted, declared
    nor dispatched to, and an empty sequence emits nothing at all -- which is
    what a unit carrying only the material's whole residual for the merit gets.
    """
    return published_residual_forms(
        form_dependencies, unit_name, mixes_energy_and_residual
    )


def _geometry_value_nodes(dependencies, dim, offset=None):
    """The per-point geometry a body reads, from the plan that decides it.

    `plans.geometry_quantities.local_geometry_quantities` already says which of
    the offset, the determinant and the adjugate a kernel needs, and two sites
    in this emitter consult it.  Four others opened their scope with the offset
    and the determinant unconditionally, so a body that reads neither still
    declared both -- and where the rest of the body was empty as well, the
    scope existed for nothing.  That accounted for 234 of the 375 assignments
    the lean audit found nothing reads.
    """
    nodes = []
    for quantity in local_geometry_quantities(dependencies, dim):
        if quantity.name == "goff":
            nodes.append(
                BufferDeclNode(
                    "const ptrdiff_t",
                    "goff",
                    (),
                    expr_ref(
                        _offset("q", "geometry_stride") if offset is None else offset
                    ),
                )
            )
        elif quantity.name == "determinant":
            nodes.append(
                BufferDeclNode(
                    "const s_t", "det", (), expr_ref("determinant[goff]")
                )
            )
        else:
            nodes.extend(
                BufferDeclNode(
                    "const s_t",
                    "adj%d" % i,
                    (),
                    expr_ref("adjugate[%d][goff]" % i),
                )
                for i in _adjugate_components(dependencies, dim)
            )
    return nodes


def _assemble_local_phases(sections, stepped=False):
    """Order a local kernel's phases the way the plan says, and fuse them.

    ``residual_local_phase_plans`` states the sequence: evaluate the trial
    functions, transform to the physical element, evaluate the material,
    contract against the test functions.  This walks that order and asks
    ``sections`` for the nodes of each, so the emitter contributes statements
    and the plan decides where they go.

    Adjacent phases at lane scope are fused into a single work-item loop
    rather than getting one each.  That is a real scheduling decision and it
    is made here, once, instead of being implied by the order somebody happened
    to append things in: transform and material share a loop because they read
    the same staged values, and splitting them would reload every one.
    """
    body = []
    stepped_body = []
    pending = []
    step_dependent = (
        frozenset(residual_step_dependent_phases()) if stepped else frozenset()
    )

    def flush():
        if not pending:
            return
        target = stepped_body if stepped and in_step[0] else body
        target.append(_work_item_loop_node(tuple(pending)))
        del pending[:]

    # Which side of the trial-step boundary the phases land on.  The boundary
    # is not a new decision about where statements go: the plan already says
    # which phases read the state, and the lane loop already closes between the
    # trial-function accumulation and the transform, because the two are at
    # different scopes.  The step loop opens in that existing seam.
    in_step = [False]
    for phase_plan in residual_local_phase_plans():
        scope, nodes = sections[phase_plan.phase]
        if not nodes:
            continue
        step_phase = phase_plan.phase in step_dependent
        if step_phase != in_step[0]:
            flush()
            in_step[0] = step_phase
        if scope == _LANE_SCOPE:
            pending.extend(nodes)
            continue
        flush()
        (stepped_body if stepped and in_step[0] else body).extend(nodes)
    flush()
    if not stepped_body:
        return tuple(body)
    # The lane loop is inside this, never outside it.  A work item is a SIMD
    # lane, and a lane loop with another loop in it is no longer innermost and
    # does not vectorise -- the same measured reason the stepped objective
    # records for putting its alphas here rather than one level in.
    return tuple(body) + (
        _counted_loop_node(
            "step",
            "nsteps",
            (
                BufferDeclNode(
                    "const s_t", "alpha", (), expr_ref("steps[step]")
                ),
            )
            + tuple(stepped_body),
        ),
    )


def _work_item_loop_node(body):
    """One work-item scope, asked of the bound target.

    The quadrature helper builds exactly one of these; the generic simplex
    body opens five, which is why it is a function rather than inlined.

    The body of this used to live here, and it was the only one of six
    re-spellings of the work-item loop that read the policy and returned a
    node.  It now lives on `TargetPlatform`, where the other five can reach it.

    A temporary this body declares and copies once into a staged buffer is
    fused by `SingleUseCopyPass`, not here: that shape occurs in bodies no
    work-item loop wraps, so the pass sits at the one place every AST is
    rendered rather than at each place one is built.
    """
    return _target().work_item_scope_node(body)


def _shape_loop_node(name, body):
    """A loop over shape functions -- ``trial`` or ``test``."""
    index = iterator(name, "int")
    return LoopNode(
        LoopKind.SHAPE,
        index,
        iteration_range(0, expr_ref("NS", "shape_count")),
        pre_increment(index),
        body=tuple(body),
    )


def _quadrature_lane_kernel_node(lane_body, name="quadrature_lane_body"):
    """The quadrature-over-lane loop nest as a node, ready to nest in a function.

    The lane loop's index, type and vectorisation come from the target's
    lowering policy, so the printed text is the one
    ``Target.work_item_loop_lines`` produces -- the difference is that the
    structure is a tree rather than a list of lines.

    A target whose policy emits no lane loop opens a bare block instead, which
    the IR has no node for; that path comes back as a ``RawLinesNode`` so the
    caller can still treat every kernel body uniformly, and so the gap is
    counted rather than hidden.
    """
    quadrature = iterator("q", "int")

    # The lane is a thread on some targets, an iteration on others; the scope
    # helper answers that, and before BlockNode existed the thread case had no
    # node at all and the whole nest fell back to text.
    work_item = _work_item_loop_node(lane_body)

    return LoopNode(
        LoopKind.QUADRATURE,
        quadrature,
        iteration_range(0, expr_ref("NQ", "quadrature_count")),
        pre_increment(quadrature),
        body=(work_item,),
    )


def _quadrature_lane_kernel_lines(lane_body, indent="  ", name="quadrature_lane_body"):
    """The printed view of :func:`_quadrature_lane_kernel_node`."""
    node = _quadrature_lane_kernel_node(lane_body, name=name)
    target = _target()
    policy = target.loop_lowering_policy()
    pragma = target.vectorize_pragma() if policy.vectorize_lane_loop else None
    ast_lines = render_kernel_ast_lines(
        name,
        (node,),
        printer=CLikeKernelASTPrinter(vectorize_pragma=pragma or ""),
    )
    return ["%s%s" % (indent, line) for line in ast_lines]


def _quadrature_point_data(rule):
    """The geometry offset, the weight and the loop nest of a simplex body on `rule`.  The
    one point of a closed-form element is folded: no stride, no weight table, no loop."""
    weight = constant_p1_simplex_weight(rule)
    if weight is None:
        return _offset("q", "geometry_stride"), "q_weight[q]", _quadrature_lane_kernel_node
    return _work_item_index(), _sfem_ccode(weight), _expanded_lane_kernel_node


def _simplex_gradient_metric_body(system, rule, dependencies, specialization,
                                  stream_layout="pointer"):
    """The constant-P1 simplex gradient-metric kernel body, built as a KernelAST.

    This is the first kernel whose structure is expressed in the IR rather than
    assembled as strings.  The loop nest comes from the plan: every statement
    here is scoped either to the quadrature loop or to the vector lane, which is
    exactly what ``EvaluationStatement.hoist_scope`` records, and the printer
    turns the two ``LoopNode`` objects and their statements into text.

    Expressions remain opaque C strings from ``_sfem_ccode``.  An expression IR
    is a separate subsystem; carrying pre-rendered strings is what keeps this
    step small enough to prove byte-identical.
    """
    dim = system.dim
    field = system.fields[0]
    group = _dependency_stream_group_by_name(dependencies, specialization.stream_group_name)
    field_index = specialization.field_index
    scale = _sfem_ccode(specialization.scale)
    offset, weight, loop_nest = _quadrature_point_data(rule)

    def declare(name, expression):
        return BufferDeclNode("const s_t", name, (), expr_ref(expression))

    body = []
    for trial in range(rule.n_shape):
        body.append(
            declare(
                "coeff_%s_%s_%d" % (group.name, field.name, trial),
                ('%s[%d]' + _stream_slot(stream_layout))
                % (group.name, trial * len(system.fields) + field_index),
            )
        )
    for d in range(dim):
        terms = []
        for trial in range(rule.n_shape):
            factor = specialization.reference_gradient(trial, d)
            if factor == 0:
                continue
            terms.append(
                _scaled_cpp_term(
                    factor,
                    "coeff_%s_%s_%d" % (group.name, field.name, trial),
                )
            )
        body.append(
            declare(
                "%s%s_grad_%d_ref_value" % (field.name, group.symbol_suffix, d),
                _sum_cpp_terms(terms),
            )
        )
    body.append(
        BufferDeclNode(
            "const ptrdiff_t",
            "goff",
            (),
            expr_ref(offset),
        )
    )
    body.append(
        declare(
            "metric_factor",
            weight if scale == "1" else "%s * (%s)" % (weight, scale),
        )
    )
    for left in range(dim):
        for right in range(left, dim):
            body.append(
                declare(
                    "geom_metric%d%d" % (left, right),
                    "metric_factor * geom_metric[%d][goff]"
                    % specialization.metric_component(left, right),
                )
            )
    for left in range(dim):
        terms = []
        for right in range(dim):
            terms.append(
                "%s * %s"
                % (
                    "geom_metric%d%d" % (min(left, right), max(left, right)),
                    "%s%s_grad_%d_ref_value" % (field.name, group.symbol_suffix, right),
                )
            )
        body.append(
            declare(
                "%s%s_metric_grad_%d_ref_value" % (field.name, group.symbol_suffix, left),
                _sum_cpp_terms(terms),
            )
        )
    for test in range(rule.n_shape):
        terms = []
        for left in range(dim):
            test_factor = specialization.reference_gradient(test, left)
            if test_factor == 0:
                continue
            terms.append(
                _scaled_cpp_term(
                    test_factor,
                    "%s%s_metric_grad_%d_ref_value"
                    % (field.name, group.symbol_suffix, left),
                )
            )
        if terms:
            body.append(
                ScatterNode(
                    expr_ref(
                        ('output[%d]' + _stream_slot(stream_layout))
                        % (test * len(system.fields) + field_index),
                        "scatter_target",
                    ),
                    expr_ref(_sum_cpp_terms(terms), "scatter_value"),
                    "+=",
                )
            )

    return loop_nest(body, name="simplex_gradient_metric_body")


def _scaled_cpp_term(factor, expression):
    factor = sp.sympify(factor)
    if factor == 1:
        return expression
    if factor == -1:
        return "-(%s)" % expression
    return "(%s) * (%s)" % (_sfem_ccode(factor), expression)


def _sum_cpp_terms(terms):
    terms = tuple(term for term in terms if term)
    if not terms:
        return "s_t(0)"
    expression = terms[0]
    for term in terms[1:]:
        if term.startswith("-("):
            expression += " - " + term[2:-1]
        else:
            expression += " + " + term
    return expression


def _tensor_local_body(system, prefix, coefficients, dependencies, stream_layout="pointer"):
    """The tensor-product body, built as IR.

    The last body to migrate, and the one whose structure is calls rather than
    loops: fields are evaluated at every quadrature point up front by a helper
    template, contracted per point, then integrated back by another helper.
    """
    dim = system.dim
    n_fields = len(system.fields)
    # One predicate, not two.  uses_determinant already contains uses_adjugate,
    # so "uses_determinant or uses_adjugate" restated it rather than widening
    # it; the offset and the determinant are needed under exactly the same
    # condition.  plans.geometry_quantities owns the derivation now, which is
    # what made the redundancy visible.
    uses_determinant = uses_geometry_offset = uses_geometry_values(dependencies)
    if not dependencies.uses_test_coefficients:
        return ()

    contiguous = stream_layout == "contiguous"
    suffix = "_contiguous" if contiguous else ""
    templates = ("s_t", "NQ", "NS") + _width_factors() + ("ND", "NC")

    nodes = []
    for group, enabled in (
        ("current", dependencies.current),
        ("previous", dependencies.previous),
        ("direction", dependencies.direction),
    ):
        if not enabled:
            continue
        uses_gradient = getattr(dependencies, "%s_gradient" % group)
        nodes.append(
            BufferDeclNode(
                "s_t", "%s_value" % group, (_width_product("NC", "NQ"),)
            )
        )
        if uses_gradient:
            nodes.append(
                BufferDeclNode(
                    "s_t",
                    "%s_grad_ref" % group,
                    (_width_product("NC", "NQ", "ND"),),
                )
            )
            nodes.append(
                CallNode(
                    _micro_kernel("tensor_evaluate%s" % suffix),
                    _micro_kernel_arguments(
                        ("ne", "shape_1d", "grad_1d", group,
                         "%s_value" % group, "%s_grad_ref" % group)
                    ),
                    templates,
                    wrap_arguments=True,
                )
            )
        else:
            nodes.append(
                CallNode(
                    _micro_kernel("tensor_evaluate_value%s" % suffix),
                    _micro_kernel_arguments(
                        ("ne", "shape_1d", group, "%s_value" % group)
                    ),
                    templates,
                    wrap_arguments=True,
                )
            )

    nodes.append(
        BufferDeclNode("s_t", "value_coeff", (_width_product("NC", "NQ"),))
    )
    # One buffer per contracted quantity beyond the value, which is always
    # staged.  `contracted_test_quantities` is the plan's list; a form that
    # contracts no test gradient names no reference-gradient buffer because the
    # sequence does not contain one.
    nodes.extend(
        BufferDeclNode("s_t", "grad_coeff_ref", (_width_product("NC", "NQ", "ND"),))
        for quantity in contracted_test_quantities(dependencies)
        if quantity == "gradient"
    )
    nodes.append(
        BufferDeclNode(
            "static constexpr int", "NQ1", (), expr_ref("integer_root(NQ, ND)")
        )
    )

    quadrature_body = []
    if dim == 2:
        quadrature_body.extend(
            [
                BufferDeclNode("const int", "qx", (), expr_ref("q % NQ1")),
                BufferDeclNode("const int", "qy", (), expr_ref("q / NQ1")),
                BufferDeclNode(
                    "const s_t", "qw", (),
                    expr_ref("q_weight_1d[qx] * q_weight_1d[qy]"),
                ),
            ]
        )
    else:
        quadrature_body.extend(
            [
                BufferDeclNode("const int", "qx", (), expr_ref("q % NQ1")),
                BufferDeclNode("const int", "qy", (), expr_ref("(q / NQ1) % NQ1")),
                BufferDeclNode("const int", "qz", (), expr_ref("q / (NQ1 * NQ1)")),
                BufferDeclNode(
                    "const s_t", "qw", (),
                    expr_ref("q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz]"),
                ),
            ]
        )

    lane_body = []
    if uses_determinant:
        quadrature_body.append(
            BufferDeclNode(
                "const s_t *const RSTR", "det_q", (),
                expr_ref("determinant + q * geometry_stride"),
            )
        )
        lane_body.append(
            BufferDeclNode("const s_t", "det", (), expr_ref('det_q' + _ptr()))
        )
    for i in _adjugate_components(dependencies, dim):
        quadrature_body.append(
            BufferDeclNode(
                "const s_t *const RSTR", "adj_q%d" % i, (),
                expr_ref("adjugate[%d] + q * geometry_stride" % i),
            )
        )
        lane_body.append(
            BufferDeclNode(
                "const s_t", "adj%d" % i, (), expr_ref(('adj_q%d' + _ptr()) % i)
            )
        )
    field_hoists, field_aliases = _tensor_field_alias_nodes(system, dependencies)
    quadrature_body.extend(field_hoists)
    lane_body.extend(field_aliases)
    lane_body.extend(
        _coefficient_evaluation_nodes(system, coefficients, dependencies)
    )
    for row in range(n_fields):
        value = _VALUE_COEFFICIENT_TERM[
            bool(dependencies.value_coefficients[row])
        ](row, None)
        quadrature_body.append(
            BufferDeclNode(
                "s_t *const RSTR", "value_coeff_q%d" % row, (),
                expr_ref(
                    "&value_coeff[%s]"
                    % _width_product(c_group(c_sum(c_product(row, "NQ"), "q")))
                ),
            )
        )
        lane_body.append(
            AssignmentNode(
                expr_ref(('value_coeff_q%d' + _ptr()) % row), expr_ref(value)
            )
        )
        # `contracted_gradient_components` is this question phrased as a range,
        # in its own words: empty when the form contracts only values, so the
        # loop simply does not run.
        for k in contracted_gradient_components(dependencies, dim):
            terms = [
                "adj%d * grad_coeff%d_%d" % (k * dim + d, row, d)
                for d in range(dim)
                if dependencies.gradient_coefficients[row][d]
            ]
            value = "qw * (%s)" % " + ".join(terms) if terms else "s_t(0)"
            quadrature_body.append(
                BufferDeclNode(
                    "s_t *const RSTR", "grad_coeff_ref_q%d_%d" % (row, k), (),
                    expr_ref(
                        "&grad_coeff_ref[%s]"
                        % _width_product(
                            c_group(
                                c_sum(
                                    c_product(
                                        c_group(c_sum(c_product(row, "NQ"), "q")), "ND"
                                    ),
                                    k,
                                )
                            )
                        )
                    ),
                )
            )
            lane_body.append(
                AssignmentNode(
                    expr_ref(('grad_coeff_ref_q%d_%d' + _ptr()) % (row, k)),
                    expr_ref(value),
                )
            )

    quadrature_body.append(_work_item_loop_node(lane_body))
    quadrature = iterator("q", "int")
    nodes.append(
        LoopNode(
            LoopKind.QUADRATURE,
            quadrature,
            iteration_range(0, expr_ref("NQ", "quadrature_count")),
            pre_increment(quadrature),
            body=tuple(quadrature_body),
        )
    )

    entry_point, arguments = _TENSOR_INTEGRATE_BY_QUANTITIES[
        contracted_test_quantities(dependencies)
    ]
    nodes.append(
        CallNode(
            _micro_kernel(entry_point % suffix),
            _micro_kernel_arguments(arguments),
            templates,
            wrap_arguments=True,
        )
    )
    return tuple(nodes)


def _field_evaluation_lines(system, dependencies, indent, tensor):
    if tensor:
        raise AssertionError("tensor aliases are emitted separately")
    dim = system.dim
    lines = []
    groups = _dependency_stream_groups(dependencies)
    for field_index, field in enumerate(system.fields):
        for group in groups:
            read = field_stream_usage(dependencies, field, group.name)
            if not read.is_read:
                continue
            if read.uses_value:
                lines.append(
                    "%ss_t %s%s = s_t(0);"
                    % (indent, field.name, group.symbol_suffix)
                )
            if read.uses_gradient:
                for d in range(dim):
                    lines.append(
                        "%ss_t %s%s_grad_%d_ref = s_t(0);"
                        % (indent, field.name, group.symbol_suffix, d)
                    )
            lines.append("%sfor (int trial = 0; trial < NS; ++trial) {" % indent)
            lines.append(
                ('%s  const s_t coeff = %s[%s]' + _wi() + ';')
                % (indent, group.name, c_sum(c_product("trial", "NC"), field_index))
            )
            if read.uses_value:
                lines.append(
                    "%s  %s%s += coeff * shape[q * NS + trial];"
                    % (indent, field.name, group.symbol_suffix)
                )
            if read.uses_gradient:
                for d in range(dim):
                    lines.append(
                        "%s  %s%s_grad_%d_ref += coeff * %s[q * NS + trial];"
                        % (
                            indent,
                            field.name,
                            group.symbol_suffix,
                            d,
                            sfem_simplex_grad_ref_name("grad_ref", d),
                        )
                    )
            lines.append("%s}" % indent)
            if read.uses_gradient:
                lines.extend(
                    _physical_gradient_lines(
                        field.name + group.symbol_suffix,
                        dim,
                        read.gradient_components,
                        indent,
                    )
                )
    return lines


def _print_statement_nodes(nodes, indent):
    """Render a flat sequence of IR statements at ``indent``.

    The bridge that lets a node builder serve the call sites that still want
    lines: each statement helper produces nodes, and its ``_lines`` variant is
    this function applied to them.
    """
    printer = CLikeKernelASTPrinter()
    return [line for node in nodes for line in printer.print_node(node, indent)]


def _physical_gradient_nodes(stem, dim, directions):
    """The chain rule taking a reference gradient to a physical one, as IR.

    ``grad_d = (sum_k grad_k_ref * adj[k][d]) / det`` -- one declaration per
    physical direction the form reads.  This is the node-producing form;
    ``_physical_gradient_lines`` prints exactly these nodes, so the two cannot
    drift apart.

    `directions` is `plans.streams.FieldStreamUsage.gradient_components`.  It
    used to be `range(dim)` unconditionally, which is why a form contracting the
    divergence built all nine components of a 3D velocity gradient and read
    three.  The sum over `k` stays whole: a physical direction is a combination
    of every reference direction, so narrowing the outer loop does not narrow
    the staging that feeds it.
    """
    return [
        BufferDeclNode(
            "const s_t",
            "%s_grad_%d" % (stem, d),
            (),
            expr_ref(
                "(%s) / det"
                % " + ".join(
                    "%s_grad_%d_ref * adj%d" % (stem, k, k * dim + d)
                    for k in range(dim)
                )
            ),
        )
        for d in directions
    ]


def _physical_gradient_lines(stem, dim, directions, indent):
    """The printed view of :func:`_physical_gradient_nodes`."""
    return _print_statement_nodes(
        _physical_gradient_nodes(stem, dim, directions), indent
    )


def _tensor_field_alias_nodes(system, dependencies):
    """Read one quadrature point's staged field values back out, as IR.

    The tensor-product path evaluates every field at every quadrature point up
    front into flat buffers; this names the slice belonging to the current
    point and lane, then applies the chain rule to it.
    """
    dim = system.dim
    nodes = []
    hoisted = []
    groups = _dependency_stream_groups(dependencies)
    for field_index, field in enumerate(system.fields):
        for group in groups:
            stem = field.name + group.symbol_suffix
            read = field_stream_usage(dependencies, field, group.name)
            if not read.is_read:
                continue
            if read.uses_value:
                hoisted.append(
                    BufferDeclNode(
                        "const s_t *const RSTR",
                        "%s_value_q%d" % (group.name, field_index),
                        (),
                        expr_ref(
                            "&%s_value[%s]"
                            % (
                                group.name,
                                _width_product(
                                    c_group(c_sum(c_product(field_index, "NQ"), "q"))
                                ),
                            )
                        ),
                    )
                )
                nodes.append(
                    BufferDeclNode(
                        "const s_t",
                        stem,
                        (),
                        expr_ref(('%s_value_q%d' + _ptr()) % (group.name, field_index)),
                    )
                )
            if read.uses_gradient:
                hoisted.extend(
                    BufferDeclNode(
                        "const s_t *const RSTR",
                        "%s_grad_ref_q%d_%d" % (group.name, field_index, k),
                        (),
                        expr_ref(
                            "&%s_grad_ref[%s]"
                            % (
                                group.name,
                                _width_product(
                                    c_group(
                                        c_sum(
                                            c_product(
                                                c_group(
                                                    c_sum(
                                                        c_product(field_index, "NQ"), "q"
                                                    )
                                                ),
                                                "ND",
                                            ),
                                            k,
                                        )
                                    )
                                ),
                            )
                        ),
                    )
                    for k in range(dim)
                )
                nodes.extend(
                    BufferDeclNode(
                        "const s_t",
                        "%s_grad_%d_ref" % (stem, k),
                        (),
                        expr_ref(
                            ('%s_grad_ref_q%d_%d' + _ptr()) % (group.name, field_index, k)
                        ),
                    )
                    for k in range(dim)
                )
                nodes.extend(_physical_gradient_nodes(stem, dim, read.gradient_components))
    return tuple(hoisted), tuple(nodes)


def _coefficient_evaluation_lines(system, coefficients, indent, weight, dependencies=None):
    """The printed view of :func:`_coefficient_evaluation_nodes`.

    ``weight`` is accepted and ignored -- the quadrature weight is applied by
    the caller at the accumulation, not here.  It stays in the signature
    because five call sites pass it positionally.
    """
    return _print_statement_nodes(
        _coefficient_evaluation_nodes(system, coefficients, dependencies), indent
    )


def _coefficient_evaluation_nodes(system, coefficients, dependencies=None):
    """Coefficient values and gradients, common-subexpression-eliminated, as IR.

    The sympy-to-C bridge: the CSE temporaries first, then the coefficient
    targets that reference them, each one a scalar declaration.
    """
    expressions = []
    targets = []
    for row, coefficient in enumerate(coefficients):
        if dependencies is None or dependencies.value_coefficients[row]:
            expressions.append(coefficient.value)
            targets.append("value_coeff%d" % row)
        for d, expression in enumerate(coefficient.gradient):
            if dependencies is None or dependencies.gradient_coefficients[row][d]:
                expressions.append(expression)
                targets.append("grad_coeff%d_%d" % (row, d))
    if not expressions:
        return []
    temporaries, reduced = sp.cse(
        [kernel_arithmetic(expression) for expression in expressions],
        symbols=sp.numbered_symbols("residual_tmp"),
    )
    temporaries = _prune_dead_cse_intermediates(temporaries, reduced)
    nodes = [
        BufferDeclNode(
            "const s_t", str(symbol), (), expr_ref(_sfem_ccode(expression))
        )
        for symbol, expression in temporaries
    ]
    nodes.extend(
        BufferDeclNode(
            "const s_t", target, (), expr_ref(_sfem_ccode(expression))
        )
        for target, expression in zip(targets, reduced)
    )
    return nodes


def _geometry_metric_stream_initializer(name, dim):
    return "{%s}" % ", ".join(
        "%s[%d]" % (name, index)
        for index in range(symmetric_metric_component_count(dim))
    )


def _numbered_geometry_metric_stream_initializer(prefix, dim, component_order):
    entries = []
    for left in range(dim):
        for right in range(left, dim):
            entries.append(
                (
                    symmetric_metric_component_index(left, right),
                    symmetric_metric_storage_component_index(
                        dim, left, right, component_order
                    ),
                )
            )
    return ", ".join(
        "%s%d" % (prefix, storage_index)
        for _, storage_index in sorted(entries)
    )


def _indexed_geometry_metric_stream_initializer(name, dim, component_order):
    entries = []
    for left in range(dim):
        for right in range(left, dim):
            entries.append(
                (
                    symmetric_metric_component_index(left, right),
                    symmetric_metric_storage_component_index(
                        dim, left, right, component_order
                    ),
                )
            )
    return ", ".join(
        "%s[%d]" % (name, storage_index)
        for _, storage_index in sorted(entries)
    )


def _geometry_metric_grouping_lines(
    dim,
    determinant_expr,
    adjugate_expr,
    metric_target,
    indent,
    prefix,
    scalar_type="s_t",
):
    lines = ["%sconst %s %s_det = %s;" % (indent, scalar_type, prefix, determinant_expr)]
    for component in range(dim * dim):
        lines.append(
            "%sconst %s %s_adj%d = %s;"
            % (indent, scalar_type, prefix, component, adjugate_expr(component))
        )
    for left in range(dim):
        for right in range(left, dim):
            dot = " + ".join(
                "%s_adj%d * %s_adj%d"
                % (prefix, left * dim + d, prefix, right * dim + d)
                for d in range(dim)
            )
            lines.append(
                "%s%s = (%s) / %s_det;"
                % (
                    indent,
                    metric_target(symmetric_metric_component_index(left, right)),
                    dot,
                    prefix,
                )
            )
    return lines


def _reference_header_files(rules, references_for):
    """The shared headers these rules' tables live in, once each."""
    seen = {}
    for rule in rules:
        for entry in reference_header_files(rule, references_for(rule)):
            seen[entry.path] = entry
    return tuple(seen[path] for path in sorted(seen))


def _reference_includes(rules, references_for):
    """The shared reference headers a source forwards into, once each.

    A rule whose element evaluates in closed form contributes none: its kernels
    name no table, so the header held the accessors for declarations that are
    gone, and the `#include` outlived the last use of what it brings in.  The
    test is the strategy's -- one point -- and not "is this a P1 element", whose
    gradients are constant under a rule of any size while its shape values are
    not.
    """
    seen = []
    for rule in (rule for rule in rules if not _uses_constant_p1_expansion(rule)):
        for line in reference_include_lines(rule, references_for(rule)):
            if line not in seen:
                seen.append(line)
    return tuple(seen)


def _local_header_prologue_lines():
    """What a local kernel header would have brought into a source.

    Two things: the index types -- `idx_t`, `count_t`, `element_idx_t` -- and
    the scalar helpers the emitted arithmetic calls, `pow_2` among them.  A
    source that includes a local header inherits both.  A unit whose only kernel
    is the node-centric merit kernel has no local header, so it takes the same
    prologue directly, and spelling it once keeps the two from drifting.
    """
    return [
        "#if defined(__has_include)",
        '#if __has_include("sfem_base.hpp")',
        '#include "sfem_base.hpp"',
        "#endif",
        "#endif",
        '#include "%s"' % _header("kernel_math"),
    ]


def _operator_source(
    system,
    prefix,
    local_prefix,
    specialization,
    affine_specialization,
    local_name,
    residual_coeffs,
    action_coeffs,
    basis_family=None,
    geometry_family=None,
    matrix_format_plan=None,
    emit_diagnostics=True,
    unit_name="",
    mixes_energy_and_residual=False,
    local_files=("local",),
):
    rule = specialization.quadrature_rule
    dim = system.dim
    n_fields = len(system.fields)
    n_shape = rule.n_shape
    n_qp = rule.n_qp
    vector_size = current_target().effective_vector_size(specialization.vector_size)
    element = rule.element_type.lower()
    tensor_product = is_tensor_product_family(basis_family)
    lines = [
        "#include <type_traits>",
        "#include <cstdint>",
        "#include <cstdlib>",
        "#include <string.h>",
        # Only when a local kernel header was written for this unit.  It is
        # also where the index types reach this source -- `count_t`,
        # `element_idx_t`, `idx_t` -- so a unit without one takes the same
        # prologue directly rather than inheriting it.
        *('#include "%s"' % local_name for _local in local_files),
        *(
            line
            for _absent in ((),) if not local_files
            for line in _local_header_prologue_lines()
        ),
        '#include "%s"' % _header("geometry_kernels"),
        '#include "%s"' % _header("kernel_diagnostics"),
        *_packed_thread_scratch_includes(),
        *_reference_includes(
            (affine_specialization.quadrature_rule, rule),
            sfem_mesh_reference_data,
        ),
        "#if defined(__has_include)",
        '#if __has_include("smesh_types.hpp")',
        '#include "smesh_types.hpp"',
        "#endif",
        "#endif",
        "",
        "#ifdef _OPENMP",
        "#include <omp.h>",
        "#endif",
        "#include <cstdio>",
        "",
    ]
    lines.extend(affine_geometry_stream_helper_lines())
    # Built before the diagnostics rather than after, because the diagnostics
    # describe the kernels below and have to be told which of them exist.
    form_dependencies = {
        "residual": residual_codegen_dependencies(
            system,
            residual_coeffs,
            system.residual_dependencies(),
        ),
        "jacobian_action": residual_codegen_dependencies(
            system,
            action_coeffs,
            system.jacobian_action_dependencies(),
        ),
    }
    if emit_diagnostics:
        lines.extend(
            _residual_diagnostics_lines(
                system, prefix, specialization, form_dependencies["jacobian_action"]
            )
        )
        lines.append("")
    # Which forms publish a kernel is the plan's answer, and the loop walks
    # what it returns: a form that contracts nothing has no element entry
    # point, rather than one wrapping an empty loop nest.
    for form in _published_forms(
        form_dependencies, unit_name, mixes_energy_and_residual
    ):
        dependencies = form_dependencies[form]
        coefficients = residual_coeffs if form == "residual" else action_coeffs
        function = "%s_%s_esoa" % (prefix, form)
        # The element-SoA entry point reaches the same kernel the mesh operator
        # does.  Where this element evaluates in closed form that is the
        # specialisation, which takes no reference data -- so the plan is asked
        # for the streams with the same answer the signature was built with,
        # and the entry point stops fetching three tables to pass them on.
        specialized_block_prefix = _constant_p1_affine_specialized_local_prefix(
            local_prefix, rule
        )
        block_needs_reference_basis = not _uses_constant_p1_expansion(rule)
        # Its block takes the metric, which the entry point then forms from the
        # determinant and the adjugate it is handed.
        gradient_metric = specialized_block_prefix and simplex_gradient_metric_transformation(
            system.fields, rule, coefficients, dependencies
        )
        block = "%s_%s_block" % (
            specialized_block_prefix or local_prefix,
            form,
        )
        # Only where the caller's streams are host memory.  The entry point
        # runs the block on the arrays it is handed, on the calling thread; a
        # device target would hand that loop device pointers and ignore the
        # stream it is given, and there is no element-SoA device kernel for it
        # to launch instead.  The diagnostics above are published either way.
        if not _target().supports_device_kernels:
            scalar_type = "s_t"
            params = list(
                _local_kernel_count_params(_uses_constant_p1_expansion(rule))
            ) + ["const %s *const RSTR determinant" % scalar_type]
            params.extend(
                "const %s *const RSTR %s[%d]"
                % (scalar_type, quantity.name, quantity.components)
                for quantity in local_geometry_quantities(dependencies, dim)
                if quantity.is_indexed
            )
            params.extend(
                "const %s *const RSTR %s[%d]"
                % (scalar_type, role.name, n_fields * n_shape)
                for role in live_field_roles(dependencies)
            )
            params.extend(
                "const %s %s" % (scalar_type, parameter)
                for parameter in dependencies.parameters
            )
            params.append(
                "%s *const RSTR output[%d]"
                % (scalar_type, n_fields * n_shape)
            )
            call_args = _local_kernel_count_args(
                _uses_constant_p1_expansion(rule), "ne", "geometry_stride"
            )
            pre_call_lines = []
            if gradient_metric is not None:
                pre_call_lines.extend(
                    [
                        kernel_constant("NQ", n_qp, indent="  "),
                        *_width_constant_lines(vector_size),
                        "  %s geom_metric_data[%d][%s];"
                        % (
                            scalar_type,
                            gradient_metric.metric_components,
                            _width_product("NQ"),
                        ),
                        "  const %s *const geom_metric[%d] = %s;"
                        % (
                            scalar_type,
                            gradient_metric.metric_components,
                            _geometry_metric_stream_initializer(
                                "geom_metric_data",
                                dim,
                            ),
                        ),
                        "  for (int q = 0; q < NQ; ++q) {",
                        *_work_item_loop_lines("    "),
                        "      const ptrdiff_t goff = %s;" % _quadrature_point_data(rule)[0],
                    ]
                )
                pre_call_lines.extend(
                    _geometry_metric_grouping_lines(
                        dim,
                        "((const s_t *)determinant)[goff]",
                        lambda component: "((const s_t *const *)adjugate)[%d][goff]" % component,
                        lambda component: "geom_metric_data[%d][%s]"
                        % (component, _block_offset("q")),
                        "      ",
                        "metric",
                        scalar_type,
                    )
                )
                pre_call_lines.extend(["    }", "  }"])
            # The plan already decided which streams this kernel takes and in
            # what order, for the signature.  The call reads the same plan
            # rather than re-deriving it, so the two cannot disagree.
            #
            # Spelled per instantiation, not once: a reference table is reached
            # through `ref_<key><scalar>::shape()`, so it needs the concrete
            # scalar.  The parameter list is written in `s_t` and erased by the
            # entry point; the call is not, and using the same name for both
            # emitted `ref_line_p1_q2<s_t>` into an `extern "C"` body, where
            # `s_t` does not exist.
            def stream_arguments(concrete):
                def spell(stream):
                    if stream.role is DataStreamRole.REFERENCE:
                        return quadrature_reference_accessor(
                            rule, stream.name, concrete
                        )
                    return stream.name

                return _stream_call_arguments(
                    local_kernel_stream_plans(
                        dependencies,
                        dim=dim,
                        n_fields=n_fields,
                        tensor_product=tensor_product,
                        uses_gradient_metric=gradient_metric is not None,
                        metric_components=symmetric_metric_component_count(dim),
                        grad_ref_name=lambda d: sfem_simplex_grad_ref_name(
                            "grad_ref", d
                        ),
                        needs_reference_basis=block_needs_reference_basis,
                    ),
                    spell,
                )

            def body(concrete, arguments, _pre=tuple(pre_call_lines),
                     _leading=tuple(call_args)):
                # Every argument goes through `cast_arguments`, including the
                # stream names: it casts what names a parameter and passes
                # anything else through, so the reference accessors -- already
                # concrete expressions -- are left alone.
                spelled = cast_arguments(
                    params,
                    tuple(_leading) + tuple(stream_arguments(concrete)),
                    concrete,
                )
                return list(
                    line.replace("s_t", concrete) for line in _pre
                ) + [
                    "  sfem::codegen::%s<%s>(%s);"
                    % (
                        block,
                        ", ".join(
                            (concrete, str(n_qp), str(n_shape))
                            + tuple(str(vector_size) for _ in _width_factors())
                        ),
                        ", ".join(spelled),
                    ),
                    "  return SFEM_SUCCESS;",
                ]

            lines.extend(
                _runtime_typed_entry_point(function, params, (), body)
            )
        # The operator's product is a team body (`kernel_target`).
        with use_target(kernel_target(form, _target())):
            lines.extend(
                _mesh_operator_source(
                    system,
                    prefix,
                    local_prefix,
                    affine_specialization,
                    specialization,
                    form,
                    dependencies,
                    coefficients,
                    basis_family,
                    geometry_family,
                )
            )
        # The AoS wrapper forwards to the isoparametric SoA kernel, so it
        # goes wherever that goes.  `apply_variants` already records that AoS
        # only ever appears with isoparametric geometry.
        for _aos_mode in geometry_variant_plan(
            None, rule, specialized=False
        ).isoparametric_modes:
            lines.extend(
                _aos_dispatch_source(
                    system,
                    prefix,
                    form,
                    dependencies,
                )
            )
    # Assembly takes the element's own geometry, which is the plan's answer and
    # not this emitter's: an element with an isoparametric kernel assembles
    # through it, and one without has an affine kernel that computes the same
    # numbers on a constant Jacobian.
    for _assembly_mode in geometry_variant_plan(
        None, rule, specialized=False, assembles_matrix=True
    ).assembly_modes:
        lines.extend(
            _scalar_crs_matrix_assembly_source(
                system,
                prefix,
                local_prefix,
                specialization,
                form_dependencies["jacobian_action"],
                action_coeffs,
                basis_family,
                geometry_family,
                matrix_format_plan,
                geometry_mode=_assembly_mode,
            )
        )
    # The node-centric merit kernel, where the unit and the element admit one.
    # It goes in the per-element source rather than the family header because
    # it is both: it needs an orientation, which only the affine simplices
    # have, and it contracts the whole residual, which only the combined unit
    # is.  The family header is shared by every element of a family and by the
    # block units, so a kernel gated on either would generate one file two ways.
    stepped = stepped_residual_dependencies(form_dependencies["residual"])
    material_parameters = tuple(
        str(parameter) for parameter in form_dependencies["residual"].parameters
    )
    for kernel in published_patch_merit_kernels(
        rule,
        unit_name,
        has_parallel_region=_target().parallel_region_pragma() is not None,
    ):
        # Inside the namespace the entry point below names it in.  The
        # surrounding source has closed it by this point, so the kernel opens
        # its own rather than being declared at file scope and called qualified.
        lines.extend(["", "namespace sfem {", "namespace codegen {", ""])
        lines.extend(patch_orientation_table_lines(rule.element_type))
        lines.append("")
        lines.extend(
            patch_merit_kernel_lines(
                system,
                rule,
                residual_coeffs,
                stepped,
                rule.element_type,
                "%s_%s" % (prefix, kernel),
                _print_statement_nodes(
                    _coefficient_evaluation_nodes(system, residual_coeffs, stepped), ""
                ),
                parameters=material_parameters,
            )
        )
        lines.extend(["", "} // namespace codegen", "} // namespace sfem", ""])
        # The entry point over it, built from the same parameter sequence the
        # kernel declared.  Two lists would be one call that compiles and
        # passes the wrong pointer.
        kernel_params = patch_merit_kernel_parameters(
            system, rule, stepped, material_parameters
        )
        kernel_arguments = patch_merit_argument_names(
            system, rule, stepped, material_parameters
        )
        # The entry point carries the geometry and layout markers every mesh
        # kernel's name carries, so the wrapper layer parses it and builds the
        # dimension-generic dispatch for it like any other.  `a` is not a
        # choice: the orientation gate already restricted this kernel to affine
        # simplices.
        lines.append("")
        lines.extend(
            _runtime_typed_entry_point(
                "%s_merit_patch_a_msoa" % prefix,
                list(kernel_params),
                list(kernel_arguments),
                lambda scalar_type, arguments, _name="%s_%s" % (prefix, kernel): [
                    "  return sfem::codegen::%s<%s, geom_t, %d, %d, %d>(%s);"
                    % (_name, scalar_type, n_qp, n_shape, vector_size,
                       ", ".join(arguments)),
                ],
            )
        )
    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _mixed_operator_source(
    system,
    prefix,
    local_prefix,
    local_name,
    cell_specialization,
    compatible_element,
    field_element_types,
    residual_coeffs,
    action_coeffs,
    basis_family=None,
    geometry_family=None,
):
    rule = cell_specialization.quadrature_rule
    element = compatible_element.name.lower()
    lines = [
        "#include <type_traits>",
        '#include "%s"' % local_name,
        *_reference_includes(
            (rule,),
            lambda cell_rule: _mixed_reference_data(
                cell_rule, system, field_element_types, basis_family
            ),
        ),
        '#include "%s"' % _header("kernel_math"),
        '#include "%s"' % _header("geometry_kernels"),
        '#include "%s"' % _header("kernel_diagnostics"),
        "",
        *restrict_prelude(""),
        *_inline_definition_lines(),
        *sfem_scalar_type_fallback(),
        "#ifdef _OPENMP",
        "#include <omp.h>",
        "#endif",
        "",
    ]
    lines.extend(affine_geometry_stream_helper_lines())
    lines.extend(
        _mixed_residual_diagnostics_lines(
            system,
            prefix,
            element,
            cell_specialization,
            field_element_types,
            residual_coeffs,
            action_coeffs,
            basis_family,
        )
    )
    lines.append("")
    form_data = (
        (
            "residual",
            residual_coeffs,
            residual_codegen_dependencies(
                system,
                residual_coeffs,
                system.residual_dependencies(),
            ),
        ),
        (
            "jacobian_action",
            action_coeffs,
            residual_codegen_dependencies(
                system,
                action_coeffs,
                system.jacobian_action_dependencies(),
            ),
        ),
    )
    for form, coefficients, dependencies in form_data:
        # The operator's product is a team body (`kernel_target`).
        with use_target(kernel_target(form, _target())):
            lines.extend(
                _mixed_affine_function(
                    system,
                    prefix,
                    local_prefix,
                    element,
                    rule,
                    AFFINE_MODE,
                    # Through the target, as every other mesh operator's width
                    # is.  Passed raw, a device mixed kernel declared `VS = 16`
                    # and blocked its staging over sixteen elements while the
                    # micro-kernels it calls hold one, so it handed a scalar entry
                    # point a lane-blocked tile -- which nvcc rejects, and which
                    # would have computed the wrong numbers had it compiled.
                    current_target().effective_vector_size(
                        cell_specialization.vector_size
                    ),
                    field_element_types,
                    form,
                    dependencies,
                    basis_family,
                )
            )
            lines.extend(
                _mixed_isoparametric_function(
                    system,
                    prefix,
                    local_prefix,
                    element,
                    rule,
                    ISOPARAMETRIC_MODE,
                    # Through the target, as every other mesh operator's width
                    # is.  Passed raw, a device mixed kernel declared `VS = 16`
                    # and blocked its staging over sixteen elements while the
                    # micro-kernels it calls hold one, so it handed a scalar entry
                    # point a lane-blocked tile -- which nvcc rejects, and which
                    # would have computed the wrong numbers had it compiled.
                    current_target().effective_vector_size(
                        cell_specialization.vector_size
                    ),
                    field_element_types,
                    form,
                    coefficients,
                    dependencies,
                    basis_family,
                    geometry_family,
                )
            )
    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _mixed_reference_data(cell_rule, system, field_element_types, basis_family=None):
    if is_tensor_product_family(basis_family):
        data = (
            SfemReferenceData("q_weight_1d", cell_rule.tensor_product_weights_1d),
        )
        for element_type in _mixed_tensor_reference_element_types(
            cell_rule,
            system,
            field_element_types,
        ):
            data += sfem_tensor_product_field_reference_data(
                element_type,
                cell_rule,
                _tensor_reference_prefix(element_type),
            )
    else:
        data = (SfemReferenceData("q_weight", cell_rule.weights),)
        for element_type in _mixed_simplex_reference_element_types(
            cell_rule,
            system,
            field_element_types,
        ):
            data += sfem_simplex_field_reference_data(
                element_type,
                cell_rule,
                _simplex_reference_prefix(element_type),
            )
    return data


def _mixed_tensor_reference_element_types(cell_rule, system, field_element_types):
    seen = set()
    element_types = []
    for element_type in (cell_rule.element_type,) + tuple(
        _field_element_type(field, cell_rule, field_element_types)
        for field in system.fields
    ):
        element_type = str(element_type).upper()
        if element_type in seen:
            continue
        seen.add(element_type)
        element_types.append(element_type)
    return tuple(element_types)


def _mixed_simplex_reference_element_types(cell_rule, system, field_element_types):
    seen = set()
    element_types = []
    for element_type in (cell_rule.element_type,) + tuple(
        _field_element_type(field, cell_rule, field_element_types)
        for field in system.fields
    ):
        element_type = str(element_type).upper()
        if element_type in seen:
            continue
        seen.add(element_type)
        element_types.append(element_type)
    return tuple(element_types)


def _tensor_reference_prefix(element_type):
    return str(element_type).lower()


def _simplex_reference_prefix(element_type):
    return str(element_type).lower()


def _mixed_tensor_cell_reference_alias_lines(prefix, reference_stage, cell_rule):
    reference_prefix = _tensor_reference_prefix(cell_rule.element_type)
    return [
        "  const s_t *const %s_shape_1d = %s;"
        % (
            reference_stage,
            quadrature_reference_accessor(cell_rule, "%s_shape_1d" % reference_prefix),
        ),
        "  const s_t *const %s_grad_1d = %s;"
        % (
            reference_stage,
            quadrature_reference_accessor(cell_rule, "%s_grad_1d" % reference_prefix),
        ),
    ]


def _mixed_simplex_cell_reference_alias_lines(prefix, reference_stage, cell_rule):
    reference_prefix = _simplex_reference_prefix(cell_rule.element_type)
    return [
        "  const s_t *const %s_cell_grad_ref_%d = %s;"
        % (
            reference_stage,
            d,
            quadrature_reference_accessor(
                cell_rule,
                sfem_simplex_grad_ref_name("%s_grad_ref" % reference_prefix, d),
            ),
        )
        for d in range(cell_rule.dim)
    ]


def _mixed_affine_function(
    system,
    prefix,
    local_prefix,
    element,
    cell_rule,
    reference_stage,
    vector_size,
    field_element_types,
    form,
    dependencies,
    basis_family=None,
):
    dim = system.dim
    layout = MixedFieldLayout.create(system, cell_rule, field_element_types)
    params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
    ]
    params.extend(mesh_geometry_parameters(dependencies, dim))
    params.extend("const s_t %s" % parameter for parameter in dependencies.parameters)
    params.extend(_mixed_mesh_dependency_params(layout, dependencies))
    params.append("const ptrdiff_t out_stride")
    for field_group in layout.groups:
        if field_group.components == 1:
            params.append("s_t *const RSTR %s_out" % field_group.name)
        else:
            params.append(
                "s_t *const RSTR %s_out[%d]"
                % (field_group.name, field_group.components)
            )

    params = with_team_element_range(params, _target())
    impl = "%s_%s_%s_affine_mesh_mixed_impl" % (prefix, element, form)
    block = "%s_%s_block" % (local_prefix, form)
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename s_t, typename g_t>",
        _target().mesh_function_line(impl),
    ]
    for index, param in enumerate(params):
        lines.append("    %s%s" % (param, "," if index + 1 < len(params) else ""))
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", cell_rule.n_qp, indent="  "),
            kernel_constant("CELL_NS", cell_rule.n_shape, indent="  "),
            kernel_constant("NS", "CELL_NS", indent="  "),
            kernel_constant("NC", layout.n_reference_fields, indent="  "),
            kernel_constant("N_FIELD_STREAMS", layout.total_streams, indent="  "),
            *_width_constant_lines(vector_size),
            discard_unused("nnodes", indent="  "),
            discard_unused("nelements", indent="  "),
        ]
    )
    if not publishes_kernel(dependencies):
        return []
    lines.extend(
        _mixed_reference_pointer_lines(
            system,
            cell_rule,
            dependencies,
            "  ",
            field_element_types,
            basis_family,
        )
    )
    field_element_lines, field_element_arrays = _mixed_field_element_alias_lines(
        layout,
        cell_rule,
        field_element_types,
        basis_family,
        "  ",
    )
    lines.extend(field_element_lines)
    lines.extend(
        [
            "",
            *_mesh_loop_lines(),
        ]
    )
    for role in live_field_roles(dependencies):
        lines.append(
            "    s_t b%s[N_FIELD_STREAMS]%s;" % (role.name, _wi_extent())
        )
    lines.extend(
        [
            "    s_t boutput[N_FIELD_STREAMS]%s;" % _wi_extent(),
        ]
    )
    field_gather = _mixed_field_gather_lines(system, layout, dependencies, "    ", field_element_arrays)
    if field_gather:
        lines.extend(["", *field_gather])
    lines.extend(["", *_zero_block_output_lines("boutput", layout.total_streams, "    ")])
    affine_geometry_streams = tuple(
        "adj%d" % i
        for i in _adjugate_components(dependencies, dim)
    ) + ("det0",)
    affine_geometry_stream_indices = {
        stream: index for index, stream in enumerate(affine_geometry_streams)
    }
    lines.extend(_affine_geometry_stream_conversion_lines(affine_geometry_streams, "    "))
    lines.extend(
        line
        for _buffer in _geometry_buffer_arguments(
            dependencies, dim, {"adjugate": "badjugate"}
        )
        for line in (
            "    const s_t *badjugate[ND * ND];",
            "    for (int component = 0; component < ND * ND; ++component) {",
            "      badjugate[component] = bageom_streams[component];",
            "    }",
        )
    )
    block_stream_lines, block_stream_args = _mixed_block_stream_pointer_lines(
        layout,
        dependencies,
        "    ",
        cell_rule,
        field_element_types,
        basis_family,
        force_contiguous=True,
    )
    lines.extend(block_stream_lines)
    block_function = "%s_contiguous" % block if not block_stream_lines else block
    call_args = list(_local_kernel_count_args(False, "ne", "0")) + [
        "bageom_streams[%d]"
        % affine_geometry_stream_indices["det0"],
    ]
    call_args.extend(
        _geometry_buffer_arguments(dependencies, dim, {"adjugate": "badjugate"})
    )
    call_args.extend(_mixed_reference_call_args(cell_rule, dependencies, basis_family))
    call_args.extend(
        block_stream_args[group.name]
        for group in _dependency_stream_groups(dependencies)
    )
    call_args.extend(map(str, dependencies.parameters))
    call_args.append(block_stream_args["output"])
    lines.extend(
        [
            "",
            "    %s%s(%s);"
            % (
                block_function,
                _micro_kernel_template(shape="CELL_NS"),
                ", ".join(call_args),
            ),
            "",
        ]
    )
    lines.extend(_mixed_field_atomic_scatter_lines(system, layout, "    ", field_element_arrays))
    lines.extend(
        [
            "  }",
            *_target().success_return_lines(),
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )

    function = "%s_%s_%s_a_msoa" % (prefix, element, form)
    call_args = ["nelements", "nnodes", "elements"]
    call_args.extend(mesh_geometry_argument_names(dependencies, dim))
    call_args.extend(map(str, dependencies.parameters))
    call_args.extend(_mixed_mesh_dependency_call_args(layout, dependencies))
    call_args.append("out_stride")
    call_args.extend("%s_out" % group.name for group in layout.groups)
    call_args = with_team_element_range_arguments(call_args, _target())
    lines.extend(
        _runtime_typed_entry_point(
            function,
            params,
            call_args,
            lambda scalar_type, arguments: list(
                _target().mesh_launch_lines(impl, "%s, geom_t" % scalar_type, arguments)
            ),
        )
    )
    return lines


def _mixed_isoparametric_function(
    system,
    prefix,
    local_prefix,
    element,
    cell_rule,
    reference_stage,
    vector_size,
    field_element_types,
    form,
    coefficients,
    dependencies,
    basis_family=None,
    geometry_family=None,
):
    dim = system.dim
    layout = MixedFieldLayout.create(system, cell_rule, field_element_types)
    params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
        "const geom_t *const *const RSTR points",
    ]
    params.extend("const s_t %s" % parameter for parameter in dependencies.parameters)
    params.extend(_mixed_mesh_dependency_params(layout, dependencies))
    params.append("const ptrdiff_t out_stride")
    for field_group in layout.groups:
        if field_group.components == 1:
            params.append("s_t *const RSTR %s_out" % field_group.name)
        else:
            params.append(
                "s_t *const RSTR %s_out[%d]"
                % (field_group.name, field_group.components)
            )
    params = with_team_element_range(params, _target())
    impl = "%s_%s_%s_isoparametric_mesh_mixed_impl" % (prefix, element, form)
    block = "%s_%s_block" % (local_prefix, form)
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename s_t>",
        _target().mesh_function_line(impl),
    ]
    for index, param in enumerate(params):
        lines.append("    %s%s" % (param, "," if index + 1 < len(params) else ""))
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", cell_rule.n_qp, indent="  "),
            kernel_constant("CELL_NS", cell_rule.n_shape, indent="  "),
            kernel_constant("NS", "CELL_NS", indent="  "),
            kernel_constant("NC", layout.n_reference_fields, indent="  "),
            kernel_constant("N_FIELD_STREAMS", layout.total_streams, indent="  "),
            *_width_constant_lines(vector_size),
            discard_unused("nnodes", indent="  "),
            discard_unused("nelements", indent="  "),
        ]
    )
    if not publishes_kernel(dependencies):
        return []
    tensor_product = is_tensor_product_family(basis_family)
    tensor_product_geometry = is_tensor_product_family(geometry_family)
    if tensor_product:
        lines.extend(_mixed_tensor_cell_reference_alias_lines(prefix, reference_stage, cell_rule))
    else:
        lines.extend(_mixed_simplex_cell_reference_alias_lines(prefix, reference_stage, cell_rule))
    field_element_lines, field_element_arrays = _mixed_field_element_alias_lines(
        layout,
        cell_rule,
        field_element_types,
        basis_family,
        "  ",
    )
    lines.extend(field_element_lines)
    coordinate_element_lines, coordinate_element_array = (
        _coordinate_element_alias_lines(
            dim,
            cell_rule.n_shape,
            cell_rule.element_type,
            "  ",
        )
        if tensor_product_geometry
        else ([], "elements")
    )
    lines.extend(coordinate_element_lines)
    lines.extend(
        [
            *_mesh_loop_lines(),
            "    s_t bcoordinates[ND * CELL_NS]%s;" % _wi_extent(),
            "    s_t badjugate_data[ND * ND][%s];" % _width_product("NQ"),
            "    s_t bdeterminant[%s];" % _width_product("NQ"),
        ]
    )
    for role in live_field_roles(dependencies):
        lines.append(
            "    s_t b%s[N_FIELD_STREAMS]%s;" % (role.name, _wi_extent())
        )
    lines.extend(
        [
            "    s_t boutput[N_FIELD_STREAMS]%s;" % _wi_extent(),
        ]
    )
    lines.extend(["", *_coordinate_gather_lines(dim, "    ", coordinate_element_array)])
    field_gather = _mixed_field_gather_lines(system, layout, dependencies, "    ", field_element_arrays)
    if field_gather:
        lines.extend(["", *field_gather])
    lines.extend(["", *_zero_block_output_lines("boutput", layout.total_streams, "    ")])
    if tensor_product_geometry:
        lines.append("")
        lines.extend(
            tensor_product_gradient_isoparametric_geometry_lines(
                dim=dim,
                n_shape=cell_rule.n_shape,
                n_qp=cell_rule.n_qp,
                local_prefix=local_prefix,
                coordinate_streams="bcoordinates",
                contiguous_coordinate_streams=True,
                adjugate_target=lambda component, index: (
                    "badjugate_data[%d][%s]" % (component, index)
                ),
                determinant_target=lambda index: (
                    "bdeterminant[%s]" % index
                ),
                adjugate_streams=tuple(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                determinant_stream="bdeterminant",
                shape_name="%s_shape_1d" % reference_stage,
                grad_name="%s_grad_1d" % reference_stage,
            )
        )
    else:
        lines.extend(
            [
                "",
                "    s_t *badjugate_streams[ND * ND] = {%s};"
                % ", ".join(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                "    for (int q = 0; q < NQ; ++q) {",
            ]
        )
        # The cell's coordinates and its reference gradients, named above the
        # work-item loop: `dim * dim` Jacobian entries each read the same
        # `n_shape * dim` rows and table entries, and every one of them is the
        # same for every element of the block.
        coordinate_row = {}
        reference_name = {}
        for shape in range(cell_rule.n_shape):
            for i in range(dim):
                declarations, coordinate_row[(shape, i)] = _hoisted_row_lines(
                    "const s_t *const RSTR",
                    "coordinate_row%d" % (shape * dim + i),
                    "bcoordinates[%d]" % (shape * dim + i),
                    "      ",
                )
                lines.extend(declarations)
        for j in range(dim):
            for shape in range(cell_rule.n_shape):
                reference_name[(j, shape)] = "cell_grad_ref%d_%d" % (j, shape)
                lines.append(
                    "      const s_t %s = %s_cell_grad_ref_%d[%s];"
                    % (
                        reference_name[(j, shape)],
                        reference_stage,
                        j,
                        c_sum(c_product("q", "CELL_NS"), shape),
                    )
                )
        lines.extend(_work_item_loop_lines("      "))
        for i in range(dim):
            for j in range(dim):
                terms = [
                    "%s%s * %s"
                    % (
                        coordinate_row[(shape, i)],
                        _wi(),
                        reference_name[(j, shape)],
                    )
                    for shape in range(cell_rule.n_shape)
                ]
                lines.append(
                    "        const s_t J%d%d = %s;"
                    % (i, j, " + ".join(terms))
                )
        lines.extend(_isoparametric_geometry_assignment_lines(dim, "        ", cell_rule))
        lines.extend(["      }", "    }"])
    lines.extend([""])
    lines.extend(
        _mixed_reference_pointer_lines(
            system,
            cell_rule,
            dependencies,
            "    ",
            field_element_types,
            basis_family,
        )
    )
    lines.append(
        "    const s_t *const badjugate[ND * ND] = {%s};"
        % ", ".join("badjugate_data[%d]" % i for i in range(dim * dim))
    )
    block_stream_lines, block_stream_args = _mixed_block_stream_pointer_lines(
        layout,
        dependencies,
        "    ",
        cell_rule,
        field_element_types,
        basis_family,
        force_contiguous=True,
    )
    lines.extend(block_stream_lines)
    block_function = "%s_contiguous" % block if not block_stream_lines else block
    call_args = list(
        _local_kernel_count_args(False, "ne", _work_item_block_stride())
    ) + ["bdeterminant"]
    call_args.extend(
        _geometry_buffer_arguments(dependencies, dim, {"adjugate": "badjugate"})
    )
    call_args.extend(_mixed_reference_call_args(cell_rule, dependencies, basis_family))
    call_args.extend(
        block_stream_args[group.name]
        for group in _dependency_stream_groups(dependencies)
    )
    call_args.extend(map(str, dependencies.parameters))
    call_args.append(block_stream_args["output"])
    lines.extend(
        [
            "",
            "    %s%s(%s);"
            % (
                block_function,
                _micro_kernel_template(shape="CELL_NS"),
                ", ".join(call_args),
            ),
            "",
        ]
    )
    lines.extend(_mixed_field_atomic_scatter_lines(system, layout, "    ", field_element_arrays))
    lines.extend(
        [
            "  }",
            *_target().success_return_lines(),
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )
    function = "%s_%s_%s_i_msoa" % (prefix, element, form)
    call_args = ["nelements", "nnodes", "elements", "points"]
    call_args.extend(map(str, dependencies.parameters))
    call_args.extend(_mixed_mesh_dependency_call_args(layout, dependencies))
    call_args.append("out_stride")
    call_args.extend("%s_out" % group.name for group in layout.groups)
    call_args = with_team_element_range_arguments(call_args, _target())
    lines.extend(
        _runtime_typed_entry_point(
            function,
            params,
            call_args,
            lambda scalar_type, arguments: list(
                _target().mesh_launch_lines(impl, scalar_type, arguments)
            ),
        )
    )
    return lines


def _mixed_stream_component_offsets(layout):
    group_component_begin = {}
    component_begin = 0
    for group in layout.groups:
        group_component_begin[group.name] = component_begin
        component_begin += group.components

    offsets = []
    for field_index, field in enumerate(layout.fields):
        group = layout.group_for_field(field_index)
        component = int(getattr(field, "component", 0))
        component_offset = group_component_begin[group.name] + component
        offsets.extend(component_offset for _ in range(layout.n_shape(field_index)))
    return tuple(offsets)






def _mixed_triplet_group_names_from_prefix(prefix, layout):
    marker = "_form_2_"
    groups = tuple(group.name for group in layout.groups)
    if marker not in prefix:
        return groups, groups

    suffix = prefix.split(marker, 1)[1]
    for row in groups:
        row_prefix = "%s_" % row
        if not suffix.startswith(row_prefix):
            continue
        column = suffix[len(row_prefix) :]
        if column in groups:
            return (row,), (column,)
    return (), ()


def _residual_diagnostics_lines(system, prefix, specialization, action_dependencies):
    rule = specialization.quadrature_rule
    diagnostics = [
        (
            "%s_residual_esoa" % prefix,
            residual_diagnostic_cost(system),
            system.residual_dependencies(),
            "residual",
        )
    ]
    # The blocks that publish a kernel, which is the same list
    # `generate_coupled_residual_sfem_files` asks the plan to carry.  Advertising
    # a `KernelDiagnostics` record for a block that was never emitted describes a
    # kernel nothing can call.
    block_expressions = published_jacobian_blocks(system, action_dependencies)
    for block in block_expressions:
        # What a block is called is the plan's decision, not this function's.
        block_plan = jacobian_block_plan(block)
        diagnostics.append(
            (
                "%s_%s" % (prefix, block_plan.name),
                jacobian_block_diagnostic_cost(system, block),
                system.dependencies_for_expressions((block.expression,)),
                block_plan.name,
            )
        )
    diagnostics.append(
        (
            "%s_jacobian_action_esoa" % prefix,
            jacobian_action_diagnostic_cost(system),
            system.jacobian_action_dependencies(),
            "jacobian_action",
        )
    )
    lines = []
    for public_name, cost, dependencies, form_name in diagnostics:
        if lines:
            lines.append("")
        lines.extend(
            _kernel_diagnostics_lines(
                system,
                public_name,
                cost,
                specialization,
                dependencies,
                form_name=form_name,
            )
        )
    return lines


def _mixed_residual_diagnostics_lines(
    system,
    prefix,
    element,
    specialization,
    field_element_types,
    residual_coeffs,
    action_coeffs,
    basis_family,
):
    diagnostics = (
        (
            "%s_%s_residual_esoa" % (prefix, element),
            residual_diagnostic_cost(system),
            residual_codegen_dependencies(
                system,
                residual_coeffs,
                system.residual_dependencies(),
            ),
            "residual",
        ),
        (
            "%s_%s_jacobian_action_esoa" % (prefix, element),
            jacobian_action_diagnostic_cost(system),
            residual_codegen_dependencies(
                system,
                action_coeffs,
                system.jacobian_action_dependencies(),
            ),
            "jacobian_action",
        ),
    )
    lines = []
    for public_name, cost, dependencies, form_name in diagnostics:
        if lines:
            lines.append("")
        lines.extend(
            _mixed_kernel_diagnostics_lines(
                system,
                public_name,
                cost,
                specialization,
                field_element_types,
                dependencies,
                basis_family,
                form_name=form_name,
            )
        )
    return lines


def _mixed_kernel_diagnostics_lines(
    system,
    public_name,
    cost,
    specialization,
    field_element_types,
    dependencies,
    basis_family,
    form_name="",
):
    rule = specialization.quadrature_rule
    layout = MixedFieldLayout.create(system, rule, field_element_types)
    return _kernel_diagnostics_lines(
        system,
        public_name,
        cost,
        specialization,
        dependencies,
        field_streams=layout.total_streams,
        reference_data=_mixed_reference_data(rule, system, field_element_types, basis_family),
        form_name=form_name,
    )


def _kernel_diagnostics_lines(
    system,
    public_name,
    cost,
    specialization,
    dependencies,
    *,
    field_streams=None,
    reference_data=None,
    form_name="",
):
    rule = specialization.quadrature_rule
    n_fields = len(system.fields)
    if field_streams is None:
        field_streams = n_fields * rule.n_shape
    geometry_streams = system.dim * system.dim + 1
    if reference_data is None:
        reference_data = sfem_reference_data(rule)
    reference_scalars, quadrature_weight_scalars = reference_data_traffic(
        reference_data
    )
    variable_name = "%s_diagnostics_data" % public_name
    # What the element costs beyond its material evaluation.  These two were
    # literal zeros here, which made `total_flops` report the constitutive cost
    # alone for every kernel this emitter prints.
    flops = element_flops_plan(
        form_name,
        rule.element_type,
        system.dim,
        rule.n_qp,
        rule.n_shape,
        n_fields,
        rule,
        cost.flops,
    )
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "static const KernelDiagnostics %s = {" % variable_name,
        '  "%s",' % public_name,
        '  "%s",' % rule.element_type,
        "  %d," % system.dim,
        "  %d," % rule.n_qp,
        "  %d," % rule.n_shape,
        "  %d," % specialization.vector_size,
        "  %d," % rule.order,
        "  %d," % cost.adds,
        "  %d," % cost.muls,
        "  %d," % cost.divs,
        "  %d," % cost.sqrts,
        "  %d," % cost.pows,
        "  %d," % cost.exps,
        "  %d," % cost.logs,
        "  %d," % cost.trigs,
        "  %d," % cost.loads,
        "  %d," % cost.stores,
        "  %d," % cost.flops,
        "  %d," % flops.affine_mesh_flops_per_element,
        "  %d," % flops.isoparametric_mesh_flops_per_element,
        "  %d," % cost.temporaries,
        "  %d," % cost.estimated_registers,
        "  %d," % geometry_streams,
        "  %d," % reference_scalars,
        "  %d," % quadrature_weight_scalars,
        "  %d," % len(dependencies.parameters),
        "  %d,"
        % (
            field_streams
            * (int(dependencies.current) + int(dependencies.previous))
        ),
        "  %d," % (field_streams if dependencies.direction else 0),
        "  %d," % field_streams,
        "  1,",
        "  1,",
        "  1.0,",
        "  1.0,",
        "  8.0,",
        "  12.0,",
        "  16.0,",
        "  20.0,",
        "  20.0,",
        "  24.0,",
        "  1.0,",
        "  1.0",
        "};",
        "",
        "} // namespace codegen",
        "} // namespace sfem",
        "",
        'extern "C" const sfem::codegen::KernelDiagnostics *%s(void) {'
        % _target().entry_point_name("%s_diagnostics" % public_name),
        "  return &sfem::codegen::%s;" % variable_name,
        # Only the record is published.  See the note in
        # `emitters/energy_codegen.py`: the intensity and print-rate helpers
        # take the record and live in `kernel_diagnostics.hpp`, so wrapping
        # each of them per kernel named a call the caller can already spell.
        "}",
    ]
    return lines


#: How each stream layout is spelled.  Which layout it is belongs to
#: `plans.streams.field_stream_layout`; a lane-major tile the kernel indexes
#: directly against an array of pointers is C, and stays here.
_STREAM_HELPER_SUFFIX = {
    DataStreamLayout.AOS: "_contiguous",
    DataStreamLayout.SOA: "",
}

_STREAM_PARAMETER = {
    DataStreamLayout.AOS: (
        lambda qualifier, name, total: "%s %s[%d]%s"
        % (qualifier, name, total, _wi_extent())
    ),
    DataStreamLayout.SOA: (
        lambda qualifier, name, total: "%s *const RSTR %s[%d]"
        % (qualifier, name, total)
    ),
}


def _aos_field_stream_argument(layout, field_index, field, group, shape_name):
    """An offset into the tile: no pointer array to declare."""
    return "%s + %d" % (group.name, layout.offset(field_index)), ()


def _soa_field_stream_argument(layout, field_index, field, group, shape_name):
    """A pointer array, declared here and passed by name."""
    name = "%s_%s_streams" % (group.name, field.name)
    return name, (
        "  const s_t *const %s[%s] = {%s};"
        % (name, shape_name, _field_stream_initializer(layout, field_index, group.name)),
    )


def _aos_output_stream_argument(layout, row, field, offset, shape_name):
    return "output + %d" % offset, ()


def _soa_output_stream_argument(layout, row, field, offset, shape_name):
    name = "%s_output_streams" % field.name
    return name, (
        "  s_t *const %s[%s] = {%s};"
        % (
            name,
            shape_name,
            _indexed_stream_range_initializer("output", offset, layout.n_shape(row)),
        ),
    )


_FIELD_STREAM_ARGUMENT = {
    DataStreamLayout.AOS: _aos_field_stream_argument,
    DataStreamLayout.SOA: _soa_field_stream_argument,
}
_OUTPUT_STREAM_ARGUMENT = {
    DataStreamLayout.AOS: _aos_output_stream_argument,
    DataStreamLayout.SOA: _soa_output_stream_argument,
}


#: Which contraction entry point a tensor-product kernel calls, per the test
#: quantities it contracts onto.  The one that takes the reference gradients and
#: the one that does not are different functions, and a kernel that declared the
#: gradient buffer and called the entry point without it -- or the reverse --
#: would not compile.  Keying both off one plan answer is what makes that
#: unrepresentable rather than merely true.
#: The extent of each staged coefficient buffer, in the kernel's own constants.
#: Which of them exist is `plans.dependencies.staged_test_quantities`; how many
#: elements each holds is emission's, because `NQ` and `ND` are this text's.
_STAGED_COEFFICIENT_BUFFER = {
    "value": ("value_coeff", lambda: _width_product("NQ")),
    "gradient": ("grad_coeff_ref", lambda: _width_product("NQ", "ND")),
}


#: Which contraction reads those buffers, and with what arguments.  The same
#: question `_TENSOR_INTEGRATE_BY_QUANTITIES` below answers for the IR path,
#: spelled for the field-prefixed buffers this body stages and for the shape
#: tables it indexes by reference.  The helper's contiguous suffix is appended
#: at the call, so the stem here names the contraction rather than the variant.
_TENSOR_INTEGRATE_CALL_BY_QUANTITIES = {
    ("value",): (
        "tensor_integrate_value",
        "      %(ne)sfield_shape_1d[%(i)d], %(f)s_value_coeff, %(out)s);",
    ),
    ("value", "gradient"): (
        "tensor_integrate",
        "      %(ne)sfield_shape_1d[%(i)d], field_grad_1d[%(i)d], "
        "%(f)s_value_coeff, %(f)s_grad_coeff_ref, %(out)s);",
    ),
}


_TENSOR_INTEGRATE_BY_QUANTITIES = {
    ("value",): (
        "tensor_integrate_value%s",
        ("ne", "shape_1d", "value_coeff", "output"),
    ),
    ("value", "gradient"): (
        "tensor_integrate%s",
        ("ne", "shape_1d", "grad_1d", "value_coeff", "grad_coeff_ref", "output"),
    ),
    # A form with no value coefficient still stages `value_coeff` and still
    # calls the contraction that reads it; only the gradient half is optional.
    ("gradient",): (
        "tensor_integrate%s",
        ("ne", "shape_1d", "grad_1d", "value_coeff", "grad_coeff_ref", "output"),
    ),
}


def _mixed_test_value_declaration(axis, field, test, reference_index,
                                  n_shape_name, dim):
    """The test function's value at this point."""
    return "      const s_t test_value_%s_%d = field_shape[%d][%s];" % (
        field, test, reference_index, c_sum(c_product("q", n_shape_name), test)
    )


def _mixed_test_gradient_declaration(axis, field, test, reference_index,
                                     n_shape_name, dim):
    """One physical derivative of it, mapped through the adjugate."""
    terms = [
        "fgref[%s][%s] * adj%d"
        % (
            c_sum(c_product(reference_index, "ND"), k),
            c_sum(c_product("q", n_shape_name), test),
            k * dim + axis,
        )
        for k in range(dim)
    ]
    return "      const s_t test_grad%d_%s_%d = (%s) / det;" % (
        axis, field, test, " + ".join(terms)
    )


#: What a mixed body declares for a coefficient of each kind.  Which kinds are
#: live is `plans.dependencies.live_test_coefficients`; these are the two
#: declarations, one per kind.
_MIXED_TEST_DECLARATION = {
    "value": _mixed_test_value_declaration,
    "gradient": _mixed_test_gradient_declaration,
}


#: The same, in a mixed body, where the test function's name carries the field
#: and the test index because several spaces share one kernel.
_MIXED_TEST_FACTOR = {
    "value": lambda axis, field, test: "test_value_%s_%d" % (field, test),
    "gradient": lambda axis, field, test: "test_grad%d_%s_%d" % (axis, field, test),
}

#: A row's value-coefficient contribution to the quadrature buffer, or the zero
#: that stands in its place.  The buffer exists for every row whatever the form
#: needs, so unlike the staging above this cannot be an absent entry -- a row
#: with no value coefficient writes a zero rather than writing nothing.
_VALUE_COEFFICIENT_TERM = {
    True: lambda row, column: "qw * det * %s" % column_coefficient(
        "value_coeff%d" % row, column
    ),
    False: lambda row, column: "s_t(0)",
}


def column_coefficient(coefficient, column):
    """One column pass's copy of a tangent coefficient.

    The tensor-product element matrix used to open one trial loop per column
    field, and each of them recomputed the whole trial-independent preamble: the
    tensor indices, the quadrature weight, nine adjugate offsets, the trial
    function's reference gradient, and its physical gradient with three
    divisions by the determinant.  None of that depends on the column, so the
    three loops are now one and share it.

    What does depend on the column is the coefficient each pass contracts into,
    so the name carries it.  `None` means there is only one pass and the name
    stays as it was, which is what every other caller wants.
    """
    return _COLUMN_COEFFICIENT[column is None](coefficient, column)


_COLUMN_COEFFICIENT = {
    True: lambda coefficient, column: coefficient,
    False: lambda coefficient, column: "%s_c%d" % (coefficient, column),
}

#: Which of a tensor integration's arguments belong to one column pass.  The
#: output is the matrix column this pass fills; the two coefficient buffers are
#: what it filled during the shared quadrature loop.  Everything else -- the
#: work-item count and the one-dimensional tables -- is the element's.
_INTEGRATE_COLUMN_ARGUMENTS = frozenset(("value_coeff", "grad_coeff_ref"))


def _integrate_argument(argument, column):
    return _INTEGRATE_ARGUMENT[argument in _INTEGRATE_COLUMN_ARGUMENTS](
        argument, column
    )


_INTEGRATE_ARGUMENT = {
    True: lambda argument, column: column_coefficient(argument, column),
    False: lambda argument, column: (
        "column" if argument == "output" else argument
    ),
}


#: What a coefficient of each kind multiplies, in a local body.  The plan says
#: which coefficients are live and what they are called; this is the test
#: function's half of the product, which is the body's own spelling.
_LOCAL_TEST_FACTOR = {
    "value": lambda axis: "test_value",
    "gradient": lambda axis: "test_grad%d" % axis,
}


def _blocked_adjugate_array_lines(dependencies, dim, extent, indent):
    """The block's adjugate as a pointer array, where the kernel reads one.

    Which per-point geometry a lane body reads is
    `plans.geometry_quantities.local_geometry_quantities`, and a form that maps
    no reference gradient reads no adjugate -- so the sequence is empty and
    nothing is declared, rather than a branch declining to declare it.

    That module's own docstring records this being asked as
    `if dependencies.uses_adjugate:` at some twenty sites; these were two of the
    four left.
    """
    return [
        "%sconst s_t *const b%s[%s] = {%s};"
        % (
            indent,
            quantity.name,
            extent,
            ", ".join(
                "b%s_data[%d]" % (quantity.name, component)
                for component in range(quantity.components)
            ),
        )
        for quantity in local_geometry_quantities(dependencies, dim)
        if quantity.name == "adjugate"
    ]


def _mesh_operator_source(
    system,
    prefix,
    local_prefix,
    affine_specialization,
    isoparametric_specialization,
    form,
    dependencies,
    coefficients,
    basis_family=None,
    geometry_family=None,
):
    rule = affine_specialization.quadrature_rule
    dim = system.dim
    n_fields = len(system.fields)
    n_shape = rule.n_shape
    n_qp = rule.n_qp
    vector_size = current_target().effective_vector_size(affine_specialization.vector_size)
    tensor_product = is_tensor_product_family(basis_family)
    specialized_prefix = _constant_p1_affine_specialized_local_prefix(
        local_prefix,
        rule,
    )
    gradient_metric = (
        None
        if tensor_product or specialized_prefix is None
        else simplex_gradient_metric_transformation(
            system.fields,
            rule,
            coefficients,
            dependencies,
        )
    )
    uses_cached_affine_metric = _uses_cached_affine_metric(gradient_metric)
    # The aliases go when nothing reads them: a gradient-metric loop has the
    # basis contracted into the metric before the call, and a closed-form one has
    # the whole reference basis folded into the kernel.  A specialisation exists
    # for any P1 rule -- its gradients are constant however many points it
    # carries -- but it folds only under the one-point rule, so the question is
    # the strategy's and not the specialisation's.
    omit_simplex_reference_basis_inputs = (
        gradient_metric is not None or _uses_constant_p1_expansion(rule)
    )
    shape_order = gather_shape_order(rule.element_type, dim, n_shape, tensor_product)
    field_stream_order = streams_in_shape_order(
        tuple(range(n_fields * n_shape)),
        n_fields,
        shape_order,
    )
    impl = "%s_%s_a_msoa_impl" % (prefix, form)
    # Wherever a specialisation exists, which is wherever this element evaluates
    # in closed form.  It used to be routed to only when a gradient metric had
    # been isolated, so on every other form the specialised kernel was emitted,
    # never called, and -- having nothing to specialise before the shape values
    # and the weight were folded -- byte-identical to the generic one.
    block_prefix = specialized_prefix if specialized_prefix is not None else local_prefix
    block = "%s_%s_block" % (block_prefix, form)
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename s_t, typename g_t>",
        _target().mesh_function_line(impl),
    ]
    params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
    ]
    params.extend(
        mesh_geometry_parameters(
            dependencies,
            dim,
            gradient_metric.metric_components if uses_cached_affine_metric else None,
        )
    )
    params.extend(
        "const s_t %s" % parameter for parameter in dependencies.parameters
    )
    params.extend(_mesh_stream_parameters(dependencies, system.fields))
    params = with_team_element_range(params, _target())
    for index, param in enumerate(params):
        lines.append(
            "    %s%s" % (param, "," if index + 1 < len(params) else "")
        )
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_shape, indent="  "),
            kernel_constant("NC", n_fields, indent="  "),
            *_width_constant_lines(vector_size),
            discard_unused("nnodes", indent="  "),
            discard_unused("nelements", indent="  "),
        ]
    )
    fast_path_body = _simplex_metric_scalar_affine_fast_path_body(
        system,
        rule,
        dependencies,
        gradient_metric,
    )
    if fast_path_body is not None:
        lines.extend(fast_path_body)
        lines.extend(
            [
                "",
                "  return SFEM_SUCCESS;",
                "}",
                "",
                "} // namespace codegen",
                "} // namespace sfem",
                "",
            ]
        )
        function = "%s_%s_a_msoa" % (prefix, form)
        lines.extend(
            _affine_mesh_public_wrapper_lines(
                function,
                impl,
                params,
                uses_cached_affine_metric,
                gradient_metric,
                dependencies,
                system,
                dim,
            )
        )
        lines.extend(
            _simplex_metric_scalar_affine_aos_wrapper_lines(
                function,
                system,
                rule,
                dependencies,
                gradient_metric,
            )
        )
        for _packed_form in packed_kernel_forms(form):
            lines.extend(
                _scalar_packed_affine_jacobian_action_source(
                    system,
                    prefix,
                    local_prefix,
                    affine_specialization,
                    dependencies,
                    coefficients,
                    basis_family,
                )
            )
            lines.extend(
                _scalar_packed_affine_jacobian_action_source(
                    system,
                    prefix,
                    local_prefix,
                    affine_specialization,
                    dependencies,
                    coefficients,
                    basis_family,
                    two_pass=True,
                )
            )
        # Iterated, not tested: a constant-P1 simplex publishes no
        # isoparametric kernel, because its affine one computes the same
        # numbers from a Jacobian that does not vary over the cell.
        for _isoparametric_mode in geometry_variant_plan(
            None, rule, specialized=False
        ).isoparametric_modes:
            lines.extend(
                _isoparametric_mesh_operator_source(
                    system,
                    prefix,
                    local_prefix,
                    isoparametric_specialization,
                    form,
                    dependencies,
                    coefficients,
                    basis_family,
                    geometry_family,
                )
            )
        return lines
    lines.extend(
        _mesh_reference_alias_lines(
            prefix,
            rule,
            AFFINE_MODE,
            emit_reference_basis=not omit_simplex_reference_basis_inputs,
        )
    )
    field_shape_order = _single_field_shape_order(n_shape, n_fields, field_stream_order)
    field_element_lines, field_element_array = _single_field_element_alias_lines(
        n_shape,
        field_shape_order,
        "  ",
    )
    lines.extend(field_element_lines)
    lines.extend(
        [
            "",
            *_mesh_loop_lines(),
        ]
    )
    for role in live_field_roles(dependencies):
        lines.append(
            "    s_t b%s[NC * NS]%s;" % (role.name, _wi_extent())
        )
    if gradient_metric is not None and not uses_cached_affine_metric:
        lines.append(
            "    s_t bgeom_metric_data[%d]%s;"
            % (gradient_metric.metric_components, _wi_extent())
        )
    lines.extend(
        [
            "    s_t boutput[NC * NS]%s;" % _wi_extent(),
        ]
    )
    # The element loop runs four phases.  MeshPhasePlan states which and in
    # what order; this collects the lines of each and lets the plan sequence
    # them.  The computations between them stay where they are: several
    # cross phases -- block_stream_args is built here and consumed at the
    # call -- and moving them would be a different change.
    gather, geometry, local_call, scatter = [], [], [], []
    gather.extend(_field_gather_lines(system, dependencies, "    ", field_element_array))
    gather.extend(["", *_zero_block_output_lines("boutput", n_fields * n_shape, "    "), ""])
    block_stream_lines, block_stream_args = _single_field_block_stream_arguments(
        dependencies,
        n_fields * n_shape,
        field_stream_order,
        "    ",
        force_contiguous=bool(field_element_lines),
    )
    gather.extend(block_stream_lines)
    block_function = "%s_contiguous" % block if not block_stream_lines else block
    # Which geometry streams an affine kernel carries, and in what order, is
    # `plans.geometry_quantities`: the cached metric, or the adjugate when the
    # form needs one, followed by the determinant.  This site and one more
    # spelled the same three cases as a nested ternary.
    affine_geometry = local_geometry_streams(
        dependencies,
        dim,
        gradient_metric.metric_components if uses_cached_affine_metric else None,
    )
    affine_geometry_streams = tuple(name for name, _role in affine_geometry)
    affine_geometry_stream_indices = {
        stream: index for index, stream in enumerate(affine_geometry_streams)
    }
    geometry.extend(_affine_geometry_stream_conversion_lines(affine_geometry_streams, "    "))
    geometry.extend(_affine_adjugate_alias_lines(affine_geometry, "    "))
    if uses_cached_affine_metric:
        geometry.append(
            "    const s_t *const bgeom_metric[%d] = {%s};"
            % (
                gradient_metric.metric_components,
                _indexed_geometry_metric_stream_initializer(
                    "bageom_streams",
                    dim,
                    getattr(
                        gradient_metric,
                        "affine_geometry_component_order",
                        "upper_column_major",
                    ),
                ),
            )
        )
        geometry.append(
            "    static const s_t cached_affine_metric_q_weight[1] = {s_t(1)};"
        )
    elif gradient_metric is not None:
        geometry.extend(["", *_work_item_loop_lines("    ")])
        geometry.extend(
            _geometry_metric_grouping_lines(
                dim,
                ('bageom_streams[%d]' + _ptr())
                % affine_geometry_stream_indices["det0"],
                lambda component: ('bageom_streams[%d]' + _ptr())
                % affine_geometry_stream_indices["adj%d" % component],
                lambda component: ('bgeom_metric_data[%d]' + _wi()) % component,
                "      ",
                "metric",
            )
        )
        geometry.append("    }")
        geometry.append(
            "    const s_t *const bgeom_metric[%d] = %s;"
            % (
                gradient_metric.metric_components,
                _geometry_metric_stream_initializer(
                    "bgeom_metric_data",
                    dim,
                ),
            )
        )
    call_args = _local_kernel_count_args(
        _uses_constant_p1_expansion(rule), "ne", "0"
    )
    call_args.extend(
        _stream_call_arguments(
            _block_stream_plans(
                dependencies,
                dim,
                n_fields,
                tensor_product,
                gradient_metric,
                needs_reference_basis=not _uses_constant_p1_expansion(rule),
            ),
            lambda stream: _block_call_argument(
                stream,
                AFFINE_MODE,
            _affine_block_names(
                affine_geometry_stream_indices, uses_cached_affine_metric, block_stream_args
            ),
            ),
        )
    )
    local_call.extend(
        [
            "",
            "    %s%s(%s);"
            % (block_function, _micro_kernel_template(), ", ".join(call_args)),
            "",
        ]
    )
    scatter.extend(_field_atomic_scatter_lines(system, "    ", field_element_array))
    lines.extend(
        _assemble_mesh_phases(
            {
                MeshPhase.GATHER: gather,
                MeshPhase.GEOMETRY: geometry,
                MeshPhase.LOCAL_CALL: local_call,
                MeshPhase.SCATTER: scatter,
            }
        )
    )
    lines.extend(
        [
            "  }",
            "",
            *_target().success_return_lines(),
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )
    function = "%s_%s_a_msoa" % (prefix, form)
    call_args = ["nelements", "nnodes", "elements"]
    call_args.extend(
        mesh_geometry_argument_names(
            dependencies,
            dim,
            gradient_metric.metric_components
            if uses_cached_affine_metric
            else None,
        )
    )
    call_args.extend(map(str, dependencies.parameters))
    call_args.extend(_mesh_stream_arguments(dependencies, system.fields))
    call_args = with_team_element_range_arguments(call_args, _target())
    lines.extend(
        _runtime_typed_entry_point(
            function,
            params,
            call_args,
            lambda scalar_type, arguments: list(
                _target().mesh_launch_lines(impl, "%s, geom_t" % scalar_type, arguments)
            ),
        )
    )
    for _packed_form in packed_kernel_forms(form):
        lines.extend(
            _scalar_packed_affine_jacobian_action_source(
                system,
                prefix,
                local_prefix,
                affine_specialization,
                dependencies,
                coefficients,
                basis_family,
            )
        )
        lines.extend(
            _scalar_packed_affine_jacobian_action_source(
                system,
                prefix,
                local_prefix,
                affine_specialization,
                dependencies,
                coefficients,
                basis_family,
                two_pass=True,
            )
        )
    # Iterated, not tested: a constant-P1 simplex publishes no
    # isoparametric kernel, because its affine one computes the same
    # numbers from a Jacobian that does not vary over the cell.
    for _isoparametric_mode in geometry_variant_plan(
        None, rule, specialized=False
    ).isoparametric_modes:
        lines.extend(
            _isoparametric_mesh_operator_source(
                system,
                prefix,
                local_prefix,
                isoparametric_specialization,
                form,
                dependencies,
                coefficients,
                basis_family,
                geometry_family,
            )
        )
    for _packed_form in packed_kernel_forms(form):
        lines.extend(
            _scalar_packed_jacobian_action_source(
                system,
                prefix,
                local_prefix,
                isoparametric_specialization,
                dependencies,
                coefficients,
                basis_family,
                geometry_family,
            )
        )
        lines.extend(
            _scalar_packed_jacobian_action_source(
                system,
                prefix,
                local_prefix,
                isoparametric_specialization,
                dependencies,
                coefficients,
                basis_family,
                geometry_family,
                two_pass=True,
            )
        )
    return lines


def _aos_dispatch_source(system, prefix, form, dependencies):
    # The AoS entry point forwards to the SoA one, which the target names --
    # so this call has to name it the same way.  `_runtime_typed_entry_point`
    # already names the forwarder itself; only the callee was left logical, and
    # it went unnoticed because the materials compiled so far publish no AoS
    # dispatch for an element that also has one.
    target = _target().entry_point_name("%s_%s_i_msoa" % (prefix, form))
    function = "%s_%s_i_maos" % (prefix, form)
    n_fields = len(system.fields)
    lines = []
    params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
        "const geom_t *const *const RSTR points",
        "const s_t *const RSTR parameters",
    ]
    params.extend(
        "const s_t *const RSTR %s" % role.name
        for role in live_field_roles(dependencies)
    )
    params.append("s_t *const RSTR output")
    # The arguments are offsets into the interleaved buffers rather than the
    # buffers themselves, so they are spelled per instantiation: pointer
    # arithmetic needs the concrete element type, which `void *` does not
    # carry.  The target is itself a runtime-typed entry point now, so the
    # width is passed straight through rather than selecting a suffixed twin.
    def _forward(scalar_type, _arguments):
        arguments = ["nelements", "nnodes", "elements", "points"]
        arguments.extend(
            "((const %s *)parameters)[%d]" % (scalar_type, index)
            for index, parameter in enumerate(system.parameters)
            if parameter in dependencies.parameters
        )
        for role in live_field_roles(dependencies):
            arguments.append(str(n_fields))
            arguments.extend(
                "(const %s *)%s + %d" % (scalar_type, role.name, index)
                for index in range(n_fields)
            )
        arguments.append(str(n_fields))
        arguments.extend(
            "(%s *)output + %d" % (scalar_type, index) for index in range(n_fields)
        )
        # ... and pass whatever the target appends, which the callee now takes
        return [
            "  return %s(scalar_bytes, %s);"
            % (
                target,
                ", ".join(
                    list(arguments)
                    + [
                        parameter.split()[-1].lstrip("*")
                        for parameter in _target().entry_point_suffix_parameters()
                    ]
                ),
            ),
        ]

    lines.extend(_runtime_typed_entry_point(function, params, (), _forward))
    return lines


def _compatible_matrix_field_indices_from_prefix(prefix, system, element_type):
    fields = tuple(system.fields)
    names = tuple(field.name for field in fields)
    marker = "_form_2_"
    if marker not in prefix:
        all_indices = tuple(range(len(fields)))
        return all_indices, all_indices

    suffix = prefix.split(marker, 1)[1]
    element_suffix = "_%s" % str(element_type).lower()
    if suffix.endswith(element_suffix):
        suffix = suffix[: -len(element_suffix)]

    for row_index, row_name in sorted(
        enumerate(names),
        key=lambda item: len(item[1]),
        reverse=True,
    ):
        row_prefix = "%s_" % row_name
        if not suffix.startswith(row_prefix):
            continue
        column_name = suffix[len(row_prefix) :]
        if column_name in names:
            return (row_index,), (names.index(column_name),)

    all_indices = tuple(range(len(fields)))
    return all_indices, all_indices








def _crs_find_cols_lines(function_base, n_shape):
    lines = [
        "%s void %s_find_cols(" % (_function_qualifier(), function_base),
        "    const idx_t *const RSTR targets,",
        "    const idx_t *const RSTR row,",
        "    const int lenrow,",
        "    idx_t *const RSTR ks) {",
    ]
    if n_shape <= 10:
        lines.append("#pragma unroll(%d)" % n_shape)
    lines.extend(
        [
            "  for (int d = 0; d < %d; ++d) {" % n_shape,
            "    ks[d] = 0;",
            "  }",
            "  for (int k = 0; k < lenrow; ++k) {",
        ]
    )
    if n_shape <= 10:
        lines.append("#pragma unroll(%d)" % n_shape)
    lines.extend(
        [
            "    for (int d = 0; d < %d; ++d) {" % n_shape,
            "      ks[d] += row[k] < targets[d];",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    return lines


def _crs_reduction_lines(reduction_policy, lhs, rhs, indent, pragma_indent=None):
    """How the plan's reduction policy is spelled for this target."""
    if str(reduction_policy) != "atomic_add":
        raise ValueError(
            "unsupported CRS reduction policy '%s'; the emitter can spell "
            "atomic_add only" % reduction_policy
        )
    return _scatter_add_lines(lhs, rhs, indent, pragma_indent)


def _scalar_crs_matrix_scatter_lines(function_base, n_shape, assembly=None):
    """Scatter one element matrix into CRS storage.

    The stream names and the reduction come from ``CRSAssemblyPlan``, which is
    where they are defined; this function spells them.  Its defaults are the
    names the generated kernels have always used, so the emitted text is
    unchanged.

    What changing the plan changes is *this scatter's* parameters.  The mesh
    operators that call it still name ``rowptr``, ``colidx`` and ``values`` as
    literals -- fourteen sites for the row pointer alone across the two
    emitters -- so a rename here would not reach them and the result would not
    compile.  Centralizing those is what would make the plan drive the ABI;
    until then ``test_assembly_plans_name_the_kernels`` pins the agreement.
    """
    assembly = CRSAssemblyPlan() if assembly is None else assembly
    row_pointer = assembly.row_pointer
    column_index = assembly.column_index
    value_stream = assembly.value_stream
    reduction = _crs_reduction_lines(
        assembly.reduction_policy,
        "%s[entries[i * NS + j]]" % value_stream,
        "v_t(element_matrix[i * NS + j])",
        "      ",
        "",
    )
    return _crs_find_cols_lines(function_base, n_shape) + [
        # The values of their own type v_t: a BSR tangent may be stored in
        # single precision (runtime_typed_abi.VALUES_TYPE_PARAMETER).
        "template <typename s_t, typename v_t>",
        "%s void %s_scatter_crs(" % (_function_qualifier(), function_base),
        "    const idx_t *const RSTR ev,",
        "    const s_t *const RSTR element_matrix,",
        "    const count_t *const RSTR %s," % row_pointer,
        "    const idx_t *const RSTR %s," % column_index,
        "    v_t *const RSTR values) {",
        kernel_constant("NS", n_shape, indent="  "),
        "  count_t entries[NS * NS];",
        "  idx_t ks[NS];",
        "  for (int i = 0; i < NS; ++i) {",
        "    const count_t row_begin = %s[ev[i]];" % row_pointer,
        "    const int lenrow = (int)(%s[ev[i] + 1] - row_begin);" % row_pointer,
        "    const idx_t *const RSTR cols = &%s[row_begin];" % column_index,
        "    %s_find_cols(ev, cols, lenrow, ks);" % function_base,
        "    for (int j = 0; j < NS; ++j) {",
        "      entries[i * NS + j] = row_begin + ks[j];",
        "    }",
        "  }",
        "  for (int i = 0; i < NS; ++i) {",
        "    for (int j = 0; j < NS; ++j) {",
        *reduction,
        "    }",
        "  }",
        "}",
        "",
    ]


def _block_scatter_side_lines(side, streams, n_fields, n_shape, indent):
    """The component loop for one side of the block scatter, and its field.

    Nothing is emitted for the field when the side covers the fields in order,
    because the loop variable is then the field itself.  A block whose rows or
    columns are a subset -- an off-diagonal `_form_2_` block -- gets an
    `n_fields`-entry list, which is the field list, not a table indexed by every
    stream.
    """
    fields = compatible_matrix_stream_fields(streams, n_fields, n_shape)
    table, component = [], side
    if fields != tuple(range(len(fields))):
        table = [
            "%sstatic constexpr int %s_FIELD[%d] = {%s};"
            % (indent, side.upper(), len(fields), ", ".join(str(f) for f in fields))
        ]
        component = "%s_field" % side
    # `NC` where the side covers every field, which is every block the tree
    # produces today; the count only differs for a subset block.
    extent = "NC" if len(fields) == n_fields else str(len(fields))
    header = [
        "%sfor (int %s = 0; %s < %s; ++%s) {" % (indent, side, side, extent, side)
    ]
    if component != side:
        header.append(
            "%s  const int %s = %s_FIELD[%s];" % (indent, component, side.upper(), side)
        )
    return table, header, component


def _block_scatter_loop_lines(n_shape, n_fields, row_streams, column_streams):
    """The scatter's loop nest: component, then shape, on each side.

    The element matrix is component-major, so a stream is `component * NS +
    shape` and both indices are closed-form in the position.  This was four
    `constexpr` tables of `NC * NS` entries -- the stored inverse of a
    flattening the loop nest does not have to perform -- and the column pair was
    byte-identical to the row pair whenever the block is square.  Nesting the
    loops spells both indices as loop variables, and the row's offset into the
    element matrix hoists out of the two inner loops with them.
    """
    row_table, row_header, bi = _block_scatter_side_lines(
        "bi", row_streams, n_fields, n_shape, "  "
    )
    col_table, col_header, bj = _block_scatter_side_lines(
        "bj", column_streams, n_fields, n_shape, "      "
    )
    return (
        row_table
        + col_table
        + row_header
        + [
            "    for (int row_shape = 0; row_shape < NS; ++row_shape) {",
            "      const s_t *const RSTR row = "
            "&element_matrix[(bi * NS + row_shape) * N_COL_STREAMS];",
        ]
        + col_header
        + [
            "        for (int col_shape = 0; col_shape < NS; ++col_shape) {",
            "          v_t *const block = "
            "&values[(ptrdiff_t)entries[row_shape * NS + col_shape] * NC * NC];",
        ]
        + [
            line
            for line in _scatter_add_lines(
                "block[%s * NC + %s]" % (bi, bj),
                "v_t(row[bj * NS + col_shape])",
                "          ",
                "",
            )
        ]
        + [
            "        }",
            "      }",
            "    }",
            "  }",
        ]
    )


def _compatible_crs_matrix_scatter_lines(function_base, n_shape, n_fields, row_streams, column_streams):
    return _crs_find_cols_lines(function_base, n_shape) + [
        # The values of their own type v_t, as in the scalar scatter.
        "template <typename s_t, typename v_t>",
        "%s void %s_scatter_crs(" % (_function_qualifier(), function_base),
        "    const idx_t *const RSTR ev,",
        "    const s_t *const RSTR element_matrix,",
        "    const count_t *const RSTR rowptr,",
        "    const idx_t *const RSTR colidx,",
        "    v_t *const RSTR values) {",
        kernel_constant("NS", n_shape, indent="  "),
        kernel_constant("NC", n_fields, indent="  "),
        kernel_constant("N_COL_STREAMS", len(column_streams), indent="  "),
        "  count_t entries[NS * NS];",
        "  idx_t ks[NS];",
        "  for (int i = 0; i < NS; ++i) {",
        "    const count_t row_begin = rowptr[ev[i]];",
        "    const int lenrow = (int)(rowptr[ev[i] + 1] - row_begin);",
        "    const idx_t *const RSTR cols = &colidx[row_begin];",
        "    %s_find_cols(ev, cols, lenrow, ks);" % function_base,
        "    for (int j = 0; j < NS; ++j) {",
        "      entries[i * NS + j] = row_begin + ks[j];",
        "    }",
        "  }",
        *_block_scatter_loop_lines(n_shape, n_fields, row_streams, column_streams),
        "}",
        "",
    ]


def _scalar_crs_packed_matrix_helpers(function_base, n_shape, n_fields, row_streams, column_streams):
    lines = [
        "%s idx_t %s_packed_global_node(" % (_function_qualifier(), function_base),
        "    const uint16_t packed_node,",
        "    const ptrdiff_t pack,",
        "    const ptrdiff_t *const RSTR owned_nodes_ptr,",
        "    const ptrdiff_t *const RSTR ghost_ptr,",
        "    const idx_t *const RSTR ghost_idx) {",
        "  const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];",
        "  return packed_node < n_contiguous ? idx_t(owned_nodes_ptr[pack] + packed_node) : ghost_idx[ghost_ptr[pack] + packed_node - n_contiguous];",
        "}",
        "",
        "template <typename s_t>",
        "%s void %s_discover_packed_crs_entries(" % (_function_qualifier(), function_base),
        "    const idx_t *const RSTR ev,",
        "    const count_t *const RSTR rowptr,",
        "    const idx_t *const RSTR colidx,",
        "    count_t *const RSTR entries) {",
        kernel_constant("NS", n_shape, indent="  "),
        "  idx_t ks[NS];",
        "  for (int i = 0; i < NS; ++i) {",
        "    const count_t row_begin = rowptr[ev[i]];",
        "    const int lenrow = (int)(rowptr[ev[i] + 1] - row_begin);",
        "    const idx_t *const RSTR cols = &colidx[row_begin];",
        "    %s_find_cols(ev, cols, lenrow, ks);" % function_base,
        "    for (int j = 0; j < NS; ++j) {",
        "      entries[i * NS + j] = row_begin + ks[j];",
        "    }",
        "  }",
        "}",
        "",
    ]
    if n_fields == 1:
        lines.extend(
            [
                "template <typename s_t>",
                "%s void %s_scatter_packed_crs_entries(" % (_function_qualifier(), function_base),
                "    const s_t *const RSTR element_matrix,",
                "    const count_t *const RSTR entries,",
                "    s_t *const RSTR values) {",
                kernel_constant("NS", n_shape, indent="  "),
                "  for (int i = 0; i < NS; ++i) {",
                "    for (int j = 0; j < NS; ++j) {",
                *_scatter_add_lines(
                    "values[entries[i * NS + j]]",
                    "element_matrix[i * NS + j]",
                    "      ",
                    "",
                ),
                "    }",
                "  }",
                "}",
                "",
            ]
        )
        return lines

    lines.extend(
        [
            "template <typename s_t>",
            "%s void %s_scatter_packed_crs_entries(" % (_function_qualifier(), function_base),
            "    const s_t *const RSTR element_matrix,",
            "    const count_t *const RSTR entries,",
            "    s_t *const RSTR values) {",
            kernel_constant("NS", n_shape, indent="  "),
            kernel_constant("NC", n_fields, indent="  "),
            kernel_constant("N_COL_STREAMS", len(column_streams), indent="  "),
            *_block_scatter_loop_lines(n_shape, n_fields, row_streams, column_streams),
            "}",
            "",
        ]
    )
    return lines


def _scalar_crs_precision_entry_points(
    geometry_streams,
    dependencies,
    function_base,
    impl,
    lines,
    matrix_formats,
    packed_crs_passes,
    packed_discover_impl,
    packed_fill_impl,
    packed_fill_params,
    packed_params,
    params,
    state_dependencies,
    system,
):
    """One entry point per assembled format, typed at run time.

    This was the last site in this emitter still standing on `precision_axis()`
    while every other entry point had moved to `_runtime_typed_entry_point`, and
    the seven `hessian_bsr` twins the shipped tree carried all came from here --
    a residual unit's assembly, beside an energy unit's that was already
    converted.  A material with both, Mooney-Rivlin Kelvin-Voigt, published one
    symbol for its elastic block and two for its viscous one.
    """
    # The geometry the implementation takes, which is the element's own: the
    # coordinates, or the cached Jacobian an affine assembly reads.
    matrix_arguments = ["nelements", "nnodes", "elements", *geometry_streams]
    matrix_arguments.extend(map(str, dependencies.parameters))
    matrix_arguments.extend(
        _mesh_stream_arguments(state_dependencies, system.fields, output=False)
    )
    matrix_arguments.extend(("rowptr", "colidx", "values"))

    def _forward(implementation):
        #: No leading indent: `_runtime_typed_entry_point` indents what it is
        #: given, and the launch lines carry their own.
        return lambda scalar_type, arguments: list(
            _target().mesh_launch_lines(
                implementation, scalar_type, arguments, indent=""
            )
        )

    def _forward_values(implementation):
        #: The implementation instantiated on the scalar and the values' type.
        return lambda scalar_type, arguments, values_type: list(
            _target().mesh_launch_lines(
                implementation, "%s, %s" % (scalar_type, values_type), arguments, indent=""
            )
        )

    if "crs" in matrix_formats:
        # A CRS matrix stores the scalar.
        crs_params = [param.replace("v_t", "s_t") for param in params]
        lines.extend(
            _runtime_typed_entry_point(
                function_base,
                crs_params,
                matrix_arguments,
                lambda scalar_type, arguments: _forward_values(impl)(
                    scalar_type, arguments, scalar_type
                ),
            )
        )
    if "bsr" in matrix_formats:
        lines.extend(
            _runtime_typed_entry_point(
                function_base.replace("_hessian_crs_", "_hessian_bsr_"),
                params,
                matrix_arguments,
                _forward_values(impl),
            )
        )
    if "crs" in matrix_formats and "one_pass" in packed_crs_passes:
        one_pass_arguments = [
            "n_packs",
            "n_elements_per_pack",
            "nelements",
            "nnodes",
            "max_nodes_per_pack",
            "elements",
            "owned_nodes_ptr",
            "n_shared_nodes",
            "ghost_ptr",
            "ghost_idx",
            "points",
        ]
        one_pass_arguments.extend(map(str, dependencies.parameters))
        one_pass_arguments.extend(
            _mesh_stream_arguments(state_dependencies, system.fields, output=False)
        )
        one_pass_arguments.extend(("packed_element_entries", "values"))
        lines.extend(
            _runtime_typed_entry_point(
                function_base.replace(
                    "_hessian_crs_", "_hessian_crs_packed_one_pass_"
                ),
                list(packed_fill_params),
                one_pass_arguments,
                _forward(packed_fill_impl),
            )
        )
    if "crs" in matrix_formats and "two_pass" in packed_crs_passes:
        two_pass_params = list(packed_params) + [
            "const count_t *const RSTR rowptr",
            "const idx_t *const RSTR colidx",
            "count_t *const RSTR packed_element_entries",
            "s_t *const RSTR values",
        ]
        common_arguments = [
            "n_packs",
            "n_elements_per_pack",
            "nelements",
            "nnodes",
            "max_nodes_per_pack",
            "elements",
            "owned_nodes_ptr",
            "n_shared_nodes",
            "ghost_ptr",
            "ghost_idx",
        ]
        fill_arguments = common_arguments + ["points"]
        fill_arguments.extend(map(str, dependencies.parameters))
        fill_arguments.extend(
            _mesh_stream_arguments(state_dependencies, system.fields, output=False)
        )
        fill_arguments.extend(("packed_element_entries", "values"))
        discover_arguments = common_arguments + [
            "rowptr",
            "colidx",
            "packed_element_entries",
        ]

        # Two calls, so the casts are applied to each argument list rather than
        # to one the entry point happens to be handed.
        def _discover_then_fill(scalar_type, arguments):
            return [
                "const int graph_status = sfem::codegen::%s<%s>(%s);"
                % (
                    packed_discover_impl,
                    scalar_type,
                    ", ".join(
                        cast_arguments(
                            two_pass_params, discover_arguments, scalar_type
                        )
                    ),
                ),
                "if (graph_status != SFEM_SUCCESS) return graph_status;",
                "return sfem::codegen::%s<%s>(%s);"
                % (packed_fill_impl, scalar_type, ", ".join(arguments)),
            ]

        lines.extend(
            _runtime_typed_entry_point(
                function_base.replace(
                    "_hessian_crs_", "_hessian_crs_packed_two_pass_"
                ),
                two_pass_params,
                fill_arguments,
                _discover_then_fill,
            )
        )


def _node_order_lines(name, order, indent):
    """The node order, where the element does not already have it.

    An element whose mesh numbers its nodes the way the kernel wants emits
    nothing; the rest emit the convention itself, which is `n_shape` entries
    rather than the `n_fields * n_shape` product a flattened table would hold.
    """
    return [
        "%sstatic const int %s[%d] = {%s};"
        % (indent, name, len(order), ", ".join(str(value) for value in order))
        for _ in (order,)
        if not is_identity_order(order)
    ]


def _node_order_expr(name, order, index):
    """`order[index]`, or `index` where the order is the identity."""
    return (
        [index]
        + ["%s[%s]" % (name, index) for _ in (order,) if not is_identity_order(order)]
    )[-1]


def _nested_element_matrix_fill_lines(
    indent,
    row_streams,
    column_streams,
    row_order,
    column_order,
    n_fields,
    n_shape,
    block_function,
    call_args,
):
    """Probing, with the local index nested rather than tabulated.

    The local index is component-major over a node-major stream layout, and
    every part of that but the node order is arithmetic.  So the loops that
    produce it are nested and the index is computed; what is left is the node
    convention, and only for the elements that do not already carry the
    kernel's one.

    This is still probing, which is the defect `plans.direct_assembly` exists
    to retire.  Nesting the index does not make it less so; it makes it read as
    what it is instead of hiding the shape behind a twenty-four case switch.
    """
    n_columns = len(column_streams)
    lines = [
        "%sfor (int entry = 0; entry < %d; ++entry) {"
        % (indent, len(row_streams) * n_columns),
        "%s  element_matrix[entry] = s_t(0);" % indent,
        "%s}" % indent,
    ]
    lines.extend(_node_order_lines("trial_node_order", column_order, indent))
    lines.extend(_node_order_lines("test_node_order", row_order, indent))
    trial = _node_order_expr("trial_node_order", column_order, "trial_node")
    test = _node_order_expr("test_node_order", row_order, "test_node")
    lines.extend(
        [
            "%sfor (int trial_component = 0; trial_component < %d; ++trial_component) {"
            % (indent, n_fields),
            "%s  for (int trial_node = 0; trial_node < %d; ++trial_node) {"
            % (indent, n_shape),
            "%s    const int trial_local = trial_component * %d + trial_node;"
            % (indent, n_shape),
            "%s    const int trial = %s * %d + trial_component;"
            % (indent, trial, n_fields),
            "%s    for (int stream = 0; stream < N_STREAMS; ++stream) {" % indent,
            "%s      bdirection[stream][0] = s_t(0);" % indent,
            "%s      boutput[stream][0] = s_t(0);" % indent,
            "%s    }" % indent,
            "%s    bdirection[trial][0] = s_t(1);" % indent,
            "%s    %s%s(%s);"
            % (indent, block_function, _micro_kernel_template(), ", ".join(call_args)),
            "%s    for (int test_component = 0; test_component < %d; ++test_component) {"
            % (indent, n_fields),
            "%s      for (int test_node = 0; test_node < %d; ++test_node) {"
            % (indent, n_shape),
            "%s        const int test_local = test_component * %d + test_node;"
            % (indent, n_shape),
            "%s        const int test = %s * %d + test_component;"
            % (indent, test, n_fields),
            "%s        element_matrix[test_local * %d + trial_local] = boutput[test][0];"
            % (indent, n_columns),
            "%s      }" % indent,
            "%s    }" % indent,
            "%s  }" % indent,
            "%s}" % indent,
        ]
    )
    return lines


def _element_matrix_fill_lines(
    indent,
    row_streams,
    column_streams,
    row_tensor_streams,
    column_tensor_streams,
    block_function,
    call_args,
    element_matrix_kernel=None,
    element_matrix_args=(),
    n_fields=None,
    n_shape=None,
):
    """Fill `element_matrix` with this element's entries.

    Two shapes, and which of them applies is the element's answer rather than
    this site's.  A closed-form element gets one call to a kernel that writes
    every entry; everything else still recovers the matrix one column at a time
    by applying the operator to a unit basis vector.

    That second shape is probing.  It costs one apply per trial degree of
    freedom -- thirty per element on TET10 -- and each of those applies repeats
    all of the geometry and state work for the column it keeps.  It is what
    `plans.direct_assembly` exists to retire, and it is written here once rather
    than in both the unpacked and the packed pass so that retiring it for the
    remaining elements is one change rather than two that can disagree.
    """
    if element_matrix_kernel is not None:
        return [
            "%s%s%s(%s);"
            % (
                indent,
                element_matrix_kernel,
                _micro_kernel_template(),
                ", ".join(element_matrix_args),
            )
        ]
    # Nested where the mapping decomposes, tabulated where it does not.
    # `component_major_index_decomposition` is the question, so this site walks
    # the answer rather than deciding what the index looks like.
    row_order = component_major_index_decomposition(
        row_tensor_streams, n_fields, n_shape
    )
    column_order = component_major_index_decomposition(
        column_tensor_streams, n_fields, n_shape
    )
    nested = [
        _nested_element_matrix_fill_lines(
            indent,
            row_streams,
            column_streams,
            row_order,
            column_order,
            n_fields,
            n_shape,
            block_function,
            call_args,
        )
        for _ in (row_order,)
        if row_order is not None and column_order is not None
    ]
    if nested:
        return nested[0]
    # The index used to be tabulated here, as a switch from local index to
    # stream with one case per degree of freedom, and the loop under it probed
    # -- one apply per trial degree of freedom, through a unit basis vector.
    # Both are banned: the table is the flattening `plans/layout` says to nest,
    # and probing is what `plans/direct_assembly` exists to retire.  Nothing
    # the generator produces reaches here, because every element either writes
    # its entries where the kernel puts them or delegates to the twin that
    # does, so refusing is the honest end rather than a third spelling nobody
    # may have.
    raise ValueError(
        "no element-matrix kernel and no nested index for this block: the "
        "mapping from local index to stream does not decompose into a node "
        "order and a component, so the only shapes left are a lookup table "
        "and probing, and neither is allowed"
    )


#: What an element settles for when its own shape declines the form.  A
#: closed-form element folds its basis into the arithmetic and so has no shape
#: values; a form that contracts the trial function's value or the test
#: function's needs them, and the quadrature shape reads both from the table.
#:
#: Written down as a fallback rather than left to the element, because the
#: alternative is not "some other shape" -- it is probing, and there is no form
#: for which probing is the right answer.  A tensor-product element has no
#: fallback and needs none: the factorised shape reads every table there is.
_ELEMENT_MATRIX_FALLBACK = {
    EvaluationStrategy.EXPANDED: EvaluationStrategy.QUADRATURE,
}


def _element_matrix_kernel_for(strategy, kernels):
    """The kernel this element uses, or the one it falls back to."""
    kernel = kernels.get(strategy)
    if kernel is not None:
        return kernel
    return kernels.get(_ELEMENT_MATRIX_FALLBACK.get(strategy))


def _assembly_geometry_stream_names(dependencies, dim):
    """The adjugate and determinant an assembly kernel stages, in ABI order.

    The streams the kernel it calls reads, from the plan that declares that
    kernel: the determinant always, the adjugate where the form reads a
    gradient.  A mass reads values alone, and an affine assembly that staged its
    adjugate anyway filled a buffer nothing read.  The metric form is a
    matrix-free contraction and has no bearing here.
    """
    return tuple(name for name, _ in local_geometry_streams(dependencies, dim))


def _scalar_crs_matrix_assembly_source(*arguments, **keywords):
    """The assembly, emitted for a target whose work item is one element.

    Assembly holds one element -- `plans` says so, and the scatter that reads the
    element matrix has no lane index to give it -- so it is emitted under
    `Target.holding_one_element`.  Every answer that depends on having a width
    already reads `kernel_vector_width`, so the width constant, the `[VS]`
    extents, the one-trip lane loop, the slot and the choice between the blocked
    and the scalar micro-kernels all follow: the same machinery the device
    kernels use, asked of a kernel rather than of a machine.
    """
    with use_target(_target().holding_one_element()):
        return _holding_one_element_crs_matrix_assembly_source(
            *arguments, **keywords
        )


def _drop_unread_adjugate_views(lines):
    """Drop a `badjugate` view the code after it, up to the next one, never reads.

    The element's adjugate is staged for every form, and a form that contracts only values -- a
    mass -- passes the determinant alone: the view was declared and never read.
    """
    declaration = re.compile(r"^\s*const s_t \*const badjugate\[ND \* ND\] = ")
    read = re.compile(r"\bbadjugate\b")
    kept = []
    for index, line in enumerate(lines):
        if declaration.match(line):
            following = []
            for later in lines[index + 1 :]:
                if declaration.match(later):
                    break
                following.append(later)
            if not any(read.search(later) for later in following):
                continue
        kept.append(line)
    return kept


def _holding_one_element_crs_matrix_assembly_source(
    system,
    prefix,
    local_prefix,
    specialization,
    dependencies,
    coefficients,
    basis_family,
    geometry_family,
    matrix_format_plan,
    geometry_mode=ISOPARAMETRIC_MODE,
):
    matrix_formats = published_matrix_formats(matrix_format_plan)
    if not {"crs", "bsr"}.intersection(matrix_formats):
        return []
    if not dependencies.direction:
        return []
    crs_passes = packed_crs_passes(matrix_format_plan)

    rule = specialization.quadrature_rule
    dim = system.dim
    n_fields = len(system.fields)
    n_shape = rule.n_shape
    n_streams = n_fields * n_shape
    n_qp = rule.n_qp
    tensor_product = is_tensor_product_family(basis_family)
    tensor_product_geometry = is_tensor_product_family(geometry_family)
    row_fields, column_fields = _compatible_matrix_field_indices_from_prefix(
        prefix,
        system,
        rule.element_type,
    )
    row_streams = _compatible_matrix_stream_indices(row_fields, n_shape, n_fields)
    column_streams = _compatible_matrix_stream_indices(column_fields, n_shape, n_fields)
    shape_order = gather_shape_order(rule.element_type, dim, n_shape, tensor_product)
    field_stream_order = streams_in_shape_order(tuple(range(n_shape)), 1, shape_order)
    if n_fields != 1:
        field_stream_order = streams_in_shape_order(
            tuple(range(n_streams)),
            n_fields,
            shape_order,
        )
    field_shape_order = _single_field_shape_order(n_shape, n_fields, field_stream_order)
    field_streams_in_tensor_order = _stream_to_tensor_order(field_stream_order)
    row_tensor_streams = tuple(field_streams_in_tensor_order[stream] for stream in row_streams)
    column_tensor_streams = tuple(field_streams_in_tensor_order[stream] for stream in column_streams)
    # How this element's matrix is built is the element's answer:
    # `plans.evaluation_strategy` is the same table the apply reads, and the
    # local header defines one kernel per shape it serves.  Both sides name the
    # kernel from one plan, so they cannot disagree.
    #
    # The order check is not redundant with that.  Either kernel writes its
    # entries at fixed offsets in the whole field-major square, so it can only
    # serve an operator whose rows and columns sit where it puts them: a
    # permuted stream order, or a single Jacobian block of a coupled system, is
    # a different matrix and falls back rather than being filled wrongly.
    entries_sit_where_the_kernel_writes_them = (
        row_tensor_streams == row_streams
        and column_tensor_streams == column_streams
    )
    element_matrix_kernel = (
        _element_matrix_kernel_for(
            evaluation_strategy(rule.element_type),
            _element_matrix_kernels(
                system,
                local_prefix,
                specialization,
                coefficients,
                dependencies,
                matrix_format_plan,
                _ElementMatrixBlock(row_fields, column_fields),
                basis_family=basis_family,
            ),
        )
        if entries_sit_where_the_kernel_writes_them
        else None
    )
    serves_this_matrix = element_matrix_kernel is not None
    # Whether this mesh loop maps the element itself or reads a cached adjugate.
    # Asked here because `kept_reference_tables` below needs it: an affine loop
    # builds no Jacobian, so it reads no reference gradient either.
    builds_its_own_jacobian = geometry_mode != AFFINE_MODE
    # The geometry the element's matrix is built from is whatever the kernel
    # called for it reads: the element-matrix kernel, or the block it probes.
    geometry_streams = _assembly_geometry_stream_names(
        assembled_matrix_dependencies(dependencies)
        if serves_this_matrix
        else jacobian_action_dependencies(dependencies),
        dim,
    )
    # A loop that maps the element builds the adjugate on its way to the
    # determinant; an affine one stages it only for a kernel that reads it.
    stages_adjugate = builds_its_own_jacobian or "adj0" in geometry_streams
    element_matrix_call = (
        element_matrix_kernel.name if serves_this_matrix else None
    )
    # A mesh loop that maps the element builds its Jacobian from the reference
    # gradients.  Which of the other tables survive is the kernel's: a
    # closed-form one reads none of them, so the shape values and the quadrature
    # weights would be two aliases with no reader, while a quadrature one is
    # handed all of them.  An *affine* loop maps nothing -- it reads the cached
    # adjugate -- so even the gradients had no reader there, which is three dead
    # aliases per assembly on every constant-P1 element.
    kernel_shape = (
        _ELEMENT_MATRIX_SHAPES[element_matrix_kernel.strategy]
        if serves_this_matrix
        else None
    )
    kept_reference_tables = (
        tuple(sfem_simplex_grad_ref_name("grad_ref", d) for d in range(dim))
        if kernel_shape is not None
        and not kernel_shape.needs_reference_basis
        and not tensor_product_geometry
        and builds_its_own_jacobian
        else _KEPT_REFERENCE_TABLES[
            (
                kernel_shape is not None and kernel_shape.needs_reference_basis,
                bool(builds_its_own_jacobian),
            )
        ]
    )
    # The geometry stride: an affine loop stages the cached adjugate and determinant once per
    # element, in slot 0, so every quadrature point reads that slot; a loop that maps the
    # element stages one per point. A stride of 1 there read NQ - 1 slots nothing wrote -- unseen
    # while every affine element assembled in closed form, which reads no geometry stream.
    element_matrix_call_args = (
        list(_local_kernel_count_args(False, "1", "1" if builds_its_own_jacobian else "0"))
        + _stream_call_arguments(
            local_kernel_stream_plans(
                assembled_matrix_dependencies(dependencies),
                dim=dim,
                n_fields=n_fields,
                tensor_product=kernel_shape.tensor_product,
                uses_gradient_metric=False,
                metric_components=symmetric_metric_component_count(dim),
                stream_layout="contiguous",
                grad_ref_name=lambda d: sfem_simplex_grad_ref_name("grad_ref", d),
                needs_reference_basis=kernel_shape.needs_reference_basis,
                reads_shape_values=_reads_shape_values(dependencies),
                output=element_matrix_stream_plan(),
            ),
            lambda stream: _block_call_argument(
                stream, ISOPARAMETRIC_MODE, {"element_matrix": "element_matrix"}
            ),
        )
        if kernel_shape is not None
        else []
    )
    field_element_lines, field_element_array = _single_field_element_alias_lines(
        n_shape,
        field_shape_order,
        "  ",
    )
    coordinate_element_lines, coordinate_element_array = (
        _coordinate_element_alias_lines(
            dim,
            n_shape,
            rule.element_type,
            "  ",
        )
        if tensor_product_geometry
        else ([], "elements")
    )
    is_affine_assembly = geometry_mode == AFFINE_MODE
    # `crs` stays in the base: the `bsr` twin and the packed passes are spliced
    # out of this name, so dropping it renames every format at once.
    function_base = "%s_hessian_crs_%s" % (prefix, abi_mesh_fragment(geometry_mode))
    impl = "%s_impl" % function_base
    block = "%s_jacobian_action_block" % local_prefix
    params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
    ]
    # The geometry this element's other kernels already read, or the
    # coordinates.  An element whose Jacobian is constant has it cached once,
    # and rebuilding it here is the same quantity computed a second way --
    # which is what left a constant-P1 simplex affine everywhere except in the
    # kernel that assembles its matrix.
    if is_affine_assembly:
        params.extend(
            "const geom_t *const RSTR %s" % abi_geometry_name(stream)
            for stream in geometry_streams
        )
    else:
        params.append("const geom_t *const *const RSTR points")
    params.extend(
        "const s_t %s" % parameter for parameter in dependencies.parameters
    )
    state_dependencies = assembled_matrix_dependencies(dependencies)
    params.extend(
        _mesh_stream_parameters(state_dependencies, system.fields, output=False)
    )
    params.extend(
        [
            "const count_t *const RSTR rowptr",
            "const idx_t *const RSTR colidx",
            # Of their own type: the BSR entry point stores them in v_t, the CRS
            # one in s_t (_scalar_crs_precision_entry_points).
            "v_t *const RSTR values",
        ]
    )

    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
    ]
    if n_fields == 1:
        lines.extend(_scalar_crs_matrix_scatter_lines(function_base, n_shape))
    else:
        lines.extend(
            _compatible_crs_matrix_scatter_lines(
                function_base,
                n_shape,
                n_fields,
                row_streams,
                column_streams,
            )
        )
    if crs_passes:
        lines.extend(
            _scalar_crs_packed_matrix_helpers(
                function_base,
                n_shape,
                n_fields,
                row_streams,
                column_streams,
            )
        )
    lines.extend(
        [
            "template <typename s_t, typename v_t>",
            _target().mesh_function_line(impl),
        ]
    )
    for index, param in enumerate(params):
        lines.append(
            "    %s%s" % (param, "," if index + 1 < len(params) else "")
        )
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_shape, indent="  "),
            kernel_constant("NC", n_fields, indent="  "),
            kernel_constant("N_STREAMS", "NC * NS", indent="  "),
            kernel_constant("VS", "1", indent="  "),
            discard_unused("nnodes", indent="  "),
        ]
    )
    lines.extend(
        _mesh_reference_alias_lines(
            prefix,
            rule,
            ISOPARAMETRIC_MODE,
            keep=kept_reference_tables,
        )
    )
    lines.extend(field_element_lines)
    lines.extend(coordinate_element_lines)
    lines.extend(
        [
            "",
            *element_loop_lines(_target()),
            kernel_local("evb", "element", "const ptrdiff_t", indent="    "),
            kernel_local("ne", "1", "const int", indent="    "),
            "    idx_t ev[NS];",
            "    s_t element_matrix[%d];" % (len(row_streams) * len(column_streams)),
            *([] if is_affine_assembly else ["    s_t bcoordinates[ND * NS]%s;" % _wi_extent()]),
            *(
                ["    s_t badjugate_data[ND * ND][%s];" % _width_product("NQ")]
                if stages_adjugate
                else []
            ),
            "    s_t bdeterminant[%s];" % _width_product("NQ"),
        ]
    )
    for role in live_field_roles(state_dependencies):
        lines.append(
            "    s_t b%s[N_STREAMS]%s;" % (role.name, _wi_extent())
        )
    if not serves_this_matrix:
        # The direction and the answer to applying the operator to it exist
        # only for probing.  A closed-form element applies nothing.
        lines.extend(
            [
                "    s_t bdirection[N_STREAMS]%s;" % _wi_extent(),
                "    s_t boutput[N_STREAMS]%s;" % _wi_extent(),
            ]
        )
    lines.extend(
        [
            *(
                []
                if is_affine_assembly
                else [
                    "    const geom_t *const coordinate_components[ND] = {%s};"
                    % ", ".join("points[%d]" % d for d in range(dim))
                ]
            ),
            "",
            "    for (int shape = 0; shape < NS; ++shape) {",
            "      const idx_t node = elements[shape][element];",
            *(
                []
                if is_affine_assembly
                else [
                    "      const idx_t coordinate_node = %s[shape][element];"
                    % coordinate_element_array
                ]
            ),
            "      ev[shape] = node;",
            *(
                []
                if is_affine_assembly
                else [
                    "      for (int d = 0; d < ND; ++d) {",
                    "        bcoordinates[shape * ND + d]%s = s_t(coordinate_components[d][coordinate_node]);" % _first_slot(),
                    "      }",
                ]
            ),
        ]
    )
    for position, role in enumerate(live_field_roles(state_dependencies)):
        if field_element_lines:
            # The field node index is shared by every role, so the first one
            # to need it declares it.
            if position == 0:
                lines.append("      const idx_t field_node = %s[shape][element];" % field_element_array)
            for field_index, field in enumerate(system.fields):
                lines.append(
                    "      b%s[shape * NC + %d]%s = %s[field_node * %s];"
                    % (
                        role.name,
                        field_index,
                        _first_slot(),
                        role.field_pointer(field.name),
                        role.stride,
                    )
                )
        else:
            for field_index, field in enumerate(system.fields):
                lines.append(
                    "      b%s[shape * NC + %d]%s = %s[node * %s];"
                    % (
                        role.name,
                        field_index,
                        _first_slot(),
                        role.field_pointer(field.name),
                        role.stride,
                    )
                )
    lines.extend(
        [
            "    }",
            "",
        ]
    )
    if is_affine_assembly:
        # One element's worth: this is the mode a constant-P1 simplex takes and
        # its Jacobian does not vary over the element, so `NQ` and `VS` are both
        # one and the staged buffers hold a single entry each.
        lines.append("")
        lines.extend(
            "    badjugate_data[%d][0] = s_t(%s[element]);"
            % (component, abi_geometry_name("adj%d" % component))
            for component in range(dim * dim)
            if stages_adjugate
        )
        lines.append(
            "    bdeterminant[0] = s_t(%s[element]);" % abi_geometry_name("det0")
        )
    elif tensor_product_geometry:
        lines.extend(
            tensor_product_gradient_isoparametric_geometry_lines(
                dim=dim,
                n_shape=n_shape,
                n_qp=rule.n_qp,
                local_prefix=local_prefix,
                coordinate_streams="bcoordinates",
                contiguous_coordinate_streams=True,
                adjugate_target=lambda component, index: (
                    "badjugate_data[%d][%s]" % (component, index)
                ),
                determinant_target=lambda index: (
                    "bdeterminant[%s]" % index
                ),
                adjugate_streams=tuple(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                determinant_stream="bdeterminant",
                shape_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "shape_1d"),
                grad_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "grad_1d"),
            )
        )
    else:
        lines.extend(
            [
                "    s_t *badjugate_streams[ND * ND] = {%s};"
                % ", ".join(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                *quadrature_scope_lines(rule.element_type, "    "),
            ]
        )
        hoists, coordinate, reference = _isoparametric_jacobian_hoists(
            rule, dim, n_shape, "      "
        )
        lines.extend(hoists)
        lines.extend(_target().work_item_prologue_lines("      "))
        for i in range(dim):
            for j in range(dim):
                terms = _isoparametric_jacobian_terms(
                    rule, dim, n_shape, i, j, coordinate, reference
                )
                lines.append(
                    "      const s_t J%d%d = %s;"
                    % (i, j, " + ".join(terms))
                )
        lines.extend(_isoparametric_geometry_assignment_lines(dim, "      ", rule))
        lines.extend(["    }"])
    if field_element_lines:
        state_stream_args = {
            role.name: _BLOCK_FMT % role.name
            for role in live_field_roles(state_dependencies)
        }
        direction_arg = "bdirection"
        output_arg = "boutput"
        block_function = "%s_contiguous" % block
    else:
        state_stream_args = {}
        for role in live_field_roles(state_dependencies, roles=STATE_FIELD_ROLES):
            role_lines, role_arg = _block_stream_argument(
                "const s_t *",
                "b%s_streams" % role.name,
                _BLOCK_FMT % role.name,
                n_streams,
                field_stream_order,
                "    ",
                mutable=False,
            )
            lines.extend(role_lines)
            state_stream_args[role.name] = role_arg
        direction_lines, direction_arg = _block_stream_argument(
            "const s_t *",
            "bdirection_streams",
            "bdirection",
            n_streams,
            field_stream_order,
            "    ",
            mutable=False,
        )
        output_lines, output_arg = _block_stream_argument(
            "s_t *",
            "boutput_streams",
            "boutput",
            n_streams,
            field_stream_order,
            "    ",
            mutable=True,
        )
        lines.extend(direction_lines)
        lines.extend(output_lines)
        block_function = (
            block
            if direction_lines or output_lines
            else "%s_contiguous" % block
        )
    if stages_adjugate:
        lines.append(
            "    const s_t *const badjugate[ND * ND] = {%s};"
            % ", ".join("badjugate_data[%d]" % i for i in range(dim * dim))
        )
    call_args = ["1", "1"]
    call_args.extend(
        _stream_call_arguments(
            _block_stream_plans(
                jacobian_action_dependencies(dependencies), dim, n_fields, tensor_product
            ),
            lambda stream: _block_call_argument(
                stream, ISOPARAMETRIC_MODE, dict(
                    state_stream_args,
                    direction=direction_arg,
                    output=output_arg,
                )
            ),
        )
    )
    lines.extend([""])
    lines.extend(
        _element_matrix_fill_lines(
            "    ",
            row_streams,
            column_streams,
            row_tensor_streams,
            column_tensor_streams,
            block_function,
            call_args,
            element_matrix_kernel=element_matrix_call,
            element_matrix_args=element_matrix_call_args,
            n_fields=n_fields,
            n_shape=n_shape,
        )
    )
    lines.extend(
        [
            "",
            "    %s_scatter_crs(ev, element_matrix, rowptr, colidx, values);"
            % function_base,
            "  }",
            "",
            *_target().success_return_lines(),
            "}",
            "",
        ]
    )
    # Bound inside the guard below, and read afterwards by the precision entry
    # points -- whose own reads sit behind the same predicate, so they were safe
    # while the two lived in one function body and Python never evaluated the
    # dead branch.  Passing them across a call makes the read eager, so they
    # have to exist even when no packed CRS pass was requested.
    packed_discover_impl = packed_fill_impl = None
    packed_params = packed_fill_params = ()
    if crs_passes:
        packed_fill_impl = "%s_packed_fill_impl" % function_base
        packed_discover_impl = "%s_packed_discover_impl" % function_base
        packed_params = [
            argument.declaration for argument in PACKED_MESH_CORE_ARGUMENTS
        ] + [
            "const geom_t *const *const RSTR points",
        ]
        packed_params.extend(
            "const s_t %s" % parameter for parameter in dependencies.parameters
        )
        packed_params.extend(
            _mesh_stream_parameters(state_dependencies, system.fields, output=False)
        )
        packed_fill_params = tuple(
            packed_params
            + [
                "const count_t *const RSTR packed_element_entries",
                "s_t *const RSTR values",
            ]
        )
        packed_discover_params = tuple(
            [argument.declaration for argument in PACKED_MESH_CORE_ARGUMENTS]
            + [
                "const count_t *const RSTR rowptr",
                "const idx_t *const RSTR colidx",
                "count_t *const RSTR packed_element_entries",
            ]
        )
        lines.extend(
            [
                "template <typename s_t>",
                "%s int %s(" % (_function_qualifier(), packed_discover_impl),
            ]
        )
        for index, param in enumerate(packed_discover_params):
            lines.append("    %s%s" % (param, "," if index + 1 < len(packed_discover_params) else ""))
        lines.extend(
            [
                ") {",
                kernel_constant("NS", n_shape, indent="  "),
                discard_unused("nnodes", indent="  "),
                discard_unused("max_nodes_per_pack", indent="  "),
                discard_unused("n_shared_nodes", indent="  "),
                "#pragma omp parallel for schedule(static)",
                "  for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {",
                "    const ptrdiff_t e_start = pack * n_elements_per_pack;",
                "    const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);",
                "    for (ptrdiff_t element = e_start; element < e_end; ++element) {",
                "      idx_t ev[NS];",
                "      for (int shape = 0; shape < NS; ++shape) {",
                "        ev[shape] = %s_packed_global_node(elements[shape][element], pack, owned_nodes_ptr, ghost_ptr, ghost_idx);" % function_base,
                "      }",
                "      count_t *const entries = &packed_element_entries[element * NS * NS];",
                "      %s_discover_packed_crs_entries<s_t>(ev, rowptr, colidx, entries);" % function_base,
                "    }",
                "  }",
                "  return SFEM_SUCCESS;",
                "}",
                "",
                "template <typename s_t>",
                "%s int %s(" % (_function_qualifier(), packed_fill_impl),
            ]
        )
        for index, param in enumerate(packed_fill_params):
            lines.append("    %s%s" % (param, "," if index + 1 < len(packed_fill_params) else ""))
        lines.extend(
            [
                ") {",
                kernel_constant("ND", dim, indent="  "),
                kernel_constant("NQ", n_qp, indent="  "),
                kernel_constant("NS", n_shape, indent="  "),
                kernel_constant("NC", n_fields, indent="  "),
                kernel_constant("N_STREAMS", "NC * NS", indent="  "),
                kernel_constant("VS", "1", indent="  "),
                discard_unused("nnodes", indent="  "),
                discard_unused("n_shared_nodes", indent="  "),
            ]
        )
        lines.extend(
            _mesh_reference_alias_lines(
                prefix,
                rule,
                ISOPARAMETRIC_MODE,
                keep=kept_reference_tables,
            )
        )
        packed_coordinate_element_lines, packed_coordinate_element_array = (
            _coordinate_element_alias_lines(
                dim,
                n_shape,
                rule.element_type,
                "  ",
                pointer_type="uint16_t",
            )
            if tensor_product_geometry
            else ([], "elements")
        )
        lines.extend(packed_coordinate_element_lines)
        packed_field_element_lines, packed_field_element_array = _single_field_element_alias_lines(
            n_shape,
            field_shape_order,
            "  ",
            pointer_type="uint16_t",
        )
        lines.extend(packed_field_element_lines)
        lines.extend(
            [
                "",
                "#pragma omp parallel",
                "  {",
                "    s_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<s_t>(0, (size_t)ND * (size_t)max_nodes_per_pack);",
            ]
        )
        for role in live_field_roles(state_dependencies):
            # Slot 0 holds the coordinates; the roles follow in ABI order.
            lines.append(
                "    s_t *const RSTR pk_%s = sfem::codegen::thread_scratch<s_t>(%d, (size_t)NC * (size_t)max_nodes_per_pack);"
                % (role.name, role.index + 1)
            )
        lines.extend(
            [
                "",
                "#pragma omp for schedule(static)",
                "    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {",
                "      const ptrdiff_t e_start = pack * n_elements_per_pack;",
                "      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);",
                "      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];",
                "      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];",
                "      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];",
                "      const geom_t *const coordinate_components[ND] = {%s};"
                % ", ".join("points[%d]" % d for d in range(dim)),
                "      for (int d = 0; d < ND; ++d) {",
                "        s_t *const RSTR pk_coordinate = pk_coordinates + d * max_nodes_per_pack;",
                "        const geom_t *const RSTR coordinate_component = coordinate_components[d];",
                "        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                "          pk_coordinate[k] = s_t(coordinate_component[owned_nodes_ptr[pack] + k]);",
                "        }",
                "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                "          pk_coordinate[n_contiguous + k] = s_t(coordinate_component[ghosts[k]]);",
                "        }",
                "      }",
            ]
        )
        for role in live_field_roles(state_dependencies, roles=STATE_FIELD_ROLES):
            for field_index, field in enumerate(system.fields):
                pointer = role.field_pointer(field.name)
                lines.extend(
                    [
                        "      {",
                        "        s_t *const RSTR pk_field = pk_%s + %d * max_nodes_per_pack;"
                        % (role.name, field_index),
                        "        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                        "          pk_field[k] = %s[(owned_nodes_ptr[pack] + k) * %s_stride];"
                        % (pointer, role.name),
                        "        }",
                        "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                        "          pk_field[n_contiguous + k] = %s[ghosts[k] * %s_stride];"
                        % (pointer, role.name),
                        "        }",
                        "      }",
                    ]
                )
        lines.extend(
            [
                "",
                "      for (ptrdiff_t element = e_start; element < e_end; ++element) {",
                kernel_local("ne", "1", "const int", indent="        "),
                "        s_t element_matrix[%d];" % (len(row_streams) * len(column_streams)),
                "        s_t bcoordinates[ND * NS]%s;" % _wi_extent(),
                "        s_t badjugate_data[ND * ND][%s];" % _width_product("NQ"),
                "        s_t bdeterminant[%s];" % _width_product("NQ"),
            ]
        )
        for role in live_field_roles(state_dependencies):
            lines.append(
                "        s_t b%s[N_STREAMS]%s;" % (role.name, _wi_extent())
            )
        if not serves_this_matrix:
            lines.extend(
                [
                    "        s_t bdirection[N_STREAMS]%s;" % _wi_extent(),
                    "        s_t boutput[N_STREAMS]%s;" % _wi_extent(),
                ]
            )
        lines.extend(
            [
                "",
                "        for (int shape = 0; shape < NS; ++shape) {",
                "          const uint16_t packed_node = elements[shape][element];",
                "          const uint16_t coordinate_packed_node = %s[shape][element];" % packed_coordinate_element_array,
                "          for (int d = 0; d < ND; ++d) {",
                "            bcoordinates[shape * ND + d]%s = pk_coordinates[d * max_nodes_per_pack + coordinate_packed_node];" % _first_slot(),
                "        }",
            ]
        )
        for position, role in enumerate(live_field_roles(state_dependencies)):
            if packed_field_element_lines:
                if position == 0:
                    lines.append("          const uint16_t field_packed_node = %s[shape][element];" % packed_field_element_array)
                for field_index in range(len(system.fields)):
                    lines.append(
                        "          b%s[shape * NC + %d]" + _first_slot() + " = pk_%s[%d * max_nodes_per_pack + field_packed_node];"
                        % (role.name, field_index, role.name, field_index)
                    )
            else:
                for field_index in range(len(system.fields)):
                    lines.append(
                        "          b%s[shape * NC + %d]" + _first_slot() + " = pk_%s[%d * max_nodes_per_pack + packed_node];"
                        % (role.name, field_index, role.name, field_index)
                    )
        lines.extend(["        }", ""])
        if tensor_product_geometry:
            lines.extend(
                tensor_product_gradient_isoparametric_geometry_lines(
                    dim=dim,
                    n_shape=n_shape,
                    n_qp=rule.n_qp,
                    local_prefix=local_prefix,
                    coordinate_streams="bcoordinates",
                    contiguous_coordinate_streams=True,
                    adjugate_target=lambda component, index: (
                        "badjugate_data[%d][%s]" % (component, index)
                    ),
                    determinant_target=lambda index: (
                        "bdeterminant[%s]" % index
                    ),
                    adjugate_streams=tuple(
                        "badjugate_data[%d]" % component
                        for component in range(dim * dim)
                    ),
                    determinant_stream="bdeterminant",
                    shape_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "shape_1d"),
                    grad_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "grad_1d"),
                )
            )
        else:
            lines.extend(
                [
                    "      s_t *badjugate_streams[ND * ND] = {%s};"
                    % ", ".join(
                        "badjugate_data[%d]" % component
                        for component in range(dim * dim)
                    ),
                    *quadrature_scope_lines(rule.element_type, "      "),
                ]
            )
            hoists, coordinate, reference = _isoparametric_jacobian_hoists(
                rule, dim, n_shape, "        "
            )
            lines.extend(hoists)
            lines.extend(_target().work_item_prologue_lines("        "))
            for i in range(dim):
                for j in range(dim):
                    terms = _isoparametric_jacobian_terms(
                        rule, dim, n_shape, i, j, coordinate, reference
                    )
                    lines.append(
                        "        const s_t J%d%d = %s;"
                        % (i, j, " + ".join(terms))
                    )
            lines.extend(_isoparametric_geometry_assignment_lines(dim, "        ", rule))
            lines.extend(["      }"])
        if packed_field_element_lines:
            state_stream_args.update(
                (role.name, _BLOCK_FMT % role.name)
                for role in live_field_roles(
                    state_dependencies, roles=STATE_FIELD_ROLES
                )
            )
            direction_arg = "bdirection"
            output_arg = "boutput"
        else:
            for role in live_field_roles(state_dependencies, roles=STATE_FIELD_ROLES):
                role_lines, role_arg = _block_stream_argument(
                    "const s_t *",
                    "b%s_streams" % role.name,
                    _BLOCK_FMT % role.name,
                    n_streams,
                    field_stream_order,
                    "      ",
                    mutable=False,
                )
                lines.extend(role_lines)
                state_stream_args[role.name] = role_arg
            direction_lines, direction_arg = _block_stream_argument(
                "const s_t *",
                "bdirection_streams",
                "bdirection",
                n_streams,
                field_stream_order,
                "      ",
                mutable=False,
            )
            output_lines, output_arg = _block_stream_argument(
                "s_t *",
                "boutput_streams",
                "boutput",
                n_streams,
                field_stream_order,
                "      ",
                mutable=True,
            )
            lines.extend(direction_lines)
            lines.extend(output_lines)
        lines.append(
            "      const s_t *const badjugate[ND * ND] = {%s};"
            % ", ".join("badjugate_data[%d]" % i for i in range(dim * dim))
        )
        packed_call_args = list(call_args)
        packed_call_args[-1] = output_arg
        lines.extend([""])
        lines.extend(
            _element_matrix_fill_lines(
                "      ",
                row_streams,
                column_streams,
                row_tensor_streams,
                column_tensor_streams,
                block_function,
                packed_call_args,
                element_matrix_kernel=element_matrix_call,
                element_matrix_args=element_matrix_call_args,
                n_fields=n_fields,
                n_shape=n_shape,
            )
        )
        lines.extend(
            [
                "",
                "      const count_t *const entries = &packed_element_entries[element * NS * NS];",
                "      %s_scatter_packed_crs_entries(element_matrix, entries, values);" % function_base,
                "      }",
                "    }",
            ]
        )
        lines.extend(
            [
                "  }",
                "  return SFEM_SUCCESS;",
                "}",
                "",
            ]
        )
    lines.extend(
        [
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )
    _scalar_crs_precision_entry_points(
        tuple(abi_geometry_name(stream) for stream in geometry_streams)
        if is_affine_assembly
        else ("points",),
        dependencies,
        function_base,
        impl,
        lines,
        matrix_formats,
        crs_passes,
        packed_discover_impl,
        packed_fill_impl,
        packed_fill_params,
        packed_params,
        params,
        state_dependencies,
        system,
    )
    return _drop_unread_adjugate_views(lines)


def _isoparametric_mesh_operator_source(
    system,
    prefix,
    local_prefix,
    specialization,
    form,
    dependencies,
    coefficients,
    basis_family=None,
    geometry_family=None,
):
    rule = specialization.quadrature_rule
    dim = system.dim
    n_fields = len(system.fields)
    n_shape = rule.n_shape
    n_qp = rule.n_qp
    vector_size = current_target().effective_vector_size(specialization.vector_size)
    tensor_product = is_tensor_product_family(basis_family)
    tensor_product_geometry = is_tensor_product_family(geometry_family)
    gradient_metric = None
    shape_order = gather_shape_order(rule.element_type, dim, n_shape, tensor_product)
    field_stream_order = streams_in_shape_order(
        tuple(range(n_fields * n_shape)),
        n_fields,
        shape_order,
    )
    impl = "%s_%s_i_msoa_impl" % (prefix, form)
    block = "%s_%s_block" % (local_prefix, form)
    params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
        "const geom_t *const *const RSTR points",
    ]
    params.extend(
        "const s_t %s" % parameter for parameter in dependencies.parameters
    )
    params.extend(_mesh_stream_parameters(dependencies, system.fields))
    params = with_team_element_range(params, _target())
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename s_t>",
        _target().mesh_function_line(impl),
    ]
    for index, param in enumerate(params):
        lines.append(
            "    %s%s" % (param, "," if index + 1 < len(params) else "")
        )
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_shape, indent="  "),
            kernel_constant("NC", n_fields, indent="  "),
            *_width_constant_lines(vector_size),
            discard_unused("nnodes", indent="  "),
            discard_unused("nelements", indent="  "),
        ]
    )
    lines.extend(_mesh_reference_alias_lines(prefix, rule, ISOPARAMETRIC_MODE))
    field_shape_order = _single_field_shape_order(n_shape, n_fields, field_stream_order)
    field_element_lines, field_element_array = _single_field_element_alias_lines(
        n_shape,
        field_shape_order,
        "  ",
    )
    lines.extend(field_element_lines)
    coordinate_element_lines, coordinate_element_array = (
        _coordinate_element_alias_lines(
            dim,
            n_shape,
            rule.element_type,
            "  ",
        )
        if tensor_product_geometry
        else ([], "elements")
    )
    lines.extend(coordinate_element_lines)
    lines.extend(
        [
            "",
            *_mesh_loop_lines(),
            "    s_t bcoordinates[%d * NS]%s;" % (dim, _wi_extent()),
            "    s_t badjugate_data[%d][%s];"
            % (dim * dim, _width_product("NQ")),
            "    s_t bdeterminant[%s];" % _width_product("NQ"),
        ]
    )
    for role in live_field_roles(dependencies):
        lines.append(
            "    s_t b%s[NC * NS]%s;" % (role.name, _wi_extent())
        )
    if gradient_metric is not None:
        lines.append(
            "    s_t bgeom_metric_data[%d][%s];"
            % (gradient_metric.metric_components, _width_product("NQ"))
        )
    lines.extend(
        [
            "    s_t boutput[NC * NS]%s;" % _wi_extent(),
        ]
    )
    lines.extend(["", *_coordinate_gather_lines(dim, "    ", coordinate_element_array)])
    lines.extend(_field_gather_lines(system, dependencies, "    ", field_element_array))
    lines.extend(["", *_zero_block_output_lines("boutput", n_fields * n_shape, "    ")])
    if tensor_product_geometry:
        lines.append("")
        lines.extend(
            tensor_product_gradient_isoparametric_geometry_lines(
                dim=dim,
                n_shape=n_shape,
                n_qp=rule.n_qp,
                local_prefix=local_prefix,
                coordinate_streams="bcoordinates",
                contiguous_coordinate_streams=True,
                adjugate_target=lambda component, index: (
                    "badjugate_data[%d][%s]" % (component, index)
                ),
                determinant_target=lambda index: (
                    "bdeterminant[%s]" % index
                ),
                adjugate_streams=tuple(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                determinant_stream="bdeterminant",
                shape_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "shape_1d"),
                grad_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "grad_1d"),
            )
        )
    else:
        lines.extend(
            [
                "",
                "    s_t *badjugate_streams[ND * ND] = {%s};"
                % ", ".join(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                *quadrature_scope_lines(rule.element_type, "    "),
            ]
        )
        hoists, coordinate, reference = _isoparametric_jacobian_hoists(
            rule, dim, n_shape, "      "
        )
        lines.extend(hoists)
        lines.extend(_work_item_loop_lines("      "))
        for i in range(dim):
            for j in range(dim):
                terms = _isoparametric_jacobian_terms(
                    rule, dim, n_shape, i, j, coordinate, reference
                )
                lines.append(
                    "        const s_t J%d%d = %s;"
                    % (i, j, " + ".join(terms))
                )
        lines.extend(_isoparametric_geometry_assignment_lines(dim, "        ", rule))
        lines.extend(["      }", "    }"])
    if gradient_metric is not None:
        lines.extend(
            [
                "",
                *quadrature_scope_lines(rule.element_type, "    "),
                *_work_item_loop_lines("      "),
                "        const ptrdiff_t goff = %s;" % _block_offset("q"),
            ]
        )
        lines.extend(
            _geometry_metric_grouping_lines(
                dim,
                "bdeterminant[goff]",
                lambda component: "badjugate_data[%d][goff]" % component,
                lambda component: "bgeom_metric_data[%d][goff]" % component,
                "        ",
                "metric",
            )
        )
        lines.extend(["      }", "    }"])
    lines.append("")
    block_stream_lines, block_stream_args = _single_field_block_stream_arguments(
        dependencies,
        n_fields * n_shape,
        field_stream_order,
        "    ",
        force_contiguous=bool(field_element_lines),
    )
    lines.extend(block_stream_lines)
    block_function = "%s_contiguous" % block if not block_stream_lines else block
    lines.extend(
        _blocked_adjugate_array_lines(dependencies, dim, "%d" % (dim * dim), "    ")
    )
    if gradient_metric is not None:
        lines.append(
            "    const s_t *const bgeom_metric[%d] = %s;"
            % (
                gradient_metric.metric_components,
                _geometry_metric_stream_initializer(
                    "bgeom_metric_data",
                    dim,
                ),
            )
        )
    call_args = _local_kernel_count_args(False, "ne", _work_item_block_stride())
    call_args.extend(
        _stream_call_arguments(
            _block_stream_plans(
                dependencies,
                dim,
                n_fields,
                tensor_product,
                gradient_metric,
            ),
            lambda stream: _block_call_argument(
                stream, ISOPARAMETRIC_MODE, block_stream_args
            ),
        )
    )
    lines.extend(
        [
            "",
            "    %s%s(%s);"
            % (block_function, _micro_kernel_template(), ", ".join(call_args)),
            "",
        ]
    )
    lines.extend(_field_atomic_scatter_lines(system, "    ", field_element_array))
    lines.extend(
        [
            "  }",
            "",
            *_target().success_return_lines(),
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )
    function = "%s_%s_i_msoa" % (prefix, form)
    call_args = ["nelements", "nnodes", "elements", "points"]
    call_args.extend(map(str, dependencies.parameters))
    call_args.extend(_mesh_stream_arguments(dependencies, system.fields))
    call_args = with_team_element_range_arguments(call_args, _target())
    lines.extend(
        _runtime_typed_entry_point(
            function,
            params,
            call_args,
            lambda scalar_type, arguments: list(
                _target().mesh_launch_lines(impl, scalar_type, arguments)
            ),
        )
    )
    return lines


def _scalar_packed_jacobian_action_source(
    system,
    prefix,
    local_prefix,
    specialization,
    dependencies,
    coefficients,
    basis_family=None,
    geometry_family=None,
    two_pass=False,
):
    if not publishes_scalar_jacobian_action(system, dependencies):
        return []
    rule = specialization.quadrature_rule
    dim = system.dim
    n_fields = len(system.fields)
    n_shape = rule.n_shape
    n_qp = rule.n_qp
    tensor_product = is_tensor_product_family(basis_family)
    tensor_product_geometry = is_tensor_product_family(geometry_family)
    shape_order = gather_shape_order(rule.element_type, dim, n_shape, tensor_product)
    field_stream_order = streams_in_shape_order(
        tuple(range(n_fields * n_shape)),
        n_fields,
        shape_order,
    )
    packed_token = "jacobian_action_packed_two_pass_i_msoa" if two_pass else "jacobian_action_packed_i_msoa"
    function = "%s_%s" % (prefix, packed_token)
    impl = "%s_impl" % function
    block = "%s_jacobian_action_block" % local_prefix
    block_function = "%s_contiguous" % block
    params = [
        argument.declaration for argument in PACKED_MESH_CORE_ARGUMENTS
    ]
    if two_pass:
        params.extend(
            [
                argument.declaration
                for argument in packed_mesh_ghost_reduce_arguments()
            ]
        )
    params.append("const geom_t *const *const RSTR points")
    params.extend("const s_t %s" % parameter for parameter in dependencies.parameters)
    params.extend(
        _mesh_stream_parameters(
            jacobian_action_dependencies(dependencies), system.fields
        )
    )
    coordinate_element_lines, coordinate_element_array = (
        _coordinate_element_alias_lines(
            dim,
            n_shape,
            rule.element_type,
            "  ",
            pointer_type="uint16_t",
        )
        if tensor_product_geometry
        else ([], "elements")
    )
    field_shape_order = _single_field_shape_order(n_shape, n_fields, field_stream_order)
    field_element_lines, field_element_array = _single_field_element_alias_lines(
        n_shape,
        field_shape_order,
        "  ",
        pointer_type="uint16_t",
    )
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename s_t>",
        "%s int %s(" % (_function_qualifier(), impl),
    ]
    for index, param in enumerate(params):
        lines.append("    %s%s" % (param, "," if index + 1 < len(params) else ""))
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_shape, indent="  "),
            kernel_constant("NC", n_fields, indent="  "),
            kernel_constant("N_STREAMS", "NC * NS", indent="  "),
            *_width_constant_lines(current_target().effective_vector_size(specialization.vector_size)),
            discard_unused("nnodes", indent="  "),
        ]
    )
    lines.extend(_mesh_reference_alias_lines(prefix, rule, ISOPARAMETRIC_MODE))
    lines.extend(coordinate_element_lines)
    lines.extend(field_element_lines)
    lines.extend(
        [
            "",
            *_parallel_region_lines(),
            "  {",
            "    s_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<s_t>(0, (size_t)ND * (size_t)max_nodes_per_pack);",
        ]
    )
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        # Both state roles are handed scratch slot 1, which aliases them if a
        # form ever reads current and previous together here.  No shipped
        # material does -- these emitters are guarded to single-field kernels
        # and no single-field material has a previous state, so pack_previous
        # appears in none of the generated sources.  Preserved verbatim rather
        # than corrected: the gate on this branch is byte-identity, and a fix
        # belongs with a case that can exercise it.  ARCHITECTURE.html OP 12.
        lines.append(
            "    s_t *const RSTR pk_%s = sfem::codegen::thread_scratch<s_t>(1, (size_t)max_nodes_per_pack);"
            % role.name
        )
    lines.extend(
        [
            "    s_t *const RSTR pk_direction = sfem::codegen::thread_scratch<s_t>(2, (size_t)max_nodes_per_pack);",
            "    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)max_nodes_per_pack);",
            "",
            *_worksharing_for_lines("static"),
            "    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {",
            "      const ptrdiff_t e_start = pack * n_elements_per_pack;",
            "      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);",
            "      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];",
            "      const ptrdiff_t n_shared = n_shared_nodes[pack];",
            "      const ptrdiff_t n_not_shared = n_contiguous - n_shared;",
            "      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];",
            "      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];",
            "      const geom_t *const coordinate_components[ND] = {%s};"
            % ", ".join("points[%d]" % d for d in range(dim)),
            "      for (int d = 0; d < ND; ++d) {",
            "        s_t *const RSTR pk_coordinate = pk_coordinates + d * max_nodes_per_pack;",
            "        const geom_t *const RSTR coordinate_component = coordinate_components[d];",
            "        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
            "          pk_coordinate[k] = s_t(coordinate_component[owned_nodes_ptr[pack] + k]);",
            "        }",
            "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
            "          pk_coordinate[n_contiguous + k] = s_t(coordinate_component[ghosts[k]]);",
            "        }",
            "      }",
        ]
    )
    field = system.fields[0]
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        lines.extend(
            [
                "      for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                "        const idx_t node = owned_nodes_ptr[pack] + k;",
                "        pk_%s[k] = %s[node * %s];"
                % (role.name, role.field_pointer(field.name), role.stride),
                "      }",
                "      for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                "        pk_%s[n_contiguous + k] = %s[ghosts[k] * %s];"
                % (role.name, role.field_pointer(field.name), role.stride),
                "      }",
            ]
        )
    lines.extend(
        [
            "      for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
            "        const idx_t node = owned_nodes_ptr[pack] + k;",
            "        pk_direction[k] = %s_direction[node * direction_stride];" % field.name,
            "      }",
            "      for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
            "        pk_direction[n_contiguous + k] = %s_direction[ghosts[k] * direction_stride];" % field.name,
            "      }",
            "",
            "      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {",
            "        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);",
            "        s_t bcoordinates[ND * NS]%s;" % _wi_extent(),
            "        s_t badjugate_data[ND * ND][%s];" % _width_product("NQ"),
            "        s_t bdeterminant[%s];" % _width_product("NQ"),
        ]
    )
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        lines.append(
            "        s_t b%s[N_STREAMS]%s;" % (role.name, _wi_extent())
        )
    lines.extend(
        [
            "        s_t bdirection[N_STREAMS]%s;" % _wi_extent(),
            "        s_t boutput[N_STREAMS]%s;" % _wi_extent(),
            "",
            "        for (int shape = 0; shape < NS; ++shape) {",
            "          const uint16_t *const RSTR coordinate_shape = %s[shape];" % coordinate_element_array,
            "          const uint16_t *const RSTR field_shape = %s[shape];" % field_element_array,
            "          for (int d = 0; d < ND; ++d) {",
            *_hoisted_row_lines(
                "s_t *const RSTR",
                "bcoordinate_row",
                "bcoordinates[shape * ND + d]",
                "            ",
            )[0],
            *work_item_scope_header_lines("            "),
            "              %s%s = pk_coordinates[d * max_nodes_per_pack + coordinate_shape[%s]];"
            % (
                _hoisted_row_lines(
                    "s_t *const RSTR",
                    "bcoordinate_row",
                    "bcoordinates[shape * ND + d]",
                    "            ",
                )[1],
                _wi(),
                _elem(),
            ),
            "            }",
            "          }",
        ]
    )
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        lines.extend(
            [
                *work_item_scope_header_lines("          "),
                ('            b%s[shape]' + _wi() + ' = pk_%s[field_shape[' + _elem() + ']];')
                % (role.name, role.name),
                "          }",
            ]
        )
    lines.extend(
        [
            *work_item_scope_header_lines("          "),
            '            bdirection[shape]' + _wi() + ' = pk_direction[field_shape[' + _elem() + ']];',
            '            boutput[shape]' + _wi() + ' = s_t(0);',
            "          }",
            "        }",
        ]
    )
    if tensor_product_geometry:
        lines.append("")
        lines.extend(
            tensor_product_gradient_isoparametric_geometry_lines(
                dim=dim,
                n_shape=n_shape,
                n_qp=rule.n_qp,
                local_prefix=local_prefix,
                coordinate_streams="bcoordinates",
                contiguous_coordinate_streams=True,
                adjugate_target=lambda component, index: (
                    "badjugate_data[%d][%s]" % (component, index)
                ),
                determinant_target=lambda index: ("bdeterminant[%s]" % index),
                adjugate_streams=tuple(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                determinant_stream="bdeterminant",
                shape_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "shape_1d"),
                grad_name=_mesh_reference_name(ISOPARAMETRIC_MODE, "grad_1d"),
            )
        )
    else:
        lines.extend(
            [
                "",
                "        s_t *badjugate_streams[ND * ND] = {%s};"
                % ", ".join(
                    "badjugate_data[%d]" % component
                    for component in range(dim * dim)
                ),
                *quadrature_scope_lines(rule.element_type, "        "),
            ]
        )
        hoists, coordinate, reference = _isoparametric_jacobian_hoists(
            rule, dim, n_shape, "          "
        )
        lines.extend(hoists)
        lines.extend(_work_item_loop_lines("          "))
        for i in range(dim):
            for j in range(dim):
                terms = _isoparametric_jacobian_terms(
                    rule, dim, n_shape, i, j, coordinate, reference
                )
                lines.append(
                    "            const s_t J%d%d = %s;"
                    % (i, j, " + ".join(terms))
                )
        lines.extend(_isoparametric_geometry_assignment_lines(dim, "            ", rule))
        lines.extend(["          }", "        }"])
    lines.extend(
        _blocked_adjugate_array_lines(dependencies, dim, "ND * ND", "        ")
    )
    call_args = _local_kernel_count_args(False, "ne", _work_item_block_stride())
    call_args.extend(
        _stream_call_arguments(
            _block_stream_plans(
                jacobian_action_dependencies(dependencies), dim, n_fields, tensor_product
            ),
            lambda stream: _block_call_argument(
                stream, ISOPARAMETRIC_MODE
            ),
        )
    )
    lines.extend(
        [
            "",
            "        %s%s(%s);"
            % (block_function, _micro_kernel_template(), ", ".join(call_args)),
            "",
            "        for (int shape = 0; shape < NS; ++shape) {",
            "          const uint16_t *const RSTR field_shape = %s[shape];"
            % field_element_array,
            # Serial on purpose: two work items of one block can land on the
            # same packed node, so this scope must not vectorize.
            *work_item_scope_header_lines("          ", serial=True),
            '            pk_out[field_shape[' + _elem() + ']] += boutput[shape]' + _wi() + ';',
            "          }",
            "        }",
            "      }",
            "",
        ]
    )
    if two_pass:
        lines.extend(
            [
                "      const ptrdiff_t ghost_off = ghost_ptr[pack];",
                "      for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                "        %s_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_out[k];" % field.name,
                "        pk_out[k] = s_t(0);",
                "      }",
                "      for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                "        ghost_buf[ghost_off + k] = pk_out[n_contiguous + k];",
                "        pk_out[n_contiguous + k] = s_t(0);",
                "      }",
                "    }",
                "  }",
                "",
                *_target().parallel_element_loop_lines("static"),
                "  for (ptrdiff_t row = 0; row < n_ghost_reduce_rows; ++row) {",
                "    const idx_t dest = ghost_reduce_dest[row];",
                "    const ptrdiff_t begin = ghost_reduce_ptr[row];",
                "    const ptrdiff_t end = ghost_reduce_ptr[row + 1];",
                "    s_t sum = s_t(0);",
                "    for (ptrdiff_t j = begin; j < end; ++j) {",
                "      sum += ghost_buf[ghost_reduce_idx[j]];",
                "    }",
                "    %s_out[dest * out_stride] += sum;" % field.name,
                "  }",
                "  return SFEM_SUCCESS;",
                "}",
                "",
                "} // namespace codegen",
                "} // namespace sfem",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "      for (ptrdiff_t k = 0; k < n_not_shared; ++k) {",
                "        %s_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_out[k];" % field.name,
                "        pk_out[k] = s_t(0);",
                "      }",
                "      for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {",
                *_scatter_add_lines(
                    "%s_out[(owned_nodes_ptr[pack] + k) * out_stride]" % field.name,
                    "pk_out[k]",
                    "        ",
                    "",
                ),
                "        pk_out[k] = s_t(0);",
                "      }",
                "      for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                *_scatter_add_lines(
                    "%s_out[ghosts[k] * out_stride]" % field.name,
                    "pk_out[n_contiguous + k]",
                    "        ",
                    "",
                ),
                "        pk_out[n_contiguous + k] = s_t(0);",
                "      }",
                "    }",
                "  }",
                "  return SFEM_SUCCESS;",
                "}",
                "",
                "} // namespace codegen",
                "} // namespace sfem",
                "",
            ]
        )
    call_args = [
        "n_packs",
        "n_elements_per_pack",
        "nelements",
        "nnodes",
        "max_nodes_per_pack",
        "elements",
        "owned_nodes_ptr",
        "n_shared_nodes",
        "ghost_ptr",
        "ghost_idx",
    ]
    if two_pass:
        call_args.extend(
            [
                "n_ghost_entries",
                "n_ghost_reduce_rows",
                "ghost_reduce_ptr",
                "ghost_reduce_idx",
                "ghost_reduce_dest",
                "ghost_buf",
            ]
        )
    call_args.append("points")
    call_args.extend(map(str, dependencies.parameters))
    call_args.extend(
        _mesh_stream_arguments(
            jacobian_action_dependencies(dependencies), system.fields
        )
    )
    lines.extend(
        _runtime_typed_entry_point(
            function,
            params,
            call_args,
            lambda scalar_type, arguments: [
                "  return sfem::codegen::%s<%s>(%s);"
                % (impl, scalar_type, ", ".join(arguments)),
            ],
        )
    )
    return lines


def _scalar_packed_affine_jacobian_action_source(
    system,
    prefix,
    local_prefix,
    specialization,
    dependencies,
    coefficients,
    basis_family=None,
    two_pass=False,
):
    if not publishes_scalar_jacobian_action(system, dependencies):
        return []
    # Affine packed two-pass is covered by isoparametric packed two-pass emission and
    # hand-written PackedLaplacian; skip incomplete specialized affine two-pass paths.
    if two_pass:
        return []
    rule = specialization.quadrature_rule
    dim = system.dim
    n_fields = len(system.fields)
    n_shape = rule.n_shape
    n_qp = rule.n_qp
    vector_size = current_target().effective_vector_size(specialization.vector_size)
    tensor_product = is_tensor_product_family(basis_family)
    specialized_prefix = _constant_p1_affine_specialized_local_prefix(
        local_prefix,
        rule,
    )
    gradient_metric = (
        None
        if tensor_product or specialized_prefix is None
        else simplex_gradient_metric_transformation(
            system.fields,
            rule,
            coefficients,
            dependencies,
        )
    )
    uses_cached_affine_metric = _uses_cached_affine_metric(gradient_metric)
    # The aliases go when nothing reads them: a gradient-metric loop has the
    # basis contracted into the metric before the call, and a closed-form one has
    # the whole reference basis folded into the kernel.  A specialisation exists
    # for any P1 rule -- its gradients are constant however many points it
    # carries -- but it folds only under the one-point rule, so the question is
    # the strategy's and not the specialisation's.
    omit_simplex_reference_basis_inputs = (
        gradient_metric is not None or _uses_constant_p1_expansion(rule)
    )
    shape_order = gather_shape_order(rule.element_type, dim, n_shape, tensor_product)
    field_stream_order = streams_in_shape_order(
        tuple(range(n_fields * n_shape)),
        n_fields,
        shape_order,
    )
    packed_token = "jacobian_action_packed_two_pass_a_msoa" if two_pass else "jacobian_action_packed_a_msoa"
    function = "%s_%s" % (prefix, packed_token)
    impl = "%s_impl" % function
    # Wherever a specialisation exists, which is wherever this element evaluates
    # in closed form.  It used to be routed to only when a gradient metric had
    # been isolated, so on every other form the specialised kernel was emitted,
    # never called, and -- having nothing to specialise before the shape values
    # and the weight were folded -- byte-identical to the generic one.
    block_prefix = specialized_prefix if specialized_prefix is not None else local_prefix
    block = "%s_jacobian_action_block" % block_prefix
    block_function = "%s_contiguous" % block
    # Which geometry streams an affine kernel carries, and in what order, is
    # `plans.geometry_quantities`: the cached metric, or the adjugate when the
    # form needs one, followed by the determinant.  This site and one more
    # spelled the same three cases as a nested ternary.
    affine_geometry = local_geometry_streams(
        dependencies,
        dim,
        gradient_metric.metric_components if uses_cached_affine_metric else None,
    )
    affine_geometry_streams = tuple(name for name, _role in affine_geometry)
    affine_geometry_stream_indices = {
        stream: index for index, stream in enumerate(affine_geometry_streams)
    }
    params = [
        argument.declaration for argument in PACKED_MESH_CORE_ARGUMENTS
    ]
    params.extend(
        mesh_geometry_parameters(
            dependencies,
            dim,
            gradient_metric.metric_components if uses_cached_affine_metric else None,
        )
    )
    params.extend("const s_t %s" % parameter for parameter in dependencies.parameters)
    params.extend(
        _mesh_stream_parameters(
            jacobian_action_dependencies(dependencies), system.fields
        )
    )
    field = system.fields[0]
    field_shape_order = _single_field_shape_order(n_shape, n_fields, field_stream_order)
    field_element_lines, field_element_array = _single_field_element_alias_lines(
        n_shape,
        field_shape_order,
        "  ",
        pointer_type="uint16_t",
    )
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename s_t, typename g_t>",
        "%s int %s(" % (_function_qualifier(), impl),
    ]
    for index, param in enumerate(params):
        lines.append("    %s%s" % (param, "," if index + 1 < len(params) else ""))
    lines.extend(
        [
            ") {",
            kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_shape, indent="  "),
            kernel_constant("NC", n_fields, indent="  "),
            kernel_constant("N_STREAMS", "NC * NS", indent="  "),
            *_width_constant_lines(vector_size),
            discard_unused("nnodes", indent="  "),
            discard_unused("max_nodes_per_pack", indent="  "),
        ]
    )
    lines.extend(
        _mesh_reference_alias_lines(
            prefix,
            rule,
            AFFINE_MODE,
            emit_reference_basis=not omit_simplex_reference_basis_inputs,
        )
    )
    lines.extend(field_element_lines)
    lines.extend(
        [
            "",
            *_parallel_region_lines(),
            "  {",
        ]
    )
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        # Both state roles are handed scratch slot 1, which aliases them if a
        # form ever reads current and previous together here.  No shipped
        # material does -- these emitters are guarded to single-field kernels
        # and no single-field material has a previous state, so pack_previous
        # appears in none of the generated sources.  Preserved verbatim rather
        # than corrected: the gate on this branch is byte-identity, and a fix
        # belongs with a case that can exercise it.  ARCHITECTURE.html OP 12.
        lines.append(
            "    s_t *const RSTR pk_%s = sfem::codegen::thread_scratch<s_t>(1, (size_t)max_nodes_per_pack);"
            % role.name
        )
    lines.extend(
        [
            "    s_t *const RSTR pk_direction = sfem::codegen::thread_scratch<s_t>(2, (size_t)max_nodes_per_pack);",
            "    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)max_nodes_per_pack);",
            "",
            *_worksharing_for_lines("static"),
            "    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {",
            "      const ptrdiff_t e_start = pack * n_elements_per_pack;",
            "      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);",
            "      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];",
            "      const ptrdiff_t n_shared = n_shared_nodes[pack];",
            "      const ptrdiff_t n_not_shared = n_contiguous - n_shared;",
            "      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];",
            "      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];",
        ]
    )
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        lines.extend(
            [
                "      for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                "        const idx_t node = owned_nodes_ptr[pack] + k;",
                "        pk_%s[k] = %s[node * %s];"
                % (role.name, role.field_pointer(field.name), role.stride),
                "      }",
                "      for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                "        pk_%s[n_contiguous + k] = %s[ghosts[k] * %s];"
                % (role.name, role.field_pointer(field.name), role.stride),
                "      }",
            ]
        )
    lines.extend(
        [
            "      for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
            "        const idx_t node = owned_nodes_ptr[pack] + k;",
            "        pk_direction[k] = %s_direction[node * direction_stride];" % field.name,
            "      }",
            "      for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
            "        pk_direction[n_contiguous + k] = %s_direction[ghosts[k] * direction_stride];" % field.name,
            "      }",
            "",
            "      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {",
            "        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);",
        ]
    )
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        lines.append(
            "        s_t b%s[N_STREAMS]%s;" % (role.name, _wi_extent())
        )
    lines.extend(
        [
            "        s_t bdirection[N_STREAMS]%s;" % _wi_extent(),
            "        s_t boutput[N_STREAMS]%s;" % _wi_extent(),
            "",
            "        for (int shape = 0; shape < NS; ++shape) {",
            "          const uint16_t *const RSTR field_shape = %s[shape];" % field_element_array,
        ]
    )
    for role in live_field_roles(dependencies, roles=STATE_FIELD_ROLES):
        lines.extend(
            [
                *work_item_scope_header_lines("          "),
                ('            b%s[shape]' + _wi() + ' = pk_%s[field_shape[' + _elem() + ']];')
                % (role.name, role.name),
                "          }",
            ]
        )
    lines.extend(
        [
            *work_item_scope_header_lines("          "),
            '            bdirection[shape]' + _wi() + ' = pk_direction[field_shape[' + _elem() + ']];',
            '            boutput[shape]' + _wi() + ' = s_t(0);',
            "          }",
            "        }",
        ]
    )
    lines.extend(_affine_geometry_stream_conversion_lines(affine_geometry_streams, "        "))
    lines.extend(_affine_adjugate_alias_lines(affine_geometry, "        "))
    if uses_cached_affine_metric:
        lines.append(
            "        const s_t *const bgeom_metric[%d] = {%s};"
            % (
                gradient_metric.metric_components,
                _indexed_geometry_metric_stream_initializer(
                    "bageom_streams",
                    dim,
                    getattr(
                        gradient_metric,
                        "affine_geometry_component_order",
                        "upper_column_major",
                    ),
                ),
            )
        )
        lines.append(
            "        static const s_t cached_affine_metric_q_weight[1] = {s_t(1)};"
        )
    elif gradient_metric is not None:
        lines.append(
            "        s_t bgeom_metric_data[%d]%s;"
            % (gradient_metric.metric_components, _wi_extent())
        )
        lines.extend(["", *_work_item_loop_lines("        ")])
        lines.extend(
            _geometry_metric_grouping_lines(
                dim,
                ('bageom_streams[%d]' + _ptr())
                % affine_geometry_stream_indices["det0"],
                lambda component: ('bageom_streams[%d]' + _ptr())
                % affine_geometry_stream_indices["adj%d" % component],
                lambda component: ('bgeom_metric_data[%d]' + _wi()) % component,
                "          ",
                "metric",
            )
        )
        lines.append("        }")
        lines.append(
            "        const s_t *const bgeom_metric[%d] = %s;"
            % (
                gradient_metric.metric_components,
                _geometry_metric_stream_initializer(
                    "bgeom_metric_data",
                    dim,
                ),
            )
        )
    call_args = _local_kernel_count_args(
        _uses_constant_p1_expansion(rule), "ne", "0"
    )
    call_args.extend(
        _stream_call_arguments(
            _block_stream_plans(
                jacobian_action_dependencies(dependencies),
                dim,
                n_fields,
                tensor_product,
                gradient_metric,
                needs_reference_basis=not _uses_constant_p1_expansion(rule),
            ),
            lambda stream: _block_call_argument(
                stream,
                AFFINE_MODE,
            _affine_block_names(
                affine_geometry_stream_indices, uses_cached_affine_metric
            ),
            ),
        )
    )
    lines.extend(
        [
            "",
            "        %s%s(%s);"
            % (block_function, _micro_kernel_template(), ", ".join(call_args)),
            "",
            "        for (int shape = 0; shape < NS; ++shape) {",
            "          const uint16_t *const RSTR field_shape = %s[shape];" % field_element_array,
            # Serial on purpose: two work items of one block can land on the
            # same packed node, so this scope must not vectorize.
            *work_item_scope_header_lines("          ", serial=True),
            '            pk_out[field_shape[' + _elem() + ']] += boutput[shape]' + _wi() + ';',
            "          }",
            "        }",
            "      }",
            "",
            "      for (ptrdiff_t k = 0; k < n_not_shared; ++k) {",
            "        %s_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_out[k];" % field.name,
            "        pk_out[k] = s_t(0);",
            "      }",
            "      for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {",
            *_scatter_add_lines(
                "%s_out[(owned_nodes_ptr[pack] + k) * out_stride]" % field.name,
                "pk_out[k]",
                "        ",
                "",
            ),
            "        pk_out[k] = s_t(0);",
            "      }",
            "      for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
            *_scatter_add_lines(
                "%s_out[ghosts[k] * out_stride]" % field.name,
                "pk_out[n_contiguous + k]",
                "        ",
                "",
            ),
            "        pk_out[n_contiguous + k] = s_t(0);",
            "      }",
            "    }",
            "  }",
            "  return SFEM_SUCCESS;",
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )
    call_args = [
        "n_packs",
        "n_elements_per_pack",
        "nelements",
        "nnodes",
        "max_nodes_per_pack",
        "elements",
        "owned_nodes_ptr",
        "n_shared_nodes",
        "ghost_ptr",
        "ghost_idx",
    ]
    call_args.extend(
        mesh_geometry_argument_names(
            dependencies,
            dim,
            gradient_metric.metric_components
            if uses_cached_affine_metric
            else None,
        )
    )
    call_args.extend(map(str, dependencies.parameters))
    call_args.extend(
        _mesh_stream_arguments(
            jacobian_action_dependencies(dependencies), system.fields
        )
    )
    lines.extend(
        _runtime_typed_entry_point(
            function,
            params,
            call_args,
            lambda scalar_type, arguments: [
                "  return sfem::codegen::%s<%s, geom_t>(%s);"
                % (impl, scalar_type, ", ".join(arguments)),
            ],
        )
    )
    return lines


def _isoparametric_jacobian_hoists(rule, dim, n_shape, indent):
    """Everything the isoparametric Jacobian reads that the work item does not.

    The Jacobian is a sum over the shape functions, unrolled, and every one of
    its `dim * dim` entries reads the same two things: a row of the coordinate
    tile, whose offset is a compile-time constant, and an entry of the reference
    gradient table, which is a constant of the quadrature point.  Written inline
    that is `n_shape * dim` address computations and `n_shape * dim` table reads
    *per entry*, all of them inside the vectorised loop -- ninety reads of thirty
    values for a TET10.

    Returns the lines to place above the work-item loop and two lookups the terms
    are then spelled with.  A constant-P1 element folds its gradients, so it has
    no table to read and the reference lookup is empty.
    """
    lines = []
    coordinate = {}
    for shape in range(n_shape):
        for row in range(dim):
            declarations, base = _hoisted_row_lines(
                "const s_t *const RSTR",
                "coordinate_row%d" % (shape * dim + row),
                "bcoordinates[%d]" % (shape * dim + row),
                indent,
            )
            lines.extend(declarations)
            coordinate[(shape, row)] = base
    reference = {}
    for _ in (constant_p1_simplex_reference_gradients(rule),):
        if _ is not None:
            continue
        for col in range(dim):
            for shape in range(n_shape):
                name = "cell_grad_ref%d_%d" % (col, shape)
                lines.append(
                    "%sconst s_t %s = %s[q * NS + %d];"
                    % (
                        indent,
                        name,
                        _mesh_reference_name(
                            ISOPARAMETRIC_MODE,
                            sfem_simplex_grad_ref_name("grad_ref", col),
                        ),
                        shape,
                    )
                )
                reference[(col, shape)] = name
    return lines, coordinate, reference


def _isoparametric_jacobian_terms(rule, dim, n_shape, row, col,
                                  coordinate=None, reference=None):
    """One Jacobian entry's terms: a sum over the shape functions, or its fold.

    An affine simplex has constant reference gradients, so the sum collapses to
    the edge from the element's first vertex to its `col`-th neighbour and the
    reference table disappears with it.  Folded as exact rationals, and the
    zero terms drop out by arithmetic rather than by a test written here.

    The energy path folds the same sum in
    `emitters/energy_codegen._constant_p1_jacobian_value_lines`; this is the
    residual path's four copies of it reaching the same answer.
    """
    gradients = constant_p1_simplex_reference_gradients(rule)
    folded = [
        [
            _sfem_ccode(
                sum(
                    (
                        sp.sympify(gradients[shape][col])
                        * sp.Symbol(
                            "%s%s" % (coordinate[(shape, row)], _wi())
                        )
                        for shape in range(n_shape)
                    ),
                    sp.S.Zero,
                )
            )
        ]
        for _ in (gradients,)
        if gradients is not None
    ]
    general = [
        [
            "%s%s * %s"
            % (coordinate[(shape, row)], _wi(), reference[(col, shape)])
            for shape in range(n_shape)
        ]
        for _ in (gradients,)
        if gradients is None
    ]
    return (folded + general)[0]


#: Where an isoparametric tile writes its adjugate, keyed on whether the
#: element carries a single quadrature point.  With one point there is no
#: stride, and after the Jacobian above is folded there is no `q` in scope to
#: stride with either.
_ISOPARAMETRIC_GEOMETRY_INDEX = {
    True: lambda: _wi().strip("[]"),
    False: lambda: _block_offset("q"),
}


def _isoparametric_geometry_assignment_lines(dim, indent, rule=None):
    return isoparametric_adjugate_call_lines(
        dim=dim,
        indent=indent,
        index=_ISOPARAMETRIC_GEOMETRY_INDEX[
            constant_p1_simplex_reference_gradients(rule) is not None
        ](),
        stream_array_name="badjugate_streams",
        determinant_stream="bdeterminant",
    )


#: What survives when the kernel takes no reference basis: nothing at all where
#: the loop maps no element either, and "whatever the rule carries" where it does.
#: What a mesh loop keeps when the gradient-only case below does not apply:
#: every table the rule publishes (`None`), or none of them.
#:
#: Two things read these aliases -- the element-matrix kernel the loop calls,
#: and the loop's own Jacobian -- so the key is both.  Keying on the Jacobian
#: alone was wrong for an *affine* assembly, which maps nothing and therefore
#: reads no gradient itself: a 6-point TRI3 was handed `shape`, `grad_ref_x`,
#: `grad_ref_y` and `q_weight` that nothing in the function had declared, and
#: the configuration that shows it -- `two_phase_flow` with the crs and bsr
#: formats -- is not in the shipped tree, so no gate compiled it.
_KEPT_REFERENCE_TABLES = {
    # (the kernel reads the reference basis, the loop builds its own Jacobian)
    (True, True): None,
    (True, False): None,
    (False, True): None,
    (False, False): (),
}


def _mesh_reference_alias_lines(
    prefix, rule, geometry_mode, emit_reference_basis=True, keep=None
):
    """The reference tables this mesh loop reads, aliased once at the top.

    `keep` names them outright, for a loop that reads some and not others: a
    closed-form assembly builds its Jacobian from the reference gradients and
    then calls a kernel that takes no reference data at all, so the shape values
    and the quadrature weights would be two aliases nothing reads -- and an
    unused `const s_t *const` is a warning, not merely untidy.
    """
    references = tuple(sfem_mesh_reference_data(rule))
    if not emit_reference_basis:
        # Nothing, not "the weights only": a kernel that takes no reference
        # basis takes no weight either -- a closed-form one has it folded, and a
        # cached-metric one reads the `cached_affine_metric_q_weight` this file
        # declares beside the call.  The alias was dead in both.
        references = ()
    if keep is not None:
        wanted = set(keep)
        references = tuple(
            reference for reference in references if reference.name in wanted
        )
    return [
        kernel_local(
            _mesh_reference_name(geometry_mode, reference.name),
            quadrature_reference_accessor(rule, reference.name),
            "const s_t *const",
        )
        for reference in references
    ]
