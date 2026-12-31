import collections
import contextlib
from dataclasses import dataclass
import functools
import sympy as sp

from codegen.framework.emitters.kernel_prologue import (
    discard_unused,
    kernel_constant,
    kernel_local,
    resolve_dead_parameters,
    resolve_kernel_constants,
)
from codegen.framework.plans.conventions import (
    with_team_element_range,
    PREFIXES,
    abi_geometry_name,
    generated_include,
    abi_local_level,
    abi_mesh_fragment,
    INLINE_QUALIFIER_MACROS,
    inline_qualifier_prelude,
    restrict_prelude,
    sfem_scalar_type_fallback,
    sfem_scalar_type_prelude,
)

#: The staged-buffer and per-thread-scratch prefixes, from the one
#: table that owns them.  Spelling either here again is what made the
#: declaration and the use disagree six times over.
_BLOCK_FMT = PREFIXES["block"] + "%s"
_PACK_FMT = PREFIXES["pack"] + "%s"

from codegen.framework.plans.affine_element_kernel import (
    dof_symbols,
    metric_symbols,
    p1_simplex_metric_apply_plan,
)
from codegen.framework.plans.form_transformations import (
    kernel_arithmetic,
    one_point_arithmetic,
    stabilise_constant_cancellation,
)
from codegen.framework.plans.geometry_variants import (
    MERGED_LOOP_LANES,
    SIMPLEX_JACOBIAN,
    geometry_variant_plan,
    kernel_target,
    simplex_jacobian_header,
)
from codegen.framework.plans.stress_increments import stress_from_rest
from codegen.framework.plans import quadrature_fields
from codegen.framework.emitters.kernel_diagnostics_record import (
    STRUCT_NAME,
    DiagnosticsRecord,
    diagnostics_accessor_lines,
    diagnostics_record_lines,
    diagnostics_struct_lines,
)
from codegen.framework.emitters.runtime_typed_abi import (
    cast_arguments,
    parameter_name,
    runtime_typed_entry_point_lines,
)
from codegen.framework.plans.form_transformations import (
    metric_value_scale,
)
from codegen.framework.plans.form_emission import (
    FormAccumulation,
    form_is_integrated,
    element_api_field_roles,
    form_material_parameter_names,
    form_reads_current,
    state_parameter_names,
    form_reads_direction,
    at_the_state,
    publishes_objective_steps,
    form_accumulation,
    mesh_output_shape,
    mesh_output_streams,
    output_assignment,
    output_is_accumulated,
    FormContraction,
    form_contraction,
    form_order,
    form_n_field_components,
    objective_kernel_variants,
    writes_per_shape,
    POINTWISE_OUTPUT_KERNELS,
)
from codegen.framework.plans.evaluation_strategy import (
    quadrature_scope_lines,
)
from codegen.framework.emitters.macro_traversal import (
    NODE_SHARING_ARGUMENTS,
    NODE_SHARING_PARAMETERS,
    element_share_header_source,
    macro_kernel_lines,
    macro_lattice_header_source,
    mesh_entry_point_lines,
)
from codegen.framework.emitters.device_assembly import pair_assembly_header_source, pair_assembly_lines
from codegen.framework.emitters.device_points import trilinear_point_header_source
from codegen.framework.emitters.device_walk import (
    ENERGY_SUMS_PARAMETER,
    device_lattice_header_source,
    device_walk_header_source,
    weights_lines,
    device_walk_lines,
)
from codegen.framework.plans.macro_traversal import replaced_loops, walk_plan, walk_plans
from codegen.framework.emitters.macro_assembly import (
    affine_assembly_mesh_lines,
    element_matrix_block_lines,
    macro_assembly_header_source,
)
from codegen.framework.emitters.nodal_diagonal import (
    affine_diagonal_block_lines,
    constant_p1_diagonal_block_lines,
    nodal_diagonal_mesh_lines,
    quadrature_diagonal_block_lines,
    tensor_product_diagonal_header_source,
)
from codegen.framework.plans.nodal_diagonal import forms_blocks_by_points, nodal_diagonal_plans, tangent_entries
from codegen.framework.plans.affine_modes import (
    affine_mode_family_elements,
    affine_mode_kernel_plans,
    node_symbol,
)
from codegen.framework.plans.affine_element_kernel import (
    expanded_simplex_metric_plan,
    expanded_simplex_metric_value_plan,
)

from codegen.framework.ir.kernel_ast import (
    AssignmentNode,
    BufferDeclNode,
    CallNode,
    FunctionDefNode,
    IfNode,
    LoopHeaderNode,
    LoopKind,
    LoopNode,
    RawLinesNode,
    ReturnNode,
    ScatterNode,
    add_assign_increment,
    expr_ref,
    iteration_range,
    iterator,
    pre_increment,
)
from codegen.framework.emitters.ast_printer import (
    CLikeKernelASTPrinter,
    PrinterLayout,
    lane_loop_header_lines,
    work_item_scope_header_lines,
    render_kernel_ast_lines,
)
from codegen.framework.emitters.tensor_product_kernels import (
    work_item_block_stride as _work_item_block_stride,
    micro_kernel as _micro_kernel,
    micro_kernel_count as _micro_kernel_count,
    micro_kernel_template as _micro_kernel_template,
    width_factors as _width_factors,
)
from dataclasses import replace as dataclass_replace
from codegen.framework.targets import current_target, use_target
from codegen.framework.plans.diagnostics import energy_reference_data_traffic
from codegen.framework.plans.kernel_signature import (
    PACKED_MESH_CORE_ARGUMENTS,
    packed_mesh_ghost_reduce_arguments,
)
from codegen.framework.plans.layout import is_tensor_product_family
from codegen.framework.plans.matrix_formats import (
    pattern_scattered_formats,
    BSRAssemblyPlan,
    BlockDiagSymAssemblyPlan,
    packed_crs_passes,
    projected_matrix_formats,
    published_matrix_formats,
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
    kernel_status_macro_lines,
    _component_name,
    parameter_list_lines,
    _cpp_argument_name,
    _cpp_macro_name,
    _sfem_ccode,
    _sfem_math_header_source,
)
from codegen.framework.fem.reference import (
    SfemElementQuadratureRule,
    SfemSoAElementSpecialization,
    sfem_element_quadrature_rule,
    sfem_mesh_reference_data,
    sfem_soa_element_specialization,
    sfem_soa_reference_input,
    sfem_tensor_product_hex_uses_cartesian_ordering,
    sfem_tensor_product_quad_uses_cartesian_ordering,
)
from codegen.framework.emitters.tensor_product_geometry import (
    isoparametric_adjugate_call_lines,
    isoparametric_adjugate_stream_array_lines,
    streams_in_shape_order,
    tensor_product_cartesian_shape_order,
    tensor_product_coordinate_gradient_lines,
    tensor_product_current_q_isoparametric_geometry_lines,
    tensor_product_gradient_isoparametric_geometry_lines,
)
from codegen.framework.emitters.quadrature_codegen import (
    quadrature_reference_accessor,
    reference_header_files,
    reference_include_lines,
    tensor_product_q_index_lines,
    tensor_product_quadrature_weight_expr,
    quadrature_reference_owner,
)
from codegen.framework.plans.diagnostics import validate_diagnostics_plan_names
from codegen.framework.plans.reference_data import validate_reference_data_plan
from codegen.framework.plans.form_transformations import (
    constant_p1_simplex_reference_gradients,
    constant_p1_simplex_weight,
)
from codegen.framework.plans.direct_assembly import (
    assembles_in_closed_form,
    block_assembly_admits,
    block_diagonal_admits,
    check_tangent_symmetry,
    direct_matrix_assembly_available,
    matrix_core_apply_admits,
    matrix_core_apply_launch_admits,
    simplex_point_tangent_admits,
    tensor_product_block_diagonal_admits,
    tensor_product_point_tangent_admits,
)


def _default_openmp_energy_source_builder():
    from codegen.framework.emitters.energy import OpenMPEnergySoASourceBuilder

    return OpenMPEnergySoASourceBuilder()


def _sfem_packed_thread_scratch_header_source():
    return "\n".join(
        [
            "#pragma once",
            "",
            "#include <cstddef>",
            "#include <cstdlib>",
            "",
            *restrict_prelude(),
            "",
            "#ifndef SFEM_INLINE",
            "#define SFEM_INLINE inline",
            "#endif",
            "",
            "namespace sfem {",
            "namespace codegen {",
            "",
            "template <typename T>",
            "struct ThreadScratchBuffer {",
            "  T *data{nullptr};",
            "  size_t capacity{0};",
            "",
            "  ~ThreadScratchBuffer() { std::free(data); }",
            "",
            "  T *ensure(const size_t size) {",
            "    if (capacity < size) {",
            "      std::free(data);",
            "      data = static_cast<T *>(std::calloc(size, sizeof(T)));",
            "      capacity = data ? size : 0;",
            "    }",
            "    return data;",
            "  }",
            "};",
            "",
            "template <typename T>",
            "SFEM_INLINE T *thread_scratch(const int slot, const size_t size) {",
            "  static thread_local ThreadScratchBuffer<T> buffers[4];",
            "  return buffers[slot].ensure(size);",
            "}",
            "",
            "template <typename T>",
            "SFEM_INLINE void prealloc_thread_scratch(const int slot, const size_t size) {",
            "#pragma omp parallel",
            "  {",
            "    (void)thread_scratch<T>(slot, size);",
            "  }",
            "}",
            "",
            "}  // namespace codegen",
            "}  // namespace sfem",
            "",
        ]
    )


def _sfem_owner_computes_header_source():
    """The host BSR assembly's traversal: owner computes over the node-to-element map.

    A thread owns the rows whose first element lies in its range of elements.  It walks the elements
    of the range and reaches the others through its rows, each once, and adds the block rows of the
    element's nodes it owns.  No two threads write a row, so there are no atomics, and a row's
    contributions come in a fixed order for a given number of threads.

    Elements, not rows, are split since the numbers of the nodes need not follow the elements: with
    ranges of rows, 72 threads evaluate the elements of a TET10 mesh whose edge nodes come after its
    corners 3.9 times (1.8 here), and the busiest thread allowed a speed-up of 5 (39 here).

    The ranges balance the evaluations: a bucket of elements counts those its rows reach, up to all of
    them, and the rows' share of the later ones, three times: the weight that balanced best over HEX8,
    TET4 and TET10 on 72 threads, whole and in 4 windows.

    Rows without blocks -- the rows outside a window of a stored tangent's graph -- are nobody's, so a
    window assembles its own rows only, and costs its share of the elements.  The first elements of a
    window's rows can lie far apart where nodes and elements are numbered differently: buckets without
    one weigh nothing, so one thread could get them all, and are not walked but reached through the rows.
    """
    target = current_target()
    return "\n".join(
        [
            "#pragma once",
            "",
            "#include <algorithm>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <cstdlib>",
            "#ifdef _OPENMP",
            "#include <omp.h>",
            "#endif",
            "",
            *restrict_prelude(),
            "",
            "namespace sfem {",
            "namespace codegen {",
            "",
            "// body(element, owned): owned(node) is whether that node is a row of the calling thread. The elements have",
            "// ns nodes.",
            "// The elements of a node are ascending in n2e_idx, one that has the node twice (a wedge as HEX8) is there twice.",
            "template <typename C, typename I, typename E, typename Body>",
            "inline void owner_computes(const int ns, const ptrdiff_t nnodes, I **const RSTR elements, const C *const RSTR rowptr,",
            "                           const C *const RSTR n2e_ptr, const E *const RSTR n2e_idx, Body &&body) {",
            "  // The rows with blocks lie in [r0, r1), their first elements in [begin, end).",
            "  const ptrdiff_t r0 = std::upper_bound(rowptr, rowptr + nnodes + 1, rowptr[0]) - rowptr - 1;",
            "  const ptrdiff_t r1 = std::lower_bound(rowptr, rowptr + nnodes + 1, rowptr[nnodes]) - rowptr;",
            "  // The first element of each row, -1 where it has no blocks or no element",
            "  E *const starts = (E *)std::malloc(sizeof(E) * (size_t)std::max(r1 - r0, ptrdiff_t(1)));",
            "  ptrdiff_t begin = PTRDIFF_MAX, end = 0, nbuckets = 0;",
            "  int shift = 0;",
            "  bool gaps = false;  // Whether no row starts in some bucket",
            "  int64_t *counts = nullptr;  // The rows' elements by bucket, for each thread",
            "  ptrdiff_t *cuts = nullptr;",
            target.parallel_region_pragma(),
            "  {",
            "    int nt = 1, t = 0;",
            "#ifdef _OPENMP",
            "    nt = omp_get_num_threads();",
            "    t = omp_get_thread_num();",
            "#endif",
            target.worksharing_for_pragma("static", reductions=("min : begin", "max : end")),
            "    for (ptrdiff_t n = r0; n < r1; ++n) {",
            "      starts[n - r0] = E(-1);",
            "      if (rowptr[n] == rowptr[n + 1] || n2e_ptr[n] == n2e_ptr[n + 1]) continue;",
            "      const ptrdiff_t first = (ptrdiff_t)(starts[n - r0] = n2e_idx[n2e_ptr[n]]);",
            "      begin = std::min(begin, first);",
            "      end = std::max(end, first + 1);",
            "    }",
            target.single_pragma(),
            "    if (begin < end) {",
            "      while (((end - begin - 1) >> shift) >= 128 * (ptrdiff_t)nt) ++shift;",
            "      nbuckets = ((end - begin - 1) >> shift) + 1;",
            "      counts = (int64_t *)std::malloc(sizeof(int64_t) * (size_t)(nt * nbuckets));",
            "      cuts = (ptrdiff_t *)std::malloc(sizeof(ptrdiff_t) * (size_t)(nt + 1));",
            "    }",
            "    if (nbuckets) {",
            "      int64_t *const mine = counts + t * nbuckets;",
            "      std::fill(mine, mine + nbuckets, int64_t(0));",
            target.worksharing_for_pragma("static"),
            "      for (ptrdiff_t n = r0; n < r1; ++n) {",
            "        const E first = starts[n - r0];",
            "        if (first != E(-1)) mine[((ptrdiff_t)first - begin) >> shift] += n2e_ptr[n + 1] - n2e_ptr[n];",
            "      }",
            target.worksharing_for_pragma("static"),
            "      for (ptrdiff_t b = 0; b < nbuckets; ++b) {",
            "        int64_t sum = 0;",
            "        for (int k = 0; k < nt; ++k) sum += counts[k * nbuckets + b];",
            "        counts[b] = ns * std::min(sum, int64_t(1) << shift) + 3 * sum;",
            "      }",
            target.single_pragma(),
            "      {",
            "        int64_t total = 0, before = 0;",
            "        for (ptrdiff_t b = 0; b < nbuckets; ++b) {",
            "          total += counts[b];",
            "          gaps = gaps || !counts[b];",
            "        }",
            "        int k = 0;",
            "        for (ptrdiff_t b = 0; b < nbuckets; ++b) {",
            "          for (; k <= nt && before * nt >= total * k; ++k) cuts[k] = begin + (b << shift);",
            "          before += counts[b];",
            "        }",
            "        for (; k <= nt; ++k) cuts[k] = end;",
            "      }",
            "      const ptrdiff_t e0 = cuts[t], e1 = cuts[t + 1];",
            "      auto is_mine = [&](const ptrdiff_t n) {",
            "        return n >= r0 && n < r1 && (ptrdiff_t)starts[n - r0] >= e0 && (ptrdiff_t)starts[n - r0] < e1;",
            "      };",
            "      // The elements visited one after the other: of the range, in the buckets where a row starts",
            "      auto is_walked = [&](const ptrdiff_t e) { return e < e1 && (!gaps || counts[(e - begin) >> shift]); };",
            "      for (ptrdiff_t e = e0; e < e1; ++e) {",
            "        if (gaps && !counts[(e - begin) >> shift]) {",
            "          e = begin + ((((e - begin) >> shift) + 1) << shift) - 1;",
            "          continue;",
            "        }",
            "        const E self = (E)e;",
            "        // The element, then the elements of its nodes that are not walked and are met here first",
            "        for (int a = -1; a < ns; ++a) {",
            "          const E *p = &self, *last = p + 1;",
            "          ptrdiff_t row = -1;",
            "          if (a >= 0) {",
            "            row = (ptrdiff_t)elements[a][e];",
            "            if (!is_mine(row) || (ptrdiff_t)starts[row - r0] != e) continue;",
            "            last = n2e_idx + n2e_ptr[row + 1];",
            "            if (!gaps && (ptrdiff_t)last[-1] < e1) continue;",
            "            bool again = false;",
            "            for (int b = 0; b < a; ++b) again = again || (ptrdiff_t)elements[b][e] == row;",
            "            if (again) continue;",
            "            p = n2e_idx + n2e_ptr[row];",
            "            if (!gaps) p = std::lower_bound(p, last, (E)e1);",
            "          }",
            "          for (const E *const first = p; p < last; ++p) {",
            "            const ptrdiff_t element = (ptrdiff_t)*p;",
            "            if (a >= 0 && (is_walked(element) || (p != first && p[-1] == *p))) continue;",
            "            bool any = false;",
            "            bool least = true;  // An element that is not walked is visited at its least row.",
            "            for (int b = 0; b < ns; ++b) {",
            "              const ptrdiff_t n = (ptrdiff_t)elements[b][element];",
            "              if (!is_mine(n)) continue;",
            "              any = true;",
            "              least = least && n >= row;",
            "            }",
            "            if (any && least) body(element, is_mine);",
            "          }",
            "        }",
            "      }",
            "    }",
            "  }",
            "  std::free(counts);",
            "  std::free(cuts);",
            "  std::free(starts);",
            "}",
            "",
            "}  // namespace codegen",
            "}  // namespace sfem",
            "",
        ]
    )


def _element_index(source_builder):
    """The element this work item holds: `evb + lane`, or `evb` itself."""
    target = getattr(source_builder, "target", None)
    if target is not None and hasattr(target, "element_index"):
        return target.element_index()
    return "evb + %s" % _work_item_index(source_builder)


def _work_item_slot(source_builder):
    """The bound target's subscript for a staged buffer: `[lane]`, or `[0]`."""
    target = getattr(source_builder, "target", None)
    if target is not None and hasattr(target, "work_item_subscript"):
        return target.work_item_subscript()
    return "[%s]" % _work_item_index(source_builder)


def _work_item_index(source_builder):
    """The work item's name, from the source builder or from the binding.

    The fallback used to be the literal `"lane"`, which is the CPU answer
    written down in the layer that must not know the target.  Every source
    builder defines `work_item_index`, so it was also unreachable -- but an
    unreachable wrong answer is still the wrong answer for whoever makes it
    reachable.
    """
    if hasattr(source_builder, "work_item_index"):
        return source_builder.work_item_index()
    return current_target().work_item_index()


def _reference_gradient_offset_lines(
    name, n_field_components, dim, indent, pointer="const s_t *const RSTR"
):
    """Name each quadrature point's slice of a reference gradient, above the loop.

    The slice belongs to the quadrature point, not to the lane, so computing
    `(3 * (NQ + q) + 1) * VS + lane` once per lane rebuilds a base address the
    whole loop shares.  Naming the base outside leaves `gu_ref1[lane]` inside,
    which is the same load without the index arithmetic and without the
    `s_t gu_ref[9]` the kernel used to fill in order to avoid writing the index
    out nine times.
    """
    return tuple(
        "%s%s %s%d = &%s_q[%s];"
        % (
            indent,
            pointer,
            name,
            row * dim + col,
            name,
            c_product(
                c_group(
                    c_sum(
                        c_product(c_group(c_sum(c_product(row, "NQ"), "q")), dim),
                        col,
                    )
                ),
                *_width_factors()
            ),
        )
        for row in range(n_field_components)
        for col in range(dim)
    )


def _lane_loop_header_lines(source_builder, indent):
    """A packed kernel's work-item scope, opened -- the caller closes it.

    Seven sites spliced `*source_builder.simd_lines()` and then wrote the `for`
    out by hand.  It now asks the target, like everything else: byte-identical
    on a CPU target, and a bare block where the work item is a thread.
    """
    return work_item_scope_header_lines(indent)


def _work_item_loop_lines(source_builder, indent):
    if hasattr(source_builder, "work_item_loop_lines"):
        target = getattr(source_builder, "target", None)
        if target is not None and hasattr(target, "loop_lowering_policy"):
            policy = target.loop_lowering_policy()
            if policy.emits_lane_loop:
                pragma = target.vectorize_pragma() if policy.vectorize_lane_loop else None
                printer = CLikeKernelASTPrinter(vectorize_pragma=pragma or "")
                lane_iterator = iterator(policy.lane_index, policy.lane_index_type)
                return tuple(
                    "%s%s" % (indent, line)
                    for line in render_kernel_ast_lines(
                        "work_item_loop_header",
                        (
                            LoopHeaderNode(
                                LoopNode(
                                    LoopKind.SIMD,
                                    lane_iterator,
                                    iteration_range(0, expr_ref("ne", "tile_extent")),
                                    pre_increment(lane_iterator),
                                    vectorized=bool(pragma),
                                )
                            ),
                        ),
                        printer=printer,
                    )
                )
            return ("%s{" % indent,)
        return source_builder.work_item_loop_lines(indent)
    index = _work_item_index(source_builder)
    simd_lines = tuple(source_builder.simd_lines())
    lane_iterator = iterator(index, "int")
    return tuple(
        "%s%s"
        % (
            indent,
            line,
        )
        for line in render_kernel_ast_lines(
            "work_item_loop_header",
            (
                LoopHeaderNode(
                    LoopNode(
                        LoopKind.SIMD,
                        lane_iterator,
                        iteration_range(0, expr_ref("ne", "tile_extent")),
                        pre_increment(lane_iterator),
                        vectorized=bool(simd_lines),
                    )
                ),
            ),
            printer=CLikeKernelASTPrinter(
                vectorize_pragma=simd_lines[0] if simd_lines else ""
            ),
        )
    )


def _sfem_soa_affine_geometry_stream_lines(
    source_builder,
    element_inputs,
    indent,
    geometry_scalar_type="g_t",
):
    lines = []
    for array_input in element_inputs:
        for stream in _soa_array_stream_names(array_input):
            lines.extend(
                [
                    "%ss_t b%s_data%s;"
                    % (indent, stream, current_target().work_item_extent()),
                    "%sconst s_t *const b%s = ageom_stream<%s>("
                    % (
                        indent,
                        stream,
                        ", ".join(("s_t", geometry_scalar_type) + _width_factors()),
                    ),
                    "%s    %s%s + evb, %s, std::is_same<%s, s_t>());"
                    % (
                        indent,
                        _micro_kernel_count(),
                        abi_geometry_name(stream),
                        current_target().staged_buffer_address("b%s_data" % stream),
                        geometry_scalar_type,
                    ),
                ]
            )
    return lines


def affine_geometry_stream_helper_lines(source_builder=None):
    """The `ageom_stream` conversion helper, once, for whichever family needs it.

    The residual family kept its own copy of this, and the copy's device
    rendering wrote `converted = s_t(source)` -- an `s_t` into an `s_t *` -- while
    this one indexes the work item.  There is one conversion, so there is one
    emission of it; the two staging shapes above it differ because the callees do,
    but this does not.
    """
    inline_qualifier = _inline_qualifier(source_builder)
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        _block_template_head("typename s_t", "typename g_t"),
        "%s const s_t *ageom_stream(" % inline_qualifier,
        *("    %s," % parameter for parameter in _unnamed_count_params()),
        "    const g_t *const RSTR source,",
        "    s_t *const RSTR,",
        "    std::true_type) {",
        "  return source;",
        "}",
        "",
        _block_template_head("typename s_t", "typename g_t"),
        "%s const s_t *ageom_stream(" % inline_qualifier,
        *("    %s," % parameter for parameter in _count_params()),
        "    const g_t *const RSTR source,",
        "    s_t *const RSTR converted,",
        "    std::false_type) {",
    ]
    if _emits_lane_loop():
        slot = _wi_slot()
        lines.extend(work_item_scope_header_lines("  "))
        lines.extend(
            [
                "    converted%s = s_t(source%s);" % (slot, slot),
                "  }",
            ]
        )
    else:
        index = current_target().work_item_index()
        lines.append("  converted[%s] = s_t(source[%s]);" % (index, index))
    lines.extend(
        [
            "  return converted;",
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
        ]
    )
    return lines


#: The stride a block call passes between quadrature points of one work item's
#: geometry.  An affine element has one point of cached geometry per element, so
#: the stride is zero; otherwise it is how many elements a work item holds.
_AFFINE_GEOMETRY_STRIDE = {
    True: lambda: "0",
    False: _work_item_block_stride,
}


def _emits_lane_loop():
    """Whether the bound target's work item is a lane of a vectorized block."""
    policy = current_target().loop_lowering_policy()
    return bool(policy.emits_lane_loop and policy.vectorize_lane_loop)


#: The one slot a kernel that holds a single element writes, keyed on whether the
#: target's buffers have a slot at all.  `[0]` where they do -- these kernels
#: declare no lane loop, so the first slot is the only one -- and nothing where a
#: work item *is* the element and the buffer is the value.
_FIRST_SLOT = {True: "[0]", False: ""}


def _first_slot():
    return _FIRST_SLOT[bool(current_target().work_item_extent())]


#: How a work-item-invariant row is reached, keyed on whether the row still has a
#: slot per work item.  Where it does the row is an address, so it is named above
#: the work-item loop and the loop indexes the name; where the slot is gone the row
#: has collapsed to the value itself and there is nothing to name.
_HOISTED_ROW = {
    True: lambda qualifier, alias, expression, indent: (
        ["%s%s %s = %s;" % (indent, qualifier, alias, expression)],
        alias,
    ),
    False: lambda qualifier, alias, expression, indent: ([], expression),
}


def _hoisted_row(qualifier, alias, expression, indent):
    """Name a staged row above the work-item loop, and say what to call it inside.

    The work-item loop is the vectorised inner loop, so an address the work item
    does not enter is the same address every iteration: `bu_data[shape * NC + d]`
    is one row of the tile, and recomputing its offset per element is arithmetic
    the loop pays for nothing.  Returns the lines to place above the loop and the
    *base* the loop reads -- the caller appends the slot, because some callers
    want it as a format -- so there is one body rather than one per target.

    Where the slot is gone the row has collapsed to the value itself, there is no
    address to name, and the base is the original expression.
    """
    return _HOISTED_ROW[bool(_wi_slot())](qualifier, alias, expression, indent)


def _wi_slot():
    """How a staged buffer is indexed at this work item: `[lane]`, or nothing."""
    return current_target().work_item_subscript()


def _ev_slot(shape):
    """Where this work item's node for shape function `shape` sits in `ev`."""
    return current_target().work_item_block_offset(shape)


def _ev_node(shape):
    """Where a shape function's node sits in the staged connectivity, by index.

    A function of the index rather than a format: the block is `VS` wide where a
    work item is a lane of one, and holds a single node per shape function where
    a work item *is* the element, in which case the index does not appear.
    """
    return lambda index: "ev[%s] * out_stride" % current_target().work_item_block_offset_at(
        shape, index
    )


def _emits_vector_lane_loop(source_builder):
    target = getattr(source_builder, "target", None)
    if target is not None and hasattr(target, "loop_lowering_policy"):
        policy = target.loop_lowering_policy()
        return bool(policy.emits_lane_loop and policy.vectorize_lane_loop)
    return True


def _scatter_add_lines(source_builder, pointer, node_node, value_expr, indent):
    """One accumulation per work item, through the connectivity.

    `node_node` is a function of the index rather than a format, because the
    index the block is walked by is not always the work item's -- a scatter loop
    walks it by its own name -- and because on a target whose work item is one
    element the block has no second dimension, so the index does not appear in
    the node expression at all.
    """
    work_item = _work_item_index(source_builder)
    if not _emits_vector_lane_loop(source_builder):
        # `value_expr` names a staged buffer and takes the whole subscript, brackets
        # included, because a target whose work item is one element stages a scalar
        # and there is no slot to write -- the subscript is empty, not `[0]`.
        return source_builder.scatter_add_lines(
            "%s[%s]" % (pointer, node_node(work_item)),
            value_expr % current_target().work_item_subscript(),
            indent,
        )

    target = getattr(source_builder, "target", None)
    atomic_pragma = (
        target.atomic_update_pragma()
        if target is not None and hasattr(target, "atomic_update_pragma")
        else None
    )
    lines = [
        "%s{" % indent,
        *(
            "%s  %s" % (indent, line)
            for line in render_kernel_ast_lines(
                "scatter_loop_header",
                (
                    LoopHeaderNode(
                        LoopNode(
                            LoopKind.SCATTER,
                            iterator("scatter", "int"),
                            iteration_range(0, expr_ref("ne", "tile_extent")),
                            pre_increment(iterator("scatter", "int")),
                        )
                    ),
                ),
            )
        ),
    ]
    if atomic_pragma is not None:
        lines.extend(
            "%s    %s" % (indent, line)
            for line in render_kernel_ast_lines(
                "scatter_add",
                (
                    ScatterNode(
                        expr_ref("%s[%s]" % (pointer, node_node("scatter")), "scatter_target"),
                        expr_ref(value_expr % "[scatter]", "scatter_value"),
                        "+=",
                        atomic=True,
                    ),
                ),
                printer=CLikeKernelASTPrinter(atomic_update_pragma=atomic_pragma),
            )
        )
    else:
        lines.extend(
            source_builder.scatter_add_lines(
                "%s[%s]" % (pointer, node_node("scatter")),
                value_expr % "[scatter]",
                "%s    " % indent,
            )
        )
    lines.extend(
        [
            "%s  }" % indent,
            "%s}" % indent,
        ]
    )
    return tuple(lines)


def _work_item_name(source_builder, name, component):
    if hasattr(source_builder, "work_item_name"):
        return source_builder.work_item_name(name, component)
    return "%s_%s%d" % (name, _work_item_index(source_builder), component)


def _host_function_qualifier(source_builder):
    """The bound target's spelling for a function the device never calls."""
    target = getattr(source_builder, "target", None)
    if target is not None and hasattr(target, "host_function_qualifier"):
        return target.host_function_qualifier()
    return _inline_qualifier(source_builder)


def _inline_qualifier(source_builder):
    """The bound target's inline spelling, or the builder's where one is in hand.

    The fallback is the target rather than a literal `SFEM_INLINE`, because a
    device source may not carry that macro at all -- `backends/cuda` refuses one
    that does -- and a helper called without a builder must still print for the
    target it is being emitted into.
    """
    if hasattr(source_builder, "inline_qualifier"):
        return source_builder.inline_qualifier()
    return current_target().inline_qualifier()


def _defines_sfem_inline(source_builder):
    return _inline_qualifier(source_builder) == "SFEM_INLINE"


def generate_sfem_soa_cpp_files(
    forms,
    *,
    prefix,
    dim,
    n_nodes,
    n_qp=1,
    vector_size=16,
    array_inputs=None,
    element_type=None,
    quadrature_order=None,
    quadrature_rule=None,
    affine_quadrature_rule=None,
    basis_family=None,
    geometry_family=None,
    local_prefix=None,
    reference_data_plan=None,
    diagnostics_plan=None,
    matrix_format_plan=None,
    source_builder=None,
):
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    forms = tuple(forms)
    if quadrature_rule is None and element_type is not None:
        quadrature_rule = sfem_element_quadrature_rule(element_type, quadrature_order)
    if quadrature_rule is None:
        # Established once, here, so that nothing below has to ask.  Every
        # production path already supplies one -- the element entry point
        # passes the specialization's rule -- and roughly twenty helpers
        # nonetheless carried an `is None` arm, three of which raised this same
        # complaint from deep inside emission.  A precondition belongs at the
        # boundary the caller crosses, not at each place that would trip over
        # its absence.
        raise ValueError(
            "energy code generation requires an element quadrature rule: pass "
            "quadrature_rule, or element_type for one to be derived from"
        )
    dim = quadrature_rule.dim
    n_nodes = quadrature_rule.n_shape
    n_qp = quadrature_rule.n_qp
    if affine_quadrature_rule is None:
        affine_quadrature_rule = quadrature_rule
    if affine_quadrature_rule.dim != dim:
        raise ValueError("affine and isoparametric quadrature rules must have the same dimension")
    if affine_quadrature_rule.n_shape != n_nodes:
        raise ValueError("affine and isoparametric quadrature rules must have the same shape count")
    n_qp = int(n_qp)
    array_inputs = tuple(
        array_inputs
        if array_inputs is not None
        else (sfem_soa_reference_input("grad_ref", n_qp, n_nodes, dim),)
    )
    if dim < 1 or dim > 3:
        raise ValueError("SoA backend currently supports dimensions 1, 2, and 3")
    if n_nodes <= 0:
        raise ValueError("n_nodes must be positive")
    if n_qp <= 0:
        raise ValueError("n_qp must be positive")
    if vector_size <= 0:
        raise ValueError("vector_size must be positive")
    for array_input in _sfem_soa_reference_inputs(array_inputs):
        if array_input.n_qp != n_qp:
            raise ValueError(
                "reference input '%s' has n_qp=%d, expected %d"
                % (array_input.name, array_input.n_qp, n_qp)
            )
        if array_input.n_shape != n_nodes:
            raise ValueError(
                "reference input '%s' has n_shape=%d, expected %d"
                % (array_input.name, array_input.n_shape, n_nodes)
            )
    _validate_sfem_soa_quadrature_rule(quadrature_rule, dim, n_nodes, n_qp, array_inputs)
    validate_reference_data_plan(
        reference_data_plan,
        prefix,
        affine_quadrature_rule,
        quadrature_rule,
        basis_family,
    )
    validate_diagnostics_plan_names(
        diagnostics_plan,
        tuple(
            _sfem_soa_public_function_name(prefix, form.name, quadrature_rule)
            for form in forms
        ),
    )

    local_prefix = prefix if local_prefix is None else str(local_prefix)
    local_name = source_builder.header_name("%s_local" % local_prefix)
    math_name = source_builder.header_name("kernel_math")
    tensor_product_name = source_builder.header_name("tensor_product_kernels")
    geometry_name = source_builder.header_name("geometry_kernels")
    diagnostics_name = source_builder.header_name("kernel_diagnostics")
    hessian_name = source_builder.header_name("%s_hessian" % local_prefix)
    header_guard_suffix = source_builder.header_guard_suffix()
    operator_name = "%s_operator.%s" % (prefix, source_builder.operator_extension)
    # The header holds one thing, the direct element matrix, and only a matrix
    # assembly calls it.  A material with no matrix format publishes no header.
    emits_hessian_header = bool(
        published_matrix_formats(matrix_format_plan)
    ) and _sfem_soa_emits_hessian_header(
        forms,
        array_inputs,
    )
    files = list(shared_primitive_files(source_builder, basis_family))
    if emits_hessian_header:
        files.append(
            GeneratedKernelFile(
                hessian_name,
                _sfem_soa_hessian_header(
                    forms,
                    local_prefix,
                    dim,
                    n_nodes,
                    array_inputs,
                    quadrature_rule,
                    basis_family,
                    math_name,
                    tensor_product_name,
                    source_builder,
                    block_diagonal="block_diag_sym" in published_matrix_formats(matrix_format_plan),
                    tangent_projection=bool(
                        matrix_format_plan is not None and matrix_format_plan.tangent_projection
                    ),
                ),
            )
        )
    files.extend(
        [
            GeneratedKernelFile(
                local_name,
                _sfem_soa_local_header(
                    forms,
                    local_prefix,
                    dim,
                    n_nodes,
                    array_inputs,
                    quadrature_rule,
                    basis_family,
                    math_name,
                    tensor_product_name,
                    source_builder,
                ),
            ),
            GeneratedKernelFile(
                source_builder.header_name("%s_element" % prefix),
                _sfem_soa_element_api_header(
                    forms,
                    prefix,
                    dim,
                    n_nodes,
                    n_qp,
                    vector_size,
                    local_prefix,
                    local_name,
                    geometry_name,
                    array_inputs,
                    quadrature_rule,
                    basis_family,
                    source_builder,
                ),
            ),
            GeneratedKernelFile(
            operator_name,
            _sfem_soa_operator_source(
                forms,
                prefix,
                dim,
                n_nodes,
                n_qp,
                vector_size,
                local_prefix,
                local_name,
                hessian_name if emits_hessian_header else None,
                geometry_name,
                diagnostics_name,
                array_inputs,
                quadrature_rule,
                affine_quadrature_rule,
                basis_family,
                geometry_family,
                matrix_format_plan,
                source_builder,
            ),
        ),
        ]
    )
    return tuple(files) + _sfem_soa_reference_header_files(
        (affine_quadrature_rule, quadrature_rule)
    )


def generate_sfem_soa_cpp_files_for_element(
    plan,
    *,
    array_inputs=None,
    source_builder=None,
):
    """Emit one element's kernels from the plan that decided them.

    The plan used to arrive here in pieces: the façade in `emitters/energy.py`
    took an `EnergySoAKernelEmissionPlan` apart into seven arguments and handed
    them over, so the plan-driven generation stopped at the door and everything
    beneath it was the argument-driven one.  Two generations of this emitter
    coexisting, with the seam exactly one function wide.

    `array_inputs` and `source_builder` stay arguments because neither is the
    plan's: the first is derived from the specialization when nobody overrides
    it, and the second is the target's spelling, which the backend binds.
    """
    forms = plan.forms
    prefix = plan.prefix
    emission_plan = plan.emission_plan
    local_prefix = plan.local_prefix
    reference_data_plan = plan.reference_data_plan
    diagnostics_plan = plan.diagnostics_plan
    matrix_format_plan = plan.matrix_format_plan
    if emission_plan is None:
        raise ValueError("energy code generation requires an ElementEmissionPlan")
    specialization = emission_plan.isoparametric_specialization
    affine_specialization = emission_plan.affine_specialization
    basis_family = emission_plan.basis_family
    geometry_family = emission_plan.geometry_family
    if isinstance(specialization, SfemElementQuadratureRule):
        specialization = SfemSoAElementSpecialization(specialization)
    if not isinstance(specialization, SfemSoAElementSpecialization):
        raise TypeError("specialization must be an SfemSoAElementSpecialization")
    if affine_specialization is None:
        affine_specialization = specialization
    if isinstance(affine_specialization, SfemElementQuadratureRule):
        affine_specialization = SfemSoAElementSpecialization(affine_specialization)
    if not isinstance(affine_specialization, SfemSoAElementSpecialization):
        raise TypeError("affine_specialization must be an SfemSoAElementSpecialization")
    array_inputs = (
        specialization.adjugate_geometry_inputs()
        if array_inputs is None
        else tuple(array_inputs)
    )
    return generate_sfem_soa_cpp_files(
        forms,
        prefix=prefix,
        dim=specialization.dim,
        n_nodes=specialization.n_shape,
        n_qp=specialization.n_qp,
        vector_size=specialization.vector_size,
        array_inputs=array_inputs,
        quadrature_rule=specialization.quadrature_rule,
        affine_quadrature_rule=affine_specialization.quadrature_rule,
        basis_family=basis_family,
        geometry_family=geometry_family,
        local_prefix=local_prefix,
        reference_data_plan=reference_data_plan,
        diagnostics_plan=diagnostics_plan,
        matrix_format_plan=matrix_format_plan,
        source_builder=source_builder,
    )


def _metric_array_inputs(array_inputs, dim):
    """The same reference data, with the metric in place of the adjugate.

    The reference gradients are unchanged -- the basis is the basis -- and only
    the geometry differs: one symmetric metric where there were `dim * dim`
    adjugate components and a determinant.
    """
    from codegen.framework.fem.reference import sfem_soa_array_input
    from codegen.framework.plans.form_transformations import (
        symmetric_metric_component_count,
    )

    # The metric kernel reads no reference data at all: the basis gradients of a
    # constant-P1 simplex are folded into the plan, and the quadrature weight is
    # already carried by `FFF`.  Keeping `grad_ref` and `q_weight` here would
    # put two unused parameters on every one of these kernels.
    return (
        sfem_soa_array_input("geom_metric", symmetric_metric_component_count(dim)),
    )

def _sfem_soa_local_header(
    forms,
    prefix,
    dim,
    n_nodes,
    array_inputs,
    quadrature_rule,
    basis_family=None,
    math_name="kernel_math.hpp",
    tensor_product_name="tensor_product_kernels.hpp",
    source_builder=None,
):
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    guard = "%s_LOCAL_%s" % (_cpp_macro_name(prefix), source_builder.header_guard_suffix())
    lines = [
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        "#include <math.h>",
        *sfem_scalar_type_prelude(),
        "",
        *source_builder.local_header_preamble_lines(
            math_name,
            tensor_product_name,
            basis_family,
        ),
        "",
        *sfem_scalar_type_fallback(),
        "",
    ]
    lines = [line for line in lines if line != ""]
    # A device tensor-product element publishes the apply at one point for the apply on the FP64
    # matrix units (HIP and CUDA builds; the header and the struct are guarded there).
    use_tensor_product_reference = _use_tensor_product_reference(
        quadrature_rule,
        _sfem_soa_reference_inputs(array_inputs),
        basis_family,
    )
    apply_points = [
        form
        for form in forms
        if matrix_core_apply_admits(
            form, dim, on_device=current_target().supports_device_kernels, tensor_product=use_tensor_product_reference
        )
    ]
    if apply_points:
        lines.extend([MATRIX_CORE_GUARD, '#include "%s"' % TENSOR_PRODUCT_MATRIX_CORE_APPLY_HEADER, "#endif"])
    lines.extend(["namespace sfem {", "namespace codegen {", ""])

    for form in forms:
        lines.extend(
            _sfem_soa_block_function(
                form,
                prefix,
                dim,
                n_nodes,
                array_inputs,
                quadrature_rule,
                basis_family,
                source_builder,
            )
        )
        lines.append("")
        for point_form in [candidate for candidate in apply_points if candidate is form]:
            lines.extend(
                _sfem_soa_tensor_product_apply_point_struct(
                    point_form, _sfem_soa_tensor_product_apply_point_name(prefix, point_form), dim
                )
            )
            lines.append("")
        specialized = _constant_p1_specialized_local(
            prefix,
            quadrature_rule,
        )
        specialized_prefix = specialized[0] if specialized is not None else None
        specialized_rule = specialized[1] if specialized is not None else None
        if specialized_prefix is not None and form.weak_form is not None:
            lines.extend(
                _sfem_soa_block_function(
                    form,
                    prefix,
                    dim,
                    n_nodes,
                    array_inputs,
                    specialized_rule,
                    basis_family,
                    source_builder,
                    function_name="%s_%s_block" % (specialized_prefix, form.name),
                    constant_p1_gradient_expansion=True,
                )
            )
            lines.append("")
            # And, when the contraction factors through the metric, a third
            # block for the affine variant alone.  It cannot replace the one
            # above: the isoparametric variant builds its geometry from
            # coordinates and has an adjugate rather than a cached metric, so
            # the two modes genuinely need different kernels.  That is the
            # shape the residual path already has.
            metric = geometry_variant_plan(form.weak_form, specialized_rule).cached_metric
            if metric is not None:
                metric_array_inputs = _metric_array_inputs(array_inputs, dim)
                lines.extend(
                    _sfem_soa_block_function(
                        form,
                        prefix,
                        dim,
                        n_nodes,
                        metric_array_inputs,
                        specialized_rule,
                        basis_family,
                        source_builder,
                        function_name="%s_metric_%s_block"
                        % (specialized_prefix, form.name),
                        constant_p1_gradient_expansion=True,
                    )
                )
                lines.append("")

        for affine_plan in (
            plan
            for element_type in affine_mode_family_elements(prefix, dim)
            for plan in _affine_mode_plans(form, prefix, element_type)
        ):
            lines.extend(
                _affine_mode_block_function(form, dim, affine_plan, source_builder)
            )
            lines.append("")

    lines.extend(["} // namespace codegen", "} // namespace sfem", "", "#endif", ""])
    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _affine_mode_plans(form, local_prefix, element_type):
    """The exact affine kernel of this form on this element: one plan or none."""
    return affine_mode_kernel_plans(
        form,
        local_prefix,
        element_type,
        form_material_parameter_names(form),
        bool(quadrature_fields.quadrature_field_streams(form)),
    )


#: The mesh kernels that can call it: the affine ones.
_AFFINE_MODE_PLANS_BY_GEOMETRY = {
    "affine": _affine_mode_plans,
    "isoparametric": lambda form, local_prefix, element_type: (),
}


def _mesh_affine_mode_plans(form, local_prefix, quadrature_rule, geometry_mode):
    return _AFFINE_MODE_PLANS_BY_GEOMETRY[geometry_mode](
        form, local_prefix, getattr(quadrature_rule, "element_type", "")
    )


#: What a mesh kernel stages for that block: its own inputs with the metric in the
#: place of the adjugate where the form reads the metric.
_AFFINE_MODE_MESH_INPUTS = {
    True: lambda array_inputs, dim: _metric_array_inputs(array_inputs, dim)
    + _sfem_soa_reference_inputs(array_inputs),
    False: lambda array_inputs, dim: array_inputs,
}


def _affine_mode_mesh_inputs(plan, array_inputs, dim):
    return _AFFINE_MODE_MESH_INPUTS[plan.reads_metric](array_inputs, dim)


def _affine_mode_array_inputs(plan, dim):
    """The geometry that kernel reads: the metric, or the adjugate and determinant."""
    return tuple(
        array_input
        for array_input in _packed_affine_geometry_inputs(dim, plan.metric_scale)
    )


def _sfem_soa_emits_hessian_header(
    forms,
    array_inputs,
):
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    return any(
        direct_matrix_assembly_available(
            form,
            reference_inputs,
        )
        for form in forms
    )


def _sfem_soa_direct_hessian_function_name(
    local_prefix,
    use_tensor_product_reference,
):
    family = "tensor_product" if use_tensor_product_reference else "reference"
    return "%s_direct_hessian_%s_element_matrix" % (local_prefix, family)


@dataclass(frozen=True)
class _ClosedFormHessian:
    """The constant-P1 element-matrix kernel of a simplex hessian header.

    Asked for by the header that defines it and by the operator that calls it,
    so the two cannot disagree about whether there is one or what it is called.

    A simplex header is shared by an element that evaluates in closed form and
    one that does not -- TET4 and TET10 reach the same file -- so the closed form
    arrives as a second, specialised kernel beside the generic one, and is
    reached through the same constant-P1 specialisation the apply already uses.
    Both generations name it from that specialisation, so the file comes out
    identical for either.
    """

    name: str
    quadrature_rule: object
    reference_gradients: tuple


def _sfem_soa_closed_form_hessian(
    local_prefix,
    quadrature_rule,
    use_tensor_product_reference,
):
    """That kernel, or None when this element does not evaluate in closed form.

    A tensor-product element is excluded outright: its evaluation strategy is
    sum factorization, and enumerating every entry of its matrix would be the
    wrong shape rather than a smaller one.
    """
    if use_tensor_product_reference:
        return None
    specialized = _constant_p1_specialized_local(local_prefix, quadrature_rule)
    if specialized is None:
        return None
    specialized_prefix, specialized_rule = specialized
    reference_gradients = constant_p1_simplex_reference_gradients(specialized_rule)
    if reference_gradients is None:
        return None
    return _ClosedFormHessian(
        name="%s_direct_hessian_element_matrix" % specialized_prefix,
        quadrature_rule=specialized_rule,
        reference_gradients=reference_gradients,
    )


def _sfem_soa_hessian_header(
    forms,
    prefix,
    dim,
    n_nodes,
    array_inputs,
    quadrature_rule,
    basis_family=None,
    math_name="kernel_math.hpp",
    tensor_product_name="tensor_product_kernels.hpp",
    source_builder=None,
    tangent_projection=False,
    block_diagonal=False,
):
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    guard = "%s_HESSIAN_%s" % (
        _cpp_macro_name(prefix),
        source_builder.header_guard_suffix(),
    )
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    use_tensor_product_reference = _use_tensor_product_reference(
        quadrature_rule,
        reference_inputs,
        basis_family,
    )
    use_reference_gradient_vectors = (
        not use_tensor_product_reference
        and len(reference_inputs) == 1
        and reference_inputs[0].name == "grad_ref"
    )
    lines = [
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        "#include <math.h>",
        *sfem_scalar_type_prelude(),
        "",
        *source_builder.local_header_preamble_lines(
            math_name,
            tensor_product_name,
            basis_family,
        ),
        "",
        *sfem_scalar_type_fallback(),
        "",
    ]
    lines = [line for line in lines if line != ""]
    # The direct element matrix calls `point_test_symmetric_scalar` and
    # `mirror_upper_triangle_scalar` on every family, and they live in the
    # tensor-product header.  A target that includes that header only for
    # tensor-product elements leaves a simplex's Hessian without them.
    tensor_include = '#include "%s"' % tensor_product_name
    if tensor_include not in lines:
        math_include = '#include "%s"' % math_name
        lines.insert(lines.index(math_include) + 1, tensor_include)
    if tangent_projection:
        lines.insert(lines.index(tensor_include) + 1, '#include "%s"' % TANGENT_PROJECTION_HEADER)
    for _diagonal in _nodal_diagonal_plans_of(forms, block_diagonal and use_tensor_product_reference)[:1]:
        lines.insert(lines.index(tensor_include) + 1, '#include "%s"' % current_target().header_name("tensor_product_diagonal"))
    # A device assembles a higher-order simplex a thread per point (`COOPERATIVE_ASSEMBLY_HEADER`),
    # from each point's tangent: the header defines it beside the element matrix.
    cooperative = simplex_point_tangent_admits(
        on_device=current_target().supports_device_kernels,
        tensor_product=use_tensor_product_reference,
        reference_gradient_vectors=use_reference_gradient_vectors,
    )
    # A device tensor-product element carries its point tangent for the assembly a block per element.
    point_tangents = [
        tensor_product_point_tangent_admits(
            form, dim, on_device=current_target().supports_device_kernels, tensor_product=use_tensor_product_reference
        )
        for form in forms
    ]
    if cooperative or any(point_tangents):
        lines.insert(lines.index(tensor_include) + 1, '#include "%s"' % COOPERATIVE_ASSEMBLY_HEADER)
    if any(point_tangents):
        lines.insert(lines.index(tensor_include) + 2, '#include "%s"' % TENSOR_PRODUCT_BSR_HESSIAN_HEADER)
        if tensor_product_block_diagonal_admits(forms, point_tangents, reference_inputs, block_diagonal):
            lines.insert(lines.index(tensor_include) + 3, '#include "%s"' % TENSOR_PRODUCT_BLOCK_DIAGONAL_HEADER)
    lines.extend(["namespace sfem {", "namespace codegen {", ""])

    emitted = set()
    for form in forms:
        if not direct_matrix_assembly_available(
            form,
            reference_inputs,
        ):
            continue
        name = _sfem_soa_direct_hessian_function_name(
            prefix,
            use_tensor_product_reference,
        )
        if name in emitted:
            continue
        emitted.add(name)
        lines.extend(
            _sfem_soa_direct_hessian_element_matrix_function(
                form,
                name,
                dim,
                quadrature_rule,
                reference_inputs,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                source_builder,
                project=tangent_projection,
            )
        )
        lines.append("")
        if cooperative:
            lines.extend(
                _sfem_soa_direct_hessian_point_tangent_function(
                    form,
                    _sfem_soa_direct_hessian_point_tangent_name(prefix),
                    dim,
                    reference_inputs,
                    source_builder,
                    project=tangent_projection,
                )
            )
            lines.append("")
        point_tangent = tensor_product_point_tangent_admits(
            form, dim, on_device=current_target().supports_device_kernels, tensor_product=use_tensor_product_reference
        )
        if point_tangent:
            lines.extend(
                _sfem_soa_tensor_product_point_tangent_struct(
                    form, _sfem_soa_tensor_product_point_tangent_name(prefix), dim, project=tangent_projection
                )
            )
            lines.append("")
        constant_p1 = _sfem_soa_closed_form_hessian(
            prefix,
            quadrature_rule,
            use_tensor_product_reference,
        )
        if constant_p1 is not None and constant_p1.name not in emitted:
            emitted.add(constant_p1.name)
            lines.extend(
                _sfem_soa_direct_hessian_element_matrix_function(
                    form,
                    constant_p1.name,
                    dim,
                    constant_p1.quadrature_rule,
                    reference_inputs,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    source_builder,
                    constant_p1=constant_p1,
                )
            )
            lines.append("")
        lines.extend(
            _nodal_diagonal_block_lines(
                form, prefix, dim, block_diagonal, quadrature_rule, use_tensor_product_reference, source_builder
            )
        )
        lines.extend(
            _AFFINE_ELEMENT_MATRIX_BY_DEVICE[current_target().supports_device_kernels](form, prefix, dim, source_builder)
        )

    lines.extend(["} // namespace codegen", "} // namespace sfem", "", "#endif", ""])
    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _sfem_soa_direct_hessian_element_matrix_function(
    form,
    name,
    dim,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    source_builder,
    constant_p1=None,
    project=False,
):
    """The element matrix of one element, as `element_matrix[NDOFS * NDOFS]`.

    With `project` it takes the `PROJECT` flag (`PROJECT_TEMPLATE_PARAMETER`) that
    projects each point's tangent; the closed form has no point tangent to
    project and never takes it.
    """
    if project and constant_p1 is not None:
        raise ValueError("the closed-form element matrix has no point tangent to project")
    n_field_components = form_n_field_components(form, dim)
    params = [
        *(
            "const s_t *const RSTR badj%d" % component
            for component in range(dim * dim)
        ),
        "const s_t *const RSTR bdet0",
    ]
    if constant_p1 is not None:
        # Its basis gradients and its weight are exact rationals in the
        # arithmetic, so it reads no table and takes none.
        pass
    elif use_tensor_product_reference:
        params.extend(
            (
                "const s_t *const RSTR shape_1d",
                "const s_t *const RSTR grad_1d",
                "const s_t *const RSTR q_weight_1d",
            )
        )
    elif use_reference_gradient_vectors:
        params.extend(_sfem_reference_gradient_vector_params(dim))
        params.append("const s_t *const RSTR q_weight")
    else:
        params.extend(
            "const %s *const RSTR %s"
            % (array_input.scalar_type, _sfem_soa_reference_param_name(array_input))
            for array_input in reference_inputs
        )
        params.append("const s_t *const RSTR q_weight")
    params.extend(_form_material_parameter_declarations(form))
    params.extend(quadrature_fields.block_parameters(quadrature_fields.quadrature_field_streams(form)))
    # The current state, where the tangent depends on it.  Same shape the apply
    # takes it in, so the caller hands over the streams it already gathered.
    # The component count is settled by the form, and the signature is written
    # before the body declares `NC`, so it goes in as a number.
    params.extend(
        "const s_t b%s_data[NS * %d]" % (stream_prefix, n_field_components)
        for _role, stream_prefix in element_api_field_roles(form)
        if stream_prefix == "u"
    )
    params.append("s_t *const RSTR element_matrix")

    lines = [
        # Same rule as every other block: a kernel whose single quadrature point
        # is folded into its arithmetic is not parameterised by a point count.
        _block_template_header(constant_p1 is not None, ()),
        "static %s void %s(" % (_inline_qualifier(source_builder), name),
    ]
    lines.extend(parameter_list_lines(params))
    lines.append(") {")
    lines.extend(_BLOCK_TEMPLATE_ASSERTS[constant_p1 is not None])
    lines.extend(
        [
            "  static_assert(NS > 0, \"NS must be positive\");",
            kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
            kernel_constant("NDOFS", "NC * NS", indent="  "),
        ]
    )
    if use_tensor_product_reference:
        lines.extend(
            [
                kernel_constant("NQ1", "integer_root(NQ, %d)" % quadrature_rule.dim, indent="  "),
                kernel_constant("NS1", "integer_root(NS, %d)" % quadrature_rule.dim, indent="  "),
                "  static_assert(ipow(NQ1, %d) == NQ, \"NQ must be tensor-product compatible\");"
                % quadrature_rule.dim,
                "  static_assert(ipow(NS1, %d) == NS, \"NS must be tensor-product compatible\");"
                % quadrature_rule.dim,
            ]
        )
    # Which shape this element's matrix is built in is its evaluation
    # strategy's answer, the same table the apply reads.  A lowest-order simplex
    # enumerates every entry and eliminates once; a tensor-product element
    # contracts its test functions dimension by dimension; anything else does it
    # point by point.
    if constant_p1 is not None:
        lines.extend(
            _sfem_soa_direct_hessian_closed_form_assembly_lines(
                form,
                dim,
                constant_p1.quadrature_rule,
                constant_p1.reference_gradients,
                "  ",
            )
        )
    elif use_tensor_product_reference:
        lines.extend(
            _sfem_soa_direct_hessian_sum_factorized_assembly_lines(
                form,
                dim,
                quadrature_rule,
                reference_inputs,
                "",
                "  ",
                emit_tensor_product_static_constants=False,
                project=project,
            )
        )
    else:
        lines.extend(
            _sfem_soa_direct_hessian_matrix_assembly_lines(
                form,
                dim,
                quadrature_rule,
                reference_inputs,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                "",
                "  ",
                emit_tensor_product_static_constants=False,
                project=project,
            )
        )
    lines.append("}")
    # The signature is a tree; the body is not yet.  Splitting the
    # finished list at its opening brace is deliberately the least
    # invasive way to get this kernel onto the IR spine: the body
    # keeps building exactly as before and is carried verbatim.
    opening = lines.index(") {")
    return _print_energy_kernel(
        FunctionDefNode(
            name,
            params=tuple(params),
            body=(
                RawLinesNode(
                    tuple(lines[opening + 1 : -1]),
                    reason="_sfem_soa_direct_hessian_element_matrix_function body: not yet IR",
                ),
            ),
            qualifier="static %s" % _inline_qualifier(source_builder),
            # The header the IR actually prints; the `lines` built above
            # only supply the body slice, which is why changing the literal
            # there left the emitted `int NQ` in place.
            template_params=_block_template_params(constant_p1 is not None, ())
            + ((PROJECT_TEMPLATE_PARAMETER,) if project else ()),
        )
    )


def _sfem_soa_direct_hessian_point_tangent_name(local_prefix):
    return "%s_direct_hessian_reference_point_tangent" % local_prefix


#: The device library of the cooperative assembly (`pullback_symmetric`, `pair_blocks_bsr`, ...).
COOPERATIVE_ASSEMBLY_HEADER = "sfem_cuda_CooperativeAssembly.cuh"

#: The device library of a tensor-product element's BSR assembly a thread per element and point
#: (`sfem::tensor_product::cuda::bsr_hessian`; `plans.direct_assembly.block_assembly_admits`).
TENSOR_PRODUCT_BSR_HESSIAN_HEADER = "sfem_cuda_TensorProductBSRHessian.cuh"

#: The device library of a tensor-product element's symmetric diagonal blocks, sum-factorized
#: (`sfem::tensor_product::cuda::block_diag_sym`; `plans.direct_assembly.block_diagonal_admits`).
TENSOR_PRODUCT_BLOCK_DIAGONAL_HEADER = "sfem_cuda_TensorProductBlockDiagonal.cuh"

def _sfem_soa_tensor_product_point_tangent_name(local_prefix):
    return "%s_point_tangent" % local_prefix


#: What an entry point needs to launch `sfem::tensor_product::cuda::bsr_hessian` or
#: `sfem::tensor_product::cuda::block_diag_sym`: the point tangent
#: (`_sfem_soa_tensor_product_point_tangent_struct`), the 1D shape and quadrature tables' structs and
#: their sizes.
TensorProductBSRLaunch = collections.namedtuple("TensorProductBSRLaunch", "point ref quad nq1 ns1")


def _tensor_product_field_arguments(streams, scalar_type):
    """The integration-point fields as the library's launches take them (`QuadratureFields`)."""
    return "{{%s}}" % (
        ", ".join("(const %s *)%s" % (scalar_type, stream.name) for stream in streams) or "nullptr"
    )


def _tensor_product_state_arguments(scalar_type, dim, uses_current):
    """The state as the library's launches take it, null for a tangent that does not read it."""
    if not uses_current:
        return ", ".join(["0"] + ["nullptr"] * dim)
    return ", ".join(["u_stride"] + ["(const %s *)u%s" % (scalar_type, _component_name(d)) for d in range(dim)])


def _tensor_product_bsr_launch_lines(
    launch,
    scalar_type,
    values_type,
    material_parameter_names,
    dim,
    uses_current=True,
    projected=False,
    streams=(),
    indent="  ",
):
    """The entry point's launch of the library's BSR assembly, on the caller's stream."""
    parameters = ", ".join("(%s)%s" % (scalar_type, parameter) for parameter in material_parameter_names)
    state = _tensor_product_state_arguments(scalar_type, dim, uses_current)
    return (
        "%sreturn sfem::tensor_product::cuda::bsr_hessian<sfem::codegen::%s, %s<%s>, %s<%s>, %s, %s, geom_t, %d, %d%s>("
        % (
            indent,
            launch.point,
            launch.ref,
            scalar_type,
            launch.quad,
            scalar_type,
            scalar_type,
            values_type,
            launch.nq1,
            launch.ns1,
            ", true" if projected else "",
        ),
        "%s    nelements, elements, points, {{%s}}, %s, %s, rowptr, colidx, (%s *)values, stream);"
        % (indent, parameters, _tensor_product_field_arguments(streams, scalar_type), state, values_type),
    )


def _tensor_product_block_diagonal_launch_lines(
    launch, scalar_type, material_parameter_names, dim, uses_current=True, projected=False, streams=(), indent="  "
):
    """The entry point's launch of the library's diagonal blocks, on the caller's stream."""
    parameters = ", ".join("(%s)%s" % (scalar_type, parameter) for parameter in material_parameter_names)
    state = _tensor_product_state_arguments(scalar_type, dim, uses_current)
    return (
        "%sreturn sfem::tensor_product::cuda::block_diag_sym<sfem::codegen::%s, %s<%s>, %s<%s>, %s, geom_t, %d, %d%s>("
        % (
            indent,
            launch.point,
            launch.ref,
            scalar_type,
            launch.quad,
            scalar_type,
            scalar_type,
            launch.nq1,
            launch.ns1,
            ", true" if projected else "",
        ),
        "%s    nelements, elements, points, {{%s}}, %s, %s, (%s *)values, stream);"
        % (indent, parameters, _tensor_product_field_arguments(streams, scalar_type), state, scalar_type),
    )


def _sfem_soa_tensor_product_point_tangent_struct(form, name, dim, project=False):
    """The tangent at one point, from the state's reference gradient there, pulled back to the
    reference cell and weighted, packed: `T[(i, m), (j, n)] = (w / det) sum_{d, e} adj[m][d]
    D[(i, d), (j, e)] adj[n][e]`, what `sfem::tensor_product::cuda::bsr_hessian` reads per point. D is
    the element-matrix kernel's own (`_sfem_soa_direct_hessian_tangent_lines`), with `project`
    projected where `PROJECT` is set. `qp` holds the integration-point fields' components at the
    point, field by field."""
    material = _sfem_soa_direct_hessian_material(form, dim)
    streams = quadrature_fields.quadrature_field_streams(form)
    offsets = [sum(stream.n_components for stream in streams[:index]) for index in range(len(streams))]
    parameters = form_material_parameter_names(form)
    adj_names = [current_target().work_item_name("adj", component) for component in range(dim * dim)]
    det_name = current_target().work_item_name("det", 0)
    at = "    "
    n_components = form_n_field_components(form, dim)
    # A tangent that does not read the state needs neither its gradient nor its push forward.
    reads_state = form_reads_current(form, default=True)
    state_reference = ["%sconst s_t gu_ref%d = gu_ref[%d];" % (at, k, k) for k in range(n_components * dim)]
    state_reference += ["%sconst s_t %s = adj[%d];" % (at, adj_name, k) for k, adj_name in enumerate(adj_names)]
    push_forward = _sfem_soa_direct_hessian_push_forward_lines(form.weak_form, dim, at)
    return [
        "// %s: the tangent at one point, pulled back to the reference cell and weighted, packed" % name,
        "// (`sfem::cooperative::packed`); the device's assembly a block per element reads it",
        "// (`%s`)." % TENSOR_PRODUCT_BSR_HESSIAN_HEADER,
        "struct %s {" % name,
        "  static constexpr int n_parameters = %d;" % len(parameters),
        "  static constexpr int n_quadrature_fields = %d;" % len(streams),
        "  static __host__ __device__ constexpr int quadrature_components(const int%s) { return %s0; }"
        % (
            " field" if streams else "",
            "".join("field == %d ? %d : " % (index, stream.n_components) for index, stream in enumerate(streams)),
        ),
        "",
        "  template <typename s_t%s>" % (", %s" % PROJECT_TEMPLATE_PARAMETER if project else ""),
        "  static __device__ __forceinline__ void point(const s_t *const RSTR parameters,",
        "                                               const s_t *const RSTR%s," % (" gu_ref" if reads_state else ""),
        "                                               const s_t *const RSTR adj,",
        "                                               const s_t det,",
        "                                               const s_t w,",
        "                                               const s_t *const RSTR%s," % (" qp" if streams else ""),
        "                                               s_t *const RSTR T) {",
        *("%sconst s_t %s = parameters[%d];" % (at, parameter, index) for index, parameter in enumerate(parameters)),
        *(
            "%sconst s_t *const RSTR %s = qp + %d;" % (at, stream.local, offset)
            for stream, offset in zip(streams, offsets)
        ),
        *(state_reference if reads_state else ()),
        "%sconst s_t %s = det;" % (at, det_name),
        "%sconst s_t idet = s_t(1) / %s;" % (at, det_name),
        *(push_forward if reads_state else ()),
        *_sfem_soa_direct_hessian_tangent_lines(material, dim, at),
        *(_projected_point_tangent_lines(len(material), at) if project else ()),
        "%ssfem::cooperative::pullback_symmetric<s_t, %d, %d>(adj, w * idet, D, T);" % (at, n_components, dim),
        "  }",
        "};",
    ]


#: The device library of the apply on the FP64 matrix units (`sfem::tensor_product::matrix_core_apply`:
#: AMD's matrix cores under HIP, NVIDIA's tensor cores under CUDA), for the elements
#: `plans.direct_assembly.matrix_core_apply_launch_admits` admits.
TENSOR_PRODUCT_MATRIX_CORE_APPLY_HEADER = "sfem_cuda_TensorProductMatrixCoreApply.cuh"

#: The guard of what reads that library: a device compiler of either vendor (a host compilation of
#: the device headers, as the compile test's, skips it).
MATRIX_CORE_GUARD = "#if defined(SFEM_ENABLE_HIP) || defined(__CUDACC__)"


def _sfem_soa_tensor_product_apply_point_name(local_prefix, form):
    return "%s_%s_point" % (local_prefix, form.name)


#: What an entry point needs to launch `sfem::tensor_product::matrix_core_apply`: the point
#: (`_sfem_soa_tensor_product_apply_point_struct`), the 1D shape and quadrature tables' structs and
#: their sizes, the field's components, the geometry and whether the state is read.
TensorProductMatrixCoreLaunch = collections.namedtuple(
    "TensorProductMatrixCoreLaunch", "point ref quad nq1 ns1 n_components isoparametric reads_current"
)


def _matrix_core_field_lines(declaration, name, cast, n_components, indent):
    """The kernel's view of a field's component arrays: a pointer per component, an array of them
    for a vector field and the one pointer for a scalar (handed on by address)."""
    components = ["(%s)%s%s" % (cast, name, _component_name(d)) for d in range(n_components)]
    return {
        True: ["%s%s %s[%d] = {%s};" % (indent, declaration, name, n_components, ", ".join(components))],
        False: ["%s%s %s = %s;" % (indent, declaration, name, components[0])],
    }[n_components > 1]


def _matrix_core_apply_launch_lines(launch, scalar_type, material_parameter_names, dim, indent="  ", order="nullptr"):
    """The entry point's launch of the library's apply on the FP64 matrix units, in double only: it
    returns unless turned off (`SFEM_MATRIX_CORE_APPLY=0`) or without FP64 tensor cores (CUDA below
    sm_80), so the generated kernel's launch after it is float's and the fallback. `order` is the
    entry point's name for the order the nodes come in."""
    if launch is None or scalar_type != "double":
        return []
    at = indent + "  "
    by_address = {True: "%s", False: "&%s"}[launch.n_components > 1]
    affine = (
        "{}"
        if launch.isoparametric
        else "{{%s}}" % ", ".join(["g_adj%d" % i for i in range(dim * dim)] + ["g_det0"])
    )
    parameters = ", ".join("(double)%s" % parameter for parameter in material_parameter_names)
    state = (
        _matrix_core_field_lines("const double *const", "u", "const double *", launch.n_components, at)
        if launch.reads_current
        else []
    )
    return [
        MATRIX_CORE_GUARD,
        "%s{" % indent,
        "%s// The FP64 matrix units (`%s`)." % (at, TENSOR_PRODUCT_MATRIX_CORE_APPLY_HEADER),
        "%sconst sfem::tensor_product::MatrixCoreAffineGeometry<geom_t> affine = %s;" % (at, affine),
        *state,
        *_matrix_core_field_lines("const double *const", "h", "const double *", launch.n_components, at),
        *_matrix_core_field_lines("double *const", "out", "double *", launch.n_components, at),
        "%sconst int matrix_core_status = sfem::tensor_product::matrix_core_apply<%s<double>, %s<double>, %d, %d, %d, %s, sfem::codegen::%s, geom_t>("
        % (
            at,
            launch.ref,
            launch.quad,
            launch.ns1,
            launch.nq1,
            launch.n_components,
            "true" if launch.isoparametric else "false",
            launch.point,
        ),
        "%s    nelements, elements, %s, affine, %s, {{%s}}, %s, %s, h_stride, %s, out_stride, %s, (cudaStream_t)stream);"
        % (
            at,
            order,
            "points" if launch.isoparametric else "nullptr",
            parameters,
            "u_stride" if launch.reads_current else "0",
            (by_address % "u") if launch.reads_current else "nullptr",
            by_address % "h",
            by_address % "out",
        ),
        "%sif (matrix_core_status != sfem::tensor_product::MATRIX_CORE_DECLINED) return matrix_core_status;" % at,
        "%s}" % indent,
        "#endif",
    ]


def _sfem_soa_tensor_product_apply_point_struct(form, name, dim):
    """The apply at one point: the reference flux `loperand` (index 3 c + k) from the direction's and,
    when the material reads it, the state's reference gradients there, the adjugate, determinant and
    weight. The apply block's point section (`_append_sfem_soa_tensor_weak_form_lines`) as a functor,
    which `sfem::tensor_product::matrix_core_apply` reads per point."""
    weak_form = form.weak_form
    parameters = form_material_parameter_names(form)
    n_components = form_n_field_components(form, dim)
    uses_current = form_reads_current(form, default=True)
    target = current_target()

    def geometry_value(geometry_name, component):
        return target.work_item_name(geometry_name, component)

    at = "    "
    lines = [
        MATRIX_CORE_GUARD,
        "// %s: the apply at one point, the apply block's point section; the device's apply on the" % name,
        "// FP64 matrix units reads it (`%s`)." % TENSOR_PRODUCT_MATRIX_CORE_APPLY_HEADER,
        "struct %s {" % name,
        "  static constexpr int n_parameters = %d;" % len(parameters),
        "  static constexpr bool reads_current = %s;" % ("true" if uses_current else "false"),
        "",
        "  template <typename s_t>",
        "  static __device__ __forceinline__ void point(const s_t *const RSTR parameters,",
        "                                               const s_t *const RSTR grad_h_ref,",
        "                                               const s_t *const RSTR%s," % (" gu_ref" if uses_current else ""),
        "                                               const s_t *const RSTR adj,",
        "                                               const s_t det,",
        "                                               const s_t qw,",
        "                                               s_t *const RSTR loperand) {",
        *("%sconst s_t %s = parameters[%d];" % (at, parameter, index) for index, parameter in enumerate(parameters)),
        *("%sconst s_t %s = adj[%d];" % (at, geometry_value("adj", component), component) for component in range(dim * dim)),
        "%sconst s_t %s = det;" % (at, geometry_value("det", 0)),
        "%sconst s_t idet = s_t(1) / %s;" % (at, geometry_value("det", 0)),
        *(["%ss_t gu[%d];" % (at, n_components * dim)] if uses_current else []),
        "%ss_t trial_grad[%d];" % (at, n_components * dim),
    ]
    mapped = [("gu_ref", "gu")] * uses_current + [("grad_h_ref", "trial_grad")]
    for row in range(n_components):
        for col in range(dim):
            for source, target_name in mapped:
                terms = " + ".join(
                    "%s[%d] * %s" % (source, row * dim + k, geometry_value("adj", k * dim + col)) for k in range(dim)
                )
                lines.append("%s%s[%d] = (%s) * idet;" % (at, target_name, row * dim + col, terms))
    material = _weak_form_material_expression(
        weak_form,
        form.name,
        _weak_form_deformation_gradient_substitutions(weak_form, "gu"),
        tuple(sp.symbols("trial_grad[%d]" % i) for i in range(weak_form.n_field_components * dim)),
    )
    _append_transformed_loperand_lines(
        lines,
        material,
        dim,
        "weak_mat_tmp",
        geometry_value,
        scalar_temporaries=True,
        destination=lambda index: "loperand[%d] =" % index,
        indent=at,
    )
    lines.extend(["  }", "};", "#endif"])
    return lines


def _projected_point_tangent_lines(n, indent):
    """A device point's tangent D projected where `PROJECT` is set: a call, not inlined
    (`project_abs_symmetric_call`)."""
    return (
        "%sif constexpr (PROJECT) {" % indent,
        "%s  sfem::cooperative::project_abs_symmetric_call<s_t, %d>(D);" % (indent, n),
        "%s}" % indent,
    )


def _sfem_soa_direct_hessian_point_tangent_function(form, name, dim, reference_inputs, source_builder, project=False):
    """One quadrature point's tangent, pulled back to the reference frame and weighted, packed:
    `T[(i, m), (j, n)] = (qw / det) sum_{d, e} adj[m][d] D[(i, d), (j, e)] adj[n][e]`.

    The device's assembly of a higher-order simplex (`sfem_cuda_CooperativeAssembly.cuh`) gives each
    point a thread and contracts these into the element's node-pair blocks; `q` is the thread's
    point, `adj` and `det` its geometry. D is the element-matrix kernel's own, projected with
    `PROJECT` (`_sfem_soa_direct_hessian_tangent_lines`).
    """
    params = [
        "const int q",
        "const s_t *const RSTR adj",
        "const s_t det",
        *(
            ("const s_t *const RSTR %s" % name).rstrip()
            for name in state_parameter_names(
                form, tuple(_sfem_reference_gradient_vector_name(component) for component in range(dim))
            )
        ),
        "const s_t *const RSTR q_weight",
        *_form_material_parameter_declarations(form),
        *quadrature_fields.block_parameters(quadrature_fields.quadrature_field_streams(form)),
        *(
            "const s_t b%s_data[NS * %d]" % (stream_prefix, form_n_field_components(form, dim))
            for _role, stream_prefix in element_api_field_roles(form)
            if stream_prefix == "u"
        ),
        "s_t *const RSTR T",
    ]
    material = _sfem_soa_direct_hessian_material(form, dim)
    adj_names = [current_target().work_item_name("adj", component) for component in range(dim * dim)]
    det_name = current_target().work_item_name("det", 0)
    body = [
        *_BLOCK_TEMPLATE_ASSERTS[False],
        '  static_assert(NS > 0, "NS must be positive");',
        kernel_constant("NC", form_n_field_components(form, dim), indent="  "),
        kernel_constant("ND", dim, indent="  "),
        "  const s_t qw = q_weight[q];",
        *("  const s_t %s = adj[%d];" % (adj_name, component) for component, adj_name in enumerate(adj_names)),
        "  const s_t %s = det;" % det_name,
        "  const s_t idet = s_t(1) / %s;" % det_name,
        *_sfem_soa_direct_hessian_point_state_lines(
            form, dim, reference_inputs, False, True, "", "  ", form_reads_current(form, default=True)
        ),
        *_sfem_soa_direct_hessian_tangent_lines(material, dim, "  "),
        *(_projected_point_tangent_lines(len(material), "  ") if project else ()),
        "  const s_t adj_q[ND * ND] = {%s};" % ", ".join(adj_names),
        "  sfem::cooperative::pullback_symmetric<s_t, NC, ND>(adj_q, qw * idet, D, T);",
    ]
    return _print_energy_kernel(
        FunctionDefNode(
            name,
            params=tuple(params),
            body=(
                RawLinesNode(
                    tuple(body),
                    reason="_sfem_soa_direct_hessian_point_tangent_function body: the element-matrix kernel's point lines, not yet IR",
                ),
            ),
            qualifier="static %s" % _inline_qualifier(source_builder),
            template_params=_block_template_params(False, ()) + ((PROJECT_TEMPLATE_PARAMETER,) if project else ()),
        )
    )


class _BlockKernelInputs:
    """What both element block kernels need before they diverge.

    Computed once by the dispatcher and handed to whichever kernel the form
    turns out to be, so the two do not each re-derive it.
    """

    __slots__ = (
        "name",
        "work_item",
        "element_inputs",
        "reference_inputs",
        "use_tensor_product_reference",
        "use_reference_gradient_vectors",
        "stream_shape_order",
        "uses_current",
        "uses_direction",
        "source_builder",
    )

    def __init__(self, **fields):
        for field in self.__slots__:
            setattr(self, field, fields[field])


#: The shape parameters a block opens with, keyed on whether the kernel has a
#: quadrature point to be parameterised by.  An expanded kernel has its single
#: point folded into its body, so `NQ` would be a template argument nothing
#: mentions and an assert about a number that cannot vary.
#:
#: The work-item width is not in the table.  It is appended by the three builders
#: below from the factors the caller has, which is none on a target whose work
#: item is one element and none for the element-matrix kernel, which holds one
#: element on every target -- `plans` says so and the scatter that reads the
#: matrix has no lane index to give it.  Spelling that kernel's tile `[NS * NC][1]`
#: and handing it `VS = 1` was the width surviving under another name, and the
#: two families had a table each saying the same thing for it.
_BLOCK_SHAPE_PARAMS = {
    True: ("typename s_t", "int NS"),
    False: ("typename s_t", "int NQ", "int NS"),
}


def _width_constant_lines(vector_size, indent="  "):
    """The kernel's own width constant, where it has a width to declare.

    A kernel that holds one element has none: the constant was `VS = 1`, which
    is the block surviving at a size of one, and every extent spelled in terms
    of it was an array of extent one.
    """
    return tuple(
        kernel_constant(name, vector_size, indent=indent)
        for name in _width_factors()
    )


def _width_parameters():
    """The work-item width, spelled as template parameters -- none where there is none."""
    return tuple("int %s" % name for name in _width_factors())


def _mesh_template_arguments(effective_vector_size):
    """A mesh kernel's template arguments: the geometry type, and the width if any.

    A device kernel is not templated on a width, so there is no argument to
    spell for it -- handing it the `1` its work item happens to hold is the
    width surviving as a template argument to a parameter that is gone.
    """
    return "".join(
        [", geom_t"] + [", %d" % effective_vector_size for _ in _width_factors()]
    )


def _wi_extent():
    """The trailing extent of a staged buffer: `[VS]`, or nothing at all."""
    return current_target().work_item_extent()


def _block_template_head(*parameters):
    """`template <...>` for a helper whose shape parameters are its own.

    The work-item width is appended where the target has one, so the affine
    geometry helper is templated on it only in the kernels that stage a block.
    """
    return "template <%s>" % ", ".join(
        parameters + tuple("int %s" % name for name in _width_factors())
    )


def _block_template_params(expanded, factors):
    """The template parameter list, as a tuple, for the IR path that prints its own."""
    return _BLOCK_SHAPE_PARAMS[bool(expanded)] + tuple(
        "int %s" % name for name in factors
    )


def _block_template_header(expanded, factors):
    """The same list, spelled as the `template <...>` a kernel opens with."""
    return "template <%s>" % ", ".join(_block_template_params(expanded, factors))


def _block_template_arguments(expanded, factors):
    """The template arguments a call passes, matching the header above."""
    names = tuple(
        parameter.split()[-1] for parameter in _BLOCK_SHAPE_PARAMS[bool(expanded)]
    )
    return "<%s>" % ", ".join(names + tuple(factors))

_BLOCK_TEMPLATE_ASSERTS = {
    True: (),
    False: ('  static_assert(NQ > 0, "NQ must be positive");',),
}


#: A device's block that integrates over a tensor-product element is a template on what it is handed in the place
#: of its 1D tables: them, or one point (`emitters/device_points.py`).
_LINE_TABLE_TYPE = {False: "s_t", True: "B"}


def _line_table_params():
    """The 1D tables of the basis, as a block's parameters."""
    scalar = _LINE_TABLE_TYPE[current_target().supports_device_kernels]
    return ["const %s *const RSTR %s" % (scalar, name) for name in ("shape_1d", "grad_1d")]


def _sfem_soa_block_signature_lines(name, params, source_builder, expanded=False):
    """The template header, parameter list and asserts both kernels open with."""
    lines = [
        "template <%s>"
        % ", ".join(
            (
                *_block_template_params(expanded, _width_factors()),
                *("typename B" for param in params if param == "const B *const RSTR shape_1d"),
            )
        ),
        "static %s void %s(" % (_inline_qualifier(source_builder), name),
    ]
    lines.extend(parameter_list_lines(params))
    lines.append(") {")
    lines.extend(_BLOCK_TEMPLATE_ASSERTS[bool(expanded)])
    lines.extend(
        '  static_assert(%s > 0, "%s must be positive");' % (name, name)
        for name in _width_factors()
    )
    return lines


def _sfem_soa_element_stream_params(shared):
    """One parameter per stream of every element input."""
    return [
        "const %s *const RSTR %s" % (array_input.scalar_type, stream)
        for array_input in shared.element_inputs
        for stream in _soa_array_stream_names(array_input)
    ]


def _sfem_soa_reference_basis_params(dim, shared, omit_reference_basis_inputs):
    """The reference basis a block kernel is handed, in its four shapes."""
    if omit_reference_basis_inputs:
        return []
    if shared.use_tensor_product_reference:
        return _line_table_params()
    if shared.use_reference_gradient_vectors:
        return list(_sfem_reference_gradient_vector_params(dim))
    return [
        "const %s *const RSTR %s"
        % (array_input.scalar_type, _sfem_soa_reference_param_name(array_input))
        for array_input in shared.reference_inputs
    ]


def _sfem_soa_block_function(
    form,
    prefix,
    dim,
    n_nodes,
    array_inputs,
    quadrature_rule,
    basis_family=None,
    source_builder=None,
    function_name=None,
    constant_p1_gradient_expansion=False,
):
    """Emit one element block kernel, of whichever kind this form is.

    Two kernels have always lived behind this name and the form decides which.
    A form carrying a lowered weak form becomes a quadrature kernel: it takes a
    geometry stride and an array of quadrature weights, and its body comes from
    the weak-form emitters.  A form without one becomes the older per-point
    kernel: it takes a quadrature index and a single scalar weight, gathers its
    inputs into local arrays, and evaluates an expression graph.  They share a
    signature shape and little else -- they do not even return the same thing,
    one a list of lines and the other a printed IR function.

    ``form.weak_form is not None`` used to be asked thirteen times through a
    single three-hundred-line body, which is what made the two hard to see.  It
    is asked once, here.  Each kernel then knows which one it is, and the
    conditions that followed collapse: the per-point kernel cannot have stream
    arrays and cannot omit its reference basis, because both are weak-form-only,
    and it no longer has to say so.
    """
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    use_tensor_product_reference = _use_tensor_product_reference(
        quadrature_rule,
        reference_inputs,
        basis_family,
    )
    shared = _BlockKernelInputs(
        name=function_name or "%s_%s_block" % (prefix, form.name),
        work_item=_work_item_index(source_builder),
        element_inputs=_sfem_soa_element_inputs(array_inputs),
        reference_inputs=reference_inputs,
        use_tensor_product_reference=use_tensor_product_reference,
        use_reference_gradient_vectors=(
            not use_tensor_product_reference
            and len(reference_inputs) == 1
            and reference_inputs[0].name == "grad_ref"
        ),
        stream_shape_order=(
            _tensor_product_stream_shape_order(quadrature_rule, dim, n_nodes)
            if use_tensor_product_reference
            else tuple(range(n_nodes))
        ),
        uses_current=form_reads_current(form, default=True),
        uses_direction=_weak_form_reads_direction(form),
        source_builder=source_builder,
    )
    lines = [
        line
        for plain in at_the_state(form)
        for line in (
            *_sfem_soa_block_function(
                plain,
                prefix,
                dim,
                n_nodes,
                array_inputs,
                quadrature_rule,
                basis_family,
                source_builder,
                _at_the_state_block_name(shared.name),
                constant_p1_gradient_expansion,
            ),
            "",
        )
    ]
    # Selected, not branched on.  Both take the same arguments now, so which
    # one runs is a lookup on a property of the form rather than a conditional
    # in emission.
    return lines + _BLOCK_FUNCTION_BY_CONTRACTION[form_contraction(form)](
        form,
        prefix,
        dim,
        n_nodes,
        array_inputs,
        quadrature_rule,
        shared,
        constant_p1_gradient_expansion=constant_p1_gradient_expansion,
    )


def _at_the_state_block_name(stepped_name):
    return stepped_name.replace("_objective_block", "_objective_at_state_block")


def _at_the_state_lines(form, name, params, direction, expanded):
    """A stepped energy at one step of zero: the block of the state alone (`plans.form_emission.at_the_state`),
    with the stepped one's arguments but the `direction`, the steps and the stride between them."""
    names = [param.split("[")[0].split()[-1].lstrip("*") for param in params]
    unread = {*direction, *(param.split()[-1] for param in _objective_step_parameters(form))}
    return [
        line
        for _plain in at_the_state(form)
        for line in (
            "  if (nsteps == 1 && steps[0] == s_t(0)) {",
            "    %s%s(%s);"
            % (
                _at_the_state_block_name(name),
                _block_template_arguments(expanded, _width_factors()),
                ", ".join(argument for argument in names if argument not in unread),
            ),
            "    return;",
            "  }",
        )
    ]


#: Whether a weak-form body forms the direction's gradient as well as the
#: base's.  A form that contracts against a direction does, and so does a
#: stepped objective, whose density mentions no direction at all: the alphas
#: are inside the block now, so it is handed the base and the direction and
#: combines them per step rather than being handed one combined field per
#: alpha.  See `ObjectiveStepLoop`.
_WEAK_FORM_READS_DIRECTION = {
    True: lambda form: True,
    False: lambda form: form_reads_direction(form, default=form.has_direction),
}


def _weak_form_reads_direction(form):
    return _WEAK_FORM_READS_DIRECTION[publishes_objective_steps(form)](form)


#: What a body calls the gradient it maps.  `gu` stays the name the energy
#: density was printed against, so a stepped body renames what it maps -- that
#: being the base of the combination rather than its value -- and leaves the
#: expression alone.
_WEAK_GRADIENT_NAME = {True: "gu_base", False: "gu"}


def _weak_gradient_name(form):
    return _WEAK_GRADIENT_NAME[publishes_objective_steps(form)]


#: How a stepped objective spells `gu = gu_base + alpha * trial_grad`.  Two
#: spellings because the bodies have two: the tensor-product body names its
#: gradient as an array and the simplex bodies as scalars, which is the axis
#: `scalar_temporaries` already carries through the substitutions.  A table
#: rather than a test, so the choice reads as the body's own.
_STEP_GRADIENT_COMBINATION = {
    True: lambda components, indent, base, direction: [
        "%sconst s_t gu%d = %s + alpha * %s;" % (indent, i, base(i), direction(i))
        for i in range(components)
    ],
    False: lambda components, indent, base, direction: (
        ["%ss_t gu[%d];" % (indent, components)]
        + [
            "%sgu[%d] = %s + alpha * %s;" % (indent, i, base(i), direction(i))
            for i in range(components)
        ]
    ),
}


class ObjectiveStepLoop:
    """The stepped objective's two work-item loops, and the alphas between them.

    A line search asks for the energy at `x + alpha * h` for several alphas, and
    the mesh kernel used to ask once per alpha: it rebuilt `u = u_base +
    alpha * h` per shape function and called the block again, so every alpha
    repeated the whole sum factorization and the whole geometric transform.
    Both are linear, so the gradient of the base and of the direction can be
    formed once, transformed once, and only their combination and the energy
    density left inside the loop.  `nsteps` gradients become two, whatever the
    line search asks for.

    Where the loop goes is decided by the work item rather than by the
    arithmetic.  Putting it inside the work-item loop is the obvious reading of
    "hoist what does not depend on alpha", and on a CPU target it is wrong: the
    work item is a SIMD lane, and a lane loop with another loop inside it is no
    longer innermost, so it does not vectorise at all.  Measured on the HEX8
    objective with `-Rpass=loop-vectorize`, clang reported the *step* loop
    vectorised -- gathering `value[step * value_stride + lane]` across steps --
    and said nothing about the lane loop.  So the alpha-independent gradients go
    to lane-indexed buffers, the first loop closes, and the step loop opens a
    second work-item loop that combines them with the lane innermost where it
    belongs.
    """

    def __init__(self, components, scalar_temporaries, work_item, source_builder,
                 geometry_lines, indent):
        self.components = components
        self.scalar_temporaries = scalar_temporaries
        self.work_item = work_item
        self.source_builder = source_builder
        self.geometry_lines = tuple(geometry_lines)
        self.indent = indent

    def buffer_lines(self):
        """Lane-indexed room for the two gradients, outside the first loop."""
        return [
            "%ss_t %s[%s];"
            % (self.indent, name, c_product(self.components, *_width_factors()))
            for name in ("gu_base_v", "trial_grad_v")
        ]

    def base(self, index):
        return "gu_base_v[%s]" % self._slot(index)

    def direction(self, index):
        return "trial_grad_v[%s]" % self._slot(index)

    def _slot(self, index):
        """Where this component of this work item lives in the two buffers.

        `index * VS + lane` where a work item is a lane of a block, and `index`
        alone where a work item *is* the element: there is no block to stride.
        """
        return current_target().work_item_block_offset(index)

    def open_lines(self):
        """Close the first work-item loop, open the step loop and the second."""
        inner = self.indent + "  "
        body = inner + "  "
        lines = [
            "%s}" % self.indent,
            "%sfor (int step = 0; step < nsteps; ++step) {" % self.indent,
            "%sconst s_t alpha = steps[step];" % inner,
        ]
        lines.extend(_work_item_loop_lines(self.source_builder, inner))
        lines.extend("%s%s" % (body, line) for line in self.geometry_lines)
        lines.extend(
            _STEP_GRADIENT_COMBINATION[self.scalar_temporaries](
                self.components, body, self.base, self.direction
            )
        )
        return lines

    def close_lines(self):
        return ["%s  }" % self.indent, "%s}" % self.indent]


#: That loop, or nothing when the form is the plain objective.
_OBJECTIVE_STEP_LOOP = {
    True: ObjectiveStepLoop,
    False: lambda *_arguments: None,
}


def _objective_step_loop(form, weak_form, dim, scalar_temporaries, work_item,
                         source_builder, geometry_lines, indent):
    return _OBJECTIVE_STEP_LOOP[publishes_objective_steps(form)](
        weak_form.n_field_components * dim,
        scalar_temporaries,
        work_item,
        source_builder,
        geometry_lines,
        indent,
    )


#: The plain 0-form, spelled as the stepped one at a single step of zero.
#:
#: `plans.form_emission.objective_kernel_variants` already settled this one
#: level up: `x + 0 * h` is `x` exactly in IEEE arithmetic for any finite
#: increment, so the plain objective is the stepped objective with one alpha of
#: zero, and the generated `Op`'s `value` forwards to `value_steps` for that
#: reason.  The element API's energy asks the same question of the same block,
#: so it gives the same answer here rather than keeping a second block that
#: differs only in taking no alphas.
#:
#: The increment is the state itself, which is what makes it free of any
#: buffer: nothing reads it, because the only thing multiplied by it is zero.
_PLAIN_OBJECTIVE_STEP_ARGUMENTS = {
    True: lambda direction_streams, value_stride: (
        direction_streams,
        "1",
        "&objective_step",
        value_stride,
    ),
    False: lambda direction_streams, value_stride: (),
}

#: And the zero it reads, declared where the element API's energy calls from.
_PLAIN_OBJECTIVE_STEP_DECLARATION = {
    True: ("    const s_t objective_step = s_t(0);",),
    False: (),
}


def _plain_objective_step_arguments(form, direction_streams, value_stride):
    return _PLAIN_OBJECTIVE_STEP_ARGUMENTS[publishes_objective_steps(form)](
        direction_streams, value_stride
    )


#: The alphas a stepped objective evaluates at, and how its output is laid out.
#: They are the block's because the step loop is the block's: see
#: `ObjectiveStepLoop` for why the alphas moved inside.  The stride is the
#: caller's -- a mesh kernel writes one element's column of a
#: `nsteps x nelements` array -- so the block is told it rather than deriving it
#: from a mesh it cannot see.
_OBJECTIVE_STEP_PARAMETERS = {
    True: (
        "const int nsteps",
        "const s_t *const RSTR steps",
        "const ptrdiff_t value_stride",
    ),
    False: (),
}


def _objective_step_parameters(form):
    return _OBJECTIVE_STEP_PARAMETERS[publishes_objective_steps(form)]


def _sfem_soa_weak_form_block_function(
    form,
    prefix,
    dim,
    n_nodes,
    array_inputs,
    quadrature_rule,
    shared,
    constant_p1_gradient_expansion=False,
):
    """The quadrature kernel: a form with a lowered weak form."""
    n_field_components = form_n_field_components(form, dim)
    source_builder = shared.source_builder
    omit_reference_basis_inputs = (
        constant_p1_gradient_expansion and not shared.use_tensor_product_reference
    )

    params = list(_count_params())
    # The expanded kernel indexes no quadrature point, so it needs neither the
    # stride between points nor the weight table.  The weight is a constant of
    # the element and is folded into the body; the stride multiplied an index
    # that is gone.  Naming them anyway would make every caller produce data
    # for a computation that no longer happens, which is the half of "no
    # per-point data" that survives removing the loop.
    #
    # Comprehensions rather than tests, for the same reason the reference basis
    # inputs beside them are already filtered this way.
    params.extend(
        name
        for name in ("const ptrdiff_t geometry_stride",)
        if not omit_reference_basis_inputs
    )
    params.extend(_sfem_soa_element_stream_params(shared))
    params.extend(
        _sfem_soa_reference_basis_params(dim, shared, omit_reference_basis_inputs)
    )
    params.extend(
        name
        for name in (
            _QUADRATURE_WEIGHT_PARAMETER[bool(shared.use_tensor_product_reference)],
        )
        if not omit_reference_basis_inputs and form_is_integrated(form)
    )
    params.extend(_form_material_parameter_declarations(form))
    params.extend(quadrature_fields.block_parameters(quadrature_fields.quadrature_field_streams(form)))
    params.extend(
        "const s_t *const RSTR %s_streams[NS * %d]" % (role, n_field_components)
        for role, read in (("u", shared.uses_current), ("h", shared.uses_direction))
        if read
    )
    params.extend(_objective_step_parameters(form))
    params.extend(
        _BLOCK_OUTPUT_PARAMETER[form_accumulation(form)](n_field_components)
    )

    lines = _sfem_soa_block_signature_lines(
        shared.name, params, source_builder, expanded=omit_reference_basis_inputs
    )
    lines.extend(
        _at_the_state_lines(
            form,
            shared.name,
            params,
            ("h_streams",),
            omit_reference_basis_inputs,
        )
    )
    if shared.use_tensor_product_reference:
        lines.extend(
            [
                kernel_constant("NQ1", "integer_root(NQ, %d)" % quadrature_rule.dim, indent="  "),
                kernel_constant("NS1", "integer_root(NS, %d)" % quadrature_rule.dim, indent="  "),
                '  static_assert(ipow(NQ1, %d) == NQ, "NQ must be tensor-product compatible");'
                % quadrature_rule.dim,
                '  static_assert(ipow(NS1, %d) == NS, "NS must be tensor-product compatible");'
                % quadrature_rule.dim,
            ]
        )
    if shared.use_tensor_product_reference:
        _append_sfem_soa_tensor_weak_form_lines(
            lines,
            form,
            prefix,
            dim,
            source_builder,
        )
        lines.append("}")
        return lines

    _append_sfem_soa_weak_form_lines(
        lines,
        form,
        prefix,
        dim,
        n_nodes,
        shared.reference_inputs,
        shared.use_tensor_product_reference,
        quadrature_rule,
        source_builder,
        constant_p1_gradient_expansion=constant_p1_gradient_expansion,
        # The geometry this block was given says which kernel it is: the metric
        # block is emitted with metric inputs, the general one with the
        # adjugate, and the body follows.
        metric=geometry_variant_plan(
            form.weak_form,
            quadrature_rule,
            specialized=any(
                getattr(entry, "name", "") == "geom_metric"
                for entry in shared.element_inputs
            ),
        ).cached_metric,
    )
    lines.append("}")
    return lines


def _affine_mode_program_lines(plan, program, streams, dim, work_item, indent):
    """An `ElementProgram` with its inputs bound to this block's arguments.

    Returns the lines and the outputs' text.
    """
    bound = {
        node_symbol(role, index): sp.Symbol("%s[%d][%s]" % (streams(role), index, work_item))
        for role in ("u", "h")
        for index in range(plan.n_streams)
    }
    bound.update(
        (sp.Symbol(stream), sp.Symbol("%s[%s]" % (stream, work_item)))
        for array_input in _packed_affine_geometry_inputs(dim, plan.metric_scale)
        for stream in _soa_array_stream_names(array_input)
    )
    lines = [
        "%sconst s_t %s = %s;" % (indent, symbol, _sfem_ccode(expression.xreplace(bound)))
        for symbol, expression in program.steps
    ]
    return lines, [_sfem_ccode(expression.xreplace(bound)) for expression in program.outputs]


def _affine_mode_element_vector_lines(plan, streams, dim, work_item, source_builder):
    """A 1- or 2-form: one loop over the lanes, one contribution per stream."""
    lines, outputs = _affine_mode_program_lines(plan, plan.element_vector(), streams, dim, work_item, "    ")
    return [
        *_work_item_loop_lines(source_builder, "  "),
        *lines,
        *("    %s[%d][%s] += %s;" % (streams("out"), i, work_item, output) for i, output in enumerate(outputs)),
        "  }",
    ]


def _affine_mode_objective_lines(plan, streams, dim, work_item, source_builder):
    """The 0-form along a line: a quadratic in the step, formed once.

    A single step of zero is the energy at the state (`value` asks for it that
    way), and reads no direction.
    """
    state, (energy,) = _affine_mode_program_lines(plan, plan.energy(), streams, dim, work_item, "      ")
    line, coefficients = _affine_mode_program_lines(
        plan, plan.energy_along_a_direction(), streams, dim, work_item, "    "
    )
    return [
        "  if (nsteps == 1 && steps[0] == s_t(0)) {",
        *_work_item_loop_lines(source_builder, "    "),
        *state,
        "      value[%s] += %s;" % (work_item, energy),
        "    }",
        "    return;",
        "  }",
        *_QUADRATIC_BY_DEVICE[current_target().supports_device_kernels](line, coefficients, work_item, source_builder),
    ]


def _quadratic_at_the_steps_lines(line, coefficients, work_item, source_builder):
    slot = _wi_slot()
    return [
        *("  s_t energy%d%s;" % (order, _wi_extent()) for order in range(3)),
        *_work_item_loop_lines(source_builder, "  "),
        *line,
        *("    energy%d%s = %s;" % (order, slot, value) for order, value in enumerate(coefficients)),
        "  }",
        "  for (int step = 0; step < nsteps; ++step) {",
        "    const s_t alpha = steps[step];",
        *_work_item_loop_lines(source_builder, "    "),
        "      value[step * value_stride + %s] += energy0%s + alpha * (energy1%s + alpha * energy2%s);"
        % (work_item, slot, slot, slot),
        "    }",
        "  }",
    ]


def _quadratic_coefficients_lines(line, coefficients, work_item, source_builder):
    """The walk adds up the coefficients, and leaves the energies of the steps itself (`macro_walk.cuh`)."""
    return [
        *_work_item_loop_lines(source_builder, "  "),
        *line,
        *("    value[%d * value_stride + %s] += %s;" % (order, work_item, value) for order, value in enumerate(coefficients)),
        "  }",
    ]


_QUADRATIC_BY_DEVICE = {False: _quadratic_at_the_steps_lines, True: _quadratic_coefficients_lines}

#: What a form does with the modes, by whether it writes per shape.
_AFFINE_MODE_BODY = {True: _affine_mode_element_vector_lines, False: _affine_mode_objective_lines}


def _affine_mode_block_function(form, dim, plan, source_builder):
    """The exact affine kernel: `plans.affine_modes`, in one loop over the lanes.

    Same arguments as the quadrature kernel of the form without what belongs to
    the rule: no stride between points, no reference tables, no weights.
    """
    components = plan.flux.n_field_components
    n_nodes = len(plan.element.nodes)
    work_item = _work_item_index(source_builder)
    fields = tuple(
        role
        for role, read in (
            ("u", form_reads_current(form, default=True)),
            ("h", _weak_form_reads_direction(form)),
        )
        if read
    )
    params = list(_count_params())
    params.extend(
        "const s_t *const RSTR %s" % stream
        for array_input in _packed_affine_geometry_inputs(dim, plan.metric_scale)
        for stream in _soa_array_stream_names(array_input)
    )
    params.extend(_form_material_parameter_declarations(form))
    params.extend("const s_t *const RSTR %s_streams[NS * %d]" % (role, components) for role in fields)
    params.extend(_objective_step_parameters(form))
    params.extend(_BLOCK_OUTPUT_PARAMETER[form_accumulation(form)](components))
    lines = _sfem_soa_block_signature_lines(plan.block_name, params, source_builder, expanded=True)
    lines.append('  static_assert(NS == %d, "NS does not match the element");' % n_nodes)
    lines.extend(
        _AFFINE_MODE_BODY[writes_per_shape(form)](
            plan, lambda role: "%s_streams" % role, dim, work_item, source_builder
        )
    )
    lines.append("}")
    return lines


def _sfem_soa_pointwise_block_function(
    form,
    prefix,
    dim,
    n_nodes,
    array_inputs,
    quadrature_rule,
    shared,
    constant_p1_gradient_expansion=True,
):
    """Emit the block kernel for a form whose contraction is already done.

    Takes the same arguments as its deferred-flux counterpart and ignores the
    ones it does not need, so the two can be selected from a table instead of
    branched on.  That interchangeability is what "no distinction below the
    form layer" means concretely for this emitter.
    """
    n_field_components = form_n_field_components(form, dim)
    """The per-point kernel: a form with no lowered weak form.

  Takes one quadrature index and one weight, gathers every input into a local
  array, and evaluates the expression graph.  Stream arrays and an omitted
  reference basis are weak-form-only, so neither appears here.
  """
    source_builder = shared.source_builder
    work_item = shared.work_item

    params = list(_count_params()) + ["const int q"]
    params.extend(_sfem_soa_element_stream_params(shared))
    params.extend(
        _sfem_soa_reference_basis_params(
            dim, shared, omit_reference_basis_inputs=False
        )
    )
    params.append("const s_t qw")
    params.extend(_form_material_parameter_declarations(form))
    if shared.uses_current:
        params.extend(
            "const s_t *const RSTR %s" % name
            for name in _field_stream_names("u", n_field_components, n_nodes)
        )
    if shared.uses_direction:
        params.extend(
            "const s_t *const RSTR %s" % name
            for name in _field_stream_names("h", n_field_components, n_nodes)
        )
    params.extend(
        "s_t *const RSTR %s" % name
        for name in _output_stream_names(form, n_field_components, n_nodes)
    )

    lines = _sfem_soa_block_signature_lines(shared.name, params, source_builder)
    lines.append(
        '  static_assert(NS == %d, \"NS does not match generated expression\");'
        % n_nodes
    )
    if shared.use_tensor_product_reference:
        lines.extend(
            [
                kernel_constant("NQ1", "%d" % quadrature_rule.tensor_product_n_qp_1d, indent="  "),
                kernel_constant("NS1", "%d" % quadrature_rule.tensor_product_n_shape_1d, indent="  "),
            ]
        )
        lines.extend(tensor_product_q_index_lines(quadrature_rule.dim, "  "))

    lines.extend(_work_item_loop_lines(source_builder, "  "))
    lines.append("    s_t u[NS * %d];" % dim)
    for array_input in array_inputs:
        if array_input.is_reference_qp_shape:
            array_decl = "%s %s[NS * %d];" % (
                array_input.scalar_type,
                array_input.name,
                array_input.components,
            )
        else:
            array_decl = "%s %s[%d];" % (
                array_input.scalar_type,
                array_input.name,
                array_input.local_size,
            )
        lines.append("    %s" % array_decl)
    if form.has_direction:
        lines.append("    s_t du[NS * %d];" % dim)

    for array_input in shared.element_inputs:
        for i, stream in enumerate(_soa_array_stream_names(array_input)):
            lines.append("    %s[%d] = %s[%s];" % (array_input.name, i, stream, work_item))

    if shared.use_tensor_product_reference:
        _append_tensor_product_reference_gradient_lines(
            lines,
            shared.reference_inputs[0].name,
            quadrature_rule,
        )
    elif shared.use_reference_gradient_vectors:
        array_input = shared.reference_inputs[0]
        for shape in range(array_input.n_shape):
            for component in range(array_input.components):
                local_idx = shape * array_input.components + component
                lines.append(
                    "    %s[%d] = %s[q * NS + %d];"
                    % (
                        array_input.name,
                        local_idx,
                        _sfem_reference_gradient_vector_name(component),
                        shape,
                    )
                )
    else:
        for array_input in shared.reference_inputs:
            source = _sfem_soa_reference_param_name(array_input)
            for shape in range(array_input.n_shape):
                for component in range(array_input.components):
                    local_idx = shape * array_input.components + component
                    lines.append(
                        "    %s[%d] = %s[(q * NS + %d) * %d + %d];"
                        % (
                            array_input.name,
                            local_idx,
                            source,
                            shape,
                            array_input.components,
                            component,
                        )
                    )

    for node in range(n_nodes):
        for d in range(dim):
            idx = node * dim + d
            component = _component_name(d)
            lines.append("    u[%d] = u%s%d[%s];" % (idx, component, node, work_item))
            if form.has_direction:
                lines.append("    du[%d] = h%s%d[%s];" % (idx, component, node, work_item))

    output_count = len(form.expression_graph.evaluation_plan.outputs)
    lines.append("    s_t element_vector[%d];" % max(1, output_count))
    _append_sfem_soa_statement_lines(lines, form.expression_graph, "element_vector")
    _append_sfem_soa_output_lines(lines, form, dim, n_nodes, work_item)
    lines.extend(["  }", "}"])
    # The signature is a tree; the body is not yet.  Splitting the
    # finished list at its opening brace is deliberately the least
    # invasive way to get this kernel onto the IR spine: the body
    # keeps building exactly as before and is carried verbatim.
    opening = lines.index(") {")
    return _print_energy_kernel(
        FunctionDefNode(
            shared.name,
            params=tuple(params),
            body=(
                RawLinesNode(
                    tuple(lines[opening + 1 : -1]),
                    reason="_sfem_soa_block_function body: not yet IR",
                ),
            ),
            qualifier="static %s" % _inline_qualifier(source_builder),
            template_params=_block_template_params(False, _width_factors()),
        )
    )

#: Which block emitter serves which contraction.  A table because the choice
#: is a property of the form and not a decision emission makes; the two
#: functions take the same arguments so either can be selected.
_BLOCK_FUNCTION_BY_CONTRACTION = {
    FormContraction.DEFERRED_FLUX: _sfem_soa_weak_form_block_function,
    FormContraction.POINTWISE: _sfem_soa_pointwise_block_function,
}



def _constant_p1_specialized_local(local_prefix, quadrature_rule):
    specialized_prefix = _constant_p1_specialized_local_prefix(
        local_prefix,
        quadrature_rule,
    )
    if specialized_prefix is not None:
        return specialized_prefix, quadrature_rule

    if not str(local_prefix).endswith("_simplex"):
        return None

    element_type = {2: "TRI3", 3: "TET4"}.get(int(getattr(quadrature_rule, "dim", 0)))
    if element_type is None:
        return None

    p1_specialization = sfem_soa_element_specialization(element_type)
    p1_prefix = _constant_p1_specialized_local_prefix(
        local_prefix,
        p1_specialization.quadrature_rule,
    )
    if p1_prefix is None:
        return None
    return p1_prefix, p1_specialization.quadrature_rule


def _constant_p1_specialized_local_prefix(local_prefix, quadrature_rule):
    if constant_p1_simplex_reference_gradients(quadrature_rule) is None:
        return None
    element_type = str(getattr(quadrature_rule, "element_type", "")).lower()
    if element_type not in ("tri3", "tet4"):
        return None
    return "%s_%s" % (local_prefix, element_type)


#: The two tails a tensor-product weak-form body can have.  Both take the same
#: arguments because they are two implementations of one step -- what this body
#: does with its integrand -- and which applies is
#: `plans.form_emission.form_accumulation`.  They were an early return in the
#: middle of the emitter, which is the same choice made where it cannot be
#: named.
def _tensor_weak_scalar_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, out_streams, closing, step_gradient=None,
):
    """A 0-form: weight the density and add it in.  Nothing to contract."""
    _append_weak_objective_accumulation(
        lines, form, weak_form, substitutions, work_item, geometry_value, closing,
        step_gradient=step_gradient,
    )


def _tensor_weak_per_shape_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, out_streams, closing, step_gradient=None,
):
    """A 1- or 2-form: form the loperand, then sum-factorise it onto the tests."""
    material = _weak_form_material_expression(
        weak_form,
        form.name,
        substitutions,
        tuple(
            sp.symbols("trial_grad[%d]" % i)
            for i in range(weak_form.n_field_components * dim)
        ),
    )
    _append_transformed_loperand_lines(
        lines,
        material,
        dim,
        "weak_mat_tmp",
        geometry_value,
        scalar_temporaries=True,
        destination=lambda index: "loperand%d[%s] =" % (index, work_item),
        indent="      ",
    )
    lines.extend(["    }", "  }"])
    for row in range(n_field_components):
        lines.append(
            "  %s%s(%sshape_1d, grad_1d, &loperand_q[%s], %s, %d);"
            % (
                _micro_kernel("tensor_test"),
                _micro_kernel_template(dim, n_field_components),
                _micro_kernel_count(),
                c_product(row, "NQ", dim, *_width_factors()),
                out_streams,
                row,
            )
        )


def _quadrature_output_expressions(weak_form, substitutions):
    """{name: components} of the tensors the material publishes: stresses, as its 1-form is."""
    return {
        name: stress_from_rest(
            [sp.sympify(component).xreplace(substitutions) for component in components],
            substitutions.values(),
        )
        for name, components in weak_form.quadrature_outputs
    }


def _append_quadrature_output_lines(lines, form, weak_form, substitutions, work_item, closing, n_points="NQ"):
    """Evaluate the declared tensors at this point and write them in place.

    Every element-type body ends here the same way: the deformation gradient of
    the point is in `gu`, the output streams are at the point
    (`quadrature_fields.point_base_lines`), and each component is one store.
    """
    outputs = _quadrature_output_expressions(weak_form, substitutions)
    expressions = []
    targets = []
    for stream in quadrature_fields.written_streams(quadrature_fields.quadrature_field_streams(form)):
        for component, expression in enumerate(outputs[stream.name]):
            expressions.append(expression)
            targets.append("%s =" % quadrature_fields.store_target(stream, component, work_item, n_points))
    _append_cse_array_assignments(lines, expressions, targets, "qp_out_tmp")
    lines.extend(closing)


def _tensor_weak_per_point_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, out_streams, closing, step_gradient=None,
):
    """A quadrature output: evaluate at the point, store, nothing to contract."""
    _append_quadrature_output_lines(lines, form, weak_form, substitutions, work_item, closing)


_TENSOR_WEAK_TAIL = {
    FormAccumulation.SCALAR: _tensor_weak_scalar_tail,
    FormAccumulation.PER_SHAPE: _tensor_weak_per_shape_tail,
    FormAccumulation.PER_POINT: _tensor_weak_per_point_tail,
}


def _append_sfem_soa_tensor_weak_form_lines(
    lines,
    form,
    prefix,
    dim,
    source_builder=None,
):
    n_field_components = form_n_field_components(form, dim)
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    work_item = _work_item_index(source_builder)
    weak_form = form.weak_form
    uses_current = form_reads_current(form, default=True)
    uses_direction = _weak_form_reads_direction(form)
    gradient_name = _weak_gradient_name(form)
    u_streams = "u_streams"
    h_streams = "h_streams"
    out_streams = "out_streams"
    block_extent = c_product("NQ", dim * dim, *_width_factors())

    if uses_current:
        lines.append("  s_t gu_ref_q[%s];" % block_extent)
    if uses_direction:
        lines.append("  s_t grad_h_ref_q[%s];" % block_extent)
    lines.extend(
        "  s_t %s[%s];" % (name, block_extent)
        for name in _POINT_BUFFERS[form_accumulation(form)]
    )

    for row in range(n_field_components):
        output_offset = c_product(row, "NQ", dim, *_width_factors())
        gradient = _micro_kernel("tensor_gradient")
        template = _micro_kernel_template(dim, n_field_components)
        count = _micro_kernel_count()
        if uses_current:
            lines.append(
                "  %s%s(%sshape_1d, grad_1d, %s, %d, &gu_ref_q[%s]);"
                % (gradient, template, count, u_streams, row, output_offset)
            )
        if uses_direction:
            lines.append(
                "  %s%s(%sshape_1d, grad_1d, %s, %d, &grad_h_ref_q[%s]);"
                % (gradient, template, count, h_streams, row, output_offset)
            )

    lines.append("  for (int q = 0; q < NQ; ++q) {")
    # The lattice coordinates serve only the weight: the point's tables are
    # reached through `q` itself.  A body that does not integrate takes neither.
    for _integrated in [candidate for candidate in (form,) if form_is_integrated(candidate)]:
        lines.extend(tensor_product_q_index_lines(dim, "    "))
        lines.append(
            "    const s_t qw = %s;"
            % tensor_product_quadrature_weight_expr(dim)
        )
    if uses_current:
        lines.extend(
            _reference_gradient_offset_lines("gu_ref", n_field_components, dim, "    ")
        )
    if uses_direction:
        lines.extend(
            _reference_gradient_offset_lines(
                "grad_h_ref", n_field_components, dim, "    "
            )
        )
    for _written in [candidate for candidate in (form,) if writes_per_shape(candidate)]:
        lines.extend(
            _reference_gradient_offset_lines(
                "loperand", n_field_components, dim, "    ", pointer="s_t *const RSTR"
            )
        )
    # The geometry stream is indexed by quadrature point and lane, and only the
    # lane part varies inside the loop, so the point's base is named once here.
    for component in range(dim * dim):
        lines.append(
            "    const s_t *const RSTR adj_q%d = adj%d + q * geometry_stride;"
            % (component, component)
        )
    lines.append("    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;")
    point_streams = quadrature_fields.quadrature_field_streams(form)
    lines.extend(quadrature_fields.point_base_lines(point_streams, "    "))
    step_loop = _objective_step_loop(
        form,
        weak_form,
        dim,
        False,
        work_item,
        source_builder,
        # The density is scaled by the measure, so the second work-item loop
        # reads the determinant again rather than carrying it across -- and
        # the integration-point fields it names.
        ["const s_t %s = det_q0[%s];"
         % (_work_item_name(source_builder, "det", 0), work_item)]
        + quadrature_fields.load_lines(point_streams, "", work_item),
        "    ",
    )
    if step_loop is not None:
        lines.extend(step_loop.buffer_lines())
    lines.extend(_work_item_loop_lines(source_builder, "    "))
    for component in range(dim * dim):
        lines.append(
            "      const s_t %s = adj_q%d[%s];"
            % (
                _work_item_name(source_builder, "adj", component),
                component,
                work_item,
            )
        )
    lines.append(
        "      const s_t %s = det_q0[%s];"
        % (_work_item_name(source_builder, "det", 0), work_item)
    )
    # With steps, this loop only maps the two gradients and the step loop,
    # which evaluates the density, reads the integration-point fields.
    for _unstepped in [candidate for candidate in (step_loop,) if candidate is None]:
        lines.extend(quadrature_fields.load_lines(point_streams, "      ", work_item))
    def geometry_value(name, component):
        return _work_item_name(source_builder, name, component)

    # Where the two mapped gradients land: scalars in this loop for the plain
    # objective, lane-indexed buffers for the stepped one, which reads them back
    # in the loop the alphas open.
    base_target = (
        (lambda index: "%s[%d]" % (gradient_name, index))
        if step_loop is None
        else step_loop.base
    )
    direction_target = (
        (lambda index: "trial_grad[%d]" % index)
        if step_loop is None
        else step_loop.direction
    )
    if step_loop is None:
        if uses_current:
            lines.append(
                "      s_t %s[%d];" % (gradient_name, weak_form.n_field_components * dim)
            )
        if uses_direction:
            lines.append(
                "      s_t trial_grad[%d];" % (weak_form.n_field_components * dim)
            )

    lines.append(
        "      const s_t idet = s_t(1) / %s;"
        % geometry_value("det", 0)
    )
    for row in range(weak_form.n_field_components):
        for col in range(dim):
            if uses_current:
                terms = [
                    "gu_ref%d[%s] * %s"
                    % (
                        row * dim + k,
                        work_item,
                        geometry_value("adj", k * dim + col),
                    )
                    for k in range(dim)
                ]
                lines.append(
                    "      %s = (%s) * idet;"
                    % (base_target(row * dim + col), " + ".join(terms))
                )
            if uses_direction:
                terms = [
                    "grad_h_ref%d[%s] * %s"
                    % (
                        row * dim + k,
                        work_item,
                        geometry_value("adj", k * dim + col),
                    )
                    for k in range(dim)
                ]
                lines.append(
                    "      %s = (%s) * idet;"
                    % (direction_target(row * dim + col), " + ".join(terms))
                )

    deformation_gradient_substitutions = _weak_form_deformation_gradient_substitutions(
        weak_form,
        "gu",
    )
    _TENSOR_WEAK_TAIL[form_accumulation(form)](
        lines,
        form,
        weak_form,
        deformation_gradient_substitutions,
        dim,
        n_field_components,
        work_item,
        geometry_value,
        out_streams,
        # The stepped tail closes the work-item loop itself, before the alphas:
        # what is left here is the quadrature loop.
        ["  }"] if step_loop is not None else ["    }", "  }"],
        step_gradient=step_loop,
    )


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


def _constant_reference_gradient_expr(reference_gradients, shape, component):
    return sp.sympify(reference_gradients[int(shape)][int(component)])


def _constant_p1_field_gradient_expr(reference_gradients, dim, field_value, component):
    terms = []
    for shape in range(dim + 1):
        factor = _constant_reference_gradient_expr(reference_gradients, shape, component)
        if factor == 0:
            continue
        terms.append(_scaled_cpp_term(factor, field_value(shape)))
    return _sum_cpp_terms(terms)


#: Which field the metric contraction reads, when it reads one.
_METRIC_CONTRACTED_FIELD = {True: "h", False: "u"}

#: What the plan's degrees of freedom are bound to.  A stepped objective
#: evaluates at `x + alpha * h`, so its are named inside the step loop rather
#: than read from one field's stream; every other form contracts a single field
#: and reads it directly.
_METRIC_DOF_NAMES = {
    True: lambda dim, stream, form: [
        "u_step%d" % shape for shape in range(dim + 1)
    ],
    False: lambda dim, stream, form: [
        stream(
            _METRIC_CONTRACTED_FIELD[
                form_reads_direction(form, default=form.has_direction)
            ],
            shape,
        )
        for shape in range(dim + 1)
    ],
}


def _metric_plan_bindings(form, dim, source_builder):
    """The plan's abstract `fff` and `u` bound to what this ABI calls them."""
    n_field_components = form_n_field_components(form, dim)
    work_item = _work_item_index(source_builder)

    def stream(field, shape):
        return "%s_streams[%s][%s]" % (
            field,
            c_product(shape, n_field_components),
            work_item,
        )

    bindings = {}
    for index, symbol in enumerate(metric_symbols(dim)):
        bindings[symbol] = sp.Symbol(
            _work_item_name(source_builder, "geom_metric", index)
        )
    names = _METRIC_DOF_NAMES[publishes_objective_steps(form)](dim, stream, form)
    for shape, symbol in enumerate(dof_symbols(dim)):
        bindings[symbol] = sp.Symbol(names[shape])
    return bindings, n_field_components, work_item, stream


def _metric_scatter_lines(dim, metric, plan, bindings, n_field_components,
                          work_item, value_index, indent):
    """A 1- or 2-form: one contribution per shape, scattered."""
    output_streams = "out_streams"
    return [
        "%s%s[%s][%s] += %s;"
        % (
            indent,
            output_streams,
            c_product(shape, n_field_components),
            work_item,
            _sfem_ccode((metric.scale * expression).xreplace(bindings)),
        )
        for shape, expression in enumerate(plan.outputs)
    ]


def _metric_value_lines(dim, metric, plan, bindings, n_field_components,
                        work_item, value_index, indent):
    """A 0-form: half the gradient contracted with its own flux, per element.

    `plan.outputs` after the first are the flux entries -- the first is minus
    their sum -- so the energy is half the gradient dotted with them, reusing
    the same temporaries.
    """
    dofs = dof_symbols(dim)
    gradient = [dofs[d + 1] - dofs[0] for d in range(dim)]
    energy = sp.Rational(1, 2) * metric.scale * sum(
        gradient[d] * plan.outputs[d + 1] for d in range(dim)
    )
    return [
        "%svalue[%s] += %s;"
        % (indent, value_index, _sfem_ccode(energy.xreplace(bindings)))
    ]


#: Which body a metric-carried form emits, by whether it scatters per shape.
#: A table rather than a test, so the choice reads as the form algebra's.
_METRIC_BODY_BY_WRITES_PER_SHAPE = {
    True: _metric_scatter_lines,
    False: _metric_value_lines,
}


def _append_constant_p1_metric_weak_form_lines(
    lines,
    form,
    dim,
    metric,
    source_builder,
):
    """The P1 simplex contraction carried through a cached metric.

    `grad(v) . flux` factors as `B^T (scale * FFF) B`, and the element
    contribution is the plan in `plans.affine_element_kernel` -- the same one
    the residual path spells, so both formulations emit the same arithmetic for
    the same operator rather than each deriving it.

    The saving is the geometry: six symmetric components where the adjugate
    form reads nine and a determinant.
    """
    plan = p1_simplex_metric_apply_plan(dim)
    steps = publishes_objective_steps(form)
    bindings, n_field_components, work_item, stream = _metric_plan_bindings(
        form, dim, source_builder
    )
    # Nothing this body computes is independent of the step -- the metric read
    # is, and it is a load -- so the alphas go outside the work-item loop rather
    # than inside it, which is where a SIMD lane has to stay innermost to
    # vectorise.  `ObjectiveStepLoop` says the same thing where there is a
    # gradient to hoist between the two loops.
    value_index = work_item
    loop_indent = "    "
    if steps:
        lines.append("    for (int step = 0; step < nsteps; ++step) {")
        lines.append("      const s_t alpha = steps[step];")
        value_index = "step * value_stride + %s" % work_item
        loop_indent = "      "
    indent = loop_indent + "  "
    lines.extend(_work_item_loop_lines(source_builder, loop_indent))
    # A constant-P1 simplex has one quadrature point, so the offset is just the
    # work item: `q` is zero and the stride term vanishes.
    lines.append(
        "%sconst ptrdiff_t goff = %s;" % (indent, work_item)
    )
    for index in range(metric.metric_components):
        lines.append(
            "%sconst s_t %s = geom_metric%d[goff];"
            % (indent, _work_item_name(source_builder, "geom_metric", index), index)
        )
    lines.extend(
        "%sconst s_t u_step%d = %s + alpha * %s;"
        % (indent, shape, stream("u", shape), stream("h", shape))
        for shape in range(dim + 1)
        if steps
    )
    for symbol, expression in plan.temporaries:
        lines.append(
            "%sconst s_t %s = %s;"
            % (indent, symbol, _sfem_ccode(expression.xreplace(bindings)))
        )
    lines.extend(
        _METRIC_BODY_BY_WRITES_PER_SHAPE[writes_per_shape(form)](
            dim, metric, plan, bindings, n_field_components,
            work_item, value_index, indent,
        )
    )
    lines.append("%s}" % loop_indent)
    if steps:
        lines.append("    }")


#: The two tails A constant-P1 specialized body can have.  Both take the same arguments
#: because they are two implementations of one step -- what this body does
#: with its integrand -- and which applies is
#: `plans.form_emission.form_accumulation`.
def _constant_p1_weak_scalar_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, reference_gradients, closing, places,
    step_gradient=None,
):
    """A 0-form: weight the density and add it in."""
    _append_weak_objective_accumulation(
        lines, form, weak_form, substitutions, work_item, geometry_value, closing,
        step_gradient=step_gradient,
    )


def _constant_p1_weak_per_shape_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, reference_gradients, closing, places,
    step_gradient=None,
):
    """A 1- or 2-form: form the loperand and contract it onto the tests."""
    material = _weak_form_material_expression(
        weak_form,
        form.name,
        substitutions,
        tuple(
            sp.symbols("trial_grad%d" % i)
            for i in range(weak_form.n_field_components * dim)
        ),
    )
    _append_transformed_loperand_lines(
        lines,
        material,
        dim,
        "weak_mat_tmp",
        geometry_value,
        scalar_temporaries=True,
    )
    for shape in range(dim + 1):
        for row in range(n_field_components):
            terms = []
            for col in range(dim):
                factor = _constant_reference_gradient_expr(reference_gradients, shape, col)
                if factor == 0:
                    continue
                terms.append(_scaled_cpp_term(factor, "loperand%d" % (row * dim + col)))
            if terms:
                lines.append(
                    "      %s %s %s;"
                    % (
                        places.output(c_sum(c_product(shape, n_field_components), row)),
                        places.assignment,
                        _sum_cpp_terms(terms),
                    )
                )
    lines.extend(["      }", "    }"])


def _constant_p1_weak_per_point_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, reference_gradients, closing, places,
    step_gradient=None,
):
    """A quadrature output at the element's one point: evaluate, store."""
    _append_quadrature_output_lines(
        lines, form, weak_form, substitutions, work_item, closing, quadrature_fields.SINGLE_POINT
    )


_CONSTANT_P1_WEAK_TAIL = {
    FormAccumulation.SCALAR: _constant_p1_weak_scalar_tail,
    FormAccumulation.PER_SHAPE: _constant_p1_weak_per_shape_tail,
    FormAccumulation.PER_POINT: _constant_p1_weak_per_point_tail,
}


@dataclass(frozen=True)
class _ClosedFormPlaces:
    """Where a lane of a closed-form body finds its element and leaves its results."""

    #: A field's value at a node, by the field, the component and the shape function.
    field_value: object
    #: What opens a lane: the adjugate and the determinant, by the names the body uses.
    element_lines: tuple
    #: Where an output stream's contribution goes, by the stream.
    output: object
    #: How it goes there.
    assignment: str
    #: What is added to a stream of integration-point fields to reach the first lane's element.
    first_element: str = ""


def _block_places(form, dim, source_builder):
    """A block's: the streams it is handed, one entry per lane."""
    n_field_components = form_n_field_components(form, dim)
    work_item = _work_item_index(source_builder)
    return _ClosedFormPlaces(
        field_value=lambda field, row, shape: "%s_streams[%s][%s]"
        % (field, c_sum(c_product(shape, n_field_components), row), work_item),
        element_lines=(
            "const ptrdiff_t goff = %s;" % work_item,
            *(
                "const s_t %s = adj%d[goff];" % (_work_item_name(source_builder, "adj", component), component)
                for component in range(dim * dim)
            ),
            "const s_t %s = det0[goff];" % _work_item_name(source_builder, "det", 0),
        ),
        output=lambda stream: "out_streams[%s][%s]" % (stream, work_item),
        assignment=output_assignment(form),
    )


def _pack_places(dim, source_builder):
    """A merged pack loop's: the pack's own nodes, and one row of outputs per stream."""
    entries = [*("adj%d" % component for component in range(dim * dim)), "det0"]
    return _ClosedFormPlaces(
        field_value=lambda field, row, shape: "pack_%s%d[node%d]" % (field, row, shape),
        element_lines=(
            *("const ptrdiff_t node%d = nodes%d%s;" % (shape, shape, _wi_slot()) for shape in range(dim + 1)),
            *("geom_t jacobian_%s;" % entry for entry in entries),
            "smesh::%s(%s);"
            % (
                SIMPLEX_JACOBIAN[dim],
                ", ".join(
                    [
                        "pack_%s[node%d]" % (_component_name(row), shape)
                        for row in range(dim)
                        for shape in range(dim + 1)
                    ]
                    + ["&jacobian_%s" % entry for entry in entries]
                ),
            ),
            *(
                "const s_t %s = jacobian_%s;"
                % (_work_item_name(source_builder, entry[:3], int(entry[3:])), entry)
                for entry in entries
            ),
        ),
        output=lambda stream: "bout_data[%s]%s" % (stream, _wi_slot()),
        assignment="=",
        first_element=" + evb",
    )


def _append_constant_p1_sfem_soa_weak_form_lines(
    lines,
    form,
    dim,
    reference_gradients,
    source_builder,
    quadrature_weight,
    places=None,
):
    places = places or _block_places(form, dim, source_builder)
    n_field_components = form_n_field_components(form, dim)
    work_item = _work_item_index(source_builder)
    weak_form = form.weak_form
    uses_current = form_reads_current(form, default=True)
    uses_direction = _weak_form_reads_direction(form)
    gradient_name = _weak_gradient_name(form)

    def geometry_value(name, component):
        return _work_item_name(source_builder, name, component)

    deformation_gradient_substitutions = _weak_form_deformation_gradient_substitutions(
        weak_form,
        "gu",
        scalar_temporaries=True,
    )

    # Only reached for a constant-P1 simplex: the caller gates on
    # `constant_p1_simplex_reference_gradients`, so NQ is one and this
    # loop has a single trip.  No strategy test is wanted here -- a
    # higher-order simplex never arrives, so a branch would describe a
    # case that cannot happen.
    point_streams = quadrature_fields.quadrature_field_streams(form)
    step_loop = _objective_step_loop(
        form,
        weak_form,
        dim,
        True,
        work_item,
        source_builder,
        # The density is scaled by the measure, so the second work-item loop
        # reads the determinant again rather than carrying it across.
        [
            "const ptrdiff_t goff = %s;" % work_item,
            "const s_t %s = det0[goff];" % geometry_value("det", 0),
        ]
        + quadrature_fields.load_lines(point_streams, "", work_item, quadrature_fields.SINGLE_POINT),
        "      ",
    )
    # No quadrature point, and so no name for one.  The rule of a lowest-order
    # simplex has a single point whose weight is a constant of the element, so
    # the weight is folded here rather than read from a table, and with `q`
    # gone the geometry offset below is the work item alone.  This is what the
    # architecture's "no per-point data" means below the loop that used to be
    # here: removing the loop and keeping the table it indexed leaves the cost
    # exactly where it was.
    #
    # Folded as an exact rational, so the emitted constant is the same double
    # the table held and the kernel's answer is bit-identical.
    lines.append("    {")
    # A body that does not integrate, a quadrature output, takes no weight.
    lines.extend(
        "      const s_t qw = %s;" % _sfem_ccode(sp.nsimplify(quadrature_weight))
        for _integrated in [candidate for candidate in (form,) if form_is_integrated(candidate)]
    )
    lines.extend(
        quadrature_fields.point_base_lines(
            point_streams, "      ", quadrature_fields.SINGLE_POINT, first_element=places.first_element
        )
    )
    if step_loop is not None:
        lines.extend(step_loop.buffer_lines())
    lines.extend(_work_item_loop_lines(source_builder, "      "))
    lines.extend("      %s" % line for line in places.element_lines)
    # With steps, this loop only maps the two gradients and the step loop,
    # which evaluates the density, reads the integration-point fields.
    for _unstepped in [candidate for candidate in (step_loop,) if candidate is None]:
        lines.extend(
            quadrature_fields.load_lines(point_streams, "      ", work_item, quadrature_fields.SINGLE_POINT)
        )
    for row in range(n_field_components):
        for col in range(dim):
            idx = row * dim + col
            if uses_current:
                lines.append(
                    "      const s_t gu_ref%d = %s;"
                    % (
                        idx,
                        _constant_p1_field_gradient_expr(
                            reference_gradients,
                            dim,
                            lambda shape, row=row: places.field_value("u", row, shape),
                            col,
                        ),
                    )
                )
            if uses_direction:
                lines.append(
                    "      const s_t grad_h_ref%d = %s;"
                    % (
                        idx,
                        _constant_p1_field_gradient_expr(
                            reference_gradients,
                            dim,
                            lambda shape, row=row: places.field_value("h", row, shape),
                            col,
                        ),
                    )
                )
    base_target = (
        (lambda index: "const s_t %s%d" % (gradient_name, index))
        if step_loop is None
        else step_loop.base
    )
    direction_target = (
        (lambda index: "const s_t trial_grad%d" % index)
        if step_loop is None
        else step_loop.direction
    )
    lines.append(
        "      const s_t idet = s_t(1) / %s;"
        % geometry_value("det", 0)
    )
    for row in range(weak_form.n_field_components):
        for col in range(dim):
            if uses_current:
                terms = [
                    "gu_ref%d * %s"
                    % (
                        row * dim + k,
                        geometry_value("adj", k * dim + col),
                    )
                    for k in range(dim)
                ]
                lines.append(
                    "      %s = (%s) * idet;"
                    % (base_target(row * dim + col), " + ".join(terms))
                )
            if uses_direction:
                terms = [
                    "grad_h_ref%d * %s"
                    % (
                        row * dim + k,
                        geometry_value("adj", k * dim + col),
                    )
                    for k in range(dim)
                ]
                lines.append(
                    "      %s = (%s) * idet;"
                    % (direction_target(row * dim + col), " + ".join(terms))
                )

    _CONSTANT_P1_WEAK_TAIL[form_accumulation(form)](
        lines,
        form,
        weak_form,
        deformation_gradient_substitutions,
        dim,
        n_field_components,
        work_item,
        geometry_value,
        reference_gradients,
        ["    }"] if step_loop is not None else ["      }", "    }"],
        places,
        step_gradient=step_loop,
    )


#: The two tails A simplex weak-form body can have.  Both take the same arguments
#: because they are two implementations of one step -- what this body does
#: with its integrand -- and which applies is
#: `plans.form_emission.form_accumulation`.
def _simplex_weak_scalar_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, reference_gradient, source_builder, closing,
    step_gradient=None,
):
    """A 0-form: weight the density and add it in."""
    _append_weak_objective_accumulation(
        lines, form, weak_form, substitutions, work_item, geometry_value, closing,
        step_gradient=step_gradient,
    )


def _simplex_weak_per_shape_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, reference_gradient, source_builder, closing,
    step_gradient=None,
):
    """A 1- or 2-form: form the loperand and contract it onto the tests."""
    material = _weak_form_material_expression(
        weak_form,
        form.name,
        substitutions,
        tuple(
            sp.symbols("trial_grad%d" % i)
            for i in range(weak_form.n_field_components * dim)
        ),
    )

    # Straight into the per-lane buffers.  This used to take delivery in
    # `const s_t loperandN` and copy each one out a line later, which is the
    # shape ISSUES.md item 5 quotes: a name that exists to be spelled again.
    # The `destination` hook is what the other caller already uses for this.
    _append_transformed_loperand_lines(
        lines,
        material,
        dim,
        "weak_mat_tmp",
        geometry_value,
        scalar_temporaries=True,
        destination=lambda index: "loperand%d_values%s =" % (index, _wi_slot()),
        indent="      ",
    )
    lines.append("      }")
    op = output_assignment(form)
    output_streams = "out_streams"
    lines.append("      for (int shape = 0; shape < NS; ++shape) {")
    # The contraction's other half, hoisted for the same reason as the
    # accumulation above it: the reference gradient and the output stream's
    # base address are the same in every lane, and one lane loop does the
    # stores that were taking one region each.
    for col in range(dim):
        lines.append(
            "        const s_t tref%d = %s;" % (col, reference_gradient(col))
        )
    for row in range(n_field_components):
        lines.append(
            "        s_t *const RSTR out_shape%d = %s[%s];"
            % (
                row,
                output_streams,
                c_sum(c_product("shape", n_field_components), row),
            )
        )
    lines.extend(_work_item_loop_lines(source_builder, "        "))
    for row in range(n_field_components):
        terms = [
            "loperand%d_values%s * tref%d" % (row * dim + col, _wi_slot(), col)
            for col in range(dim)
        ]
        lines.append(
            "          out_shape%d[%s] %s %s;"
            % (row, work_item, op, " + ".join(terms))
        )
    lines.append("        }")
    lines.extend(["      }", "    }"])


def _simplex_weak_per_point_tail(
    lines, form, weak_form, substitutions, dim, n_field_components,
    work_item, geometry_value, reference_gradient, source_builder, closing,
    step_gradient=None,
):
    """A quadrature output: evaluate at the point, store, nothing to contract."""
    _append_quadrature_output_lines(lines, form, weak_form, substitutions, work_item, closing)


_SIMPLEX_WEAK_TAIL = {
    FormAccumulation.SCALAR: _simplex_weak_scalar_tail,
    FormAccumulation.PER_SHAPE: _simplex_weak_per_shape_tail,
    FormAccumulation.PER_POINT: _simplex_weak_per_point_tail,
}


def _append_sfem_soa_weak_form_lines(
    lines,
    form,
    prefix,
    dim,
    n_nodes,
    reference_inputs,
    use_tensor_product_reference,
    quadrature_rule,
    source_builder=None,
    constant_p1_gradient_expansion=False,
    metric=None,
):
    # A metric-carrying kernel reads no reference data, so the checks below --
    # which say a weak form takes exactly one `grad_ref` -- describe the general
    # kernel rather than this one, and it is answered before them.
    if constant_p1_gradient_expansion and metric is not None:
        _append_constant_p1_metric_weak_form_lines(
            lines, form, dim, metric, source_builder,
        )
        return

    n_field_components = form_n_field_components(form, dim)
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    work_item = _work_item_index(source_builder)
    weak_form = form.weak_form
    uses_current = form_reads_current(form, default=True)
    uses_direction = _weak_form_reads_direction(form)
    gradient_name = _weak_gradient_name(form)
    if weak_form.dim != dim:
        raise ValueError("weak form dim does not match SoA kernel dim")
    if form.name not in ("objective", "gradient", "apply") + POINTWISE_OUTPUT_KERNELS:
        raise ValueError(
            "weak form kernel name must be objective, gradient, apply, or %s" % ", ".join(POINTWISE_OUTPUT_KERNELS)
        )
    if form.name == "apply" and not form.has_direction:
        raise ValueError("weak form apply kernel requires has_direction=True")
    if len(reference_inputs) != 1 or reference_inputs[0].name != "grad_ref":
        raise ValueError("weak form kernels require one grad_ref reference input")
    if use_tensor_product_reference:
        raise AssertionError("tensor-product weak forms must use the SoA tensor weak-form source_builder")
    reference_gradients = constant_p1_simplex_reference_gradients(quadrature_rule)
    if constant_p1_gradient_expansion and reference_gradients is not None:
        _append_constant_p1_sfem_soa_weak_form_lines(
            lines,
            form,
            dim,
            reference_gradients,
            source_builder,
            quadrature_rule.weights[0],
        )
        return

    def reference_gradient(component, shape="shape"):
        if use_tensor_product_reference:
            return _tensor_product_dynamic_reference_gradient_expr(dim, component)
        return "%s[q * NS + %s]" % (
            _sfem_reference_gradient_vector_name(component),
            shape,
        )

    def field_value(field, row, shape="shape"):
        return "%s_streams[%s][%s]" % (
            field,
            c_sum(c_product(shape, n_field_components), row),
            work_item,
        )

    def field_stream(field, row, shape="shape"):
        """The same stream as a pointer: everything but the work item.

        What is left is the part that does not vary over the lanes, which is
        the part that belongs above the lane loop.
        """
        return "%s_streams[%s]" % (
            field,
            c_sum(c_product(shape, n_field_components), row),
        )

    def geometry_value(name, component):
        return _work_item_name(source_builder, name, component)

    deformation_gradient_substitutions = _weak_form_deformation_gradient_substitutions(
        weak_form,
        "gu",
        scalar_temporaries=True,
    )

    point_streams = quadrature_fields.quadrature_field_streams(form)
    lines.append("    for (int q = 0; q < NQ; ++q) {")
    # A body that does not integrate, a quadrature output, takes no weights.
    lines.extend(
        "      const s_t qw = q_weight[q];"
        for _integrated in [candidate for candidate in (form,) if form_is_integrated(candidate)]
    )
    lines.extend(quadrature_fields.point_base_lines(point_streams, "      "))
    for row in range(n_field_components):
        for col in range(dim):
            idx = row * dim + col
            if uses_current:
                lines.append("      s_t gu_ref%d_values%s;" % (idx, _wi_extent()))
            if uses_direction:
                lines.append("      s_t grad_h_ref%d_values%s;" % (idx, _wi_extent()))
    lines.extend(
        "      s_t loperand%d_values%s;" % (component, _wi_extent())
        for component in _LOPERAND_COMPONENTS[form_accumulation(form)](
            n_field_components, dim
        )
    )
    zeroed = []
    for row in range(n_field_components):
        for col in range(dim):
            idx = row * dim + col
            if uses_current:
                zeroed.append("gu_ref%d_values" % idx)
            if uses_direction:
                zeroed.append("grad_h_ref%d_values" % idx)
    lines.extend(
        _zero_lane_block_lines(source_builder, "      ", zeroed, work_item)
    )
    lines.append("      for (int shape = 0; shape < NS; ++shape) {")
    # Named once per shape, above the lane loop: neither the reference gradient
    # nor the stream's base address varies over the lanes, and re-deriving them
    # inside a vector loop is address arithmetic where there should be none.
    for col in range(dim):
        lines.append(
            "        const s_t gref%d = %s;" % (col, reference_gradient(col))
        )
    for field, reads in (("u", uses_current), ("h", uses_direction)):
        lines.extend(
            "        const s_t *const RSTR %s_shape%d = %s;"
            % (field, row, field_stream(field, row))
            for row in range(n_field_components)
            if reads
        )
    # And one lane loop for every accumulation rather than one apiece: the
    # bound and the pragma are the same for all of them, so a 3D vector field
    # opened nine `#pragma omp simd` regions to do nine stores that belong
    # together.
    lines.extend(_work_item_loop_lines(source_builder, "        "))
    for row in range(n_field_components):
        for col in range(dim):
            idx = row * dim + col
            if uses_current:
                lines.append(
                    "          gu_ref%d_values%s += u_shape%d[%s] * gref%d;"
                    % (idx, _wi_slot(), row, work_item, col)
                )
            if uses_direction:
                lines.append(
                    "          grad_h_ref%d_values%s += h_shape%d[%s] * gref%d;"
                    % (idx, _wi_slot(), row, work_item, col)
                )
    lines.append("        }")
    lines.append("      }")
    step_loop = _objective_step_loop(
        form,
        weak_form,
        dim,
        True,
        work_item,
        source_builder,
        # The density is scaled by the measure, so the second work-item loop
        # reads the determinant again rather than carrying it across.
        [
            "const ptrdiff_t goff = q * geometry_stride + %s;" % work_item,
            "const s_t %s = det0[goff];" % _work_item_name(source_builder, "det", 0),
        ]
        + quadrature_fields.load_lines(point_streams, "", work_item),
        "      ",
    )
    if step_loop is not None:
        lines.extend(step_loop.buffer_lines())
    lines.extend(_work_item_loop_lines(source_builder, "      "))
    lines.append("      const ptrdiff_t goff = q * geometry_stride + %s;" % work_item)
    for component in range(dim * dim):
        lines.append(
            "      const s_t %s = adj%d[goff];"
            % (geometry_value("adj", component), component)
        )
    lines.append(
        "      const s_t %s = det0[goff];"
        % geometry_value("det", 0)
    )
    # With steps, this loop only maps the two gradients and the step loop,
    # which evaluates the density, reads the integration-point fields.
    for _unstepped in [candidate for candidate in (step_loop,) if candidate is None]:
        lines.extend(quadrature_fields.load_lines(point_streams, "      ", work_item))
    for row in range(n_field_components):
        for col in range(dim):
            idx = row * dim + col
            if uses_current:
                lines.append("      const s_t gu_ref%d = gu_ref%d_values%s;" % (idx, idx, _wi_slot()))
            if uses_direction:
                lines.append("      const s_t grad_h_ref%d = grad_h_ref%d_values%s;" % (idx, idx, _wi_slot()))
    base_target = (
        (lambda index: "const s_t %s%d" % (gradient_name, index))
        if step_loop is None
        else step_loop.base
    )
    direction_target = (
        (lambda index: "const s_t trial_grad%d" % index)
        if step_loop is None
        else step_loop.direction
    )
    lines.append(
        "    const s_t idet = s_t(1) / %s;"
        % geometry_value("det", 0)
    )
    for row in range(weak_form.n_field_components):
        for col in range(dim):
            if uses_current:
                terms = [
                    "gu_ref%d * %s"
                    % (
                        row * dim + k,
                        geometry_value("adj", k * dim + col),
                    )
                    for k in range(dim)
                ]
                lines.append(
                    "    %s = (%s) * idet;"
                    % (base_target(row * dim + col), " + ".join(terms))
                )
            if uses_direction:
                terms = [
                    "grad_h_ref%d * %s"
                    % (
                        row * dim + k,
                        geometry_value("adj", k * dim + col),
                    )
                    for k in range(dim)
                ]
                lines.append(
                    "    %s = (%s) * idet;"
                    % (direction_target(row * dim + col), " + ".join(terms))
                )

    _SIMPLEX_WEAK_TAIL[form_accumulation(form)](
        lines,
        form,
        weak_form,
        deformation_gradient_substitutions,
        dim,
        n_field_components,
        work_item,
        geometry_value,
        reference_gradient,
        source_builder,
        ["    }"] if step_loop is not None else ["      }", "    }"],
        step_gradient=step_loop,
    )


#: Where a loperand component lands, when the caller does not say.  A scalar
#: when the body keeps it in a register, an array slot when it does not.
_LOPERAND_TARGET = {
    True: lambda index: "const s_t loperand%d =" % index,
    False: lambda index: "loperand[%d] =" % index,
}


def _append_transformed_loperand_lines(
    lines,
    material,
    dim,
    temporary_prefix,
    geometry_value,
    scalar_temporaries=False,
    destination=None,
    indent="    ",
):
    material_exprs = tuple(material)
    # The flux has one row per field component and one column per direction, so
    # its own length says how many rows there are.  This counted `dim * dim`,
    # which is right only when the field has as many components as the domain
    # has dimensions -- and emitted `material3..8` for a scalar field, which
    # nothing defined.
    n_material = len(material_exprs)
    n_field_components = n_material // dim
    if scalar_temporaries:
        material_names = ["const s_t material%d =" % i for i in range(n_material)]
    else:
        material_names = ["material[%d] =" % i for i in range(n_material)]
        lines.append("    s_t material[%d];" % n_material)
    _append_cse_array_assignments(lines, material_exprs, material_names, temporary_prefix)
    # Where each component goes is the caller's to say.  A caller that stores
    # them straight into its per-lane buffers names those buffers here, instead
    # of taking delivery in a scratch array and copying it out a slot at a time.
    target = destination or _LOPERAND_TARGET[bool(scalar_temporaries)]
    for row in range(n_field_components):
        for col in range(dim):
            terms = [
                "%s * %s"
                % (
                    "material%d" % (row * dim + k)
                    if scalar_temporaries
                    else "material[%d]" % (row * dim + k),
                    geometry_value("adj", col * dim + k),
                )
                for k in range(dim)
            ]
            lines.append(
                "%s%s qw * (%s);"
                % (indent, target(row * dim + col), " + ".join(terms))
            )


def _weak_form_deformation_gradient_substitutions(
    weak_form,
    gradient_name,
    scalar_temporaries=False,
):
    substitutions = {}
    # Loop-invariant: whether the identity belongs in the variable is a
    # property of the weak form, not of the entry being substituted.
    adds_identity = weak_form.is_deformation_gradient
    for row in range(weak_form.n_field_components):
        for col in range(weak_form.dim):
            idx = row * weak_form.dim + col
            if scalar_temporaries:
                value = sp.Symbol("%s%d" % (gradient_name, idx))
            else:
                value = sp.Symbol("%s[%d]" % (gradient_name, idx))
            if row == col and adds_identity:
                value = sp.Integer(1) + value
            substitutions[weak_form.deformation_gradient[idx]] = value
    return substitutions


def _weak_form_deformation_gradient_substitutions_from_symbols(weak_form, gradient):
    substitutions = {}
    adds_identity = weak_form.is_deformation_gradient
    for row in range(weak_form.n_field_components):
        for col in range(weak_form.dim):
            idx = row * weak_form.dim + col
            value = gradient[idx]
            if row == col and adds_identity:
                value = sp.Integer(1) + value
            substitutions[weak_form.deformation_gradient[idx]] = value
    return substitutions


def _weak_form_expressions_are_identical(left, right):
    for a, b in zip(tuple(left), tuple(right)):
        diff = sp.expand(a - b)
        if diff != 0 and sp.simplify(diff) != 0:
            return False
    return True


def _weak_form_material_expression(
    weak_form,
    form_name,
    deformation_gradient_substitutions,
    trial_gradient=None,
):
    if form_name != "apply":
        return stress_from_rest(
            weak_form.first_piola().xreplace(deformation_gradient_substitutions),
            deformation_gradient_substitutions.values(),
        )

    if trial_gradient is None:
        raise ValueError("apply weak form material requires a trial gradient")

    linearized = weak_form.linearized_first_piola(trial_gradient).xreplace(
        deformation_gradient_substitutions
    )
    deformation_symbols = set()
    for value in deformation_gradient_substitutions.values():
        deformation_symbols.update(value.free_symbols)
    if any(expr.free_symbols.intersection(deformation_symbols) for expr in tuple(linearized)):
        return linearized

    first_piola_at_trial = weak_form.first_piola().xreplace(
        _weak_form_deformation_gradient_substitutions_from_symbols(
            weak_form,
            trial_gradient,
        )
    )
    if _weak_form_expressions_are_identical(first_piola_at_trial, linearized):
        return first_piola_at_trial
    return linearized


def _append_weak_objective_accumulation(
    lines, form, weak_form, substitutions, work_item, geometry_value, closing,
    step_gradient=None,
):
    """Accumulate the energy density into an objective's scalar output.

    An objective is the one form whose output is a single number rather than a
    stream per shape function, so every weak-form emitter reaches this point
    and stops: there is no test contraction to follow.  Three of them carried
    the block character for character, differing only in how deep the loops
    they close are, which ``closing`` now says.

    ``output_mode`` decides accumulate-into versus assign-over, and that is the
    form's property rather than the emitter's -- it is read here, not decided.
    ``geometry_value`` is passed in because each emitter defines its own: the
    determinant is spelled differently depending on how that kernel reaches its
    geometry, which is the caller's fact and not this block's.

    ``step_gradient`` is the `ObjectiveStepLoop` when this is the stepped
    objective, and this is the one place its alphas are opened.  It writes
    ``gu``, which is the name the density was printed against, so the expression
    below is unchanged by any of it.
    """
    target = "value[%s] %s" % (work_item, output_assignment(form))
    if step_gradient is not None:
        lines.extend(step_gradient.open_lines())
        target = "value[step * value_stride + %s] %s" % (
            work_item,
            output_assignment(form),
        )
    _append_cse_array_assignments(
        lines,
        [weak_form.energy_density.xreplace(substitutions)],
        [target],
        "weak_obj_tmp",
        scale="qw * %s" % geometry_value("det", 0),
    )
    if step_gradient is not None:
        lines.extend(step_gradient.close_lines())
    lines.extend(closing)

def _append_cse_array_assignments(lines, expressions, targets, temporary_prefix, scale=None, one_point=False):
    """`one_point`: the lines are not in a loop over lanes (`one_point_arithmetic`)."""
    # Before elimination, not after: the rewrite needs to see the `+ 1` that
    # elimination is about to hide behind a temporary.
    expressions = tuple(
        kernel_arithmetic(stabilise_constant_cancellation(expression)) for expression in expressions
    )
    temps, reduced = sp.cse(
        tuple(expressions),
        symbols=sp.numbered_symbols("%s" % temporary_prefix),
    )
    temps = _prune_dead_cse_intermediates(temps, reduced)
    if one_point and not current_target().supports_device_kernels:
        temps = [(symbol, one_point_arithmetic(expression)) for symbol, expression in temps]
        reduced = [one_point_arithmetic(expression) for expression in reduced]
    for symbol, expression in temps:
        lines.append("    const s_t %s = %s;" % (symbol, _sfem_ccode(expression)))
    for target, expression in zip(targets, reduced):
        if scale is not None:
            lines.append("    %s %s * (%s);" % (target, scale, _sfem_ccode(expression)))
        else:
            lines.append("    %s %s;" % (target, _sfem_ccode(expression)))


def _form_material_parameter_declarations(form, scalar_type="s_t"):
    return tuple(
        "const %s %s" % (scalar_type, parameter)
        for parameter in form_material_parameter_names(form)
    )


def _append_sfem_soa_statement_lines(lines, expression_graph, output_name):
    output_index = 0
    for statement in expression_graph.evaluation_plan.statements:
        expression = _sfem_ccode(statement.expression)
        if statement.kind == "intermediate":
            lines.append("    const s_t %s = %s;" % (statement.target, expression))
        else:
            lines.append("    %s[%d] = %s;" % (output_name, output_index, expression))
            output_index += 1


def _tensor_product_stream_shape_order(quadrature_rule, dim, n_nodes):
    if (
        (
            sfem_tensor_product_hex_uses_cartesian_ordering(quadrature_rule.element_type)
            or sfem_tensor_product_quad_uses_cartesian_ordering(quadrature_rule.element_type)
        )
    ):
        return tuple(range(n_nodes))
    return tensor_product_cartesian_shape_order(dim, n_nodes)


def _use_tensor_product_reference(quadrature_rule, reference_inputs, basis_family=None):
    return (
        is_tensor_product_family(basis_family)
        and len(reference_inputs) == 1
        and reference_inputs[0].name == "grad_ref"
    )


def _tensor_product_node_coords(quadrature_rule):
    dim = quadrature_rule.dim
    n_shape_1d = quadrature_rule.tensor_product_n_shape_1d
    cartesian_hex = (
        dim == 3
        and n_shape_1d == 2
        and sfem_tensor_product_hex_uses_cartesian_ordering(quadrature_rule.element_type)
    )
    cartesian_quad = dim == 2 and n_shape_1d == 2 and sfem_tensor_product_quad_uses_cartesian_ordering(quadrature_rule.element_type)
    if n_shape_1d == 2 and dim == 2 and not cartesian_quad:
        return ((0, 0), (1, 0), (1, 1), (0, 1))
    if n_shape_1d == 2 and dim == 3 and not cartesian_hex:
        return (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        )
    if dim == 2:
        return tuple(
            (sx, sy)
            for sy in range(n_shape_1d)
            for sx in range(n_shape_1d)
        )
    if dim == 3:
        return tuple(
            (sx, sy, sz)
            for sz in range(n_shape_1d)
            for sy in range(n_shape_1d)
            for sx in range(n_shape_1d)
        )
    raise ValueError("tensor-product node ordering requires dim 2 or 3")


def _tensor_product_shape_index_lines(quadrature_rule, indent):
    dim = quadrature_rule.dim
    n_shape_1d = quadrature_rule.tensor_product_n_shape_1d
    if (
        n_shape_1d == 2
        and dim == 2
        and not sfem_tensor_product_quad_uses_cartesian_ordering(quadrature_rule.element_type)
    ):
        return (
            "%sconst int sx = ((shape + 1) >> 1) & 1;" % indent,
            "%sconst int sy = shape >> 1;" % indent,
        )
    if n_shape_1d == 2 and dim == 2:
        return (
            "%sconst int sx = shape & 1;" % indent,
            "%sconst int sy = shape >> 1;" % indent,
        )
    if (
        n_shape_1d == 2
        and dim == 3
        and not sfem_tensor_product_hex_uses_cartesian_ordering(quadrature_rule.element_type)
    ):
        return (
            "%sconst int sx = ((shape + 1) >> 1) & 1;" % indent,
            "%sconst int sy = (shape >> 1) & 1;" % indent,
            "%sconst int sz = shape >> 2;" % indent,
        )
    if dim == 2:
        return (
            "%sconst int sx = shape %% NS1;" % indent,
            "%sconst int sy = shape / NS1;" % indent,
        )
    if dim == 3:
        return (
            "%sconst int sx = shape %% NS1;" % indent,
            "%sconst int sy = (shape / NS1) %% NS1;" % indent,
            "%sconst int sz = shape / (NS1 * NS1);" % indent,
        )
    raise ValueError("tensor-product shape indices require dim 2 or 3")


def _tensor_product_generic_shape_index_lines(dim, indent):
    if dim == 2:
        return (
            "%sconst int sx = shape %% NS1;" % indent,
            "%sconst int sy = shape / NS1;" % indent,
        )
    if dim == 3:
        return (
            "%sconst int sx = shape %% NS1;" % indent,
            "%sconst int sy = (shape / NS1) %% NS1;" % indent,
            "%sconst int sz = shape / (NS1 * NS1);" % indent,
        )
    raise ValueError("tensor-product shape indices require dim 2 or 3")


def _sfem_reference_gradient_vector_name(component):
    return "grad_ref_%s" % _component_name(component)


def _sfem_reference_gradient_vector_params(dim):
    return tuple(
        "const s_t *const RSTR %s"
        % _sfem_reference_gradient_vector_name(component)
        for component in range(dim)
    )


def _tensor_product_1d_factor(axis, node_axis, derivative_axis):
    qp_name = ("qx", "qy", "qz")[axis]
    table_name = "grad_1d" if axis == derivative_axis else "shape_1d"
    return "%s[%s * NS1 + %d]" % (table_name, qp_name, node_axis)


def _tensor_product_dynamic_reference_gradient_expr(
    dim,
    derivative_axis,
    shape_name="shape_1d",
    grad_name="grad_1d",
):
    factors = []
    for axis in range(dim):
        qp_name = ("qx", "qy", "qz")[axis]
        node_axis_name = ("sx", "sy", "sz")[axis]
        table_name = grad_name if axis == derivative_axis else shape_name
        factors.append("%s[%s * NS1 + %s]" % (table_name, qp_name, node_axis_name))
    return " * ".join(factors)


#: `SHAPE_X`, `SHAPE_Y` and `SHAPE_Z` -- one `NS`-entry table per axis holding
#: a node's coordinate in the tensor-product grid -- were emitted from here and
#: called by nothing.  `_tensor_product_shape_coordinate_lines` below is the
#: same three numbers as `s % NS1`, `(s / NS1) % NS1` and `s / (NS1 * NS1)`,
#: which is what every caller uses.
def _tensor_product_shape_coordinate_lines(dim, shape_expr, prefix, indent):
    if dim == 2:
        return (
            "%sconst int %s_sx = %s %% NS1;" % (indent, prefix, shape_expr),
            "%sconst int %s_sy = %s / NS1;" % (indent, prefix, shape_expr),
        )
    if dim == 3:
        return (
            "%sconst int %s_sx = %s %% NS1;" % (indent, prefix, shape_expr),
            "%sconst int %s_sy = (%s / NS1) %% NS1;"
            % (indent, prefix, shape_expr),
            "%sconst int %s_sz = %s / (NS1 * NS1);"
            % (indent, prefix, shape_expr),
        )
    raise ValueError("tensor-product shape coordinates require dim 2 or 3")


def _tensor_product_reference_gradient_expr_from_coords(
    dim,
    derivative_axis,
    coord_prefix,
    shape_name="shape_1d",
    grad_name="grad_1d",
):
    factors = []
    for axis in range(dim):
        qp_name = ("qx", "qy", "qz")[axis]
        node_axis_name = "%s_%s" % (coord_prefix, ("sx", "sy", "sz")[axis])
        table_name = grad_name if axis == derivative_axis else shape_name
        factors.append("%s[%s * NS1 + %s]" % (table_name, qp_name, node_axis_name))
    return " * ".join(factors)


def _sfem_soa_reference_gradient_expr_for_shape(
    dim,
    component,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_inputs,
    shape_expr,
    coord_prefix=None,
    reference_prefix="",
):
    if use_tensor_product_reference:
        if coord_prefix is None:
            raise ValueError("tensor-product reference gradients require coordinate variables")
        return _tensor_product_reference_gradient_expr_from_coords(
            dim,
            component,
            coord_prefix,
            "%sshape_1d" % reference_prefix,
            "%sgrad_1d" % reference_prefix,
        )
    if use_reference_gradient_vectors:
        return "%s%s[q * NS + %s]" % (
            reference_prefix,
            _sfem_reference_gradient_vector_name(component),
            shape_expr,
        )
    if len(reference_inputs) == 1 and reference_inputs[0].name == "grad_ref":
        return "%s%s[(q * NS + %s) * %d + %d]" % (
            reference_prefix,
            reference_inputs[0].name,
            shape_expr,
            dim,
            component,
        )
    raise ValueError("hessian matrix generation requires reference gradients")


def _append_tensor_product_reference_gradient_lines(lines, name, quadrature_rule):
    for shape, coords in enumerate(_tensor_product_node_coords(quadrature_rule)):
        for component in range(quadrature_rule.dim):
            factors = [
                _tensor_product_1d_factor(axis, coords[axis], component)
                for axis in range(quadrature_rule.dim)
            ]
            lines.append(
                "    %s[%d] = %s;"
                % (name, shape * quadrature_rule.dim + component, " * ".join(factors))
            )


def _general_jacobian_staging_lines(
    dim,
    source_builder,
    work_item,
    coordinate_streams,
    quadrature_rule,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_inputs,
    reference_prefix,
):
    """Accumulate the Jacobian over the shape functions, reading the tables."""
    lines = []
    for row in range(dim):
        for col in range(dim):
            lines.append("      s_t J%d%d_values%s;" % (row, col, _wi_extent()))
    lines.extend(
        _zero_lane_block_lines(
            source_builder,
            "      ",
            [
                "J%d%d_values" % (row, col)
                for row in range(dim)
                for col in range(dim)
            ],
            work_item,
        )
    )
    lines.append("      for (int shape = 0; shape < NS; ++shape) {")
    if use_tensor_product_reference:
        lines.extend(_tensor_product_shape_index_lines(quadrature_rule, "        "))
    for col in range(dim):
        lines.append(
            "        const s_t g%d = %s;"
            % (
                col,
                _sfem_soa_isoparametric_reference_gradient_expr(
                    dim,
                    col,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    reference_inputs,
                    reference_prefix,
                ),
            )
        )
    # One row of the coordinate tile per spatial direction, named above the lane
    # loop beside the reference gradients: this shape function's coordinates sit
    # at the same offset for every element of the block.
    coordinate_rows = []
    coordinate_row = {}
    for row in range(dim):
        declarations, coordinate_row[row] = _hoisted_row(
            "const s_t *const RSTR",
            "coordinate_row%d" % row,
            "%s[%s]" % (coordinate_streams, c_sum(c_product("shape", dim), row)),
            "        ",
        )
        coordinate_rows.extend(declarations)
    lines.extend(coordinate_rows)
    # One lane loop for the whole Jacobian, not one per component: the loop
    # bound and the pragma are the same for all of them, and a three-
    # dimensional element opened nine `#pragma omp simd` regions in a row for
    # nine accumulations that belong together.  Same stores, one region.
    lines.extend(_work_item_loop_lines(source_builder, "        "))
    lines.extend(
        "          J%d%d_values%s += %s%s * g%d;"
        % (row, col, _wi_slot(), coordinate_row[row], _wi_slot(), col)
        for row in range(dim)
        for col in range(dim)
    )
    lines.append("        }")
    lines.append("      }")
    return lines


def _constant_p1_jacobian_staging_lines(*_arguments):
    """Nothing to stage: the closed form is written where the value is read."""
    return []


def _general_jacobian_value_lines(dim, work_item, coordinate_streams, gradients):
    return [
        "        const s_t J%d%d = J%d%d_values%s;" % (row, col, row, col, _wi_slot())
        for row in range(dim)
        for col in range(dim)
    ]


def _constant_p1_jacobian_value_lines(dim, work_item, coordinate_streams, gradients):
    """The Jacobian of an affine simplex, in closed form.

    Column `c` is the edge from the element's first vertex to its `c`-th
    neighbour, which is what the sum over shape functions collapses to once the
    constant reference gradients are folded in.  Built as an expression and
    printed, so the zero terms drop out by arithmetic rather than by a test
    here, and the surviving coefficients are exact rationals.
    """
    lines = []
    for row in range(dim):
        for col in range(dim):
            expression = sum(
                (
                    sp.sympify(gradients[shape][col])
                    * sp.Symbol(
                        "%s[%s]%s"
                        % (
                            coordinate_streams,
                            c_sum(c_product(shape, dim), row),
                            _wi_slot(),
                        )
                    )
                    for shape in range(len(gradients))
                ),
                sp.S.Zero,
            )
            lines.append(
                "        const s_t J%d%d = %s;" % (row, col, _sfem_ccode(expression))
            )
    return lines


#: How the Jacobian is produced, keyed on whether the element's reference
#: gradients are constant.  A table because this is the element's evaluation
#: strategy reaching the geometry, the same decision the kernel body already
#: takes -- not a special case bolted onto the general path.
_JACOBIAN_STAGING_LINES = {
    True: _constant_p1_jacobian_staging_lines,
    False: _general_jacobian_staging_lines,
}

_JACOBIAN_VALUE_LINES = {
    True: _constant_p1_jacobian_value_lines,
    False: _general_jacobian_value_lines,
}

#: Whether the point strides the block, for the general case below: `q * VS + lane`
#: where a work item is a lane of a block, `q` where a work item is the element,
#: and the work item alone where the write is not q-major.
_Q_MAJOR_GEOMETRY_INDEX = {
    True: lambda work_item: current_target().work_item_block_offset("q"),
    False: lambda work_item: work_item,
}

#: Where the adjugate is written.  A element with one quadrature point has no
#: `q` to stride by, and after the fold above there is no `q` in scope either.
_GEOMETRY_OUTPUT_INDEX = {
    True: lambda q_major, work_item: work_item,
    False: (
        lambda q_major, work_item: _Q_MAJOR_GEOMETRY_INDEX[bool(q_major)](work_item)
    ),
}


def _sfem_soa_isoparametric_geometry_lines(
    dim,
    n_nodes,
    quadrature_rule,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_inputs,
    q_major=False,
    reference_prefix="",
    source_builder=None,
    coordinate_streams="bcoordinate_data",
):
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    work_item = _work_item_index(source_builder)
    stream_array_name = "badj_streams"
    lines = isoparametric_adjugate_stream_array_lines(
        dim_name="ND",
        dim=dim,
        indent="      ",
        stream_array_name=stream_array_name,
        adjugate_streams=tuple(
            "badj%d" % component
            for component in range(dim * dim)
        ),
    )
    # An affine simplex has constant basis gradients, so the sum over shape
    # functions that builds its Jacobian has a closed form and is folded.  The
    # element then stages nothing: no `_values` arrays, no zeroing pass, no
    # shape loop, and no reference table to read them from.
    gradients = constant_p1_simplex_reference_gradients(quadrature_rule)
    constant_p1 = gradients is not None
    lines.extend(
        _JACOBIAN_STAGING_LINES[constant_p1](
            dim,
            source_builder,
            work_item,
            coordinate_streams,
            quadrature_rule,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            reference_inputs,
            reference_prefix,
        )
    )
    lines.extend(_work_item_loop_lines(source_builder, "      "))
    lines.extend(
        _JACOBIAN_VALUE_LINES[constant_p1](
            dim, work_item, coordinate_streams, gradients
        )
    )
    output_index = _GEOMETRY_OUTPUT_INDEX[constant_p1](q_major, work_item)
    lines.extend(
        isoparametric_adjugate_call_lines(
            dim=dim,
            indent="        ",
            index=output_index,
            stream_array_name=stream_array_name,
            determinant_stream="bdet0",
        )
    )
    lines.append("      }")
    return lines


def _sfem_soa_isoparametric_reference_gradient_expr(
    dim,
    component,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_inputs,
    reference_prefix="",
):
    if use_tensor_product_reference:
        return _tensor_product_dynamic_reference_gradient_expr(
            dim,
            component,
            "%sshape_1d" % reference_prefix,
            "%sgrad_1d" % reference_prefix,
        )
    if use_reference_gradient_vectors:
        return "%s%s[q * NS + shape]" % (
            reference_prefix,
            _sfem_reference_gradient_vector_name(component),
        )
    if len(reference_inputs) == 1 and reference_inputs[0].name == "grad_ref":
        return "%s%s[(q * NS + shape) * %d + %d]" % (
            reference_prefix,
            reference_inputs[0].name,
            dim,
            component,
        )
    raise ValueError("isoparametric geometry generation requires one grad_ref reference input")


def _append_sfem_soa_output_lines(lines, form, dim, n_nodes, work_item):
    output_count = len(form.expression_graph.evaluation_plan.outputs)
    if output_count == 1:
        op = output_assignment(form)
        lines.append("    value[%s] %s element_vector[0];" % (work_item, op))
        return

    if output_count != dim * n_nodes:
        raise ValueError(
            "SoA form '%s' has %d outputs, expected 1 or dim*n_nodes=%d"
            % (form.name, output_count, dim * n_nodes)
        )

    for node in range(n_nodes):
        for d in range(dim):
            stream = "out%s%d" % (_component_name(d), node)
            idx = node * dim + d
            op = output_assignment(form)
            lines.append("    %s[%s] %s element_vector[%d];" % (stream, work_item, op, idx))


def _sfem_soa_reference_header_paths(rules, forms, local_prefix, matrix_formats):
    """The shared reference headers a source forwards into, once each.

    Paths rather than `#include` lines: `operator_preamble_lines` already takes
    `extra_headers` and spells the directive, so this goes through the hook that
    exists instead of adding a second one.
    """
    seen = []
    # A rule whose element evaluates in closed form contributes nothing: its
    # kernel names no table, so the header held the accessors for a declaration
    # that is gone with `_sfem_soa_mesh_reference_alias_lines`.  Iterated rather
    # than tested, so emission walks the rules that carry data instead of asking
    # about each one.  A pointwise form folds nothing: it reads every rule's tables.
    # Neither do the nodes' own blocks, but for those with a closed form.
    reads_point_tables = any(form_contraction(form) is FormContraction.POINTWISE for form in forms)
    diagonals = tuple(form for form in forms if _nodal_diagonal_plans_of((form,), "block_diag_sym" in matrix_formats))
    for rule in (
        rule
        for rule in rules
        if reads_point_tables
        or constant_p1_simplex_reference_gradients(rule) is None
        or any(not _affine_mode_plans(form, local_prefix, rule.element_type) for form in diagonals)
    ):
        for line in reference_include_lines(rule, sfem_mesh_reference_data(rule)):
            path = line.split('"')[1]
            if path not in seen:
                seen.append(path)
    return tuple(seen)


def _sfem_soa_reference_header_files(rules):
    seen = {}
    for rule in rules:
        for entry in reference_header_files(rule, sfem_mesh_reference_data(rule)):
            seen[entry.path] = entry
    return tuple(seen[path] for path in sorted(seen))


def _sfem_soa_operator_source(
    forms,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    local_prefix,
    local_name,
    hessian_name,
    geometry_name,
    diagnostics_name,
    array_inputs,
    quadrature_rule,
    affine_quadrature_rule,
    basis_family=None,
    geometry_family=None,
    matrix_format_plan=None,
    source_builder=None,
):
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    lines = [
        *source_builder.operator_preamble_lines(
            local_name,
            geometry_name,
            diagnostics_name,
            extra_headers=(
                (() if hessian_name is None else (hessian_name,))
                + _sfem_soa_reference_header_paths(
                    (affine_quadrature_rule, quadrature_rule),
                    forms,
                    local_prefix,
                    published_matrix_formats(matrix_format_plan),
                )
            ),
        ),
        "",
        "#include <cstdint>",
        "#include <cstdlib>",
    ]
    if getattr(source_builder, "operator_extension", "cpp") == "cpp":
        lines.append('#include "packed_thread_scratch.hpp"')
        lines.append('#include "element_share.hpp"')
        lines.append('#include "macro_lattice.hpp"')
        lines.append('#include "owner_computes.hpp"')
        lines.append('#include "macro_assembly.hpp"')
        lines.extend(
            '#include "%s"' % header
            for header in dict.fromkeys(
                simplex_jacobian_header(dim)
                for variants in (geometry_variant_plan(form.weak_form, quadrature_rule) for form in forms)
                if variants.packed_mesh_layouts and variants.packed_element_loop == "merged"
            )
        )
    else:
        lines.append('#include "macro_walk.cuh"')
        lines.append('#include "pair_assembly.cuh"')
        lines.append('#include "trilinear_point.cuh"')
    lines = [line for line in lines if line != ""]
    lines.append("")
    lines.extend(
        affine_geometry_stream_helper_lines(
            source_builder,
        )
    )
    lines.append("")

    for form in forms:
        lines.extend(
            _sfem_soa_diagnostics_lines(
                form,
                prefix,
                dim,
                n_nodes,
                n_qp,
                vector_size,
                array_inputs,
                quadrature_rule,
                basis_family,
                affine_quadrature_rule,
                local_prefix,
            )
        )
        lines.append("")
        objective_variants = objective_kernel_variants(
            form, source_builder.emit_objective_steps
        )
        if _sfem_soa_has_adjugate_geometry_inputs(array_inputs, dim):
            affine_rule = affine_quadrature_rule
            variants = geometry_variant_plan(
                form.weak_form,
                quadrature_rule,
                # The form-role test lives here rather than as a branch around
                # the emission: only the 2-form assembles, and the plan is where
                # that belongs.
                assembles_matrix=(
                    form.name == "apply"
                    and matrix_format_plan is not None
                    and not matrix_format_plan.is_empty
                ),
            )
            # Iterated, not tested.  A constant-P1 simplex yields no
            # isoparametric mode -- its affine kernel computes the same numbers
            # from a Jacobian that does not vary over the cell -- and a 2D
            # element yields no affine one.  Emission walks what it is given.
            for _affine_mode in variants.affine_modes:
                if "plain" in objective_variants:
                    lines.append("")
                    with _product_in_a_team(form, source_builder) as builder:
                        lines.extend(
                            _sfem_soa_mesh_operator_function(
                                form,
                                prefix,
                                dim,
                                n_nodes,
                                affine_rule.n_qp,
                                vector_size,
                                local_prefix,
                                array_inputs,
                                affine_rule,
                                basis_family,
                                geometry_family,
                                geometry_mode="affine",
                                matrix_format_plan=matrix_format_plan,
                                source_builder=builder,
                            )
                        )
                if "steps" in objective_variants:
                    lines.append("")
                    lines.extend(
                        _sfem_soa_mesh_objective_steps_function(
                            form,
                            prefix,
                            dim,
                            n_nodes,
                            affine_rule.n_qp,
                            vector_size,
                            local_prefix,
                            array_inputs,
                            affine_rule,
                            basis_family,
                            geometry_family,
                            geometry_mode="affine",
                            source_builder=source_builder,
                        )
                    )
            for _isoparametric_mode in variants.isoparametric_modes:
                if "plain" in objective_variants:
                    lines.append("")
                    with _product_in_a_team(form, source_builder) as builder:
                        lines.extend(
                            _sfem_soa_mesh_operator_function(
                                form,
                                prefix,
                                dim,
                                n_nodes,
                                n_qp,
                                vector_size,
                                local_prefix,
                                array_inputs,
                                quadrature_rule,
                                basis_family,
                                geometry_family,
                                geometry_mode="isoparametric",
                                matrix_format_plan=matrix_format_plan,
                                source_builder=builder,
                            )
                        )
                if "steps" in objective_variants:
                    lines.append("")
                    lines.extend(
                        _sfem_soa_mesh_objective_steps_function(
                            form,
                            prefix,
                            dim,
                            n_nodes,
                            n_qp,
                            vector_size,
                            local_prefix,
                            array_inputs,
                            quadrature_rule,
                            basis_family,
                            geometry_family,
                            geometry_mode="isoparametric",
                            source_builder=source_builder,
                        )
                    )
            # Assembly has its own axis: a form that publishes no
            # isoparametric matrix-free kernel still assembles a matrix if it
            # was asked to.  This used to sit inside the isoparametric loop,
            # which is why the P1 rule had to keep that mode alive.
            for _diagonal_mode in variants.nodal_diagonal_modes:
                lines.extend(
                    _nodal_diagonal_operator_lines(
                        form,
                        prefix,
                        local_prefix,
                        dim,
                        n_nodes,
                        vector_size,
                        array_inputs,
                        {"affine": affine_rule, "isoparametric": quadrature_rule}[_diagonal_mode],
                        basis_family,
                        geometry_family,
                        published_matrix_formats(matrix_format_plan),
                        _diagonal_mode,
                        source_builder,
                    )
                )
            for _affine_mode in variants.affine_assembly_modes:
                lines.extend(
                    _affine_assembly_operator_lines(
                        form,
                        prefix,
                        local_prefix,
                        dim,
                        n_nodes,
                        affine_rule,
                        basis_family,
                        array_inputs,
                        published_matrix_formats(matrix_format_plan),
                    )
                )
            for _assembly_mode in variants.assembly_modes:
                lines.append("")
                lines.extend(
                    _sfem_soa_hessian_matrix_assembly_function(
                        form,
                        prefix,
                        dim,
                        n_nodes,
                        n_qp,
                        local_prefix,
                        array_inputs,
                        quadrature_rule,
                        basis_family,
                        geometry_family,
                        matrix_format_plan,
                        geometry_mode=_assembly_mode,
                        source_builder=source_builder,
                    )
                )
        lines.append("")

    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _packed_coordinate_scratch_line(coordinate_type="geom_t"):
    """The scratch of a pack's coordinates, in the mesh's precision: half the size of doubles."""
    return (
        "    %s *const RSTR pk_coordinates = "
        "sfem::codegen::thread_scratch<%s>(0, (size_t)ND * (size_t)max_nodes_per_pack);"
        % (coordinate_type, coordinate_type)
    )


def _packed_coordinate_gather_lines(dim, coordinate_type="geom_t"):
    """A pack's node coordinates into its scratch, in a loop over the ND coordinates.

    Never inside the loop over the NC components of the field: a scalar field would get x alone.
    """
    return [
        "      const %s *const coordinate_components[ND] = {%s};"
        % (coordinate_type, ", ".join(_component_name(d) for d in range(dim))),
        "      for (int d = 0; d < ND; ++d) {",
        "        %s *const RSTR pk_coordinate = pk_coordinates + d * max_nodes_per_pack;" % coordinate_type,
        "        const %s *const RSTR coordinate_component = coordinate_components[d];" % coordinate_type,
        "        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
        "          pk_coordinate[k] = coordinate_component[owned_nodes_ptr[pack] + k];",
        "        }",
        "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
        "          pk_coordinate[n_contiguous + k] = coordinate_component[ghosts[k]];",
        "        }",
        "      }",
    ]


def _staged_block_geometry_lines(
    dim,
    n_nodes,
    quadrature_rule,
    local_prefix,
    reference_inputs,
    use_tensor_product_reference,
    use_tensor_product_geometry,
    use_reference_gradient_vectors,
    reference_prefix,
    source_builder,
):
    """The adjugate and the determinant at the points of a block, from its gathered
    coordinates: what every traversal that stages coordinates calls its block with."""
    if use_tensor_product_geometry:
        return tensor_product_gradient_isoparametric_geometry_lines(
            dim_name="ND",
            dim=dim,
            n_shape=n_nodes,
            n_qp=quadrature_rule.n_qp,
            local_prefix=local_prefix,
            coordinate_streams="bcoordinate_data",
            contiguous_coordinate_streams=True,
            adjugate_target=lambda component, index: "badj%d[%s]" % (component, index),
            determinant_target=lambda index: "bdet0[%s]" % index,
            adjugate_streams=tuple("badj%d" % component for component in range(dim * dim)),
            determinant_stream="bdet0",
            shape_name="%sshape_1d" % reference_prefix,
            grad_name="%sgrad_1d" % reference_prefix,
        )
    geometry_lines = _sfem_soa_isoparametric_geometry_lines(
        dim,
        n_nodes,
        quadrature_rule,
        use_tensor_product_reference,
        use_reference_gradient_vectors,
        reference_inputs,
        q_major=True,
        reference_prefix=reference_prefix,
        source_builder=source_builder,
        coordinate_streams="bcoordinate_data",
    )
    return [
        "",
        *quadrature_scope_lines(quadrature_rule.element_type, "        "),
        *("  %s" % line if line else line for line in geometry_lines),
        "        }",
    ]


def _staged_block_call_arguments(
    dim,
    metric,
    is_affine,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    omit_reference_basis_inputs,
    reference_prefix,
    material_parameter_names,
    quadrature_streams,
):
    """The block's arguments before the fields it reads and what it writes."""
    call_args = _count_args()
    # An expanded kernel indexes no quadrature point, so it takes
    # neither the stride between points nor the weight below.
    call_args.extend(
        argument
        for argument in (_AFFINE_GEOMETRY_STRIDE[bool(is_affine)](),)
        if not omit_reference_basis_inputs
    )
    if is_affine:
        call_args.extend(
            _BLOCK_FMT % stream
            for array_input in _packed_affine_geometry_inputs(dim, metric)
            for stream in _soa_array_stream_names(array_input)
        )
    else:
        call_args.extend(["badj%d" % i for i in range(dim * dim)] + ["bdet0"])
    if omit_reference_basis_inputs:
        pass
    elif use_tensor_product_reference:
        call_args.extend(("%sshape_1d" % reference_prefix, "%sgrad_1d" % reference_prefix))
    elif use_reference_gradient_vectors:
        call_args.extend(
            "%s%s" % (reference_prefix, _sfem_reference_gradient_vector_name(component))
            for component in range(dim)
        )
    else:
        call_args.extend("%s%s" % (reference_prefix, array_input.name) for array_input in reference_inputs)
    call_args.extend(
        argument
        for argument in (
            _QUADRATURE_WEIGHT_ARGUMENT[bool(use_tensor_product_reference)](
                "%sq_weight_1d" % reference_prefix, "%sq_weight" % reference_prefix
            ),
        )
        if not omit_reference_basis_inputs
    )
    call_args.extend(material_parameter_names)
    call_args.extend(quadrature_fields.block_call_arguments(quadrature_streams, "evb", "nelements"))
    return call_args


def _mesh_operator_parameters(
    form,
    dim,
    geometry_mode,
    element_inputs,
    uses_current,
    uses_direction,
):
    """The signature a mesh operator declares, and its wrapper spelling.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.  That
    function is six hundred lines with three axes woven through it --
    geometry mode, contraction, and whether the form writes per shape --
    and nothing in it can be selected from a table while they are
    interleaved.  Taking the parameter list out first is the smallest
    piece that stands on its own: it reads six values and produces two,
    and only `impl_params` and `wrapper_params` were used downstream.

    The `geometry_mode` branch inside is the one worth noticing.  The
    residual emitter asks the same question through
    `plans.geometry_quantities.mesh_geometry_parameters`, but derives the
    names from `dependencies` where this derives them from
    `element_inputs`.  Same concept, two local structures -- which is what
    the two emitters have to stop having before they can share the plan.
    """
    n_field_components = form_n_field_components(form, dim)
    base_params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
    ]
    if geometry_mode == "affine":
        base_params.extend(
            "const g_t *const RSTR %s" % abi_geometry_name(stream)
            for array_input in element_inputs
            for stream in _soa_array_stream_names(array_input)
        )
    else:
        base_params.append("const g_t *const *const RSTR points")

    material_params = _form_material_parameter_declarations(form) + quadrature_fields.mesh_parameters(
        quadrature_fields.quadrature_field_streams(form)
    )
    field_params = []
    if uses_current:
        field_params.append("const ptrdiff_t u_stride")
        field_params.extend(
            "const s_t *const RSTR u%s" % _component_name(d)
            for d in range(n_field_components)
        )
    if uses_direction:
        field_params.append("const ptrdiff_t h_stride")
        field_params.extend(
            "const s_t *const RSTR h%s" % _component_name(d)
            for d in range(n_field_components)
        )
    # The output's shape is `plans.form_emission.mesh_output`; only how C
    # declares a pointer is this emitter's business.  A scalar output carries no
    # element stride, which is the plan's `stride` being empty.
    output = mesh_output_shape(form)
    output_params = tuple(
        "const ptrdiff_t %s" % name for name in (output.stride,) if name
    ) + tuple(
        "s_t *const RSTR %s" % name
        for name in _OUTPUT_ABI_BUFFERS[form_accumulation(form)](
            n_field_components, _component_name
        )
    )

    impl_params = tuple(
        with_team_element_range(
            tuple(base_params)
            + tuple(material_params)
            + tuple(field_params)
            + tuple(output_params),
            current_target(),
        )
    )
    wrapper_params = tuple(
        param.replace("g_t", "geom_t").replace("g_t", "geom_t")
        for param in impl_params
    )
    return impl_params, wrapper_params


def _append_mesh_operator_stream_arrays(
    lines,
    form,
    dim,
    n_nodes,
    compact_stream_buffers,
    stream_shape_order,
    uses_current,
    uses_direction,
):
    """The stream pointer arrays a mesh operator hands its block kernel.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.  It reads
    eight values and writes only to `lines`, which is what makes it safe to
    move: nothing it computes is read further down.
    """
    n_field_components = form_n_field_components(form, dim)
    if compact_stream_buffers:
        lines.append("")
        for field, read in (("u", uses_current), ("h", uses_direction)):
            if read:
                lines.extend(
                    _ordered_stream_pointer_array_lines(
                        "const s_t *",
                        "b%s_streams" % field,
                        "b%s_data" % field,
                        n_field_components,
                        stream_shape_order,
                        "    ",
                    )
                )
        lines.extend(
            _BLOCK_OUTPUT_STREAM_ARRAY[form_accumulation(form)](
                form, n_field_components, n_nodes, stream_shape_order,
            )
        )


def _per_shape_block_output_stream_array(form, n_field_components, n_nodes, stream_shape_order):
    """The pointer array the block writes its per-shape output through."""
    return _ordered_stream_pointer_array_lines(
        "s_t *", "bout_streams", "bout_data", n_field_components, stream_shape_order, "    "
    )


#: The output pointer arrays a block declares.  A scalar accumulator has none --
#: an empty sequence, which emits nothing without anyone deciding not to.
_BLOCK_OUTPUT_STREAM_ARRAY = {
    FormAccumulation.SCALAR: (
        lambda form, n_field_components, n_nodes, order: []
    ),
    FormAccumulation.PER_POINT: (
        lambda form, n_field_components, n_nodes, order: []
    ),
    FormAccumulation.PER_SHAPE: _per_shape_block_output_stream_array,
}


#: How a mesh kernel's block reaches the mesh: the two are different operations
#: rather than one at two sizes.  A scalar accumulator adds its lane into the
#: element's slot; a per-shape output scatters through the connectivity, which
#: is an indirect write and needs the atomics the target supplies.  Which
#: applies is `plans.form_emission.form_accumulation`.
def _scalar_output_scatter(lines, form, dim, n_nodes, n_field_components,
                           compact_stream_buffers, work_item, source_builder):
    """One accumulator per element, written where the element is."""
    lines.extend(_work_item_loop_lines(source_builder, "    "))
    lines.append("      value[evb + %s] += bvalue[%s];" % (work_item, work_item))
    lines.append("    }")


def _per_shape_output_scatter(lines, form, dim, n_nodes, n_field_components,
                              compact_stream_buffers, work_item, source_builder):
    """One contribution per shape function, scattered through the connectivity."""
    if compact_stream_buffers:
        lines.append("    s_t *const out_components[NC] = {%s};" % ", ".join("out%s" % _component_name(d) for d in range(n_field_components)))
        # The row of the output tile this (shape, component) accumulates, named
        # above the scatter loop: the offset into the tile is the same for every
        # element of the block.
        output_rows, output_row = _hoisted_row(
            "const s_t *const RSTR",
            "bout_row",
            "bout_data[shape * NC + d]",
            "        ",
        )
        lines.extend(
            [
                "",
                "    for (int shape = 0; shape < NS; ++shape) {",
                "      const idx_t *const RSTR ev_shape = &ev[%s];" % c_product("shape", *_width_factors()),
                "      for (int d = 0; d < NC; ++d) {",
                *output_rows,
                *_scatter_add_lines(
                    source_builder,
                    "out_components[d]",
                    lambda index: "ev_shape[%s] * out_stride" % index,
                    output_row + "%s",
                    "        ",
                ),
                "      }",
                "    }",
            ]
        )
    else:
        for shape in range(n_nodes):
            for d in range(dim):
                component = _component_name(d)
                lines.extend(
                    list(
                        _scatter_add_lines(
                            source_builder,
                            "out%s" % component,
                            _ev_node(shape),
                            "bout%s%d%%s" % (component, shape),
                            "    ",
                        )
                    )
                    + [""]
                )


_OUTPUT_SCATTER = {
    FormAccumulation.SCALAR: _scalar_output_scatter,
    FormAccumulation.PER_SHAPE: _per_shape_output_scatter,
    # The block wrote the integration-point streams; there is nothing to move.
    FormAccumulation.PER_POINT: lambda *args: None,
}


def _append_mesh_operator_scalar_output(
    lines,
    form,
    dim,
    n_nodes,
    compact_stream_buffers,
    work_item,
    source_builder,
):
    """How a 0-form returns its single accumulated value.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.  The guard
    stays inside because it is what the block is: everything here exists
    only for a form that accumulates a scalar rather than scattering to
    shape functions.  Seven inputs, and nothing it binds is read further
    down.
    """
    n_field_components = form_n_field_components(form, dim)
    _OUTPUT_SCATTER[form_accumulation(form)](
        lines, form, dim, n_nodes, n_field_components,
        compact_stream_buffers, work_item, source_builder,
    )


def _append_mesh_operator_compact_buffers(
    compact_coordinate_buffers,
    compact_stream_buffers,
    dim,
    form,
    geometry_mode,
    lines,
    n_nodes,
    uses_current,
    uses_direction
):
    """The compacted per-element buffers a mesh operator stages into.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.  Its loop
    variables shadow names the function reuses further down, which is why
    the automated escape check flagged them; they do not escape, and the
    byte-identity gate is what settles that rather than the reading.
    """
    if compact_stream_buffers:
        if uses_current:
            lines.append("    s_t bu_data[NS * NC]%s;" % current_target().work_item_extent())
        if uses_direction:
            lines.append("    s_t bh_data[NS * NC]%s;" % current_target().work_item_extent())
        output = mesh_output_shape(form)
        lines.extend(
            "    s_t %s%s%s;"
            % (
                block,
                "".join("[%s]" % extent for extent in output.extents),
                current_target().work_item_extent(),
            )
            for block in (output.block,)
            if block
        )
        if compact_coordinate_buffers:
            lines.append("    s_t bcoordinate_data[NS * ND]%s;" % _wi_extent())
    elif compact_coordinate_buffers:
        lines.append("    s_t bcoordinate_data[NS * ND]%s;" % _wi_extent())
    elif geometry_mode == "isoparametric":
        for stream in _coordinate_stream_names(dim, n_nodes):
            lines.append("    s_t b%s%s;" % (stream, _wi_extent()))


def _append_mesh_operator_isoparametric_flux(
    coordinate_streams_name,
    dim,
    element_inputs,
    form,
    geometry_mode,
    lines,
    local_prefix,
    n_nodes,
    quadrature_rule,
    reference_inputs,
    reference_prefix,
    source_builder,
    tensor_grad_name,
    tensor_shape_name,
    use_reference_gradient_vectors,
    use_tensor_product_geometry,
):
    """The isoparametric geometry and deferred-flux staging.

    The largest remaining block, and the one where the two axes this
    function weaves together actually meet: it runs only for an
    isoparametric element whose form defers its flux.  Sixteen inputs is a
    lot, and it is the honest measure of how coupled this was.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.
    """
    if (
        geometry_mode == "isoparametric"
        and form.weak_form is not None
        and use_tensor_product_geometry
    ):
        lines.append("")
        lines.extend(
            tensor_product_gradient_isoparametric_geometry_lines(
                dim_name="ND",
                dim=dim,
                n_shape=n_nodes,
                n_qp=quadrature_rule.n_qp,
                local_prefix=local_prefix,
                coordinate_streams="bcoordinate_data",
                contiguous_coordinate_streams=True,
                adjugate_target=lambda component, index: (
                    "badj%d[%s]" % (component, index)
                ),
                determinant_target=lambda index: (
                    "bdet0[%s]" % index
                ),
                adjugate_streams=tuple(
                    "badj%d" % component
                    for component in range(dim * dim)
                ),
                determinant_stream="bdet0",
                shape_name=tensor_shape_name,
                grad_name=tensor_grad_name,
            )
        )
    elif geometry_mode == "isoparametric" and form.weak_form is not None:
        lines.extend(["", *quadrature_scope_lines(quadrature_rule.element_type, "    ")])
        if use_tensor_product_geometry:
            lines.extend(tensor_product_q_index_lines(dim, "      "))
        lines.extend(
            _sfem_soa_isoparametric_geometry_lines(
                dim,
                n_nodes,
                quadrature_rule,
                use_tensor_product_geometry,
                use_reference_gradient_vectors,
                reference_inputs,
                q_major=form.weak_form is not None,
                reference_prefix=reference_prefix,
                source_builder=source_builder,
                coordinate_streams=coordinate_streams_name,
            )
        )
        lines.append("    }")
    elif geometry_mode == "isoparametric":
        lines.extend(
            _sfem_soa_isoparametric_geometry_lines(
                dim,
                n_nodes,
                quadrature_rule,
                use_tensor_product_geometry,
                use_reference_gradient_vectors,
                reference_inputs,
                False,
                reference_prefix=reference_prefix,
                source_builder=source_builder,
                coordinate_streams=coordinate_streams_name,
            )
        )
    elif geometry_mode == "affine":
        lines.extend(
            _sfem_soa_affine_geometry_stream_lines(
                source_builder,
                element_inputs,
                "    ",
            )
        )


def _append_mesh_operator_compact_stream_buffers(
    geometry_mode,
    lines,
    omit_reference_basis_inputs,
    prefix,
    quadrature_rule,
    reference_inputs,
    use_reference_gradient_vectors,
    use_tensor_product_reference,
    integrated=True,
    reads_point_tables=False,
):
    """The compacted stream buffers a mesh operator stages into.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.
    """
    lines.extend(
        _sfem_soa_mesh_reference_alias_lines(
            prefix,
            quadrature_rule,
            reference_inputs,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            geometry_mode,
            emit_reference_basis=(
                not omit_reference_basis_inputs or geometry_mode == "isoparametric"
            ),
            integrated=integrated,
            reads_point_tables=reads_point_tables,
        )
    )


def _append_mesh_operator_stream_buffer_views(
    compact_stream_buffers,
    dim,
    form,
    lines,
    n_nodes,
    source_builder,
    uses_current,
    uses_direction,
    work_item,
):
    """The per-element views a compacted stream layout is read through.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.
    """
    n_field_components = form_n_field_components(form, dim)
    if compact_stream_buffers:
        if uses_current:
            lines.append("    const s_t *const u_components[NC] = {%s};" % ", ".join("u%s" % _component_name(d) for d in range(n_field_components)))
        if uses_direction:
            lines.append("    const s_t *const h_components[NC] = {%s};" % ", ".join("h%s" % _component_name(d) for d in range(n_field_components)))
        lines.extend(
            [
                "",
            ]
        )
        # One row of each tile per (shape, component), named above the lane loop:
        # the offset into the tile does not depend on the element, so computing it
        # per element is arithmetic the vectorised loop pays for nothing.
        current_rows, current_row = _hoisted_row(
            "s_t *const RSTR", "bu_row", "bu_data[shape * NC + d]", "        "
        )
        direction_rows, direction_row = _hoisted_row(
            "s_t *const RSTR", "bh_row", "bh_data[shape * NC + d]", "        "
        )
        lines.extend(
            [
                "    for (int shape = 0; shape < NS; ++shape) {",
                "      const idx_t *const RSTR ev_shape = &ev[%s];" % c_product("shape", *_width_factors()),
                "      for (int d = 0; d < NC; ++d) {",
            ]
        )
        lines.extend(current_rows if uses_current else [])
        lines.extend(direction_rows if uses_direction else [])
        lines.extend(
            [
                *_work_item_loop_lines(source_builder, "        "),
                "          const idx_t node = ev_shape[%s];" % work_item,
            ]
        )
        if uses_current:
            lines.append("          %s%s = u_components[d][node * u_stride];" % (current_row, _wi_slot()))
        if uses_direction:
            lines.append("          %s%s = h_components[d][node * h_stride];" % (direction_row, _wi_slot()))
        lines.extend(["        }", "      }", "    }"])
        # One loop per extent the plan states, innermost the lane loop.  A
        # scalar output has no extents and gets the lane loop alone, which is
        # the same text the two branches here used to spell separately.
        lines.extend(
            _zero_fill_lines(mesh_output_shape(form), source_builder, work_item)
        )
    else:
        lines.extend([""])
        lines.extend(_work_item_loop_lines(source_builder, "    "))
        for shape in range(n_nodes):
            for d in range(dim):
                component = _component_name(d)
                if uses_current:
                    lines.append(
                        "      bu%s%d%s = u%s[ev[%s] * u_stride];"
                        % (component, shape, _wi_slot(), component, _ev_slot(shape))
                    )
                if uses_direction:
                    lines.append(
                        "      bh%s%d%s = h%s[ev[%s] * h_stride];"
                        % (component, shape, _wi_slot(), component, _ev_slot(shape))
                    )
        for stream in _output_stream_names(form, n_field_components, n_nodes):
            lines.append("      b%s%s = s_t(0);" % (stream, _wi_slot()))
        lines.append("    }")


def _zero_lane_block_lines(source_builder, indent, targets, work_item):
    """One lane loop that zeroes every target, instead of one loop per target.

    The lane loop is the vectorised inner loop, so opening a fresh one per
    component emitted a `#pragma omp simd` region per component for a set of
    stores that belong in one.  A three-dimensional Jacobian produced nine of
    them in a row, a two-dimensional one four, and the reference-gradient
    accumulators three; across the tree there were 2173 such single-statement
    loops.  The stores are the same, the loop and the pragma are paid once.
    """
    if not targets:
        return []
    lines = list(_work_item_loop_lines(source_builder, indent))
    lines.extend(
        "%s  %s%s = s_t(0);" % (indent, target, _wi_slot()) for target in targets
    )
    lines.append("%s}" % indent)
    return lines


def _append_mesh_operator_isoparametric_jacobian(
    compact_coordinate_buffers,
    dim,
    geometry_mode,
    identity_stream_shape_order,
    lines,
    n_nodes,
    source_builder,
    work_item,
):
    """The Jacobian an isoparametric element builds from its coordinates.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.
    """
    if geometry_mode == "isoparametric":
        if compact_coordinate_buffers:
            lines.append("    const g_t *const coordinate_components[ND] = {%s};" % ", ".join(_component_name(d) for d in range(dim)))
            lines.extend(
                [
                    "",
                    "    for (int shape = 0; shape < NS; ++shape) {",
                    *(["      const idx_t *const RSTR ev_shape = &ev[%s];" % c_product("shape", *_width_factors())] if identity_stream_shape_order else ["      const idx_t *const RSTR coordinate_element_shape = coordinate_elements[shape];"]),
                    "      for (int d = 0; d < ND; ++d) {",
                    *_hoisted_row(
                        "s_t *const RSTR",
                        "bcoordinate_row",
                        "bcoordinate_data[shape * ND + d]",
                        "        ",
                    )[0],
                    *_work_item_loop_lines(source_builder, "        "),
                    "          %s%s = coordinate_components[d][%s];"
                    % (
                        _hoisted_row(
                            "s_t *const RSTR",
                            "bcoordinate_row",
                            "bcoordinate_data[shape * ND + d]",
                            "        ",
                        )[1],
                        _wi_slot(),
                        "ev_shape[%s]" % work_item
                        if identity_stream_shape_order
                        else "coordinate_element_shape[evb + %s]" % work_item,
                    ),
                    "        }",
                    "      }",
                    "    }",
                ]
            )
        else:
            lines.extend([""])
            lines.extend(_work_item_loop_lines(source_builder, "    "))
            for shape in range(n_nodes):
                for d in range(dim):
                    stream = "%s%d" % (_component_name(d), shape)
                    lines.append(
                        "      b%s%s = %s[ev[%s]];"
                        % (stream, _wi_slot(), _component_name(d), _ev_slot(shape))
                    )
            lines.append("    }")


def _macro_traversal_lines(
    form,
    form_name,
    function_name,
    block_name,
    dim,
    n_nodes,
    n_qp,
    prefix,
    local_prefix,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_tensor_product_geometry,
    use_reference_gradient_vectors,
    omit_reference_basis_inputs,
    vector_size,
    geometry_mode,
    uses_current,
    uses_direction,
    material_parameter_names,
    source_builder,
    n_field_components,
    metric,
    stream_shape_order,
    public_params,
    walks,
    weights=(),
    matrix_core_launch=None,
):
    """The mesh kernel of a form that walks its mesh (`plans/macro_traversal.py`): the kernel of
    macro elements, and at level 1 that of a mesh of elements, whose entry point launches the apply
    on the matrix units first where there is a `matrix_core_launch`."""
    lines = []
    components = tuple(_component_name(d) for d in range(n_field_components))
    streams = quadrature_fields.quadrature_field_streams(form)
    reference_prefix = "%s_" % geometry_mode
    is_affine = geometry_mode == "affine"
    geometry_streams = tuple(
        stream
        for array_input in _packed_affine_geometry_inputs(dim, metric)
        for stream in _soa_array_stream_names(array_input)
    )
    for plan in walks:
        walk_name = function_name.replace("_%s_" % form_name, "_%s_macro_" % form_name)
        call_args = _staged_block_call_arguments(
            dim,
            metric,
            is_affine,
            reference_inputs,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            omit_reference_basis_inputs,
            reference_prefix,
            material_parameter_names,
            streams,
        )
        reference_lines = _sfem_soa_mesh_reference_alias_lines(
            prefix,
            quadrature_rule,
            reference_inputs,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            geometry_mode,
            emit_reference_basis=not (is_affine and omit_reference_basis_inputs),
        )
        block_geometry_lines = [
            line
            for _geometry in plan.computed_geometry
            for line in _staged_block_geometry_lines(
                dim,
                n_nodes,
                quadrature_rule,
                local_prefix,
                reference_inputs,
                use_tensor_product_reference,
                use_tensor_product_geometry,
                use_reference_gradient_vectors,
                reference_prefix,
                source_builder,
            )
        ]
        block = "%s%s(%%s);" % (block_name, _block_template_arguments(omit_reference_basis_inputs, _width_factors()))
        lines.extend(
            _WALK_BY_DEVICE[plan.on_device](
                plan,
                walk_name,
                function_name,
                public_params,
                components,
                dim,
                n_nodes,
                n_qp,
                geometry_streams,
                _MACRO_GEOMETRY_PARAMETER[is_affine](metric),
                material_parameter_names,
                reference_lines,
                block_geometry_lines,
                lambda outputs: block % ", ".join(call_args + list(outputs)),
                stream_shape_order,
                streams,
                source_builder,
                weights,
                lambda scalar_type, order: _matrix_core_apply_launch_lines(
                    matrix_core_launch, scalar_type, material_parameter_names, dim, order=order
                ),
            )
        )
    return lines


def _host_walk_lines(
    plan,
    walk_name,
    function_name,
    public_params,
    components,
    dim,
    n_nodes,
    n_qp,
    geometry_streams,
    geometry_parameter,
    material_parameter_names,
    reference_lines,
    block_geometry_lines,
    block_call,
    shape_order,
    streams,
    source_builder,
    _weights,
    _launch_ahead,
):
    return macro_kernel_lines(
        plan,
        walk_name,
        components,
        dim,
        n_nodes,
        n_qp,
        geometry_streams,
        geometry_parameter,
        material_parameter_names,
        reference_lines,
        block_geometry_lines,
        block_call,
        source_builder,
        streams=streams,
        entry_points=plan.macro_entries,
    ) + list(
        mesh_entry_point_lines(
            plan,
            walk_name,
            function_name,
            (*public_params, *(param for _output in plan.nodal_outputs for param in NODE_SHARING_PARAMETERS)),
            shape_order,
            geometry_streams,
            material_parameter_names,
            streams,
            components,
            lambda scalar_type: [
                *(
                    argument
                    for _output in plan.nodal_outputs
                    for argument in (
                        "out_stride",
                        *("(%s *)out%s" % (scalar_type, component) for component in components),
                        *NODE_SHARING_ARGUMENTS,
                    )
                ),
                *(
                    argument
                    for _output in plan.steps_outputs
                    for argument in ("nsteps", "(const %s *)steps" % scalar_type, "(%s *)value" % scalar_type)
                ),
            ],
        )
    )


def _device_walk_lines(
    plan,
    walk_name,
    function_name,
    public_params,
    components,
    dim,
    n_nodes,
    n_qp,
    geometry_streams,
    geometry_parameter,
    material_parameter_names,
    reference_lines,
    block_geometry_lines,
    block_call,
    shape_order,
    streams,
    _source_builder,
    weights,
    launch_ahead,
):
    return device_walk_lines(
        plan,
        walk_name,
        function_name,
        (*public_params, *(ENERGY_SUMS_PARAMETER for _output in plan.steps_outputs)),
        components,
        dim,
        n_nodes,
        n_qp,
        geometry_streams,
        geometry_parameter,
        material_parameter_names,
        reference_lines,
        block_geometry_lines,
        block_call,
        shape_order,
        streams=streams,
        weights=weights_lines(weights, geometry_streams),
        launch_ahead=launch_ahead,
    )


_WALK_BY_DEVICE = {False: _host_walk_lines, True: _device_walk_lines}


#: The geometry a macro-element kernel is handed: the cached metric or Jacobian of its
#: first shape of micro element, `[component][element]`, or the coordinates.  The
#: operator reads which from the name.
_MACRO_GEOMETRY_PARAMETER = {
    True: lambda metric: "g_mets" if metric is not None else "g_jacs",
    False: lambda metric: "points",
}


def _append_mesh_operator_packed_entry_points(
    block_name,
    dim,
    effective_vector_size,
    form,
    function_name,
    geometry_mode,
    identity_stream_shape_order,
    lines,
    local_prefix,
    material_parameter_names,
    n_nodes,
    n_qp,
    omit_reference_basis_inputs,
    prefix,
    quadrature_rule,
    reference_inputs,
    source_builder,
    stream_shape_order,
    use_reference_gradient_vectors,
    use_tensor_product_geometry,
    use_tensor_product_reference,
    uses_current,
    uses_direction,
    n_field_components=None,
    metric=None,
    metric_block_name=None,
    expanded_plan=None,
):
    """The packed entry points a 1- or 2-form additionally publishes.

    Lifted out of `_sfem_soa_mesh_operator_function` unchanged.
    """
    n_field_components = dim if n_field_components is None else n_field_components
    if form.name in ("gradient", "apply"):
        lines.extend(
            _sfem_soa_packed_apply_public_wrappers(
                function_name=function_name,
                form_name=form.name,
                dim=dim,
                n_nodes=n_nodes,
                n_qp=n_qp,
                prefix=prefix,
                local_prefix=local_prefix,
                # The metric block when the contraction factors through it; its
                # reference gradients are folded into the plan, so it takes no
                # reference basis data either.
                block_name=block_name if metric is None else metric_block_name,
                quadrature_rule=quadrature_rule,
                reference_inputs=reference_inputs,
                use_tensor_product_reference=use_tensor_product_reference,
                use_tensor_product_geometry=use_tensor_product_geometry,
                use_reference_gradient_vectors=use_reference_gradient_vectors,
                omit_reference_basis_inputs=(
                    True if metric is not None else omit_reference_basis_inputs
                ),
                stream_shape_order=stream_shape_order,
                identity_stream_shape_order=identity_stream_shape_order,
                vector_size=effective_vector_size,
                geometry_mode=geometry_mode,
                uses_current=uses_current,
                uses_direction=uses_direction,
                material_parameter_names=material_parameter_names,
                source_builder=source_builder,
                n_field_components=n_field_components,
                metric=metric,
                expanded_plan=expanded_plan,
                quadrature_streams=quadrature_fields.quadrature_field_streams(form),
                merged_loop=_PACKED_ELEMENT_LOOP[
                    geometry_variant_plan(form.weak_form, quadrature_rule).packed_element_loop
                ](form, dim, quadrature_rule, MERGED_LOOP_LANES, source_builder),
            )
        )


def _expanded_simplex_metric_body(plan, source_builder):
    """The direct element loop a lowest-order simplex calls for, or None.

    The rule in ``plans.evaluation_strategy`` says a lowest-order simplex is
    evaluated in closed form: no quadrature loop, no reference tables, and --
    the part that was missing here -- no blocking.  The general body stages
    every element through ``VS``-wide stack arrays: it gathers the
    connectivity, gathers the field, zeroes the output block, builds two arrays
    of pointers into those blocks, copies six geometry streams, calls through
    the pointer arrays, and scatters back.  On a HEX8 that staging is amortised
    over 8 nodes, 3 components and 8 quadrature points.  On a TET4 carrying one
    scalar per node it is the whole cost: measured on the same operator, the
    same element and the same mesh, the blocked kernel ran at 21 MDOF/s and
    this one runs at 44.

    So this is not a fast path bolted on beside the general one.  It is the
    strategy the element already asked for, applied to the mesh loop as well as
    to the element body -- and its arithmetic is printed from
    ``p1_simplex_metric_apply_plan``, the same plan the residual emitter
    prints, so the two formulations emit one kernel rather than two maintained
    copies of it.

    Reached only when ``plans.affine_element_kernel`` produced a plan; the
    table below routes the other case, so this only spells the result.
    """
    from codegen.framework.plans.form_transformations import (
        symmetric_metric_component_count,
    )

    dim = plan.dim
    scale = _sfem_ccode(plan.scale)
    scatter = _target_scatter_add_lines(source_builder)
    lines = [discard_unused("nnodes", indent="  "), discard_unused("nelements", indent="  "), ""]
    lines.extend(source_builder.element_loop_lines("  "))
    lines.extend(
        "    const idx_t ev%d = elements[%d][element];" % (shape, shape)
        for shape in range(plan.n_shape)
    )
    lines.extend(
        "    const s_t u%d = %sx[ev%d * %s_stride];"
        % (shape, plan.input_prefix, shape, plan.input_prefix)
        for shape in range(plan.n_shape)
    )
    for component in range(symmetric_metric_component_count(dim)):
        value = "s_t(g_met%d[element])" % component
        if scale != "1":
            value = "%s * %s" % (scale, value)
        lines.append("    const s_t fff%d = %s;" % (component, value))
    lines.extend(
        "    const s_t %s = %s;" % (symbol, _sfem_ccode(expression))
        for symbol, expression in plan.kernel.temporaries
    )
    for shape, expression in enumerate(plan.kernel.outputs):
        lines.append(
            "    const s_t e%d = %s;" % (shape, _sfem_ccode(expression))
        )
        lines.extend(
            scatter("outx[ev%d * out_stride]" % shape, "e%d" % shape, "    ")
        )
    lines.extend(["  }", "", *source_builder.success_return_lines()])
    return lines


#: Whether the element's strategy produced a closed-form mesh loop decides
#: which body is spelled.  A table rather than a conditional, for the reason
#: `_METRIC_BODY_BY_WRITES_PER_SHAPE` above is one: the choice belongs to the
#: plan, and emission looks the answer up rather than making it again.
_MESH_OPERATOR_BODY_BY_EXPANDED = {
    True: lambda plan, source_builder: _expanded_simplex_metric_body(
        plan, source_builder
    ),
    False: lambda plan, source_builder: None,
}


def _target_scatter_add_lines(source_builder):
    """A scatter-add spelled by the bound target rather than by a literal."""
    target = getattr(source_builder, "target", None)
    if target is None or not hasattr(target, "scatter_add_lines"):
        return lambda lhs, rhs, indent: ["%s%s += %s;" % (indent, lhs, rhs)]
    return lambda lhs, rhs, indent: list(target.scatter_add_lines(lhs, rhs, indent))



@contextlib.contextmanager
def _product_in_a_team(form, source_builder):
    """The builder the operator's product is emitted with.

    The product (form `apply`) is what a solver applies in its Krylov loop, on
    the threads of the region the solver opened (sfem_TeamOperator.hpp): its
    bodies are team bodies (`TargetPlatform.team_body`), and its entry points
    come as the region-opening name and its `_team` twin
    (`runtime_typed_entry_point_lines`).  Every other form, and a target without
    regions, keeps the builder it was given (`kernel_target`).
    """
    target = kernel_target(form, source_builder.target)
    with use_target(target):
        yield dataclass_replace(source_builder, target=target)


def _sfem_soa_mesh_operator_function(
    form,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    local_prefix,
    array_inputs,
    quadrature_rule,
    basis_family=None,
    geometry_family=None,
    geometry_mode="affine",
    matrix_format_plan=None,
    source_builder=None,
):
    n_field_components = form_n_field_components(form, dim)
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    work_item = _work_item_index(source_builder)
    effective_vector_size = source_builder.effective_vector_size(vector_size)
    if geometry_mode not in ("affine", "isoparametric"):
        raise ValueError("mesh geometry_mode must be 'affine' or 'isoparametric'")
    material_parameter_names = form_material_parameter_names(form)

    function_name = _sfem_soa_mesh_public_function_name(
        prefix,
        form.name,
        quadrature_rule,
        geometry_mode,
    )
    implementation_name = "%s_impl" % function_name
    block_name = "%s_%s_block" % (local_prefix, form.name)
    specialized_prefix = _constant_p1_specialized_local_prefix(
        local_prefix,
        quadrature_rule,
    )
    if specialized_prefix is not None and form.weak_form is not None:
        block_name = "%s_%s_block" % (specialized_prefix, form.name)
    # The affine variant of a metric-carrying form reads the cached metric.
    # The isoparametric one cannot: it builds its geometry from coordinates and
    # holds an adjugate, so it keeps the general kernel.  This is the one place
    # the two modes take different arguments for the same form.
    metric = geometry_variant_plan(
        form.weak_form,
        quadrature_rule,
        specialized=geometry_mode == "affine" and specialized_prefix is not None,
    ).cached_metric
    # The packed entry points build their own adjugate arguments and have not
    # been converted, so they keep the general block.  Only the kernel whose
    # arguments are built below moves to the metric one.
    general_block_name = block_name
    cached_metric = metric
    if metric is not None:
        block_name = "%s_metric_%s_block" % (specialized_prefix, form.name)
        array_inputs = _metric_array_inputs(array_inputs, dim)
    # The exact affine kernel of an element that has one: another block, with the
    # geometry it reads, and nothing of the rule.
    affine_plans = _mesh_affine_mode_plans(form, local_prefix, quadrature_rule, geometry_mode)
    for affine_plan in affine_plans:
        general_block_name = block_name = affine_plan.block_name
        metric = affine_plan.metric_scale
        array_inputs = _affine_mode_mesh_inputs(affine_plan, array_inputs, dim)
    element_inputs = _sfem_soa_element_inputs(array_inputs)
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    use_tensor_product_reference = _use_tensor_product_reference(
        quadrature_rule,
        reference_inputs,
        basis_family,
    )
    use_tensor_product_geometry = (
        geometry_mode == "isoparametric"
        and is_tensor_product_family(geometry_family)
    )
    use_reference_gradient_vectors = (
        not use_tensor_product_reference
        and len(reference_inputs) == 1
        and reference_inputs[0].name == "grad_ref"
    )
    omit_reference_basis_inputs = (
        specialized_prefix is not None
        and form.weak_form is not None
        and not use_tensor_product_reference
    ) or bool(affine_plans)
    compact_stream_buffers = form.weak_form is not None
    compact_coordinate_buffers = geometry_mode == "isoparametric"
    uses_current = form_reads_current(form, default=True)
    uses_direction = form_reads_direction(form, default=form.has_direction)
    stream_shape_order = (
        _tensor_product_stream_shape_order(quadrature_rule, dim, n_nodes)
        if use_tensor_product_reference
        else tuple(range(n_nodes))
    )
    identity_stream_shape_order = tuple(stream_shape_order) == tuple(range(n_nodes))
    coordinate_streams_name = "bcoordinate_data"

    impl_params, wrapper_params = _mesh_operator_parameters(
        form,
        dim,
        geometry_mode,
        element_inputs,
        uses_current,
        uses_direction,
    )

    expanded_plan = expanded_simplex_metric_plan(
        cached_metric,
        dim,
        n_nodes,
        n_qp,
        n_field_components,
        writes_per_shape(form),
        uses_current,
        uses_direction,
    )
    expanded_body = _MESH_OPERATOR_BODY_BY_EXPANDED[expanded_plan is not None](
        expanded_plan, source_builder
    )

    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        source_builder.mesh_template_line(geometry_mode, _width_parameters()),
        source_builder.mesh_function_line(implementation_name),
    ]
    lines.extend(parameter_list_lines(impl_params))
    implementation_start = len(lines)
    lines.extend(
        [
            ") {",
            kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_nodes, indent="  "),
            discard_unused("nnodes", indent="  "),
            discard_unused("nelements", indent="  "),
        ]
    )
    if geometry_mode == "isoparametric":
        for d in range(dim):
            lines.append(
                "  const g_t *const RSTR %s = points[%d];"
                % (_component_name(d), d)
            )
        if compact_coordinate_buffers:
            lines.extend(
                _ordered_element_pointer_array_lines(
                    "idx_t",
                    "coordinate_elements",
                    "elements",
                    stream_shape_order,
                    "  ",
                )
            )
    reference_prefix = "%s_" % geometry_mode
    tensor_shape_name = "%sshape_1d" % reference_prefix
    tensor_grad_name = "%sgrad_1d" % reference_prefix
    tensor_weight_name = "%sq_weight_1d" % reference_prefix
    scalar_weight_name = "%sq_weight" % reference_prefix
    _append_mesh_operator_compact_stream_buffers(
        geometry_mode,
        lines,
        omit_reference_basis_inputs,
        prefix,
        quadrature_rule,
        reference_inputs,
        use_reference_gradient_vectors,
        use_tensor_product_reference,
        integrated=form_is_integrated(form),
        reads_point_tables=form_contraction(form) is FormContraction.POINTWISE,
    )
    if use_tensor_product_reference:
        lines.extend(
            [
                kernel_constant("NQ1", "%d" % quadrature_rule.tensor_product_n_qp_1d, indent="  "),
                kernel_constant("NS1", "%d" % quadrature_rule.tensor_product_n_shape_1d, indent="  "),
            ]
        )
    lines.append("")
    lines.extend(source_builder.parallel_for_lines())
    lines.extend(source_builder.mesh_loop_lines())
    lines.append("    idx_t ev[%s];" % c_product(*(_width_factors() + ("NS",))))

    _append_mesh_operator_compact_buffers(
        compact_coordinate_buffers,
        compact_stream_buffers,
        dim,
        form,
        geometry_mode,
        lines,
        n_nodes,
        uses_current,
        uses_direction,
    )
    if geometry_mode == "isoparametric":
        for array_input in element_inputs:
            for stream in _soa_array_stream_names(array_input):
                extent = _BLOCK_BUFFER_EXTENT[form_contraction(form)]()
                lines.append("    s_t b%s%s;" % (stream, extent))
    if not compact_stream_buffers:
        if uses_current:
            for stream in _field_stream_names("u", n_field_components, n_nodes):
                lines.append("    s_t b%s%s;" % (stream, _wi_extent()))
        if uses_direction:
            for stream in _field_stream_names("h", n_field_components, n_nodes):
                lines.append("    s_t b%s%s;" % (stream, _wi_extent()))
        for stream in _output_stream_names(form, n_field_components, n_nodes):
            lines.append("    s_t b%s%s;" % (stream, _wi_extent()))

    lines.extend(
        [
            "",
            "    for (int element_node = 0; element_node < NS; ++element_node) {",
            "      const idx_t *const RSTR element_shape = elements[element_node] + evb;",
            "      idx_t *const RSTR ev_node = &ev[%s];" % c_product("element_node", *_width_factors()),
            *_work_item_loop_lines(source_builder, "      "),
            "        ev_node[%s] = element_shape[%s];" % (work_item, work_item),
            "      }",
            "    }",
        ]
    )

    _append_mesh_operator_isoparametric_jacobian(
        compact_coordinate_buffers,
        dim,
        geometry_mode,
        identity_stream_shape_order,
        lines,
        n_nodes,
        source_builder,
        work_item,
    )

    _append_mesh_operator_stream_buffer_views(
        compact_stream_buffers,
        dim,
        form,
        lines,
        n_nodes,
        source_builder,
        uses_current,
        uses_direction,
        work_item,
    )

    _append_mesh_operator_stream_arrays(
        lines,
        form,
        dim,
        n_nodes,
        compact_stream_buffers,
        stream_shape_order,
        uses_current,
        uses_direction,
    )

    # A pointwise form is contracted at each quadrature point, so its block call
    # sits inside a loop this opens, indents and closes below.  A deferred-flux
    # form is handed the whole element and opens nothing.
    lines.extend(
        _MESH_QUADRATURE_SCOPE[form_contraction(form)](
            quadrature_rule, dim, use_tensor_product_reference, tensor_weight_name
        )
    )

    _append_mesh_operator_isoparametric_flux(
        coordinate_streams_name,
        dim,
        element_inputs,
        form,
        geometry_mode,
        lines,
        local_prefix,
        n_nodes,
        quadrature_rule,
        reference_inputs,
        reference_prefix,
        source_builder,
        tensor_grad_name,
        tensor_shape_name,
        use_reference_gradient_vectors,
        use_tensor_product_geometry,
    )

    call_args = _count_args()
    # The expanded kernel reads no quadrature point, so it is handed neither
    # the stride between points nor, below, the weight table -- the same two
    # arguments its signature stopped naming.  Both are gated on the one flag,
    # so a call and a signature cannot disagree about them.
    call_args.extend(
        argument
        for argument in (
            _MESH_GEOMETRY_CALL_ARGUMENT[form_contraction(form)](geometry_mode),
        )
        if not omit_reference_basis_inputs
    )
    if geometry_mode == "affine":
        call_args.extend(
            _BLOCK_FMT % stream
            for array_input in element_inputs
            for stream in _soa_array_stream_names(array_input)
        )
    else:
        call_args.extend(
            _BLOCK_FMT % stream
            for array_input in element_inputs
            for stream in _soa_array_stream_names(array_input)
        )
    if omit_reference_basis_inputs:
        pass
    elif use_tensor_product_reference:
        call_args.extend((tensor_shape_name, tensor_grad_name))
    elif use_reference_gradient_vectors:
        call_args.extend(
            "%s%s" % (reference_prefix, _sfem_reference_gradient_vector_name(component))
            for component in range(dim)
        )
    else:
        call_args.extend("%s%s" % (reference_prefix, array_input.name) for array_input in reference_inputs)
    call_args.extend(
        argument
        for argument in (
            _MESH_WEIGHT_CALL_ARGUMENT[form_contraction(form)](
                use_tensor_product_reference, tensor_weight_name, scalar_weight_name
            ),
        )
        if not omit_reference_basis_inputs and form_is_integrated(form)
    )
    call_args.extend(material_parameter_names)
    call_args.extend(
        quadrature_fields.block_call_arguments(
            quadrature_fields.quadrature_field_streams(form), "evb", "nelements"
        )
    )
    if compact_stream_buffers:
        if uses_current:
            call_args.append("bu_streams")
        if uses_direction:
            call_args.append("bh_streams")
        call_args.extend(_OUTPUT_CALL_ARGUMENT[form_accumulation(form)])
    else:
        if uses_current:
            call_args.extend(_BLOCK_FMT % stream for stream in _field_stream_names("u", n_field_components, n_nodes))
        if uses_direction:
            call_args.extend(_BLOCK_FMT % stream for stream in _field_stream_names("h", n_field_components, n_nodes))
        call_args.extend(_BLOCK_FMT % stream for stream in _output_stream_names(form, n_field_components, n_nodes))
    call_indent = _MESH_BLOCK_CALL_INDENT[form_contraction(form)]
    lines.extend(
        [
            "",
            "%s%s%s(%s);"
            % (
                call_indent,
                block_name,
                _block_template_arguments(omit_reference_basis_inputs, _width_factors()),
                ", ".join(call_args),
            ),
        ]
    )
    lines.extend(_MESH_QUADRATURE_SCOPE_CLOSE[form_contraction(form)])
    lines.append("")

    _append_mesh_operator_scalar_output(
        lines,
        form,
        dim,
        n_nodes,
        compact_stream_buffers,
        work_item,
        source_builder,
    )

    lines.extend(
        [
            "  }",
            "",
            *source_builder.success_return_lines(),
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )

    if expanded_body is not None:
        # The element asked for the expanded strategy, and this is where it
        # reaches the mesh loop as well as the element body.  The general body
        # above is built and then dropped rather than skipped: it is two
        # hundred lines of straight-line emission that would have to be
        # extracted whole to be made conditional, and doing that as part of
        # this change would put an untested restructuring underneath a measured
        # one.  The cost is generator time, not emitted code.
        del lines[implementation_start:]
        lines.extend(
            [
                ") {",
                *expanded_body,
                "}",
                "",
                "} // namespace codegen",
                "} // namespace sfem",
                "",
            ]
        )


    walks = walk_plans(
        form,
        form.name,
        quadrature_rule.element_type,
        n_nodes,
        geometry_mode,
        uses_current,
        uses_direction,
        on_device=current_target().supports_device_kernels,
        line_table_points=quadrature_rule.n_qp * bool(use_tensor_product_reference and not omit_reference_basis_inputs),
        closed_form=bool(affine_plans),
    )
    wrapper_args = tuple(_cpp_argument_name(param) for param in wrapper_params)
    # The apply of a tensor-product element of the orders the plan admits runs on the FP64 matrix
    # units (`TENSOR_PRODUCT_MATRIX_CORE_APPLY_HEADER`), in double; the generated kernel stays float's
    # and the fallback.
    matrix_core_admitted = matrix_core_apply_launch_admits(
        form,
        dim,
        quadrature_rule,
        on_device=current_target().supports_device_kernels,
        tensor_product=use_tensor_product_reference,
        isoparametric=geometry_mode == "isoparametric",
        tensor_product_geometry=use_tensor_product_geometry,
    )
    matrix_core_launch = (
        TensorProductMatrixCoreLaunch(
            _sfem_soa_tensor_product_apply_point_name(local_prefix, form),
            quadrature_reference_owner(quadrature_rule, "shape_1d"),
            quadrature_reference_owner(quadrature_rule, "q_weight_1d"),
            quadrature_rule.tensor_product_n_qp_1d,
            quadrature_rule.tensor_product_n_shape_1d,
            n_field_components,
            geometry_mode == "isoparametric",
            uses_current,
        )
        if matrix_core_admitted
        else None
    )
    if matrix_core_launch is not None and metric is not None:
        raise ValueError("the matrix-core apply reads the adjugate, not a cached metric")
    lines.extend(
        runtime_typed_entry_point_lines(
            function_name,
            wrapper_params,
            lambda scalar_type, _positional: [
                *_matrix_core_apply_launch_lines(matrix_core_launch, scalar_type, material_parameter_names, dim),
                *source_builder.wrapper_call_lines(
                    implementation_name,
                    scalar_type,
                    _mesh_template_arguments(effective_vector_size),
                    cast_arguments(wrapper_params, wrapper_args, scalar_type),
                ),
            ],
            parameter_lines=parameter_list_lines,
        )
    )
    # A mesh kernel that is the walk at level 1 has no loop of its own: the one above is built
    # and then dropped, like the general body where the element is evaluated in closed form.
    for _loop in replaced_loops(walks):
        del lines[:]
    # Iterated, not tested: the plan says which packed layouts this element
    # publishes, and an element that publishes none simply does not enter the
    # loop.  A branch here would be emission choosing what to emit.
    variants = geometry_variant_plan(form.weak_form, quadrature_rule)
    packed_geometry = variants.packed_geometry[geometry_mode]
    for _packed_layout in variants.packed_mesh_layouts:
        _append_mesh_operator_packed_entry_points(
            general_block_name,
            dim,
            effective_vector_size,
            form,
            function_name.replace(
                "_%s" % abi_mesh_fragment(geometry_mode), "_%s" % abi_mesh_fragment(packed_geometry)
            ),
            packed_geometry,
            identity_stream_shape_order,
            lines,
            local_prefix,
            material_parameter_names,
            n_nodes,
            n_qp,
            omit_reference_basis_inputs,
            prefix,
            quadrature_rule,
            reference_inputs,
            source_builder,
            stream_shape_order,
            use_reference_gradient_vectors,
            use_tensor_product_geometry,
            use_tensor_product_reference,
            uses_current,
            uses_direction,
            n_field_components=n_field_components,
            metric=metric,
            metric_block_name=block_name,
            expanded_plan=expanded_plan,
        )
    lines.extend(
        _macro_traversal_lines(
            form,
            form.name,
            function_name,
            block_name,
            dim,
            n_nodes,
            n_qp,
            prefix,
            local_prefix,
            quadrature_rule,
            reference_inputs,
            use_tensor_product_reference,
            use_tensor_product_geometry,
            use_reference_gradient_vectors,
            omit_reference_basis_inputs,
            effective_vector_size,
            geometry_mode,
            uses_current,
            uses_direction,
            material_parameter_names,
            source_builder,
            n_field_components,
            metric,
            stream_shape_order,
            wrapper_params,
            walks,
            weights=tuple(weight for affine_plan in affine_plans for weight in affine_plan.lattice_weights()),
            matrix_core_launch=matrix_core_launch,
        )
    )
    return lines




def _expanded_simplex_metric_packed_body(plan, uses_current, uses_direction):
    """The pack's element loop, evaluated in closed form.

    The pack gather and the pack scatter are the packed traversal's reason for
    existing and are untouched; what this replaces is the block staging between
    them.  The general body walks the pack in ``VS`` slices, declaring
    two ``[NS * NC][VS]`` arrays and two arrays of
    pointers into them per slice, gathering, zeroing, calling through the
    pointers and scattering back.  On a TET4 carrying one scalar per node that
    staging is the whole cost, exactly as it was on the unpacked path.

    Writing straight into ``pk_out`` needs no atomic: the pack's scratch is
    thread-private, which is what the packed traversal buys.  The reduction to
    the global vector happens once per pack afterwards, and that code is shared.

    Returns ``None`` when the shape does not call for it; the table below routes
    the other case.
    """
    from codegen.framework.plans.form_transformations import (
        symmetric_metric_component_count,
    )

    scale = _sfem_ccode(plan.scale)
    prefix = plan.input_prefix
    if (prefix == "u") != bool(uses_current) or (prefix == "h") != bool(uses_direction):
        return None
    lines = [
        "      for (ptrdiff_t element = e_start; element < e_end; ++element) {",
    ]
    lines.extend(
        "        const uint16_t ev%d = elements[%d][element];" % (shape, shape)
        for shape in range(plan.n_shape)
    )
    lines.extend(
        "        const s_t u%d = pk_%s[ev%d];" % (shape, prefix, shape)
        for shape in range(plan.n_shape)
    )
    for component in range(symmetric_metric_component_count(plan.dim)):
        value = "s_t(g_met%d[element])" % component
        if scale != "1":
            value = "%s * %s" % (scale, value)
        lines.append("        const s_t fff%d = %s;" % (component, value))
    lines.extend(
        "        const s_t %s = %s;" % (symbol, _sfem_ccode(expression))
        for symbol, expression in plan.kernel.temporaries
    )
    for shape, expression in enumerate(plan.kernel.outputs):
        lines.append(
            "        const s_t e%d = %s;" % (shape, _sfem_ccode(expression))
        )
        lines.append("        pk_out[ev%d] += e%d;" % (shape, shape))
    lines.extend(["      }", ""])
    return lines


#: Whether the element's strategy produced a closed-form pack loop decides
#: which body is spelled, the same way `_MESH_OPERATOR_BODY_BY_EXPANDED` does
#: for the unpacked traversal.
_PACKED_BODY_BY_EXPANDED = {
    True: lambda plan, uses_current, uses_direction: (
        _expanded_simplex_metric_packed_body(plan, uses_current, uses_direction)
    ),
    False: lambda plan, uses_current, uses_direction: None,
}


def _merged_pack_loop_lines(form, dim, rule, lanes, source_builder):
    """A pack's element loop where a lane reads the pack itself.

    The element's algebra is the block's: the same body, told other places.
    """
    reference_gradients = constant_p1_simplex_reference_gradients(rule)
    n_shape = dim + 1
    n_components = form_n_field_components(form, dim)
    streams = quadrature_fields.quadrature_field_streams(form)
    fields = [
        field
        for field, read in (
            ("u", form_reads_current(form, default=True)),
            ("h", _weak_form_reads_direction(form)),
        )
        if read
    ]
    body = []
    _append_constant_p1_sfem_soa_weak_form_lines(
        body,
        form,
        dim,
        reference_gradients,
        source_builder,
        rule.weights[0],
        _pack_places(dim, source_builder),
    )
    return [
        *(
            "      const geom_t *const RSTR pack_%s = pk_coordinates + %d * max_nodes_per_pack;"
            % (_component_name(d), d)
            for d in range(dim)
        ),
        *(
            "      const s_t *const RSTR pack_%s%d = pk_%s + %d * max_nodes_per_pack;" % (field, d, field, d)
            for field in fields
            for d in range(n_components)
        ),
        kernel_constant("LANES", lanes, indent="      "),
        "      for (ptrdiff_t evb = e_start; evb < e_end; evb += LANES) {",
        "        const int ne = (int)MIN((ptrdiff_t)LANES, e_end - evb);",
        *(
            "        const uint16_t *const RSTR nodes%d = elements[%d] + evb;" % (shape, shape)
            for shape in range(n_shape)
        ),
        *quadrature_fields.stride_lines(streams, "nelements", "        "),
        "        s_t bout_data[NS * NC][LANES];",
        *("    %s" % line for line in body),
        *_pack_scatter_lines(source_builder),
        "      }",
        "",
    ]


def _pack_scatter_lines(source_builder):
    """A block's outputs added to the pack: a lane's node once, for all its components.

    Serial on purpose: two work items of one block can land on the same packed node, so
    this scope must not vectorize.
    """
    return [
        "        for (int shape = 0; shape < NS; ++shape) {",
        "          const uint16_t *const RSTR element_shape = elements[shape];",
        *work_item_scope_header_lines("          ", serial=True),
        "            const ptrdiff_t packed_node = element_shape[%s];" % _element_index(source_builder),
        "            for (int d = 0; d < NC; ++d) {",
        "              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d]%s;" % _wi_slot(),
        "            }",
        "          }",
        "        }",
    ]


#: The closed-form element loop of a pack, by the plan's `packed_element_loop`.
_PACKED_ELEMENT_LOOP = {
    "merged": _merged_pack_loop_lines,
    "staged": lambda form, dim, rule, lanes, source_builder: None,
}


def _packed_affine_geometry_inputs(dim, metric):
    """The geometry a packed affine kernel reads, in ABI order.

    The same question `_sfem_soa_mesh_operator_function` asks of the unpacked
    kernel, asked here so that the two answer alike: a form whose contraction
    factors through the cached metric reads the symmetric metric, and
    everything else reads the adjugate and the determinant.  The packed entry
    points were left on the adjugate when the unpacked ones moved, so a packed
    laplace ran the general contraction where the unpacked one ran the compact
    form -- 18 MDOF/s against 44 on the same element.
    """
    if metric is not None:
        return _metric_array_inputs((), dim)
    return (
        _adjugate_input(dim),
        sfem_soa_reference_input("det", 1, 1, 1),
    )



def _packed_precision_forwarders(public_base, signature, impl_name):
    """Two `extern "C"` entry points over one template.

    The packed emission path wrote the whole kernel out once per precision, with
    `using s_t = double;` or `using s_t = float;` at the top and the identical
    text below it.  Every other path in this emitter already emits one
    `template <typename s_t>` and forwards to it; these did not, so the same
    arithmetic existed twice and could drift.

    `signature` is the parameter list as emitted for the template -- it already
    speaks `s_t` -- so each entry point is that list with the concrete type
    substituted, and a call passing the parameters straight through.
    """
    import re as _re

    names = []
    for line in signature:
        match = _re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*,?\s*$", line)
        if not match:
            raise ValueError("could not read a parameter name from %r" % line)
        names.append(match.group(1))

    params = [line.strip().rstrip(",") for line in signature]
    return runtime_typed_entry_point_lines(
        public_base,
        params,
        lambda scalar_type, arguments: [
            "  return %s<%s>(%s);"
            % (impl_name, scalar_type, ", ".join(arguments)),
        ],
    )


def _sfem_soa_packed_apply_public_wrappers(
    function_name,
    form_name,
    dim,
    n_nodes,
    n_qp,
    prefix,
    local_prefix,
    block_name,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_tensor_product_geometry,
    use_reference_gradient_vectors,
    omit_reference_basis_inputs,
    stream_shape_order,
    identity_stream_shape_order,
    vector_size,
    geometry_mode,
    uses_current,
    uses_direction,
    material_parameter_names,
    source_builder,
    n_field_components=None,
    metric=None,
    expanded_plan=None,
    quadrature_streams=(),
    merged_loop=None,
):
    n_field_components = dim if n_field_components is None else n_field_components
    if geometry_mode not in ("affine", "isoparametric"):
        return []
    if getattr(source_builder, "operator_extension", "cpp") != "cpp":
        return []
    if form_name not in ("gradient", "apply"):
        return []
    if form_name == "apply" and not uses_direction:
        return []

    is_affine = geometry_mode == "affine"
    reference_prefix = "%s_" % geometry_mode
    lines = ["namespace sfem {", "namespace codegen {", ""]

    for pass_mode in ("one_pass", "two_pass"):
        two_pass = pass_mode == "two_pass"
        packed_token = "_%s_packed_two_pass_" % form_name if two_pass else "_%s_packed_" % form_name
        public_base = function_name.replace("_%s_" % form_name, packed_token)
        # One body, two entry points.  The body below already speaks `s_t`; it
        # was emitted once per precision only because the alias was bound to a
        # concrete type at the top instead of being a template parameter.
        for scalar_type in ("s_t",):
            suffix = ""
            public_name = "%s_impl" % public_base
            signature_start = len(lines)
            lines.extend(
                [
                    'extern "C" int %s(' % public_name,
                    *["    %s," % argument.declaration
                      for argument in PACKED_MESH_CORE_ARGUMENTS],
                ]
            )
            if two_pass:
                lines.extend(
                    [
                        "    %s," % argument.declaration
                        for argument in packed_mesh_ghost_reduce_arguments(scalar_type)
                    ]
                )
            if is_affine:
                for array_input in _packed_affine_geometry_inputs(dim, metric):
                    for stream in _soa_array_stream_names(array_input):
                        lines.append(
                            "    const geom_t *const RSTR %s," % abi_geometry_name(stream)
                        )
            else:
                lines.append("    const geom_t *const *const RSTR points,")
            lines.extend(
                "    const %s %s," % (scalar_type, parameter)
                for parameter in material_parameter_names
            )
            lines.extend(
                "    %s," % parameter
                for parameter in quadrature_fields.mesh_parameters(quadrature_streams, scalar_type)
            )
            if uses_current:
                lines.append("    const ptrdiff_t u_stride,")
                for d in range(n_field_components):
                    lines.append(
                        "    const %s *const RSTR u%s,"
                        % (scalar_type, _component_name(d))
                    )
            if uses_direction:
                lines.append("    const ptrdiff_t h_stride,")
                for d in range(n_field_components):
                    lines.append(
                        "    const %s *const RSTR h%s,"
                        % (scalar_type, _component_name(d))
                    )
            lines.append("    const ptrdiff_t out_stride,")
            for d in range(n_field_components):
                comma = "," if d + 1 < n_field_components else ""
                lines.append(
                    "    %s *const RSTR out%s%s"
                    % (scalar_type, _component_name(d), comma)
                )
            lines.extend(
                [
                    ") {",
                    "  using s_t = %s;" % scalar_type,
                    kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
                    kernel_constant("NQ", n_qp, indent="  "),
                    kernel_constant("NS", n_nodes, indent="  "),
                    kernel_constant("VS", vector_size, indent="  "),
                    discard_unused("nnodes", indent="  "),
                    "",
                ]
            )
            if not is_affine:
                for d in range(dim):
                    lines.append(
                        "  const geom_t *const RSTR %s = points[%d];"
                        % (_component_name(d), d)
                    )
                lines.extend(
                    _ordered_element_pointer_array_lines(
                        "uint16_t",
                        "coordinate_elements",
                        "elements",
                        stream_shape_order,
                        "  ",
                    )
                )
            lines.extend(
                _sfem_soa_mesh_reference_alias_lines(
                    prefix,
                    quadrature_rule,
                    reference_inputs,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    geometry_mode,
                    emit_reference_basis=not (is_affine and omit_reference_basis_inputs),
                )
            )
            if use_tensor_product_reference:
                lines.extend(
                    [
                        kernel_constant("NQ1", "%d" % quadrature_rule.tensor_product_n_qp_1d, indent="  "),
                        kernel_constant("NS1", "%d" % quadrature_rule.tensor_product_n_shape_1d, indent="  "),
                    ]
                )
            lines.extend(
                [
                    "",
                    *source_builder.parallel_region_lines(),
                    "  {",
                ]
            )
            if not is_affine:
                lines.append(
                    _packed_coordinate_scratch_line()
                )
            if uses_current:
                lines.append(
                    "    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);"
                )
            if uses_direction:
                lines.append(
                    "    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)max_nodes_per_pack);"
                )
            lines.extend(
                [
                    "    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);",
                    "",
                    *source_builder.worksharing_for_lines("static"),
                    "    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {",
                    "      const ptrdiff_t e_start = pack * n_elements_per_pack;",
                    "      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);",
                    "      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];",
                ]
            )
            if two_pass:
                lines.extend(
                    [
                        discard_unused("n_shared_nodes", indent="      "),
                        "      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];",
                        "      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;",
                        "      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];",
                        "      const ptrdiff_t ghost_off = ghost_ptr[pack];",
                    ]
                )
            else:
                lines.extend(
                    [
                        "      const ptrdiff_t n_shared = n_shared_nodes[pack];",
                        "      const ptrdiff_t n_not_shared = n_contiguous - n_shared;",
                        "      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];",
                        "      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;",
                        "      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];",
                    ]
                )
            if not is_affine:
                lines.extend(_packed_coordinate_gather_lines(dim))
            if uses_current:
                lines.append(
                    "      const s_t *const u_components[NC] = {%s};"
                    % ", ".join("u%s" % _component_name(d) for d in range(n_field_components))
                )
            if uses_direction:
                lines.append(
                    "      const s_t *const h_components[NC] = {%s};"
                    % ", ".join("h%s" % _component_name(d) for d in range(n_field_components))
                )
            lines.extend(
                [
                    "      s_t *const out_components[NC] = {%s};"
                    % ", ".join("out%s" % _component_name(d) for d in range(n_field_components)),
                    "      for (int d = 0; d < NC; ++d) {",
                    "        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;",
                ]
            )
            if uses_current:
                lines.append(
                    "        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;"
                )
            if uses_direction:
                lines.append(
                    "        s_t *const RSTR pk_h_component = pk_h + d * max_nodes_per_pack;"
                )
            if uses_current:
                lines.append(
                    "        const s_t *const RSTR u_component = u_components[d];"
                )
            if uses_direction:
                lines.append("        const s_t *const RSTR h_component = h_components[d];")
            lines.extend(
                [
                    "        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {",
                    "          pk_component_out[k] = s_t(0);",
                    "        }",
                    "        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                    "          const idx_t node = owned_nodes_ptr[pack] + k;",
                ]
            )
            if uses_current:
                lines.append("          pk_u_component[k] = u_component[node * u_stride];")
            if uses_direction:
                lines.append("          pk_h_component[k] = h_component[node * h_stride];")
            lines.extend(
                [
                    "        }",
                    "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                    "          const idx_t node = ghosts[k];",
                ]
            )
            if uses_current:
                lines.append(
                    "          pk_u_component[n_contiguous + k] = u_component[node * u_stride];"
                )
            if uses_direction:
                lines.append(
                    "          pk_h_component[n_contiguous + k] = h_component[node * h_stride];"
                )
            lines.extend(
                [
                    "        }",
                    "      }",
                    "",
                ]
            )
            element_loop_start = len(lines)
            lines.extend(
                [
                    "      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {",
                    "        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);",
                ]
            )
            if uses_current:
                lines.append("        s_t bu_data[NS * NC]%s;" % _wi_extent())
            if uses_direction:
                lines.append("        s_t bh_data[NS * NC]%s;" % _wi_extent())
            lines.extend(
                [
                    "        s_t bout_data[NS * NC]%s;" % _wi_extent(),
                ]
            )
            if not is_affine:
                lines.append("        s_t bcoordinate_data[NS * ND]%s;" % _wi_extent())
                for stream in _soa_array_stream_names(_adjugate_input(dim)):
                    lines.append("        s_t b%s[%s];" % (stream, c_product("NQ", *_width_factors())))
                lines.append("        s_t bdet0[%s];" % c_product("NQ", *_width_factors()))
            if uses_current:
                lines.extend(
                    _ordered_stream_pointer_array_lines(
                            "const s_t *",
                            "bu_streams",
                            "bu_data",
                            n_field_components,
                            stream_shape_order,
                            "        ",
                        )
                )
            if uses_direction:
                lines.extend(
                    _ordered_stream_pointer_array_lines(
                            "const s_t *",
                            "bh_streams",
                            "bh_data",
                            n_field_components,
                            stream_shape_order,
                            "        ",
                        )
                )
            lines.extend(
                [
                    *_ordered_stream_pointer_array_lines(
                        "s_t *",
                        "bout_streams",
                        "bout_data",
                        n_field_components,
                        stream_shape_order,
                        "        ",
                    ),
                    "",
                    "        for (int shape = 0; shape < NS; ++shape) {",
                    "          const uint16_t *const RSTR element_shape = elements[shape];",
                    *([] if is_affine or identity_stream_shape_order else ["          const uint16_t *const RSTR coordinate_shape = coordinate_elements[shape];"]),
                ]
            )
            # Two loops, for the reason spelled at the other packed gather: the
            # coordinates are indexed by spatial direction and the field by
            # field component, and only a displacement makes those the same.
            if not is_affine:
                coordinate_node = (
                    "packed_node"
                    if identity_stream_shape_order
                    else "coordinate_packed_node"
                )
                coordinate_rows, coordinate_row = _hoisted_row(
                    "s_t *const RSTR",
                    "bcoordinate_row",
                    "bcoordinate_data[shape * ND + d]",
                    "            ",
                )
                lines.extend(
                    [
                        "          for (int d = 0; d < ND; ++d) {",
                        *coordinate_rows,
                        *_lane_loop_header_lines(source_builder, "            "),
                        "              const uint16_t %s = %s[%s];"
                        % (
                            coordinate_node,
                            "element_shape"
                            if identity_stream_shape_order
                            else "coordinate_shape",
                            _element_index(source_builder),
                        ),
                        "              %s%s = pk_coordinates[d * max_nodes_per_pack + %s];"
                        % (coordinate_row, _wi_slot(), coordinate_node),
                        "            }",
                        "          }",
                    ]
                )
            current_rows, current_row = _hoisted_row(
                "s_t *const RSTR", "bu_row", "bu_data[shape * NC + d]", "            "
            )
            direction_rows, direction_row = _hoisted_row(
                "s_t *const RSTR", "bh_row", "bh_data[shape * NC + d]", "            "
            )
            output_rows, output_row = _hoisted_row(
                "s_t *const RSTR", "bout_row", "bout_data[shape * NC + d]", "            "
            )
            lines.extend(
                [
                    "          for (int d = 0; d < NC; ++d) {",
                    *(current_rows if uses_current else []),
                    *(direction_rows if uses_direction else []),
                    *output_rows,
                    *_lane_loop_header_lines(source_builder, "            "),
                    "              const uint16_t packed_node = element_shape[%s];"
                    % _element_index(source_builder),
                ]
            )
            if uses_current:
                lines.append(
                    "              %s%s = pk_u[d * max_nodes_per_pack + packed_node];"
                    % (current_row, _wi_slot())
                )
            if uses_direction:
                lines.append(
                    "              %s%s = pk_h[d * max_nodes_per_pack + packed_node];"
                    % (direction_row, _wi_slot())
                )
            lines.extend(
                [
                    "              %s%s = s_t(0);" % (output_row, _wi_slot()),
                    "            }",
                    "          }",
                    "        }",
                    "",
                ]
            )
            if is_affine:
                lines.extend(
                    _sfem_soa_affine_geometry_stream_lines(
                        source_builder,
                        _packed_affine_geometry_inputs(dim, metric),
                        "        ",
                        geometry_scalar_type="geom_t",
                    )
                )
            else:
                lines.extend(
                    _staged_block_geometry_lines(
                        dim,
                        n_nodes,
                        quadrature_rule,
                        local_prefix,
                        reference_inputs,
                        use_tensor_product_reference,
                        use_tensor_product_geometry,
                        use_reference_gradient_vectors,
                        reference_prefix,
                        source_builder,
                    )
                )

            call_args = _staged_block_call_arguments(
                dim,
                metric,
                is_affine,
                reference_inputs,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                omit_reference_basis_inputs,
                reference_prefix,
                material_parameter_names,
                quadrature_streams,
            )
            if uses_current:
                call_args.append("bu_streams")
            if uses_direction:
                call_args.append("bh_streams")
            call_args.append("bout_streams")
            lines.extend(
                [
                    "",
                    "        %s%s(%s);"
                    % (
                        block_name,
                        _block_template_arguments(omit_reference_basis_inputs, _width_factors()),
                        ", ".join(call_args),
                    ),
                    "",
                    *_pack_scatter_lines(source_builder),
                    "      }",
                    "",
                ]
            )
            expanded_lines = merged_loop or _PACKED_BODY_BY_EXPANDED[expanded_plan is not None](
                expanded_plan, uses_current, uses_direction
            )
            if expanded_lines is not None:
                # The element's own strategy, reaching the pack loop.  Built and
                # dropped rather than skipped, for the reason the unpacked
                # traversal states: the general body is straight-line emission
                # that would have to be extracted whole to be made conditional.
                lines[element_loop_start:] = expanded_lines
            if two_pass:
                lines.extend(
                    [
                        "      for (int d = 0; d < NC; ++d) {",
                        "        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;",
                        "        s_t *const RSTR global_out = out_components[d];",
                        "        s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;",
                        "        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                        "          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];",
                        "          pk_component_out[k] = s_t(0);",
                        "        }",
                        "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                        "          ghost_component[ghost_off + k] = pk_component_out[n_contiguous + k];",
                        "          pk_component_out[n_contiguous + k] = s_t(0);",
                        "        }",
                        "      }",
                        "    }",
                    ]
                )
            else:
                lines.extend(
                    [
                        "      for (int d = 0; d < NC; ++d) {",
                        "        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;",
                        "        s_t *const RSTR global_out = out_components[d];",
                        "        for (ptrdiff_t k = 0; k < n_not_shared; ++k) {",
                        "          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];",
                        "          pk_component_out[k] = s_t(0);",
                        "        }",
                        "        for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {",
                        *source_builder.atomic_update_lines(),
                        "          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];",
                        "          pk_component_out[k] = s_t(0);",
                        "        }",
                        "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                        *source_builder.atomic_update_lines(),
                        "          global_out[ghosts[k] * out_stride] += pk_component_out[n_contiguous + k];",
                        "          pk_component_out[n_contiguous + k] = s_t(0);",
                        "        }",
                        "      }",
                        "    }",
                    ]
                )
            if two_pass:
                lines.extend(
                    [
                        "  }",
                        "",
                        "  s_t *const out_components[NC] = {%s};"
                        % ", ".join("out%s" % _component_name(d) for d in range(n_field_components)),
                        *source_builder.parallel_for_lines(),
                        "  for (ptrdiff_t row = 0; row < n_ghost_reduce_rows; ++row) {",
                        "    const idx_t dest = ghost_reduce_dest[row];",
                        "    const ptrdiff_t begin = ghost_reduce_ptr[row];",
                        "    const ptrdiff_t end = ghost_reduce_ptr[row + 1];",
                        "    for (int d = 0; d < NC; ++d) {",
                        "      const s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;",
                        "      s_t sum = s_t(0);",
                        "      for (ptrdiff_t j = begin; j < end; ++j) {",
                        "        sum += ghost_component[ghost_reduce_idx[j]];",
                        "      }",
                        "      out_components[d][dest * out_stride] += sum;",
                        "    }",
                        "  }",
                        "  return SFEM_SUCCESS;",
                        "}",
                        "",
                    ]
                )
            else:
                lines.extend(
                    [
                        "  }",
                        "  return SFEM_SUCCESS;",
                        "}",
                        "",
                    ]
                )

            brace = lines.index(") {", signature_start)
            signature = lines[signature_start + 1 : brace]
            lines[signature_start] = "static SFEM_INLINE int %s(" % public_name
            lines.insert(signature_start, "template <typename s_t>")
            # The alias the body used to open with is the template parameter now.
            lines.remove("  using s_t = s_t;")
            lines.extend(
                _packed_precision_forwarders(public_base, signature, public_name)
            )

    lines.extend(["} // namespace codegen", "} // namespace sfem", ""])
    return lines


def _expanded_simplex_metric_value_body(plan, source_builder):
    """The stepped 0-form of a lowest-order simplex, in closed form.

    The third member of the matrix-free triple, and the one that was left on
    the old path: while the gradient and the action moved to the cached metric
    and the closed-form loop, `objective_steps` still read nine adjugate
    components and a determinant and staged every element through
    ``VS``-wide block arrays.  Measured on TET4 at --refine 24 that is
    16.4 MDOF/s against 41.4 for the two kernels beside it.

    The element energy is `g^T (scale * FFF) g / 2` with `g` the reference
    gradient, which `p1_simplex_metric_value_plan` derives.  The geometry and
    the base state are read once per element and the step loop is inside, so
    `nsteps` evaluations share one gather -- the arrangement the blocked body
    could not express, because its staging was per element block and the step
    loop had to wrap it.

    Reached only when `plans.affine_element_kernel` produced a plan; the table
    routes the other case.
    """
    from codegen.framework.plans.form_transformations import (
        symmetric_metric_component_count,
    )

    dim = plan.dim
    scale = _sfem_ccode(plan.scale)
    lines = [
        discard_unused("nnodes", indent="  "),
        "",
    ]
    lines.extend(source_builder.element_loop_lines("  "))
    lines.extend(
        "    const idx_t ev%d = elements[%d][element];" % (shape, shape)
        for shape in range(plan.n_shape)
    )
    lines.extend(
        "    const s_t x%d = ux[ev%d * u_stride];" % (shape, shape)
        for shape in range(plan.n_shape)
    )
    lines.extend(
        "    const s_t h%d = hx[ev%d * h_stride];" % (shape, shape)
        for shape in range(plan.n_shape)
    )
    for component in range(symmetric_metric_component_count(dim)):
        value = "s_t(g_met%d[element])" % component
        if scale != "1":
            value = "%s * %s" % (scale, value)
        lines.append("    const s_t fff%d = %s;" % (component, value))
    lines.append("    for (int step = 0; step < nsteps; ++step) {")
    lines.append("      const s_t alpha = steps[step];")
    lines.extend(
        "      const s_t u%d = x%d + alpha * h%d;" % (shape, shape, shape)
        for shape in range(plan.n_shape)
    )
    lines.extend(
        "      const s_t %s = %s;" % (symbol, _sfem_ccode(expression))
        for symbol, expression in plan.kernel.temporaries
    )
    (energy,) = plan.kernel.outputs
    lines.extend(
        [
            "      value[(ptrdiff_t)step * nelements + element] = %s;"
            % _sfem_ccode(energy),
            "    }",
            "  }",
            "",
            *source_builder.success_return_lines(),
        ]
    )
    return lines


#: Which element inputs the 0-form reads follows from the same answer: the
#: closed-form kernel takes the symmetric metric and no reference data, the
#: general one takes the adjugate, the determinant and the basis it integrates
#: against.  A table, for the reason the bodies below are one.
_OBJECTIVE_STEPS_INPUTS_BY_EXPANDED = {
    True: lambda array_inputs, dim: _metric_array_inputs(array_inputs, dim),
    False: lambda array_inputs, dim: array_inputs,
}


#: Whether the element's strategy produced a closed-form 0-form decides which
#: body is spelled, as it does for the 1-form and the action.
_OBJECTIVE_STEPS_BODY_BY_EXPANDED = {
    True: lambda plan, source_builder: _expanded_simplex_metric_value_body(
        plan, source_builder
    ),
    False: lambda plan, source_builder: None,
}


def _sfem_soa_mesh_objective_steps_function(
    form,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    local_prefix,
    array_inputs,
    quadrature_rule,
    basis_family=None,
    geometry_family=None,
    geometry_mode="affine",
    source_builder=None,
):
    """The stepped objective, where the form has one.

    Whether it does is `plans.form_emission.publishes_objective_steps`: a
    0-form carrying a weak form, because there is nothing to step in a
    gradient or a Hessian action and the stepping happens on the density
    before it is contracted.  This used to be a guard returning an empty
    list five hundred lines above the end of the function it guarded.
    """
    return _OBJECTIVE_STEPS_BY_APPLICABILITY[publishes_objective_steps(form)](
        form,
        prefix,
        dim,
        n_nodes,
        n_qp,
        vector_size,
        local_prefix,
        array_inputs,
        quadrature_rule,
        basis_family,
        geometry_family,
        geometry_mode,
        source_builder,
    )


def _objective_steps_lines(
    form,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    local_prefix,
    array_inputs,
    quadrature_rule,
    basis_family,
    geometry_family,
    geometry_mode,
    source_builder,
):
    """The kernel itself, reached only when the plan layer says it exists."""
    n_field_components = form_n_field_components(form, dim)
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    # The width the *target* runs at, which is what every other operation in
    # this module instantiates with.  This function asked for the plan's width
    # instead, and it is the only one that did: on a device target, where each
    # thread handles a single element (`ne = 1`) and
    # `effective_vector_size` answers 1, `objective_steps` alone was
    # instantiated at 16.  The kernel then declared sixteen-lane arrays,
    # initialised lane zero, and handed them to micro-kernels parameterised by
    # VS=16, which read the other fifteen lanes out of uninitialised local
    # memory -- a merit of `-nan`, no out-of-bounds access for
    # `compute-sanitizer` to find, and a 283 KB stack frame per thread.
    effective_vector_size = source_builder.effective_vector_size(vector_size)
    if geometry_mode not in ("affine", "isoparametric"):
        raise ValueError("mesh geometry_mode must be 'affine' or 'isoparametric'")
    work_item = _work_item_index(source_builder)
    material_parameter_names = form_material_parameter_names(form)

    function_name = _sfem_soa_mesh_public_function_name(
        prefix,
        "objective_steps",
        quadrature_rule,
        geometry_mode,
    )
    implementation_name = "%s_impl" % function_name
    block_name = "%s_objective_block" % local_prefix
    specialized_prefix = _constant_p1_specialized_local_prefix(
        local_prefix,
        quadrature_rule,
    )
    if specialized_prefix is not None:
        block_name = "%s_objective_block" % specialized_prefix
    # The third member of the triple takes the cached metric on the same terms
    # the other two do, and additionally only when the energy really is the
    # quadratic invariant the metric can express.
    metric = geometry_variant_plan(
        form.weak_form,
        quadrature_rule,
        specialized=geometry_mode == "affine" and specialized_prefix is not None,
    ).cached_metric
    value_plan = expanded_simplex_metric_value_plan(
        metric,
        dim,
        n_nodes,
        n_qp,
        n_field_components,
        writes_per_shape(form),
        metric_value_scale(form.weak_form) if metric is not None else None,
    )
    array_inputs = _OBJECTIVE_STEPS_INPUTS_BY_EXPANDED[value_plan is not None](
        array_inputs, dim
    )
    affine_plans = _mesh_affine_mode_plans(form, local_prefix, quadrature_rule, geometry_mode)
    for affine_plan in affine_plans:
        block_name = affine_plan.block_name
        metric = affine_plan.metric_scale
        array_inputs = _affine_mode_mesh_inputs(affine_plan, array_inputs, dim)
    element_inputs = _sfem_soa_element_inputs(array_inputs)
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    use_tensor_product_reference = _use_tensor_product_reference(
        quadrature_rule,
        reference_inputs,
        basis_family,
    )
    use_tensor_product_geometry = (
        geometry_mode == "isoparametric"
        and is_tensor_product_family(geometry_family)
    )
    use_reference_gradient_vectors = (
        not use_tensor_product_reference
        and len(reference_inputs) == 1
        and reference_inputs[0].name == "grad_ref"
    )
    omit_reference_basis_inputs = (
        specialized_prefix is not None and not use_tensor_product_reference
    ) or bool(affine_plans)
    compact_coordinate_buffers = geometry_mode == "isoparametric"
    stream_shape_order = (
        _tensor_product_stream_shape_order(quadrature_rule, dim, n_nodes)
        if use_tensor_product_reference
        else tuple(range(n_nodes))
    )
    identity_stream_shape_order = tuple(stream_shape_order) == tuple(range(n_nodes))
    coordinate_streams_name = "bcoordinate_data"

    base_params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
    ]
    if geometry_mode == "affine":
        base_params.extend(
            "const g_t *const RSTR %s" % abi_geometry_name(stream)
            for array_input in element_inputs
            for stream in _soa_array_stream_names(array_input)
        )
    else:
        base_params.append("const g_t *const *const RSTR points")

    material_params = _form_material_parameter_declarations(form) + quadrature_fields.mesh_parameters(
        quadrature_fields.quadrature_field_streams(form)
    )
    field_params = ["const ptrdiff_t u_stride"]
    field_params.extend(
        "const s_t *const RSTR u%s" % _component_name(d)
        for d in range(n_field_components)
    )
    field_params.append("const ptrdiff_t h_stride")
    field_params.extend(
        "const s_t *const RSTR h%s" % _component_name(d)
        for d in range(n_field_components)
    )
    step_params = (
        "const int nsteps",
        "const s_t *const RSTR steps",
    )
    output_params = ("s_t *const RSTR value",)

    impl_params = (
        tuple(base_params)
        + tuple(material_params)
        + tuple(field_params)
        + tuple(step_params)
        + tuple(output_params)
    )
    wrapper_params = tuple(
        param.replace("g_t", "geom_t").replace("g_t", "geom_t")
        for param in impl_params
    )

    reference_prefix = "%s_" % geometry_mode
    tensor_shape_name = "%sshape_1d" % reference_prefix
    tensor_grad_name = "%sgrad_1d" % reference_prefix
    tensor_weight_name = "%sq_weight_1d" % reference_prefix
    scalar_weight_name = "%sq_weight" % reference_prefix

    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        source_builder.mesh_template_line(geometry_mode, _width_parameters()),
        source_builder.mesh_function_line(implementation_name),
    ]
    lines.extend(parameter_list_lines(impl_params))
    implementation_start = len(lines)
    lines.extend(
        [
            ") {",
            kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_nodes, indent="  "),
            discard_unused("nnodes", indent="  "),
        ]
    )
    if geometry_mode == "isoparametric":
        for d in range(dim):
            lines.append(
                "  const g_t *const RSTR %s = points[%d];"
                % (_component_name(d), d)
            )
        if compact_coordinate_buffers:
            lines.extend(
                _ordered_element_pointer_array_lines(
                    "idx_t",
                    "coordinate_elements",
                    "elements",
                    stream_shape_order,
                    "  ",
                )
            )
    lines.extend(
        _sfem_soa_mesh_reference_alias_lines(
            prefix,
            quadrature_rule,
            reference_inputs,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            geometry_mode,
            emit_reference_basis=(
                not omit_reference_basis_inputs or geometry_mode == "isoparametric"
            ),
        )
    )
    if use_tensor_product_reference:
        lines.extend(
            [
                kernel_constant("NQ1", "%d" % quadrature_rule.tensor_product_n_qp_1d, indent="  "),
                kernel_constant("NS1", "%d" % quadrature_rule.tensor_product_n_shape_1d, indent="  "),
            ]
        )

    lines.extend(
        [
            "",
            *source_builder.parallel_for_lines(),
            *source_builder.mesh_loop_lines(),
            "    idx_t ev[%s];" % c_product(*(_width_factors() + ("NS",))),
        ]
    )

    lines.append("    s_t bu_data[NS * NC]%s;" % current_target().work_item_extent())
    lines.append("    s_t bh_data[NS * NC]%s;" % current_target().work_item_extent())
    if compact_coordinate_buffers:
        lines.append("    s_t bcoordinate_data[NS * ND]%s;" % _wi_extent())
    if geometry_mode == "isoparametric":
        for array_input in element_inputs:
            for stream in _soa_array_stream_names(array_input):
                extent = c_product("NQ", *_width_factors())
                lines.append("    s_t b%s[%s];" % (stream, extent))

    lines.extend(
        [
            "",
            "    for (int element_node = 0; element_node < NS; ++element_node) {",
            "      const idx_t *const RSTR element_shape = elements[element_node] + evb;",
            "      idx_t *const RSTR ev_node = &ev[%s];" % c_product("element_node", *_width_factors()),
            *_work_item_loop_lines(source_builder, "      "),
            "        ev_node[%s] = element_shape[%s];"
            % (work_item, work_item),
            "      }",
            "    }",
        ]
    )

    if geometry_mode == "isoparametric":
        if compact_coordinate_buffers:
            lines.append("    const g_t *const coordinate_components[ND] = {%s};" % ", ".join(_component_name(d) for d in range(dim)))
            lines.extend(
                [
                    "",
                    "    for (int shape = 0; shape < NS; ++shape) {",
                    *(["      const idx_t *const RSTR ev_shape = &ev[%s];" % c_product("shape", *_width_factors())] if identity_stream_shape_order else ["      const idx_t *const RSTR coordinate_element_shape = coordinate_elements[shape];"]),
                    "      for (int d = 0; d < ND; ++d) {",
                    *_hoisted_row(
                        "s_t *const RSTR",
                        "bcoordinate_row",
                        "bcoordinate_data[shape * ND + d]",
                        "        ",
                    )[0],
                    *_work_item_loop_lines(source_builder, "        "),
                    "          %s%s = coordinate_components[d][%s];"
                    % (
                        _hoisted_row(
                            "s_t *const RSTR",
                            "bcoordinate_row",
                            "bcoordinate_data[shape * ND + d]",
                            "        ",
                        )[1],
                        _wi_slot(),
                        "ev_shape[%s]" % work_item
                        if identity_stream_shape_order
                        else "coordinate_element_shape[evb + %s]" % work_item,
                    ),
                    "        }",
                    "      }",
                    "    }",
                ]
            )
        else:
            lines.extend(["", *_work_item_loop_lines(source_builder, "    ")])
            for shape in range(n_nodes):
                for d in range(dim):
                    stream = "%s%d" % (_component_name(d), shape)
                    lines.append(
                        "      b%s%s = %s[ev[%s]];"
                        % (stream, _wi_slot(), _component_name(d), _ev_slot(shape))
                    )
            lines.append("    }")

    lines.append("")
    lines.append("    const s_t *const u_components[NC] = {%s};" % ", ".join("u%s" % _component_name(d) for d in range(n_field_components)))
    lines.append("    const s_t *const h_components[NC] = {%s};" % ", ".join("h%s" % _component_name(d) for d in range(n_field_components)))
    lines.extend(
        [
            *_ordered_stream_pointer_array_lines(
                "const s_t *",
                "bu_streams",
                "bu_data",
                n_field_components,
                stream_shape_order,
                "    ",
            ),
            *_ordered_stream_pointer_array_lines(
                "const s_t *",
                "bh_streams",
                "bh_data",
                n_field_components,
                stream_shape_order,
                "    ",
            ),
        ]
    )
    current_rows, current_row = _hoisted_row(
        "s_t *const RSTR", "bu_row", "bu_data[shape * NC + d]", "        "
    )
    direction_rows, direction_row = _hoisted_row(
        "s_t *const RSTR", "bh_row", "bh_data[shape * NC + d]", "        "
    )
    lines.extend(
        [
            "",
            "    for (int shape = 0; shape < NS; ++shape) {",
            "      const idx_t *const RSTR ev_shape = &ev[%s];" % c_product("shape", *_width_factors()),
            "      for (int d = 0; d < NC; ++d) {",
            *current_rows,
            *direction_rows,
            *_work_item_loop_lines(source_builder, "        "),
            "          const idx_t node = ev_shape[%s];" % work_item,
            "          %s%s = u_components[d][node * u_stride];" % (current_row, _wi_slot()),
            "          %s%s = h_components[d][node * h_stride];" % (direction_row, _wi_slot()),
            "        }",
            "      }",
            "    }",
        ]
    )

    if geometry_mode == "isoparametric" and use_tensor_product_geometry:
        lines.append("")
        lines.extend(
            tensor_product_gradient_isoparametric_geometry_lines(
                dim_name="ND",
                dim=dim,
                n_shape=n_nodes,
                n_qp=quadrature_rule.n_qp,
                local_prefix=local_prefix,
                coordinate_streams="bcoordinate_data",
                contiguous_coordinate_streams=True,
                adjugate_target=lambda component, index: (
                    "badj%d[%s]" % (component, index)
                ),
                determinant_target=lambda index: (
                    "bdet0[%s]" % index
                ),
                adjugate_streams=tuple(
                    "badj%d" % component
                    for component in range(dim * dim)
                ),
                determinant_stream="bdet0",
                shape_name=tensor_shape_name,
                grad_name=tensor_grad_name,
            )
        )
    elif geometry_mode == "isoparametric":
        lines.extend(["", *quadrature_scope_lines(quadrature_rule.element_type, "    ")])
        if use_tensor_product_geometry:
            lines.extend(tensor_product_q_index_lines(dim, "      "))
        lines.extend(
            _sfem_soa_isoparametric_geometry_lines(
                dim,
                n_nodes,
                quadrature_rule,
                use_tensor_product_geometry,
                use_reference_gradient_vectors,
                reference_inputs,
                q_major=True,
                reference_prefix=reference_prefix,
                source_builder=source_builder,
                coordinate_streams=coordinate_streams_name,
            )
        )
        lines.append("    }")
    elif geometry_mode == "affine":
        lines.extend(
            _sfem_soa_affine_geometry_stream_lines(
                source_builder,
                element_inputs,
                "    ",
            )
        )

    call_args = _count_args()
    # Same as the operator call: an expanded kernel indexes no quadrature
    # point, so it takes neither the stride between points nor the weight
    # table below, and both are gated on the flag that gated its signature.
    call_args.extend(
        argument
        for argument in (_MESH_GEOMETRY_STRIDE_ARGUMENT[geometry_mode](),)
        if not omit_reference_basis_inputs
    )
    if geometry_mode == "affine":
        call_args.extend(
            _BLOCK_FMT % stream
            for array_input in element_inputs
            for stream in _soa_array_stream_names(array_input)
        )
    else:
        call_args.extend(
            _BLOCK_FMT % stream
            for array_input in element_inputs
            for stream in _soa_array_stream_names(array_input)
        )
    if omit_reference_basis_inputs:
        pass
    elif use_tensor_product_reference:
        call_args.extend((tensor_shape_name, tensor_grad_name))
    elif use_reference_gradient_vectors:
        call_args.extend(
            "%s%s" % (reference_prefix, _sfem_reference_gradient_vector_name(component))
            for component in range(dim)
        )
    else:
        call_args.extend("%s%s" % (reference_prefix, array_input.name) for array_input in reference_inputs)
    call_args.extend(
        argument
        for argument in (
            _QUADRATURE_WEIGHT_ARGUMENT[bool(use_tensor_product_reference)](
                tensor_weight_name, scalar_weight_name
            ),
        )
        if not omit_reference_basis_inputs
    )
    call_args.extend(material_parameter_names)
    call_args.extend(
        quadrature_fields.block_call_arguments(
            quadrature_fields.quadrature_field_streams(form), "evb", "nelements"
        )
    )
    call_args.extend(("bu_streams", "bh_streams"))
    # `nsteps` evaluations of one element block, in one call.  The block owns
    # the step loop now (`_append_weak_objective_accumulation`), so it is handed
    # the element's column of the `nsteps x nelements` output rather than a
    # lane-wide scratch value this loop copied out per step.  What used to be
    # repeated `nsteps` times -- the gather, the geometry and the whole sum
    # factorization -- happens once.
    call_args.extend(("nsteps", "steps", "nelements", "&value[evb]"))

    lines.extend(
        [
            "",
            "    for (int step = 0; step < nsteps; ++step) {",
            *_work_item_loop_lines(source_builder, "      "),
            "        value[(ptrdiff_t)step * nelements + evb + %s] = s_t(0);"
            % work_item,
            "      }",
            "    }",
            "",
            "    %s%s(%s);"
            % (
                block_name,
                _block_template_arguments(omit_reference_basis_inputs, _width_factors()),
                ", ".join(call_args),
            ),
            "  }",
            "",
            *source_builder.success_return_lines(),
            "}",
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )

    expanded_body = _OBJECTIVE_STEPS_BODY_BY_EXPANDED[value_plan is not None](
        value_plan, source_builder
    )
    if expanded_body is not None:
        # The element's own strategy reaching the 0-form.  Built and dropped
        # rather than skipped, for the reason the other two bodies state.
        del lines[implementation_start:]
        lines.extend(
            [
                ") {",
                *expanded_body,
                "}",
                "",
                "} // namespace codegen",
                "} // namespace sfem",
                "",
            ]
        )

    wrapper_args = tuple(_cpp_argument_name(param) for param in wrapper_params)
    lines.extend(
        runtime_typed_entry_point_lines(
            function_name,
            wrapper_params,
            lambda scalar_type, _positional: source_builder.wrapper_call_lines(
                implementation_name,
                scalar_type,
                _mesh_template_arguments(effective_vector_size),
                cast_arguments(wrapper_params, wrapper_args, scalar_type),
            ),
            parameter_lines=parameter_list_lines,
        )
    )
    walks = walk_plans(
        form,
        "objective_steps",
        quadrature_rule.element_type,
        n_nodes,
        geometry_mode,
        True,
        True,
        on_device=current_target().supports_device_kernels,
        line_table_points=quadrature_rule.n_qp * bool(use_tensor_product_reference and not omit_reference_basis_inputs),
        closed_form=bool(affine_plans),
    )
    for _loop in replaced_loops(walks):  # The loop above is dropped, as in `_sfem_soa_mesh_operator_function`.
        del lines[:]
    lines.extend(
        _macro_traversal_lines(
            form,
            "objective_steps",
            function_name,
            block_name,
            dim,
            n_nodes,
            n_qp,
            prefix,
            local_prefix,
            quadrature_rule,
            reference_inputs,
            use_tensor_product_reference,
            use_tensor_product_geometry,
            use_reference_gradient_vectors,
            omit_reference_basis_inputs,
            effective_vector_size,
            geometry_mode,
            True,
            True,
            material_parameter_names,
            source_builder,
            n_field_components,
            metric,
            stream_shape_order,
            wrapper_params,
            walks,
            weights=tuple(weight for affine_plan in affine_plans for weight in affine_plan.lattice_weights()),
        )
    )
    return lines


#: Whether the form publishes this kernel decides whether there is one.  A
#: table, as `_KERNEL_BY_APPLICABILITY` is in `inexact_apply_codegen.py`:
#: emission looks the answer up rather than deciding it again.
_OBJECTIVE_STEPS_BY_APPLICABILITY = {
    True: _objective_steps_lines,
    False: lambda *arguments: [],
}


def shared_primitive_files(source_builder, basis_family):
    """The headers that belong to the target rather than to any material.

    Kernel maths, the geometry kernels, the diagnostics record, the packed
    thread scratch and the sum-factorization micro-kernels.  Not one of them
    reads a form, an element or a material: they are what the target spells,
    and a material generation writes them only because it is the thing that
    happens to run.

    Which is why they are a function and not a list inside the material path.
    The `.cuh` twins of these five are in the shipped tree without anything
    regenerating them -- `regenerate_all.sh` does not build for CUDA -- and they
    had drifted several refactors behind their `.hpp` counterparts, silently,
    because `codegen_snapshot` exempts what a plain regeneration cannot produce.
    A generator that can write them without a material is what closes that, and
    it must be this code writing them rather than a second copy of it.
    """
    header_guard_suffix = source_builder.header_guard_suffix()
    files = [
        GeneratedKernelFile(
            source_builder.header_name("kernel_math"),
            _sfem_math_header_source(
                header_guard_suffix,
                _inline_qualifier(source_builder),
                _defines_sfem_inline(source_builder),
            ),
        ),
        GeneratedKernelFile(
            source_builder.header_name("geometry_kernels"),
            source_builder.geometry_header_source(),
        ),
        GeneratedKernelFile(
            source_builder.header_name("kernel_diagnostics"),
            "\n".join(
                _sfem_soa_diagnostics_header(
                    header_guard_suffix,
                    _inline_qualifier(source_builder),
                    _defines_sfem_inline(source_builder),
                    host_qualifier=_host_function_qualifier(source_builder),
                )
            ),
        ),
    ]
    if getattr(source_builder, "operator_extension", "cpp") == "cpp":
        files.append(
            GeneratedKernelFile(
                "packed_thread_scratch.hpp",
                _sfem_packed_thread_scratch_header_source(),
            )
        )
        files.append(GeneratedKernelFile("macro_lattice.hpp", macro_lattice_header_source()))
        files.append(GeneratedKernelFile("macro_assembly.hpp", macro_assembly_header_source()))
        files.append(GeneratedKernelFile("element_share.hpp", element_share_header_source()))
        files.append(GeneratedKernelFile("owner_computes.hpp", _sfem_owner_computes_header_source()))
    else:
        files.append(GeneratedKernelFile("macro_lattice.cuh", device_lattice_header_source()))
        files.append(GeneratedKernelFile("macro_walk.cuh", device_walk_header_source()))
        files.append(GeneratedKernelFile("pair_assembly.cuh", pair_assembly_header_source()))
        files.append(GeneratedKernelFile("trilinear_point.cuh", trilinear_point_header_source()))
    if source_builder.emits_tensor_product_header(basis_family):
        files.append(
            GeneratedKernelFile(
                source_builder.header_name("tensor_product_diagonal"), tensor_product_diagonal_header_source()
            )
        )
        files.append(
            GeneratedKernelFile(
                source_builder.header_name("tensor_product_kernels"),
                source_builder.tensor_product_header_source(),
            )
        )
    return tuple(files)


def _sfem_soa_direct_hessian_push_forward_lines(weak_form, dim, indent):
    """Reference gradient to physical, through the adjugate over the determinant."""
    lines = []
    for row in range(weak_form.n_field_components):
        for col in range(dim):
            terms = [
                "gu_ref%d * %s"
                % (row * dim + k, current_target().work_item_name("adj", k * dim + col))
                for k in range(dim)
            ]
            lines.append(
                "%sconst s_t gu%d = (%s) * idet;"
                % (indent, row * dim + col, " + ".join(terms))
            )
    return lines


def _sfem_soa_direct_hessian_state_gradient_lines(dim, reference_prefix, indent):
    """The state's reference gradient at every quadrature point, sum-factorized.

    Contracting the state with each shape function's reference gradient inside
    the quadrature loop costs `NQ * NS` multiply-adds per component, which is
    `p^6` work for a degree-`p` element.  `tensor_gradient_contiguous_scalar` is
    the same contraction taken one direction at a time, at `p^4`, and it is the
    routine the matrix-free apply on this element already uses.  It answers for
    every quadrature point at once, so the call is hoisted above the loop that
    reads it.

    The `_scalar` spelling is the one this kernel wants.  Assembly has a single
    element in hand -- it scatters into a sparse row and has nowhere to put a
    block of them -- so the lane-blocked micro-kernels would carry a lane loop
    that runs once and stage buffers with `VS - 1` slots nobody writes.
    """
    return [
        "%ss_t state_gradient_ref[%s];" % (indent, c_product("NC", "NQ", "ND")),
        "%sfor (int component = 0; component < NC; ++component) {" % indent,
        "%s  tensor_gradient_contiguous_scalar<s_t, NQ, NS, %d, NC>(" % (indent, dim),
        "%s      %sshape_1d, %sgrad_1d, bu_data, component,"
        % (indent, reference_prefix, reference_prefix),
        "%s      state_gradient_ref + %s);"
        % (indent, c_product("component", "NQ", "ND")),
        "%s}" % indent,
    ]


def _sfem_soa_direct_hessian_current_gradient_lines(
    weak_form,
    dim,
    n_field_components,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_prefix,
    indent,
):
    """Rebuild the current deformation gradient from the state streams.

    A state-dependent material's tangent is an ordinary expression once `gu` is
    known, so the element matrix is computed the same way the apply computes it:
    contract the state with the reference gradients, push forward with the
    adjugate, and hand the result to the same material expression.
    """
    lines = []
    if use_tensor_product_reference:
        # Already computed for every quadrature point, above the loop.
        for row in range(n_field_components):
            for col in range(dim):
                lines.append(
                    "%sconst s_t gu_ref%d = state_gradient_ref[%s];"
                    % (
                        indent,
                        row * dim + col,
                        c_sum(c_product(row, "NQ", "ND"), c_product("q", "ND"), col),
                    )
                )
        return lines + _sfem_soa_direct_hessian_push_forward_lines(
            weak_form, dim, indent
        )
    for idx in range(n_field_components * dim):
        lines.append("%ss_t gu_ref%d = s_t(0);" % (indent, idx))
    lines.append("%sfor (int shape = 0; shape < NS; ++shape) {" % indent)
    if use_tensor_product_reference:
        lines.extend(
            _tensor_product_shape_coordinate_lines(
                dim,
                "shape",
                "state",
                "%s  " % indent,
            )
        )
    for ref_component in range(dim):
        lines.append(
            "%s  const s_t state_grad_ref%d = %s;"
            % (
                indent,
                ref_component,
                _sfem_soa_reference_gradient_expr_for_shape(
                    dim,
                    ref_component,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    reference_inputs,
                    "shape",
                    coord_prefix="state",
                    reference_prefix=reference_prefix,
                ),
            )
        )
    for row in range(n_field_components):
        lines.append(
            # No subscript: the element-matrix kernel's state tile is flat.
            "%s  const s_t state_u%d = bu_data[%s];"
            % (indent, row, c_sum(c_product("shape", "NC"), row))
        )
        for col in range(dim):
            lines.append(
                "%s  gu_ref%d += state_u%d * state_grad_ref%d;"
                % (indent, row * dim + col, row, col)
            )
    lines.append("%s}" % indent)
    return lines + _sfem_soa_direct_hessian_push_forward_lines(weak_form, dim, indent)


def _sfem_soa_direct_hessian_point_geometry_lines(dim, indent):
    """The adjugate, the determinant and its reciprocal at one quadrature point.

    Shared by the two assembly shapes: they disagree about which loop is
    outermost, not about what the geometry at a point is.
    """
    # One element, so the point *is* the offset: this kernel assembles a single
    # element matrix and carries no width, and its caller's geometry buffers are
    # strided by the point alone.  It used to open a work item and offset by a
    # width of one, which is the lane surviving where there are no lanes.
    lines = [
        "%sconst ptrdiff_t goff = q;" % indent,
    ]
    lines.extend(
        "%sconst s_t %s = badj%d[goff];"
        % (indent, current_target().work_item_name("adj", component), component)
        for component in range(dim * dim)
    )
    lines.extend(
        [
            "%sconst s_t %s = bdet0[goff];"
            % (indent, current_target().work_item_name("det", 0)),
            "%sconst s_t idet = s_t(1) / %s;"
            % (indent, current_target().work_item_name("det", 0)),
        ]
    )
    return lines


def _sfem_soa_direct_hessian_tangent_lines(material, dim, indent, declare=True, project=False):
    """The point's physical tangent D, as `s_t D[(NC * ND) * (NC * ND)]`.

    `material` is the response to a trial gradient and is linear in it, so its
    coefficients are the tangent, a function of the state and the geometry
    alone, evaluated once per point rather than once per column.  The element
    matrix of an energy is symmetric and so is D: the upper triangle is
    eliminated and mirrored, which roughly halves the elimination.  The
    symmetry is checked at a pseudo-random point before it is relied on.

    With `project`, D is then projected to positive semidefinite where the
    kernel's `PROJECT` flag is set (`project_abs_symmetric`), so the element
    matrix contracted from it is too.  The flag is a template parameter: the
    exact assembly instantiates it off and compiles to what it was without it.
    """
    n = len(material)
    trial = [sp.Symbol("trial_grad[%d]" % j) for j in range(n)]
    upper, targets = [], []
    for a in range(n):
        for b in range(a, n):
            upper.append(sp.diff(material[a], trial[b]))
            targets.append("D[%d] =" % (a * n + b))
    check_tangent_symmetry(material, trial)
    body = []
    _append_cse_array_assignments(body, tuple(upper), targets, "weak_hess_tmp", one_point=True)
    lines = ["%ss_t D[%d];" % (indent, n * n)] if declare else []
    lines.extend("%s%s" % (indent, line.strip()) for line in body)
    lines.extend(
        "%sD[%d] = D[%d];" % (indent, b * n + a, a * n + b) for a in range(n) for b in range(a + 1, n)
    )
    if project:
        lines.extend(
            [
                "%sif constexpr (PROJECT) {" % indent,
                "%s  project_abs_symmetric<s_t, %d>(D);" % (indent, n),
                "%s}" % indent,
            ]
        )
    return lines


#: The template flag of an element-matrix kernel and of its assembly that
#: selects the projected tangent, and its default: off, which is the exact one.
PROJECT_TEMPLATE_PARAMETER = "bool PROJECT = false"

#: The header that declares `project_abs_symmetric`.
TANGENT_PROJECTION_HEADER = "sfem_TangentProjection.hpp"


def _sfem_soa_direct_hessian_pullback_lines(n_components, dim, target, indent, adj_name="adj_q", weight="weight"):
    """D pulled back to the reference element and weighted, into `target % index`:

        A[(i, k), (j, l)] = qw / det sum_{d, e} adj[k][d] D[(i, d), (j, e)] adj[l][e],

    index (i * ND + k) * NC * ND + j * ND + l, written as two 3x3 products per
    block.  What a slab's columns contract against their reference gradients.
    """
    n = n_components * dim

    def adj(k, d):
        return "%s[%d]" % (adj_name, k * dim + d)

    lines = ["%sconst s_t pullback_weight = %s;" % (indent, weight)]
    for i in range(n_components):
        for j in range(n_components):
            for k in range(dim):
                for e in range(dim):
                    lines.append(
                        "%sconst s_t pullback_%d_%d_%d_%d = %s;"
                        % (
                            indent, i, j, k, e,
                            " + ".join("%s * D[%d]" % (adj(k, d), (i * dim + d) * n + j * dim + e) for d in range(dim)),
                        )
                    )
            for k in range(dim):
                for l in range(dim):
                    lines.append(
                        "%s%s = pullback_weight * (%s);"
                        % (
                            indent,
                            target % ((i * dim + k) * n + j * dim + l),
                            " + ".join("pullback_%d_%d_%d_%d * %s" % (i, j, k, e, adj(l, e)) for e in range(dim)),
                        )
                    )
    return lines


def _sfem_soa_direct_hessian_closed_form_assembly_lines(
    form,
    dim,
    quadrature_rule,
    reference_gradients,
    indent,
):
    """Every entry of the element matrix, eliminated together, with no loops.

    The shape a lowest-order simplex asks for, and the one SFEM's hand-written
    `tet4_linear_elasticity_crs_adj` is written in: the basis gradients are
    constants and the rule has one point, so every entry is an expression in the
    adjugate, the determinant and the state, and the whole matrix is a single
    elimination.

    That elimination is the reason for the shape.  A loop over trial functions
    can share subexpressions within a column and structurally cannot share them
    across columns, and on an element whose geometry and state are constant the
    columns have nearly everything in common.

    The quadrature weight and the reference gradients are folded in as exact
    rationals rather than read from tables, which is what leaves this kernel
    with no reference argument at all.
    """
    n_field_components = form_n_field_components(form, dim)
    uses_current = form_reads_current(form, default=True)
    weak_form = form.weak_form
    n_shape = len(reference_gradients)
    material = _weak_form_material_expression(
        weak_form,
        form.name,
        _weak_form_deformation_gradient_substitutions(
            weak_form,
            "gu",
            scalar_temporaries=True,
        ),
        tuple(
            sp.symbols("trial_grad[%d]" % i)
            for i in range(weak_form.n_field_components * dim)
        ),
    )

    adj = [
        sp.Symbol(current_target().work_item_name("adj", component))
        for component in range(dim * dim)
    ]
    idet = sp.Symbol("idet")
    weight = sp.nsimplify(quadrature_rule.weights[0])

    # One element and one quadrature point, so the offset is zero: this is the
    # closed-form element matrix, which carries no width for the same reason the
    # quadrature body above does not.
    lines = ["%sconst ptrdiff_t goff = 0;" % indent]
    lines.extend(
        "%sconst s_t %s = badj%d[goff];" % (indent, adj[component], component)
        for component in range(dim * dim)
    )
    lines.extend(
        [
            "%sconst s_t %s = bdet0[goff];"
            % (indent, current_target().work_item_name("det", 0)),
            "%sconst s_t idet = s_t(1) / %s;"
            % (indent, current_target().work_item_name("det", 0)),
        ]
    )
    point_streams = quadrature_fields.quadrature_field_streams(form)
    lines.extend(quadrature_fields.point_base_lines(point_streams, indent, quadrature_fields.SINGLE_POINT))
    lines.extend(
        quadrature_fields.load_lines(
            point_streams, indent, quadrature_fields.SINGLE_ELEMENT, quadrature_fields.SINGLE_POINT
        )
    )
    if uses_current:
        # The state's reference gradient is a sum over the element's nodes with
        # constant coefficients, so it needs neither a table nor a loop.  The
        # push-forward after it is the one every other shape uses.
        for row in range(n_field_components):
            for k in range(dim):
                nodal = sum(
                    (
                        sp.sympify(reference_gradients[shape][k])
                        * sp.Symbol(
                            # No subscript: the element-matrix kernel's state
                            # tile is flat, because it holds one element.
                            "bu_data[%d]"
                            % (shape * n_field_components + row,)
                        )
                        for shape in range(n_shape)
                    ),
                    sp.S.Zero,
                )
                lines.append(
                    "%sconst s_t gu_ref%d = %s;"
                    % (indent, row * dim + k, _sfem_ccode(nodal))
                )
        lines.extend(
            _sfem_soa_direct_hessian_push_forward_lines(weak_form, dim, indent)
        )

    entries = []
    for trial_component in range(n_field_components):
        for trial_shape in range(n_shape):
            substitution = {}
            for component in range(weak_form.n_field_components):
                for d in range(dim):
                    substitution[sp.Symbol("trial_grad[%d]" % (component * dim + d))] = (
                        sum(
                            (
                                sp.sympify(reference_gradients[trial_shape][k])
                                * adj[k * dim + d]
                                for k in range(dim)
                            ),
                            sp.S.Zero,
                        )
                        * idet
                        if component == trial_component
                        else sp.S.Zero
                    )
            column = [entry.subs(substitution) for entry in material]
            for test_component in range(n_field_components):
                for test_shape in range(n_shape):
                    entries.append(
                        weight
                        * sum(
                            (
                                sp.sympify(reference_gradients[test_shape][k])
                                * sum(
                                    (
                                        column[test_component * dim + d] * adj[k * dim + d]
                                        for d in range(dim)
                                    ),
                                    sp.S.Zero,
                                )
                                for k in range(dim)
                            ),
                            sp.S.Zero,
                        )
                    )

    # One elimination over the whole matrix.  Doing it per column would give
    # each column its own temporaries and share nothing between them, which is
    # the loop shape written out flat rather than the closed form.
    targets = [
        "element_matrix[%d]"
        % (
            (test_component * n_shape + test_shape) * n_field_components * n_shape
            + trial_component * n_shape
            + trial_shape
        )
        for trial_component in range(n_field_components)
        for trial_shape in range(n_shape)
        for test_component in range(n_field_components)
        for test_shape in range(n_shape)
    ]
    body = []
    _append_cse_array_assignments(
        body, tuple(entries), ["%s =" % target for target in targets], "hessian_tmp", one_point=True
    )
    lines.extend("%s%s" % (indent, line.strip()) for line in body)
    return lines


def _sfem_soa_direct_hessian_sum_factorized_assembly_lines(
    form,
    dim,
    quadrature_rule,
    reference_inputs,
    reference_prefix,
    indent,
    emit_tensor_product_static_constants=True,
    project=False,
):
    """The element matrix of a tensor-product element, accumulated as the rule is walked.

    Only the tangent of the points in hand is ever held.  Holding it at every
    point -- so that each trial column could be contracted over the whole rule
    in one factorised pass -- costs a tangent per point of memory for nothing
    the walk below does not do faster.  The walk is the element's:

    - one point at a time where the 1-D basis has two functions (HEX8, QUAD4):
      there is nothing to factorise, and the point's contribution is a dense,
      symmetric outer product (`point_test_symmetric_scalar`), upper triangle
      only, mirrored once at the end;
    - one slab at a time otherwise -- every point with the last coordinate
      fixed: the slab's tangent is pulled back and every trial column is
      contracted over the slab one dimension at a time
      (`tensor_slab_test_scalar`).  The matrix is symmetric, so a column is
      written as the row it equals, contiguously.

    Measured on Grace, one thread: on HEX8 the point walk takes 4.0 us an
    element against 5.4 us for the slab walk and 7.2 us for the tangent held at
    every point; on PROTEUS_HEX27 the slab walk takes 76 us against 84 us and
    151 us for the point walk.

    The state is evaluated once, factorised, by
    `tensor_gradient_contiguous_scalar`.  The `_scalar` micro-kernels are the
    ones assembly wants: it has a single element in hand.
    """
    n_field_components = form_n_field_components(form, dim)
    uses_current = form_reads_current(form, default=True)
    weak_form = form.weak_form
    material = _weak_form_material_expression(
        weak_form,
        form.name,
        _weak_form_deformation_gradient_substitutions(
            weak_form,
            "gu",
            scalar_temporaries=True,
        ),
        tuple(
            sp.symbols("trial_grad[%d]" % i)
            for i in range(weak_form.n_field_components * dim)
        ),
    )
    n_tangent = len(material)
    # Projected point by point on a device; on the host every point of a walk's step at once, in
    # lockstep across SIMD lanes (`project_abs_symmetric_lanes`), as in
    # `_sfem_soa_direct_hessian_matrix_assembly_lines`.
    lanes = project and not current_target().supports_device_kernels
    lines = [
        "%sfor (int entry = 0; entry < NDOFS * NDOFS; ++entry) {" % indent,
        "%s  element_matrix[entry] = s_t(0);" % indent,
        "%s}" % indent,
    ]
    if emit_tensor_product_static_constants:
        lines.extend(
            [
                kernel_constant("NQ1", quadrature_rule.tensor_product_n_qp_1d, indent=indent),
                kernel_constant("NS1", quadrature_rule.tensor_product_n_shape_1d, indent=indent),
            ]
        )
    if uses_current:
        lines.extend(
            _sfem_soa_direct_hessian_state_gradient_lines(dim, reference_prefix, indent)
        )
    point_streams = quadrature_fields.quadrature_field_streams(form)
    # The tangent at point q, its adjugate and its weight qw / det: what both
    # walks need from a point.  One evaluation, called by whichever walk this
    # element takes; the header is shared by every element of the dimension, so
    # the walk is chosen from NS1 at compile time.
    lines.append(
        "%sauto point_tangent = [&](const int q, s_t *const RSTR D, s_t *const RSTR adj_q, s_t &weight) {" % indent
    )
    point_indent = "%s  " % indent
    lines.extend(tensor_product_q_index_lines(dim, point_indent))
    lines.append(
        "%sconst s_t qw = %s;"
        % (point_indent, tensor_product_quadrature_weight_expr(dim, "%sq_weight_1d" % reference_prefix))
    )
    lines.extend(_sfem_soa_direct_hessian_point_geometry_lines(dim, point_indent))
    lines.extend(quadrature_fields.point_base_lines(point_streams, point_indent))
    lines.extend(
        quadrature_fields.load_lines(point_streams, point_indent, quadrature_fields.SINGLE_ELEMENT)
    )
    if uses_current:
        lines.extend(
            _sfem_soa_direct_hessian_current_gradient_lines(
                weak_form, dim, n_field_components, reference_inputs, True, False,
                reference_prefix, point_indent,
            )
        )
    lines.extend(
        _sfem_soa_direct_hessian_tangent_lines(material, dim, point_indent, declare=False, project=project and not lanes)
    )
    lines.extend(
        "%sadj_q[%d] = %s;" % (point_indent, c, current_target().work_item_name("adj", c))
        for c in range(dim * dim)
    )
    lines.extend(["%sweight = qw * idet;" % point_indent, "%s};" % indent])

    # One point at a time.
    size = n_tangent * n_tangent

    def point_walk(at):
        return [
            "%sfor (int q = 0; q < NQ; ++q) {" % at,
            "%s  s_t D[%d], adj_q[ND * ND], weight;" % (at, size),
            "%s  point_tangent(q, D, adj_q, weight);" % at,
            "%s  s_t g_ref[ND * NS];" % at,
            "%s  tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(%sshape_1d, %sgrad_1d, q, g_ref);"
            % (at, reference_prefix, reference_prefix),
            "%s  point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, weight, D, element_matrix);" % at,
            "%s}" % at,
        ]

    lines.append("%sif constexpr (NS1 == 2) {" % indent)
    if lanes:
        at = "%s    " % indent
        lines.extend(
            [
                "%s  if constexpr (PROJECT) {" % indent,
                "%ss_t Dq[NQ * %d], adjq[NQ * ND * ND], weights[NQ];" % (at, size),
                "%sfor (int q = 0; q < NQ; ++q) {" % at,
                "%s  point_tangent(q, &Dq[q * %d], &adjq[q * ND * ND], weights[q]);" % (at, size),
                "%s}" % at,
                "%sproject_abs_symmetric_lanes<s_t, %d, NQ>(Dq);" % (at, n_tangent),
                "%sfor (int q = 0; q < NQ; ++q) {" % at,
                "%s  s_t g_ref[ND * NS];" % at,
                "%s  tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(%sshape_1d, %sgrad_1d, q, g_ref);"
                % (at, reference_prefix, reference_prefix),
                "%s  point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, &adjq[q * ND * ND], weights[q], &Dq[q * %d], element_matrix);"
                % (at, size),
                "%s}" % at,
                "%s  } else {" % indent,
            ]
            + point_walk(at)
            + ["%s  }" % indent]
        )
    else:
        lines.extend(point_walk("%s  " % indent))
    lines.extend(
        [
            "%s  mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);" % indent,
            "%s} else {" % indent,
        ]
    )
    # One slab at a time.
    walk = "%s  " % indent
    slab = "NQ1 * NQ1" if dim == 3 else "NQ1"
    lines.extend(
        [
            "%sstatic constexpr int NP = %s;" % (walk, slab),
            "%ss_t slab_tangent[NP * %d];" % (walk, n_tangent * n_tangent),
            "%ss_t flux[NC * ND * NP];" % walk,
            "%sfor (int q_last = 0; q_last < NQ1; ++q_last) {" % walk,
        ]
    )

    def slab_points(at):
        return (
            [
                "%sfor (int p = 0; p < NP; ++p) {" % at,
                "%s  s_t D[%d], adj_q[ND * ND], weight;" % (at, size),
                "%s  point_tangent(p + NP * q_last, D, adj_q, weight);" % at,
            ]
            + _sfem_soa_direct_hessian_pullback_lines(n_field_components, dim, "slab_tangent[p * %d + %%d]" % size, "%s  " % at)
            + ["%s}" % at]
        )

    if lanes:
        at = "%s    " % walk
        lines.extend(
            [
                "%s  if constexpr (PROJECT) {" % walk,
                "%ss_t Dp[NP * %d], adjp[NP * ND * ND], wp[NP];" % (at, size),
                "%sfor (int p = 0; p < NP; ++p) {" % at,
                "%s  point_tangent(p + NP * q_last, &Dp[p * %d], &adjp[p * ND * ND], wp[p]);" % (at, size),
                "%s}" % at,
                "%sproject_abs_symmetric_lanes<s_t, %d, NP>(Dp);" % (at, n_tangent),
                "%sfor (int p = 0; p < NP; ++p) {" % at,
                "%s  const s_t *const RSTR D = &Dp[p * %d];" % (at, size),
                "%s  const s_t *const RSTR adj_q = &adjp[p * ND * ND];" % at,
                "%s  const s_t weight = wp[p];" % at,
            ]
            + _sfem_soa_direct_hessian_pullback_lines(n_field_components, dim, "slab_tangent[p * %d + %%d]" % size, "%s  " % at)
            + ["%s}" % at, "%s  } else {" % walk]
            + slab_points(at)
            + ["%s  }" % walk]
        )
    else:
        lines.extend(slab_points("%s  " % walk))
    lines.extend(
        [
            "%s  for (int trial_component = 0; trial_component < NC; ++trial_component) {" % walk,
            "%s    for (int trial_shape = 0; trial_shape < NS; ++trial_shape) {" % walk,
        ]
    )
    lines.extend(
        _tensor_product_shape_coordinate_lines(dim, "trial_shape", "trial", "%s      " % walk)
    )
    last = "trial_sz" if dim == 3 else "trial_sy"
    lines.append(
        "%s      const s_t b_last = %sshape_1d[q_last * NS1 + %s], g_last = %sgrad_1d[q_last * NS1 + %s];"
        % (walk, reference_prefix, last, reference_prefix, last)
    )
    lines.append("%s      for (int p = 0; p < NP; ++p) {" % walk)
    inner = "%s        " % walk
    if dim == 3:
        lines.extend(
            [
                "%sconst int qx = p %% NQ1, qy = p / NQ1;" % inner,
                "%sconst s_t bx = %sshape_1d[qx * NS1 + trial_sx], gx = %sgrad_1d[qx * NS1 + trial_sx];"
                % (inner, reference_prefix, reference_prefix),
                "%sconst s_t by = %sshape_1d[qy * NS1 + trial_sy], gy = %sgrad_1d[qy * NS1 + trial_sy];"
                % (inner, reference_prefix, reference_prefix),
                "%sconst s_t r0 = gx * by * b_last, r1 = bx * gy * b_last, r2 = bx * by * g_last;" % inner,
            ]
        )
    else:
        lines.extend(
            [
                "%sconst int qx = p;" % inner,
                "%sconst s_t bx = %sshape_1d[qx * NS1 + trial_sx], gx = %sgrad_1d[qx * NS1 + trial_sx];"
                % (inner, reference_prefix, reference_prefix),
                "%sconst s_t r0 = gx * b_last, r1 = bx * g_last;" % inner,
            ]
        )
    lines.extend(
        [
            "%sconst s_t *const RSTR tangent_p = &slab_tangent[p * %d + trial_component * ND];"
            % (inner, n_tangent * n_tangent),
            # Written out over the trial gradient's components: as a loop over
            # them, the slab walk was 6% slower on Grace (gcc 13).
            "%sfor (int row = 0; row < NC * ND; ++row) {" % inner,
            "%s  flux[row * NP + p] = %s;"
            % (inner, " + ".join("tangent_p[row * NC * ND + %d] * r%d" % (l, l) for l in range(dim))),
            "%s}" % inner,
            "%s      }" % walk,
            # The matrix is symmetric, so the column is written as the row it equals.
            "%s      for (int component = 0; component < NC; ++component) {" % walk,
            "%s        tensor_slab_test_scalar<s_t, NQ1, NS1, ND>(%sshape_1d, %sgrad_1d, q_last, &flux[component * ND * NP],"
            % (walk, reference_prefix, reference_prefix),
            "%s            &element_matrix[(trial_component * NS + trial_shape) * NDOFS + component * NS]);" % walk,
            "%s      }" % walk,
            "%s    }" % walk,
            "%s  }" % walk,
            "%s}" % walk,
            "%s}" % indent,
        ]
    )
    return lines


def _sfem_soa_direct_hessian_material(form, dim):
    """The material's response to a trial gradient at a point's `gu`: linear in it, its
    coefficients are the point's tangent (`_sfem_soa_direct_hessian_tangent_lines`)."""
    weak_form = form.weak_form
    return _weak_form_material_expression(
        weak_form,
        form.name,
        _weak_form_deformation_gradient_substitutions(
            weak_form,
            "gu",
            scalar_temporaries=True,
        ),
        tuple(
            sp.symbols("trial_grad[%d]" % i)
            for i in range(weak_form.n_field_components * dim)
        ),
    )


def _sfem_soa_direct_hessian_point_state_lines(
    form,
    dim,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_prefix,
    at,
    uses_current,
):
    """What the tangent at point `q` reads: its integration-point fields and, where it depends
    on the state (`uses_current`), the current gradient `gu`."""
    point_streams = quadrature_fields.quadrature_field_streams(form)
    out = list(quadrature_fields.point_base_lines(point_streams, at))
    out.extend(quadrature_fields.load_lines(point_streams, at, quadrature_fields.SINGLE_ELEMENT))
    if uses_current:
        out.extend(
            _sfem_soa_direct_hessian_current_gradient_lines(
                form.weak_form,
                dim,
                form_n_field_components(form, dim),
                reference_inputs,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                reference_prefix,
                at,
            )
        )
    return out


def _sfem_soa_direct_hessian_matrix_assembly_lines(
    form,
    dim,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_prefix,
    indent,
    emit_tensor_product_static_constants=True,
    project=False,
):
    uses_current = form_reads_current(form, default=True)
    material = _sfem_soa_direct_hessian_material(form, dim)
    lines = [
        "%sfor (int entry = 0; entry < NDOFS * NDOFS; ++entry) {" % indent,
        "%s  element_matrix[entry] = s_t(0);" % indent,
        "%s}" % indent,
    ]
    if use_tensor_product_reference and emit_tensor_product_static_constants:
        lines.extend(
            [
                kernel_constant("NQ1", quadrature_rule.tensor_product_n_qp_1d, indent=indent),
                kernel_constant("NS1", quadrature_rule.tensor_product_n_shape_1d, indent=indent),
            ]
        )
    if uses_current and use_tensor_product_reference:
        lines.extend(
            _sfem_soa_direct_hessian_state_gradient_lines(dim, reference_prefix, indent)
        )
    n_tangent = len(material)
    # The projected tangent is projected point by point on a device, where a work item is a point's
    # worth of registers already, and on the host for every point of the element at once, in
    # lockstep across SIMD lanes (`project_abs_symmetric_lanes`): the points' tangents are
    # gathered first, projected together, then contracted.
    on_device = current_target().supports_device_kernels

    def point_geometry(at, weight=True):
        out = []
        if use_tensor_product_reference:
            out.extend(tensor_product_q_index_lines(dim, at))
            if weight:
                out.append(
                    "%sconst s_t qw = %s;"
                    % (at, tensor_product_quadrature_weight_expr(dim, "%sq_weight_1d" % reference_prefix))
                )
        elif weight:
            out.append("%sconst s_t qw = %sq_weight[q];" % (at, reference_prefix))
        # No work item opened: see `_sfem_soa_direct_hessian_point_geometry_lines`.
        out.append("%sconst ptrdiff_t goff = q;" % at)
        for component in range(dim * dim):
            out.append(
                "%sconst s_t %s = badj%d[goff];"
                % (at, current_target().work_item_name("adj", component), component)
            )
        out.extend(
            [
                "%sconst s_t %s = bdet0[goff];" % (at, current_target().work_item_name("det", 0)),
                "%sconst s_t idet = s_t(1) / %s;" % (at, current_target().work_item_name("det", 0)),
            ]
        )
        return out

    def point_state(at):
        return _sfem_soa_direct_hessian_point_state_lines(
            form,
            dim,
            reference_inputs,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            reference_prefix,
            at,
            uses_current,
        )

    def point_contraction(at):
        # The point's reference gradients, every shape, laid out [k][s].
        out = ["%ss_t g_ref[ND * NS];" % at, "%sfor (int shape = 0; shape < NS; ++shape) {" % at]
        if use_tensor_product_reference:
            out.extend(_tensor_product_shape_coordinate_lines(dim, "shape", "point", "%s  " % at))
        for k in range(dim):
            out.append(
                "%s  g_ref[%d * NS + shape] = %s;"
                % (
                    at,
                    k,
                    _sfem_soa_reference_gradient_expr_for_shape(
                        dim,
                        k,
                        use_tensor_product_reference,
                        use_reference_gradient_vectors,
                        reference_inputs,
                        "shape",
                        coord_prefix="point",
                        reference_prefix=reference_prefix,
                    ),
                )
            )
        out.extend(
            [
                "%s}" % at,
                "%sconst s_t adj_q[ND * ND] = {%s};"
                % (at, ", ".join(current_target().work_item_name("adj", c) for c in range(dim * dim))),
                "%spoint_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, qw * idet, D, element_matrix);" % at,
            ]
        )
        return out

    def one_pass(at, hook):
        inner = "%s  " % at
        return (
            ["%sfor (int q = 0; q < NQ; ++q) {" % at]
            + point_geometry(inner)
            + point_state(inner)
            + _sfem_soa_direct_hessian_tangent_lines(material, dim, inner, project=hook)
            + point_contraction(inner)
            + ["%s}" % at]
        )

    if project and not on_device:
        at = "%s  " % indent
        inner = "%s    " % indent
        size = n_tangent * n_tangent
        lines.extend(
            ["%sif constexpr (PROJECT) {" % indent, "%ss_t Dq[NQ * %d];" % (at, size), "%sfor (int q = 0; q < NQ; ++q) {" % at]
            + point_geometry(inner, weight=False)
            + point_state(inner)
            + ["%ss_t *const RSTR D = &Dq[q * %d];" % (inner, size)]
            + _sfem_soa_direct_hessian_tangent_lines(material, dim, inner, declare=False)
            + [
                "%s}" % at,
                "%sproject_abs_symmetric_lanes<s_t, %d, NQ>(Dq);" % (at, n_tangent),
                "%sfor (int q = 0; q < NQ; ++q) {" % at,
            ]
            + point_geometry(inner)
            + ["%sconst s_t *const RSTR D = &Dq[q * %d];" % (inner, size)]
            + point_contraction(inner)
            + ["%s}" % at, "%s} else {" % indent]
            + one_pass(at, hook=False)
            + ["%s}" % indent]
        )
    else:
        lines.extend(one_pass(indent, hook=project))
    lines.append("%smirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);" % indent)
    return lines


def _sfem_soa_direct_hessian_element_matrix_call_lines(
    function_name,
    dim,
    material_parameter_names,
    uses_current,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    reference_inputs,
    tensor_shape_name,
    tensor_grad_name,
    tensor_weight_name,
    scalar_weight_name,
    reference_prefix,
    indent,
    constant_p1=False,
    quadrature_streams=(),
    project=False,
):
    args = [
        *("badj%d" % i for i in range(dim * dim)),
        "bdet0",
    ]
    if constant_p1:
        # It reads no table, so it is passed none: the signature and this call
        # skip the reference arguments together.
        pass
    elif use_tensor_product_reference:
        args.extend((tensor_shape_name, tensor_grad_name, tensor_weight_name))
    elif use_reference_gradient_vectors:
        args.extend(
            "%s%s" % (reference_prefix, _sfem_reference_gradient_vector_name(component))
            for component in range(dim)
        )
        args.append(scalar_weight_name)
    else:
        args.extend(
            "%s%s" % (reference_prefix, array_input.name)
            for array_input in reference_inputs
        )
        args.append(scalar_weight_name)
    args.extend(material_parameter_names)
    # One element in hand, so each stream is offset to it and strided by the mesh.
    args.extend(quadrature_fields.block_call_arguments(quadrature_streams, "element", "nelements"))
    if uses_current:
        args.append("bu_data")
    args.append("element_matrix")
    return (
        "%s%s%s(%s);"
        % (
            indent,
            function_name,
            _block_template_arguments(constant_p1, ("PROJECT",) if project else ()),
            ", ".join(args),
        ),
    )


def _sfem_soa_hessian_packed_crs_passes(
    coordinate_streams_name,
    dim,
    direct_hessian_function_name,
    function_base,
    identity_stream_shape_order,
    lines,
    local_prefix,
    material_parameter_names,
    n_nodes,
    n_qp,
    omit_reference_basis_inputs,
    packed_crs_passes,
    prefix,
    quadrature_rule,
    reference_inputs,
    reference_prefix,
    scalar_weight_name,
    source_builder,
    stream_shape_order,
    tensor_grad_name,
    tensor_shape_name,
    tensor_weight_name,
    use_reference_gradient_vectors,
    use_tensor_product_geometry,
    use_tensor_product_reference,
    uses_current,
    n_field_components=None,
    assembly=None,
    constant_p1=False,
    quadrature_streams=(),
):
    """The multi-pass packed CRS assembly: discover the pattern, then fill it.

    Lifted out of `_sfem_soa_hessian_matrix_assembly_function` unchanged --
    except that `row_pointer` and `column_index` were free variables of the
    enclosing function and did not come across, so the discover pass raised
    `NameError` the moment anything reached it.  Nothing did while the only
    materials with a packed CRS variant were vector-valued and took another
    branch first.  They are parameters now, defaulted the way every other
    scatter in this file defaults them.
    """
    assembly = BSRAssemblyPlan() if assembly is None else assembly
    row_pointer = assembly.row_pointer
    column_index = assembly.column_index
    n_field_components = dim if n_field_components is None else n_field_components
    if packed_crs_passes:
        packed_fill_impl = "%s_packed_fill_impl" % function_base
        packed_discover_impl = "%s_packed_discover_impl" % function_base
        packed_common_params = [
            argument.declaration for argument in PACKED_MESH_CORE_ARGUMENTS
        ]
        packed_state_params = [
            "const g_t *const *const RSTR points",
        ]
        packed_state_params.extend(
            "const s_t %s" % parameter
            for parameter in material_parameter_names
        )
        packed_state_params.extend(quadrature_fields.mesh_parameters(quadrature_streams))
        if uses_current:
            packed_state_params.append("const ptrdiff_t u_stride")
            packed_state_params.extend(
                "const s_t *const RSTR u%s" % _component_name(d)
                for d in range(n_field_components)
            )
        packed_fill_params = tuple(
            packed_common_params
            + packed_state_params
            + [
                "const count_t *const RSTR packed_element_entries",
                "s_t *const RSTR values",
            ]
        )
        packed_discover_params = tuple(
            packed_common_params
            + [
                "const count_t *const RSTR %s" % row_pointer,
                "const idx_t *const RSTR %s" % column_index,
                "count_t *const RSTR packed_element_entries",
            ]
        )
        lines.extend(
            [
                "template <typename s_t, typename g_t>",
                "static int %s(" % packed_discover_impl,
            ]
        )
        lines.extend(parameter_list_lines(packed_discover_params))
        lines.extend(
            [
                ") {",
                kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
                kernel_constant("NS", n_nodes, indent="  "),
                discard_unused("nnodes", indent="  "),
                discard_unused("max_nodes_per_pack", indent="  "),
                discard_unused("n_shared_nodes", indent="  "),
                *source_builder.parallel_for_lines(),
                "  for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {",
                "    const ptrdiff_t e_start = pack * n_elements_per_pack;",
                "    const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);",
                "    for (ptrdiff_t element = e_start; element < e_end; ++element) {",
                "      idx_t ev[NS];",
                "      for (int shape = 0; shape < NS; ++shape) {",
                "        ev[shape] = %s_packed_global_node(elements[shape][element], pack, owned_nodes_ptr, ghost_ptr, ghost_idx);" % function_base,
                "      }",
                "      count_t *const entries = &packed_element_entries[element * (NC * NS) * (NC * NS)];",
                "      %s_discover_packed_crs_entries<s_t>(ev, rowptr, colidx, entries);" % function_base,
                "    }",
                "  }",
                "  return SFEM_SUCCESS;",
                "}",
                "",
                "template <typename s_t, typename g_t>",
                "static int %s(" % packed_fill_impl,
            ]
        )
        lines.extend(parameter_list_lines(packed_fill_params))
        lines.extend(
            [
                ") {",
                kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
                kernel_constant("NQ", n_qp, indent="  "),
                kernel_constant("NS", n_nodes, indent="  "),
                *_width_constant_lines("1", indent="  "),
                kernel_constant("NDOFS", "NC * NS", indent="  "),
                discard_unused("nnodes", indent="  "),
                discard_unused("n_shared_nodes", indent="  "),
            ]
        )
        for d in range(dim):
            lines.append(
                "  const g_t *const RSTR %s = points[%d];"
                % (_component_name(d), d)
            )
        lines.extend(
            _ordered_element_pointer_array_lines(
                "uint16_t",
                "coordinate_elements",
                "elements",
                stream_shape_order,
                "  ",
            )
        )
        lines.extend(
            _sfem_soa_mesh_reference_alias_lines(
                prefix,
                quadrature_rule,
                reference_inputs,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                "isoparametric",
                emit_reference_basis=True,
            )
        )
        lines.extend(
            [
                "",
                "#pragma omp parallel",
                "  {",
                _packed_coordinate_scratch_line("g_t"),
            ]
        )
        if uses_current:
            lines.append(
                "    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);"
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
                *_packed_coordinate_gather_lines(dim, "g_t"),
            ]
        )
        if uses_current:
            lines.extend(
                [
                    "      const s_t *const u_components[NC] = {%s};"
                    % ", ".join("u%s" % _component_name(d) for d in range(n_field_components)),
                    "      for (int d = 0; d < NC; ++d) {",
                    "        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;",
                    "        const s_t *const RSTR u_component = u_components[d];",
                    "        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {",
                    "          pk_u_component[k] = u_component[(owned_nodes_ptr[pack] + k) * u_stride];",
                    "        }",
                    "        for (ptrdiff_t k = 0; k < n_ghost; ++k) {",
                    "          pk_u_component[n_contiguous + k] = u_component[ghosts[k] * u_stride];",
                    "        }",
                    "      }",
                ]
            )
        lines.extend(
            [
                "",
                "      for (ptrdiff_t element = e_start; element < e_end; ++element) {",
                "        s_t element_matrix[NDOFS * NDOFS];",
                "        s_t bcoordinate_data[NS * ND]%s;" % _wi_extent(),
                kernel_constant("ne", _work_item_block_stride(), indent="        "),
            ]
        )
        if uses_current:
            lines.append("        s_t bu_data[NS * NC]%s;" % _wi_extent())
        for stream in _soa_array_stream_names(_adjugate_input(dim)):
            lines.append("        s_t b%s[%s];" % (stream, c_product("NQ", *_width_factors())))
        lines.append("        s_t bdet0[%s];" % c_product("NQ", *_width_factors()))
        lines.extend(
            [
                "",
                "        for (int shape = 0; shape < NS; ++shape) {",
                "          const uint16_t packed_node = elements[shape][element];",
                *([] if identity_stream_shape_order else ["          const uint16_t coordinate_packed_node = coordinate_elements[shape][element];"]),
                "          for (int d = 0; d < ND; ++d) {",
                "            bcoordinate_data[shape * ND + d]" + _first_slot() + " = pk_coordinates[d * max_nodes_per_pack + %s];" % ("packed_node" if identity_stream_shape_order else "coordinate_packed_node"),
            ]
        )
        lines.append("          }")
        if uses_current:
            lines.extend(
                [
                    "          for (int d = 0; d < NC; ++d) {",
                    "            bu_data[shape * NC + d]%s = pk_u[d * max_nodes_per_pack + packed_node];" % _first_slot(),
                    "          }",
                ]
            )
        lines.extend(
            [
                "        }",
                "",
            ]
        )
        if use_tensor_product_geometry:
            lines.extend(
                tensor_product_gradient_isoparametric_geometry_lines(
                    dim_name="ND",
                    dim=dim,
                    n_shape=n_nodes,
                    n_qp=quadrature_rule.n_qp,
                    local_prefix=local_prefix,
                    coordinate_streams="bcoordinate_data",
                    contiguous_coordinate_streams=True,
                    adjugate_target=lambda component, index: (
                        "badj%d[%s]" % (component, index)
                    ),
                    determinant_target=lambda index: (
                        "bdet0[%s]" % index
                    ),
                    adjugate_streams=tuple(
                        "badj%d" % component
                        for component in range(dim * dim)
                    ),
                    determinant_stream="bdet0",
                    shape_name=tensor_shape_name,
                    grad_name=tensor_grad_name,
                )
            )
        else:
            lines.extend(["", *quadrature_scope_lines(quadrature_rule.element_type, "      ")])
            geometry_lines = _sfem_soa_isoparametric_geometry_lines(
                dim,
                n_nodes,
                quadrature_rule,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                reference_inputs,
                q_major=True,
                reference_prefix=reference_prefix,
                source_builder=source_builder,
                coordinate_streams=coordinate_streams_name,
            )
            lines.extend("  %s" % line if line else line for line in geometry_lines)
            lines.append("      }")
        lines.append("")
        lines.extend(
            _sfem_soa_direct_hessian_element_matrix_call_lines(
                direct_hessian_function_name,
                dim,
                material_parameter_names,
                uses_current,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                reference_inputs,
                tensor_shape_name,
                tensor_grad_name,
                tensor_weight_name,
                scalar_weight_name,
                reference_prefix,
                "      ",
                    constant_p1=constant_p1,
                quadrature_streams=quadrature_streams,
            )
        )
        lines.extend(
            [
                "",
                "      const count_t *const entries = &packed_element_entries[element * NDOFS * NDOFS];",
                "      %s_scatter_packed_crs_entries(element_matrix, entries, values);" % function_base,
                "      }",
                "    }",
                "  }",
                "  return SFEM_SUCCESS;",
                "}",
                "",
            ]
        )


def _nodal_diagonal_tangent(plan, form, dim):
    """The entries of the point's tangent `plan` needs: the lines, and each one's symbol."""
    material = _sfem_soa_direct_hessian_material(form, dim)
    trial = [sp.Symbol("trial_grad[%d]" % j) for j in range(len(material))]
    check_tangent_symmetry(material, trial)
    tangent, formed = {}, {}
    for (c, e), (d, f) in tangent_entries(plan, dim):
        row, column = sorted((c * dim + e, d * dim + f))
        expression = sp.diff(material[row], trial[column])
        symbol = sp.Symbol("tangent%d_%d" % (row, column))
        tangent[(c, e), (d, f)] = symbol if expression != 0 else expression
        formed.update(((symbol, expression),) if expression != 0 else ())
    lines = []
    _append_cse_array_assignments(
        lines, tuple(formed.values()), ["const s_t %s =" % symbol for symbol in formed], "tangent_tmp"
    )
    return ["      %s" % line.strip() for line in lines], tangent


def _nodal_diagonal_plans_of(forms, block_diagonal):
    return [
        plan
        for form in forms
        for plan in nodal_diagonal_plans(form, ("block_diag_sym",) if block_diagonal else ())
    ]


def _nodal_diagonal_block_name(local_prefix, plan):
    return "%s_%s_block" % (local_prefix, plan.operation)


def _nodal_diagonal_affine_block_name(local_prefix, plan, element_type):
    return "%s_%s_affine_%s_block" % (local_prefix, element_type.lower(), plan.operation)


def _nodal_diagonal_constant_p1_block_lines(plan, form, dim, name, rule, source_builder):
    """The block of the simplex whose basis has constant gradients."""
    streams = quadrature_fields.quadrature_field_streams(form)
    components = form_n_field_components(form, dim)
    gradients = constant_p1_simplex_reference_gradients(rule)
    item = current_target().work_item_index()
    states = range(int(form_reads_current(form, default=True)))
    tangent_lines, tangent = _nodal_diagonal_tangent(plan, form, dim)
    return constant_p1_diagonal_block_lines(
        plan,
        dim,
        functools.partial(_sfem_soa_block_signature_lines, name, source_builder=source_builder, expanded=True),
        [
            *_count_params(),
            *("const s_t *const RSTR adj%d" % k for k in range(dim * dim)),
            "const s_t *const RSTR det0",
            *_form_material_parameter_declarations(form),
            *quadrature_fields.block_parameters(streams),
            *("const s_t *const RSTR u_streams[NS * %d]" % components for _state in states),
            "s_t *const RSTR out_streams[NS * %d]" % len(plan.entries),
        ],
        streams,
        constant_p1_simplex_weight(rule),
        [
            _constant_p1_field_gradient_expr(
                gradients, dim, lambda shape, c=c: "u_streams[%d][%s]" % (shape * components + c, item), axis
            )
            for _state in states
            for c in range(components)
            for axis in range(dim)
        ],
        [[_constant_reference_gradient_expr(gradients, shape, axis) for axis in range(dim)] for shape in range(dim + 1)],
        _sfem_soa_direct_hessian_push_forward_lines(form.weak_form, dim, "      "),
        tangent_lines,
        tangent,
        lambda i, e: sp.Symbol(current_target().work_item_name("adj", i * dim + e)),
        current_target().work_item_name("det", 0),
        _sfem_ccode,
    )


def _nodal_diagonal_block_lines(
    form, local_prefix, dim, block_diagonal, quadrature_rule, use_tensor_product_reference, source_builder
):
    """The blocks `_nodal_diagonal_operator_lines` calls, in the header of the element's family:
    the closed forms of its elements in affine geometry, that of its element with constant gradients
    where it has no closed form, and the one that integrates."""
    lines = []
    closed = {
        str(affine.element.element_type).upper()
        for element_type in affine_mode_family_elements(local_prefix, dim)
        for affine in _affine_mode_plans(form, local_prefix, element_type)
    }
    constant_p1 = [
        (name, rule)
        for name, rule in filter(None, [_constant_p1_specialized_local(local_prefix, quadrature_rule)])
        if str(rule.element_type).upper() not in closed
    ]
    plans = _nodal_diagonal_plans_of((form,), block_diagonal)
    streams = quadrature_fields.quadrature_field_streams(form)
    components = form_n_field_components(form, dim)
    uses_current = form_reads_current(form, default=True)
    for plan in plans:
        for affine_plan in (
            affine
            for element_type in affine_mode_family_elements(local_prefix, dim)
            for affine in _affine_mode_plans(form, local_prefix, element_type)
        ):
            geometry = [
                stream
                for array_input in _packed_affine_geometry_inputs(dim, affine_plan.metric_scale)
                for stream in _soa_array_stream_names(array_input)
            ]
            item = current_target().work_item_index()
            bound = {sp.Symbol(stream): sp.Symbol("%s[%s]" % (stream, item)) for stream in geometry}
            lines.extend(
                affine_diagonal_block_lines(
                    plan,
                    affine_plan.diagonal(plan.entries),
                    lambda expression, bound=bound: sp.sympify(expression).xreplace(bound),
                    functools.partial(
                        _sfem_soa_block_signature_lines,
                        _nodal_diagonal_affine_block_name(local_prefix, plan, affine_plan.element.element_type),
                        source_builder=source_builder,
                        expanded=True,
                    ),
                    [*_count_params(), *("const s_t *const RSTR %s" % stream for stream in geometry)],
                    _form_material_parameter_declarations(form),
                    len(affine_plan.element.nodes),
                    _sfem_ccode,
                )
            )
        for p1_prefix, rule in constant_p1:
            lines.extend(
                _nodal_diagonal_constant_p1_block_lines(
                    plan, form, dim, _nodal_diagonal_block_name(p1_prefix, plan), rule, source_builder
                )
            )
        tangent_lines, tangent = _nodal_diagonal_tangent(plan, form, dim)
        lines.extend(
            quadrature_diagonal_block_lines(
                plan,
                dim,
                components,
                use_tensor_product_reference,
                uses_current,
                functools.partial(
                    _sfem_soa_block_signature_lines,
                    _nodal_diagonal_block_name(local_prefix, plan),
                    source_builder=source_builder,
                ),
                [
                    *_count_params(),
                    "const ptrdiff_t geometry_stride",
                    *("const s_t *const RSTR adj%d" % k for k in range(dim * dim)),
                    "const s_t *const RSTR det0",
                    *_NODAL_DIAGONAL_TABLES[bool(use_tensor_product_reference)](dim),
                    _QUADRATURE_WEIGHT_PARAMETER[bool(use_tensor_product_reference)],
                    *_form_material_parameter_declarations(form),
                    *quadrature_fields.block_parameters(streams),
                    *("const s_t *const RSTR u_streams[NS * %d]" % components for _state in range(int(uses_current))),
                    "s_t *const RSTR out_streams[NS * %d]" % len(plan.entries),
                ],
                streams,
                _NODAL_DIAGONAL_WEIGHT[bool(use_tensor_product_reference)](dim),
                _sfem_soa_direct_hessian_push_forward_lines(form.weak_form, dim, "      "),
                tangent_lines,
                tangent,
                lambda i, e: sp.Symbol(current_target().work_item_name("adj", i * dim + e)),
                current_target().work_item_name("det", 0),
                _sfem_ccode,
            )
        )
    return lines


#: The tables of the basis the integrating block reads, and a point's weight, by family.
_NODAL_DIAGONAL_TABLES = {
    True: lambda dim: _line_table_params(),
    False: lambda dim: [
        "const s_t *const RSTR %s" % _sfem_reference_gradient_vector_name(component) for component in range(dim)
    ],
}
_NODAL_DIAGONAL_WEIGHT = {
    True: lambda dim: [
        *(line.strip() for line in tensor_product_q_index_lines(dim, "")),
        "const s_t qw = %s;" % tensor_product_quadrature_weight_expr(dim),
    ],
    False: lambda dim: ["const s_t qw = q_weight[q];"],
}


def _affine_assembly_plans(form, local_prefix, element_type):
    """The closed form of this element's matrix in affine geometry, one plan or none: the host assembles it
    macro element by macro element (`emitters/macro_assembly.py`), a device by pairs of nodes
    (`emitters/device_assembly.py`)."""
    if form.name != "apply" or form.weak_form is None:
        return ()
    return _affine_mode_plans(form, local_prefix, element_type)


def _affine_element_matrix_block_name(local_prefix, element_type):
    return "%s_%s_affine_element_matrix" % (local_prefix, str(element_type).lower())


def _affine_plan_geometry_streams(plan, dim):
    return tuple(
        stream
        for array_input in _packed_affine_geometry_inputs(dim, plan.metric_scale)
        for stream in _soa_array_stream_names(array_input)
    )


def _no_element_matrix_lines(_form, _local_prefix, _dim, _source_builder):
    """A device assembles by pairs of nodes: it has no element matrix."""
    return []


def _affine_element_matrix_block_lines(form, local_prefix, dim, source_builder):
    """The closed-form element matrices of the family's elements."""
    lines = []
    for element_type in affine_mode_family_elements(local_prefix, dim):
        for plan in _affine_assembly_plans(form, local_prefix, element_type):
            geometry = _affine_plan_geometry_streams(plan, dim)
            lines.extend(
                element_matrix_block_lines(
                    plan,
                    lambda params, name=_affine_element_matrix_block_name(local_prefix, plan.element.element_type): [
                        "template <typename s_t, int NS>",
                        "static %s void %s(" % (_inline_qualifier(source_builder), name),
                        *parameter_list_lines(params),
                        ") {",
                    ],
                    ["const s_t %s" % stream for stream in geometry],
                    _form_material_parameter_declarations(form),
                    sp.sympify,
                    _sfem_ccode,
                )
            )
    return lines


_AFFINE_ELEMENT_MATRIX_BY_DEVICE = {False: _affine_element_matrix_block_lines, True: _no_element_matrix_lines}


def _host_affine_assembly_lines(form, function_name, params, plan, geometry, local_prefix, shape_order, element_type, dim):
    return affine_assembly_mesh_lines(
        function_name.replace("_hessian_", "_hessian_bsr_"),
        function_name.replace("_hessian_", "_hessian_bsr_macro_"),
        [*params, "const count_t *const RSTR n2e_ptr", "const element_idx_t *const RSTR n2e_idx"],
        walk_plan(form, "hessian_bsr", element_type, len(shape_order), "affine", False),
        form_n_field_components(form, dim),
        geometry,
        _MACRO_GEOMETRY_PARAMETER[True](plan.metric_scale),
        form_material_parameter_names(form),
        _affine_element_matrix_block_name(local_prefix, plan.element.element_type),
        shape_order,
    )


def _device_affine_assembly_lines(form, function_name, params, plan, geometry, _local_prefix, shape_order, element_type, dim):
    return pair_assembly_lines(
        plan,
        function_name.replace("_hessian_", "_hessian_bsr_"),
        function_name.replace("_hessian_", "_hessian_bsr_macro_"),
        params,
        walk_plan(form, "hessian_bsr", element_type, len(shape_order), "affine", False),
        form_n_field_components(form, dim),
        geometry,
        _MACRO_GEOMETRY_PARAMETER[True](plan.metric_scale),
        form_material_parameter_names(form),
        shape_order,
    )


_AFFINE_ASSEMBLY_BY_DEVICE = {False: _host_affine_assembly_lines, True: _device_affine_assembly_lines}


def _affine_assembly_operator_lines(form, prefix, local_prefix, dim, n_nodes, quadrature_rule, basis_family, array_inputs, matrix_formats):
    """BSR in affine geometry, where the element matrix has a closed form."""
    lines = []
    for plan in _affine_assembly_plans(form, local_prefix, quadrature_rule.element_type):
        for _bsr in (matrix_format for matrix_format in matrix_formats if matrix_format == "bsr"):
            geometry = _affine_plan_geometry_streams(plan, dim)
            use_tensor_product_reference = _use_tensor_product_reference(
                quadrature_rule, _sfem_soa_reference_inputs(array_inputs), basis_family
            )
            lines.append("")
            lines.extend(
                _AFFINE_ASSEMBLY_BY_DEVICE[current_target().supports_device_kernels](
                    form,
                    _sfem_soa_hessian_matrix_public_function_base(prefix, quadrature_rule, "affine"),
                    [
                        "const ptrdiff_t nelements",
                        "const ptrdiff_t nnodes",
                        "idx_t **const RSTR elements",
                        *("const geom_t *const RSTR %s" % abi_geometry_name(stream) for stream in geometry),
                        *_form_material_parameter_declarations(form),
                        "const count_t *const RSTR rowptr",
                        "const idx_t *const RSTR colidx",
                        "v_t *const RSTR values",
                    ],
                    plan,
                    geometry,
                    local_prefix,
                    _tensor_product_stream_shape_order(quadrature_rule, dim, n_nodes)
                    if use_tensor_product_reference
                    else tuple(range(n_nodes)),
                    quadrature_rule.element_type,
                    dim,
                )
            )
    return lines


def _nodal_diagonal_operator_lines(
    form,
    prefix,
    local_prefix,
    dim,
    n_nodes,
    vector_size,
    array_inputs,
    quadrature_rule,
    basis_family,
    geometry_family,
    matrix_formats,
    geometry_mode,
    source_builder,
):
    """The kernels of the nodes' own blocks (`plans/nodal_diagonal.py`) on this element."""
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    use_tensor_product_reference = _use_tensor_product_reference(quadrature_rule, reference_inputs, basis_family)
    use_reference_gradient_vectors = (
        not use_tensor_product_reference and len(reference_inputs) == 1 and reference_inputs[0].name == "grad_ref"
    )
    is_affine = geometry_mode == "affine"
    reference_prefix = "%s_" % geometry_mode
    material_parameter_names = form_material_parameter_names(form)
    streams = quadrature_fields.quadrature_field_streams(form)
    uses_current = form_reads_current(form, default=True)
    components = tuple(_component_name(d) for d in range(form_n_field_components(form, dim)))
    # The closed form, where the element and the form have one, or constant gradients: neither tables
    # nor weights.
    affine_plans = _mesh_affine_mode_plans(form, local_prefix, quadrature_rule, geometry_mode)
    p1_prefix = _constant_p1_specialized_local_prefix(local_prefix, quadrature_rule)
    closed_form = bool(affine_plans) or p1_prefix is not None
    metric = next((plan.metric_scale for plan in affine_plans), None)
    geometry_streams = tuple(
        stream
        for array_input in _packed_affine_geometry_inputs(dim, metric)
        for stream in _soa_array_stream_names(array_input)
    )
    lines = []
    by_points = forms_blocks_by_points(
        block_diagonal_admits(
            form,
            dim,
            quadrature_rule.n_qp,
            matrix_formats,
            on_device=current_target().supports_device_kernels,
            tensor_product=use_tensor_product_reference,
            tensor_product_geometry=is_tensor_product_family(geometry_family),
            reference_gradient_vectors=use_reference_gradient_vectors,
            affine=is_affine,
        ),
        quadrature_rule.element_type,
        closed_form,
    )
    for plan in nodal_diagonal_plans(form, matrix_formats, by_points=by_points):
        block_name = next(
            (
                _nodal_diagonal_affine_block_name(local_prefix, plan, affine_plan.element.element_type)
                for affine_plan in affine_plans
            ),
            _nodal_diagonal_block_name(p1_prefix or local_prefix, plan),
        )
        function_name = _sfem_soa_hessian_matrix_public_function_base(prefix, quadrature_rule, geometry_mode)
        call_args = _staged_block_call_arguments(
            dim,
            metric,
            is_affine,
            reference_inputs,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            closed_form,
            reference_prefix,
            material_parameter_names,
            streams,
        )
        lines.append("")
        lines.extend(
            nodal_diagonal_mesh_lines(
                plan,
                walk_plan(
                    form,
                    plan.operation,
                    quadrature_rule.element_type,
                    n_nodes,
                    geometry_mode,
                    uses_current,
                    on_device=current_target().supports_device_kernels,
                    line_table_points=quadrature_rule.n_qp * bool(use_tensor_product_reference and not closed_form),
                ),
                function_name.replace("_hessian_", "_%s_macro_" % plan.operation),
                function_name.replace("_hessian_", "_%s_" % plan.operation),
                _nodal_diagonal_public_params(
                    form, geometry_mode, geometry_streams, streams, uses_current, components
                ),
                components,
                dim,
                n_nodes,
                quadrature_rule.n_qp,
                geometry_streams,
                _MACRO_GEOMETRY_PARAMETER[is_affine](metric),
                material_parameter_names,
                streams,
                _sfem_soa_mesh_reference_alias_lines(
                    prefix,
                    quadrature_rule,
                    reference_inputs,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    geometry_mode,
                    emit_reference_basis=not closed_form,
                    reads_point_tables=True,
                ),
                _staged_block_geometry_lines(
                    dim,
                    n_nodes,
                    quadrature_rule,
                    local_prefix,
                    reference_inputs,
                    use_tensor_product_reference,
                    is_tensor_product_family(geometry_family),
                    use_reference_gradient_vectors,
                    reference_prefix,
                    source_builder,
                )
                if not is_affine
                else [],
                lambda outputs: "%s%s(%s);"
                % (
                    block_name,
                    _block_template_arguments(closed_form, _width_factors()),
                    ", ".join(call_args + list(outputs)),
                ),
                _tensor_product_stream_shape_order(quadrature_rule, dim, n_nodes)
                if use_tensor_product_reference
                else tuple(range(n_nodes)),
                source_builder,
                tuple(weight for affine_plan in affine_plans for weight in affine_plan.lattice_weights()),
            )
        )
    return lines


def _nodal_diagonal_public_params(form, geometry_mode, geometry_streams, streams, uses_current, components):
    """The mesh kernel's parameters: an assembly's, in the geometry of the product's kernels."""
    geometry = {
        "affine": ["const geom_t *const RSTR %s" % abi_geometry_name(stream) for stream in geometry_streams],
        "isoparametric": ["const geom_t *const *const RSTR points"],
    }[geometry_mode]
    state = ["const ptrdiff_t u_stride", *("const s_t *const RSTR u%s" % component for component in components)]
    return [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
        *geometry,
        *_form_material_parameter_declarations(form),
        *quadrature_fields.mesh_parameters(streams),
        *(state if uses_current else ()),
        "s_t *const RSTR values",
    ]


def _sfem_soa_hessian_matrix_assembly_function(*arguments, **keywords):
    """The assembly, emitted for a target whose work item is one element.

    Assembly holds one element: `plans` says so, and the scatter that reads the
    element matrix has no lane index to give it.  It was emitted for the block
    target anyway and then instantiated at a width of one -- `static constexpr
    int VS = 1;`, `const int ne = VS;`, tiles sized `[VS]`, and a lane loop that
    runs once.  All of that is the width surviving at one, which is what item 9
    asks to be gone and what "arrays with size one are not acceptable" rules out.

    Binding `holding_one_element` is the whole of the change: every answer that
    depends on having a width already reads `kernel_vector_width`, so the width
    constant, the extents, the loop, the slot and the choice between the blocked
    and the scalar micro-kernels all follow from it -- the same machinery the
    device kernels use, asked of a kernel rather than of a machine.
    """
    one_element = current_target().holding_one_element()
    # The source builder carries its own target, so it has to be rebound with the
    # ambient one or the mesh loop keeps asking the block target for its lane loop
    # while the kernel it calls no longer has one.
    builder = keywords.get("source_builder")
    if builder is not None:
        keywords = dict(
            keywords,
            source_builder=dataclass_replace(builder, target=one_element),
        )
    with use_target(one_element):
        return _holding_one_element_hessian_matrix_assembly_function(
            *arguments, **keywords
        )


def _holding_one_element_hessian_matrix_assembly_function(
    form,
    prefix,
    dim,
    n_nodes,
    n_qp,
    local_prefix,
    array_inputs,
    quadrature_rule,
    basis_family=None,
    geometry_family=None,
    matrix_format_plan=None,
    geometry_mode="isoparametric",
    source_builder=None,
):
    n_field_components = form_n_field_components(form, dim)
    formats = published_matrix_formats(matrix_format_plan)
    if not formats:
        return []
    element_inputs = _sfem_soa_element_inputs(array_inputs)
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    # The assembly is the direct element matrix and nothing else -- there is no
    # fallback that recovers the matrix by applying the operator to unit basis
    # vectors -- so a form that cannot reach the direct kernel publishes no
    # matrix at all.  This is the predicate the header consults, so the header
    # and the assembly cannot disagree about which kernels exist.
    if not direct_matrix_assembly_available(
        form,
        reference_inputs,
    ):
        return []
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    crs_passes = packed_crs_passes(matrix_format_plan)
    material_parameter_names = form_material_parameter_names(form)
    uses_current = form_reads_current(form, default=True)

    use_tensor_product_reference = _use_tensor_product_reference(
        quadrature_rule,
        reference_inputs,
        basis_family,
    )
    use_tensor_product_geometry = is_tensor_product_family(geometry_family)
    use_reference_gradient_vectors = (
        not use_tensor_product_reference
        and len(reference_inputs) == 1
        and reference_inputs[0].name == "grad_ref"
    )
    omit_reference_basis_inputs = (
        _constant_p1_specialized_local_prefix(local_prefix, quadrature_rule) is not None
        and not use_tensor_product_reference
    )
    stream_shape_order = (
        _tensor_product_stream_shape_order(quadrature_rule, dim, n_nodes)
        if use_tensor_product_reference
        else tuple(range(n_nodes))
    )
    identity_stream_shape_order = tuple(stream_shape_order) == tuple(range(n_nodes))
    coordinate_streams_name = "bcoordinate_data"
    # A lowest-order simplex calls the specialised kernel that folds its basis
    # gradients in; every other element calls the generic one.  One helper
    # answers for the header that defines the kernel and for this call, and the
    # element's own strategy decides which of them this operator is.
    #
    # The two questions are not the same one.  A simplex header is shared, so it
    # defines the specialised kernel whichever element generated it -- that is
    # what keeps the file identical for TET4 and TET10 -- and TET10 must not
    # then call it.
    element_folds_its_basis = assembles_in_closed_form(quadrature_rule.element_type)
    constant_p1_hessian = (
        _sfem_soa_closed_form_hessian(
            local_prefix,
            quadrature_rule,
            use_tensor_product_reference,
        )
        if element_folds_its_basis
        else None
    )
    direct_hessian_function_name = (
        constant_p1_hessian.name
        if constant_p1_hessian is not None
        else _sfem_soa_direct_hessian_function_name(
            local_prefix,
            use_tensor_product_reference,
        )
    )

    # The projected tangent is a BSR assembly's. A lowest-order simplex folds its
    # point tangent into the closed form, which has none to project: projected, it
    # takes the generic per-point kernel instead, at its one point.
    projected = bool(
        matrix_format_plan is not None
        and matrix_format_plan.tangent_projection
        and "bsr" in formats
    )
    is_affine_assembly = geometry_mode == "affine"
    # A device may form the symmetric diagonal blocks from the points' tangents, in a kernel of their
    # own: the formats below are the others', assembled as they are without it.
    points_kernel = block_diagonal_admits(
        form,
        dim,
        n_qp,
        formats,
        on_device=current_target().supports_device_kernels,
        tensor_product=use_tensor_product_reference,
        tensor_product_geometry=use_tensor_product_geometry,
        reference_gradient_vectors=use_reference_gradient_vectors,
        affine=is_affine_assembly,
    )
    # Elsewhere they have kernels of their own too, beside this function (`_nodal_diagonal_operator_lines`);
    # this one keeps those of the projected tangent.
    by_points = forms_blocks_by_points(
        points_kernel,
        quadrature_rule.element_type,
        _constant_p1_specialized_local_prefix(local_prefix, quadrature_rule) is not None
        or bool(_mesh_affine_mode_plans(form, local_prefix, quadrature_rule, geometry_mode)),
    )
    walked = any(
        plan.operation == "hessian_block_diag_sym" for plan in nodal_diagonal_plans(form, formats, by_points=by_points)
    )
    # The tangents the points' kernel is for: the exact one unless the walk has it, and the projected one.
    diagonal_kernel = tuple(
        project
        for project, used in ((False, points_kernel and not walked), (True, points_kernel and projected))
        if used
    )
    others = tuple(matrix_format for matrix_format in formats if matrix_format != "block_diag_sym")
    exact_formats = others if walked else formats
    if points_kernel or (walked and not projected):
        formats = exact_formats = others
    # So is the BSR of an affine element whose matrix has a closed form (`_affine_assembly_operator_lines`).
    if is_affine_assembly and _affine_assembly_plans(form, local_prefix, quadrature_rule.element_type):
        exact_formats = tuple(matrix_format for matrix_format in exact_formats if matrix_format != "bsr")
        formats = formats if projected else exact_formats
    # A device assembles a higher-order simplex's BSR a thread per element and point
    # (`COOPERATIVE_ASSEMBLY_HEADER`): a thread per element held the element matrix in local memory,
    # 5.5 times slower on TET10. The same element's other formats keep the element-matrix kernel.
    cooperative = (
        current_target().supports_device_kernels
        and not is_affine_assembly
        and not use_tensor_product_geometry
        and not use_tensor_product_reference
        and use_reference_gradient_vectors
        and tuple(formats) == ("bsr",)
    )
    function_base = _sfem_soa_hessian_matrix_public_function_base(
        prefix,
        quadrature_rule,
        geometry_mode,
    )
    block_assembly = block_assembly_admits(
        form,
        dim,
        n_qp,
        formats,
        on_device=current_target().supports_device_kernels,
        tensor_product=use_tensor_product_reference,
        tensor_product_geometry=use_tensor_product_geometry,
        affine=is_affine_assembly,
    )
    tensor_product_launch = (
        TensorProductBSRLaunch(
            _sfem_soa_tensor_product_point_tangent_name(local_prefix),
            quadrature_reference_owner(quadrature_rule, "shape_1d"),
            quadrature_reference_owner(quadrature_rule, "q_weight_1d"),
            quadrature_rule.tensor_product_n_qp_1d,
            quadrature_rule.tensor_product_n_shape_1d,
        )
        if use_tensor_product_reference
        else None
    )
    diagonal_lines = (
        _sfem_soa_block_diagonal_lines(
            form,
            prefix,
            dim,
            n_nodes,
            n_qp,
            quadrature_rule,
            reference_inputs,
            function_base,
            _sfem_soa_direct_hessian_point_tangent_name(local_prefix),
            geometry_mode,
            diagonal_kernel,
            tensor_product_launch,
        )
        if diagonal_kernel
        else []
    )
    if not formats:
        return diagonal_lines
    if block_assembly:
        # A thread per element and point (`TENSOR_PRODUCT_BSR_HESSIAN_HEADER`, included by the hessian
        # header with the point tangent): no kernel here, so no namespace to close either; the entry
        # points launch the library's.
        return [
            *_sfem_soa_hessian_matrix_public_wrappers(
                function_base,
                None,
                dim,
                formats,
                material_parameter_names,
                uses_current,
                geometry_mode=geometry_mode,
                quadrature_streams=quadrature_fields.quadrature_field_streams(form),
                projected_formats=projected_matrix_formats(formats) if projected else (),
                tensor_product_launch=tensor_product_launch,
            ),
            *diagonal_lines,
        ]
    implementation_name = "%s_assemble_impl" % function_base
    # The host assembles BSR owner-computes (`owner_computes.hpp`): a thread owns a range of rows,
    # visits its rows' elements through the node-to-element map and adds only its rows, without
    # atomics and in a fixed order; the device keeps its atomic and cooperative assemblies.
    owner = not current_target().supports_device_kernels and "bsr" in formats
    reference_prefix = "%s_" % geometry_mode
    tensor_shape_name = "%sshape_1d" % reference_prefix
    tensor_grad_name = "%sgrad_1d" % reference_prefix
    tensor_weight_name = "%sq_weight_1d" % reference_prefix
    scalar_weight_name = "%sq_weight" % reference_prefix

    lines = []
    lines.extend(
        _sfem_soa_hessian_scatter_lines(function_base, dim, n_nodes, formats, n_field_components=n_field_components, owner=owner)
    )
    if crs_passes:
        lines.extend(
            _sfem_soa_hessian_packed_crs_helper_lines(
                function_base,
                dim,
                n_nodes,
                n_field_components=n_field_components,
            )
        )
    lines.extend(
        [
            # The matrix values are of their own type v_t (the BSR scatter's);
            # the other formats are instantiated with v_t = s_t.
            "template <typename s_t, typename v_t, typename g_t, int FORMAT%s>"
            % (", %s" % PROJECT_TEMPLATE_PARAMETER if projected else ""),
            # A device kernel is declared as the target declares one; the host
            # keeps the spelling its tracked tree has.
            (
                current_target().cooperative_mesh_function_line(implementation_name, n_qp)
                if cooperative
                else current_target().mesh_function_line(implementation_name)
                if current_target().supports_device_kernels
                else "static int %s(" % implementation_name
            ),
            "    const ptrdiff_t nelements,",
            "    const ptrdiff_t nnodes,",
            "    idx_t **const RSTR elements,",
        ]
    )
    if is_affine_assembly:
        # The geometry this element's every other kernel already reads.  An
        # element whose Jacobian is constant has it cached once per element,
        # and rebuilding it here from the coordinates is the same quantity
        # computed a second way -- which is what left TET4 affine in its
        # matrix-free kernels and isoparametric in its assembly.
        lines.extend(
            "    const g_t *const RSTR %s," % abi_geometry_name(stream)
            for array_input in _packed_affine_geometry_inputs(dim, None)
            for stream in _soa_array_stream_names(array_input)
        )
    else:
        lines.append("    const g_t *const *const RSTR points,")
    lines.extend(
        "    const s_t %s," % parameter
        for parameter in material_parameter_names
    )
    lines.extend(
        "    %s," % parameter
        for parameter in quadrature_fields.mesh_parameters(quadrature_fields.quadrature_field_streams(form))
    )
    if uses_current:
        lines.append("    const ptrdiff_t u_stride,")
        for d in range(dim):
            comma = "," if d + 1 < dim else ","
            lines.append(
                "    const s_t *const RSTR u%s%s"
                % (_component_name(d), comma)
            )
    lines.extend(
        [
            "    const count_t *const RSTR rowptr,",
            "    const idx_t *const RSTR colidx,",
            "    v_t *const RSTR values,",
            *(
                [
                    "    const count_t *const RSTR n2e_ptr,",
                    "    const element_idx_t *const RSTR n2e_idx,",
                ]
                if owner
                else []
            ),
            "    const int *const RSTR diag_offsets,",
            "    const ptrdiff_t ndiag,",
            "    const ptrdiff_t coo_nnz,",
            "    const idx_t *const RSTR coo_rows,",
            "    const idx_t *const RSTR coo_cols,",
            "    idx_t *const RSTR coo_triplet_rows,",
            "    idx_t *const RSTR coo_triplet_cols) {",
            kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NS", n_nodes, indent="  "),
            *_width_constant_lines("1", indent="  "),
            kernel_constant("NDOFS", "NC * NS", indent="  "),
            discard_unused("nnodes", indent="  "),
            # One signature carries every sparse format's arrays so that the
            # dispatch can call it whatever the format is, but a given kernel
            # emits one format's scatter.  The rest are named by nobody, which
            # `-Wextra -Werror` rejects; the resolver checks each against the
            # body it ends up with and only unnames the ones truly unread.
            *(
                discard_unused(parameter, indent="  ")
                for parameter in (
                    "rowptr",
                    "colidx",
                    *(("n2e_ptr", "n2e_idx") if owner else ()),
                    "diag_offsets",
                    "ndiag",
                    "coo_nnz",
                    "coo_rows",
                    "coo_cols",
                    "coo_triplet_rows",
                    "coo_triplet_cols",
                )
            ),
        ]
    )
    if uses_current:
        lines.append(
            "  const s_t *const u_components[NC] = {%s};"
            % ", ".join("u%s" % _component_name(d) for d in range(n_field_components))
        )
    if not is_affine_assembly:
        for d in range(dim):
            lines.append(
                kernel_local(
                    _component_name(d), "points[%d]" % d, "const g_t *const RSTR"
                )
            )
        lines.extend(
            _ordered_element_pointer_array_lines(
                "idx_t",
                "coordinate_elements",
                "elements",
                stream_shape_order,
                "  ",
            )
        )
    lines.extend(
        _sfem_soa_mesh_reference_alias_lines(
            prefix,
            quadrature_rule,
            reference_inputs,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            geometry_mode,
            emit_reference_basis=True,
        )
    )
    if cooperative:
        lines.extend(
            _sfem_soa_cooperative_assembly_body_lines(
                form,
                dim,
                n_field_components,
                material_parameter_names,
                uses_current,
                _sfem_soa_direct_hessian_point_tangent_name(local_prefix),
                reference_prefix,
                projected,
                formats,
            )
        )
    else:
        lines.extend(
            [
                "",
                *_sfem_soa_matrix_format_assertion_lines(formats, "  "),
                *(
                    # One element's assembly, run by the owner walk for BSR and by the element loop
                    # for the other formats (below).
                    ["  auto assemble_element = [&](const ptrdiff_t element, [[maybe_unused]] const auto &owned) {"]
                    if owner
                    else source_builder.element_loop_lines()
                ),
                "    idx_t ev[NS];",
                "    s_t element_matrix[NDOFS * NDOFS];",
                *(
                    []
                    if is_affine_assembly
                    else ["    s_t bcoordinate_data[NS * ND]%s;" % _wi_extent()]
                ),
                kernel_constant("ne", _work_item_block_stride(), indent="    "),
            ]
        )
        if uses_current:
            # No width: this kernel assembles one element, and the element-matrix
            # kernel it hands the tile to takes it flat.
            lines.append("    s_t bu_data[NS * NC];")
        for stream in _soa_array_stream_names(_adjugate_input(dim)):
            lines.append("    s_t b%s[%s];" % (stream, c_product("NQ", *_width_factors())))
        lines.append("    s_t bdet0[%s];" % c_product("NQ", *_width_factors()))
        # On the device a stored tangent assembles a window of rows at a time
        # into a graph whose other rows are empty: an element none of whose
        # rows it has adds nothing, and is left before its data is read.
        skips_outside_rows = current_target().supports_device_kernels and "bsr" in formats
        if skips_outside_rows:
            lines.extend(
                [
                    "",
                    "    for (int shape = 0; shape < NS; ++shape) ev[shape] = elements[shape][element];",
                    "    if constexpr (FORMAT == %d) {" % dict(_MATRIX_FORMAT_IDS)["bsr"],
                    "      bool touches = false;",
                    "      for (int shape = 0; shape < NS; ++shape) touches |= rowptr[ev[shape]] < rowptr[ev[shape] + 1];",
                    "      if (!touches) continue;",
                    "    }",
                ]
            )
        node_loop_head = [
            "",
            "    for (int shape = 0; shape < NS; ++shape) {",
            (
                "      const idx_t node = ev[shape];"
                if skips_outside_rows
                else "      const idx_t node = elements[shape][element];"
            ),
        ]
        node_loop_body = [
            *(
                []
                if is_affine_assembly or identity_stream_shape_order
                else ["      const idx_t coordinate_node = coordinate_elements[shape][element];"]
            ),
            *([] if skips_outside_rows else ["      ev[shape] = node;"]),
        ]
        component_loop_body = [
            *(
                []
                if is_affine_assembly
                else [
                    "        bcoordinate_data[shape * ND + d]%s = s_t(points[d][%s]);"
                    % (
                        _first_slot(),
                        "node" if identity_stream_shape_order else "coordinate_node",
                    )
                ]
            ),
            *(
                ["        bu_data[shape * NC + d] = u_components[d][node * u_stride];"]
                if uses_current
                else []
            ),
        ]
        if component_loop_body:
            node_loop_body.extend(
                ["      for (int d = 0; d < ND; ++d) {", *component_loop_body, "      }"]
            )
        # An affine stored tangent that skips foreign rows has `ev` already and
        # reads no coordinates or state per node: the loop would only name `node`.
        if node_loop_body:
            lines.extend([*node_loop_head, *node_loop_body, "    }", ""])
        if is_affine_assembly:
            # One element's worth, because this is the mode a constant-P1 simplex
            # takes and its Jacobian does not vary over the element: the buffers
            # the direct kernel reads are `NQ * VS` entries with both at one.
            lines.append("")
            lines.extend(
                "    badj%d[0] = s_t(%s[element]);"
                % (component, abi_geometry_name("adj%d" % component))
                for component in range(dim * dim)
            )
            lines.append(
                "    bdet0[0] = s_t(%s[element]);" % abi_geometry_name("det0")
            )
        elif use_tensor_product_geometry:
            lines.extend(
                tensor_product_gradient_isoparametric_geometry_lines(
                    dim_name="ND",
                    dim=dim,
                    n_shape=n_nodes,
                    n_qp=quadrature_rule.n_qp,
                    local_prefix=local_prefix,
                    coordinate_streams="bcoordinate_data",
                    contiguous_coordinate_streams=True,
                    adjugate_target=lambda component, index: (
                        "badj%d[%s]" % (component, index)
                    ),
                    determinant_target=lambda index: (
                        "bdet0[%s]" % index
                    ),
                    adjugate_streams=tuple(
                        "badj%d" % component
                        for component in range(dim * dim)
                    ),
                    determinant_stream="bdet0",
                    shape_name=tensor_shape_name,
                    grad_name=tensor_grad_name,
                )
            )
        else:
            lines.extend(["", *quadrature_scope_lines(quadrature_rule.element_type, "    ")])
            lines.extend(
                _sfem_soa_isoparametric_geometry_lines(
                    dim,
                    n_nodes,
                    quadrature_rule,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    reference_inputs,
                    q_major=True,
                    reference_prefix=reference_prefix,
                    source_builder=source_builder,
                    coordinate_streams=coordinate_streams_name,
                )
            )
            lines.append("    }")

        lines.append("")
        if projected and constant_p1_hessian is not None:
            # The closed form's point, spelled for the generic kernel: its constant
            # reference gradients and weight as the tables that kernel reads.
            gradients = constant_p1_simplex_reference_gradients(constant_p1_hessian.quadrature_rule)
            weight = sp.nsimplify(constant_p1_hessian.quadrature_rule.weights[0])
            lines.append("    if constexpr (PROJECT) {")
            for component in range(dim):
                lines.append(
                    "      const s_t projected_%s[NS] = {%s};"
                    % (
                        _sfem_reference_gradient_vector_name(component),
                        ", ".join("s_t(%s)" % sp.ccode(g[component]) for g in gradients),
                    )
                )
            lines.append(
                "      const s_t projected_q_weight[1] = {s_t(%s) / s_t(%s)};" % (sp.fraction(weight)[0], sp.fraction(weight)[1])
            )
            lines.extend(
                _sfem_soa_direct_hessian_element_matrix_call_lines(
                    _sfem_soa_direct_hessian_function_name(local_prefix, False),
                    dim,
                    material_parameter_names,
                    uses_current,
                    False,
                    True,
                    reference_inputs,
                    tensor_shape_name,
                    tensor_grad_name,
                    tensor_weight_name,
                    "projected_q_weight",
                    "projected_",
                    "      ",
                    quadrature_streams=quadrature_fields.quadrature_field_streams(form),
                    project=True,
                )
            )
            lines.append("    } else {")
            lines.extend(
                _sfem_soa_direct_hessian_element_matrix_call_lines(
                    direct_hessian_function_name,
                    dim,
                    material_parameter_names,
                    uses_current,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    reference_inputs,
                    tensor_shape_name,
                    tensor_grad_name,
                    tensor_weight_name,
                    scalar_weight_name,
                    reference_prefix,
                    "      ",
                    constant_p1=True,
                    quadrature_streams=quadrature_fields.quadrature_field_streams(form),
                )
            )
            lines.append("    }")
        else:
            lines.extend(
                _sfem_soa_direct_hessian_element_matrix_call_lines(
                    direct_hessian_function_name,
                    dim,
                    material_parameter_names,
                    uses_current,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    reference_inputs,
                    tensor_shape_name,
                    tensor_grad_name,
                    tensor_weight_name,
                    scalar_weight_name,
                    reference_prefix,
                    "    ",
                    constant_p1=constant_p1_hessian is not None,
                    quadrature_streams=quadrature_fields.quadrature_field_streams(form),
                    project=projected,
                )
            )
        lines.append("")
        lines.extend(_sfem_soa_hessian_scatter_dispatch_lines(function_base, formats, "    ", owner=owner))
        if owner:
            lines.extend(
                [
                    "  };",
                    "  if constexpr (FORMAT == %d) {" % dict(_MATRIX_FORMAT_IDS)["bsr"],
                    "    sfem::codegen::owner_computes(NS, nnodes, elements, rowptr, n2e_ptr, n2e_idx, assemble_element);",
                    "  } else {",
                    *source_builder.element_loop_lines(),
                    "    assemble_element(element, [](const ptrdiff_t) { return true; });",
                    "  }",
                    "  }",
                ]
            )
        else:
            lines.append("  }")
    lines.extend(
        [
            "",
            *source_builder.success_return_lines(),
            "}",
            "",
        ]
    )
    _sfem_soa_hessian_packed_crs_passes(
        coordinate_streams_name,
        dim,
        direct_hessian_function_name,
        function_base,
        identity_stream_shape_order,
        lines,
        local_prefix,
        material_parameter_names,
        n_nodes,
        n_qp,
        omit_reference_basis_inputs,
        crs_passes,
        prefix,
        quadrature_rule,
        reference_inputs,
        reference_prefix,
        scalar_weight_name,
        source_builder,
        stream_shape_order,
        tensor_grad_name,
        tensor_shape_name,
        tensor_weight_name,
        use_reference_gradient_vectors,
        use_tensor_product_geometry,
        use_tensor_product_reference,
        uses_current,
        n_field_components=n_field_components,
        constant_p1=constant_p1_hessian is not None,
        quadrature_streams=quadrature_fields.quadrature_field_streams(form),
    )
    lines.extend(
        [
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )
    lines.extend(
        _sfem_soa_hessian_matrix_public_wrappers(
            function_base,
            implementation_name,
            dim,
            exact_formats,
            material_parameter_names,
            uses_current,
            crs_passes,
            geometry_mode=geometry_mode,
            quadrature_streams=quadrature_fields.quadrature_field_streams(form),
            projected_formats=projected_matrix_formats(formats) if projected else (),
            cooperative_points=n_qp if cooperative else None,
            owner=owner,
        )
    )
    lines.extend(diagonal_lines)
    return lines


def _sfem_soa_block_diagonal_lines(
    form,
    prefix,
    dim,
    n_nodes,
    n_qp,
    quadrature_rule,
    reference_inputs,
    function_base,
    point_tangent_name,
    geometry_mode,
    projections,
    tensor_product_launch,
):
    """The device's symmetric diagonal blocks (`plans.direct_assembly.block_diagonal_admits`): the
    entry points, which launch the library's kernel for a tensor-product element
    (`TENSOR_PRODUCT_BLOCK_DIAGONAL_HEADER`) and the one generated here for a simplex."""
    n_field_components = form_n_field_components(form, dim)
    parameters = form_material_parameter_names(form)
    uses_current = form_reads_current(form, default=True)
    streams = quadrature_fields.quadrature_field_streams(form)
    projected = True in projections
    implementation_name = "%s_block_diag_sym_impl" % function_base
    lines = []
    if tensor_product_launch is None:
        reference_prefix = "%s_" % geometry_mode
        kernel_params = [
            "const ptrdiff_t nelements",
            "idx_t **const RSTR elements",
            "const g_t *const *const RSTR points",
            *("const s_t %s" % parameter for parameter in parameters),
            *quadrature_fields.mesh_parameters(streams),
            *(
                ["const ptrdiff_t u_stride"]
                + ["const s_t *const RSTR u%s" % _component_name(d) for d in range(n_field_components)]
                if uses_current
                else []
            ),
            "s_t *const RSTR values",
        ]
        lines.extend(
            [
                "namespace sfem {",
                "namespace codegen {",
                "",
                "template <typename s_t, typename g_t%s>" % (", %s" % PROJECT_TEMPLATE_PARAMETER if projected else ""),
                current_target().cooperative_mesh_function_line(implementation_name, n_qp),
                *("    %s," % parameter for parameter in kernel_params[:-1]),
                "    %s) {" % kernel_params[-1],
                kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
                kernel_constant("NQ", n_qp, indent="  "),
                kernel_constant("NS", n_nodes, indent="  "),
                *(
                    [
                        "  const s_t *const u_components[NC] = {%s};"
                        % ", ".join("u%s" % _component_name(d) for d in range(n_field_components))
                    ]
                    if uses_current
                    else []
                ),
                *_sfem_soa_mesh_reference_alias_lines(
                    prefix,
                    quadrature_rule,
                    reference_inputs,
                    False,
                    True,
                    geometry_mode,
                    emit_reference_basis=True,
                ),
                *_sfem_soa_cooperative_assembly_body_lines(
                    form,
                    dim,
                    n_field_components,
                    parameters,
                    uses_current,
                    point_tangent_name,
                    reference_prefix,
                    projected,
                    ("block_diag_sym",),
                ),
                "}",
                "",
                "} // namespace codegen",
                "} // namespace sfem",
                "",
            ]
        )
    for project in projections:
        verb = "block_diag_sym_psd" if project else "block_diag_sym"
        params = _hessian_matrix_public_params(
            "block_diag_sym",
            dim,
            "s_t",
            parameters,
            uses_current,
            geometry_mode=geometry_mode,
            quadrature_streams=streams,
        )
        arguments = [parameter_name(param) for param in params if parameter_name(param) != "nnodes"]

        def launch(scalar_type, _positional, project=project, params=params, arguments=arguments):
            if tensor_product_launch is not None:
                return list(
                    _tensor_product_block_diagonal_launch_lines(
                        tensor_product_launch,
                        scalar_type,
                        parameters,
                        dim,
                        uses_current=uses_current,
                        projected=project,
                        streams=streams,
                    )
                )
            return list(
                current_target().cooperative_mesh_launch_lines(
                    implementation_name,
                    "%s, geom_t%s" % (scalar_type, ", true" if project else ""),
                    cast_arguments(params, arguments, scalar_type),
                    indent="  ",
                    n_qp=n_qp,
                )
            )

        lines.extend(
            runtime_typed_entry_point_lines(
                function_base.replace("_hessian_", "_hessian_%s_" % verb),
                params,
                launch,
                parameter_lines=parameter_list_lines,
                discards=("nnodes",),
            )
        )
    return lines


def _sfem_soa_cooperative_assembly_body_lines(
    form,
    dim,
    n_field_components,
    material_parameter_names,
    uses_current,
    point_tangent_name,
    reference_prefix,
    projected,
    formats,
):
    """The body of a device BSR assembly a thread per element and quadrature point
    (`COOPERATIVE_ASSEMBLY_HEADER`): the block's elements gathered into shared memory, their rows'
    places in the BSR found once, each point's tangent formed (`point_tangent_name`), then the
    elements' node-pair blocks added by the block's threads. No thread holds an element matrix.
    For the symmetric diagonal blocks there are no rows to find, and the nodes' blocks are added."""
    del n_field_components
    bsr = tuple(formats) == ("bsr",)
    gradients = [
        "%s%s" % (reference_prefix, _sfem_reference_gradient_vector_name(component))
        for component in range(dim)
    ]
    arguments = [
        "q",
        "adj",
        "det",
        *gradients,
        "%sq_weight" % reference_prefix,
        *material_parameter_names,
        *quadrature_fields.block_call_arguments(
            quadrature_fields.quadrature_field_streams(form), "element", "nelements"
        ),
        *(["bu_data[le]"] if uses_current else []),
        "T[le][q]",
    ]
    return [
        "",
        *(_sfem_soa_matrix_format_assertion_lines(formats, "  ") if bsr else []),
        kernel_constant("NE", "sfem::cooperative::ELEMENTS", indent="  "),
        "  __shared__ s_t T[NE][NQ][sfem::cooperative::n_packed<NC * ND>()];",
        "  __shared__ s_t bcoordinate_data[NE][ND][NS];",
        *(["  __shared__ s_t bu_data[NE][NS * NC];"] if uses_current else []),
        "  __shared__ idx_t ev[NE][NS];",
        *(["  __shared__ count_t pos[NE][NS][NS];"] if bsr else []),
        "  const s_t *const grad_ref[ND] = {%s};" % ", ".join(gradients),
        "  const int le = threadIdx.x / NQ;",
        "  const int q = threadIdx.x % NQ;",
        "  const ptrdiff_t first = (ptrdiff_t)blockIdx.x * NE;",
        "  const ptrdiff_t element = first + le;",
        "  const bool active = element < nelements;",
        "  if (active) {",
        "    for (int shape = q; shape < NS; shape += NQ) {",
        "      const idx_t node = elements[shape][element];",
        "      ev[le][shape] = node;",
        "      for (int d = 0; d < ND; ++d) bcoordinate_data[le][d][shape] = s_t(points[d][node]);",
        *(
            ["      for (int c = 0; c < NC; ++c) bu_data[le][shape * NC + c] = u_components[c][node * u_stride];"]
            if uses_current
            else []
        ),
        "    }",
        "  }",
        "  __syncthreads();",
        *(
            [
                "  // An element none of whose rows the graph has (a window of the rows) adds nothing.",
                "  bool touches = false;",
                "  if (active) {",
                "    for (int shape = 0; shape < NS; ++shape) touches |= rowptr[ev[le][shape]] < rowptr[ev[le][shape] + 1];",
                "  }",
                "  if (active) {",
                "    for (int shape = q; shape < NS; shape += NQ) {",
                "      sfem::cooperative::row_map<NS>(ev[le], shape, rowptr, colidx, pos[le]);",
                "    }",
                "  }",
            ]
            if bsr
            else []
        ),
        "  if (active%s) {" % (" && touches" if bsr else ""),
        "    s_t adj[ND * ND];",
        "    s_t det;",
        "    sfem::cooperative::point_geometry<s_t, NS, ND>(bcoordinate_data[le], grad_ref, q, adj, det);",
        "    %s<s_t, NQ, NS%s>(%s);" % (point_tangent_name, ", PROJECT" if projected else "", ", ".join(arguments)),
        "  }",
        "  __syncthreads();",
        "  const int count = (int)(nelements - first < NE ? nelements - first : NE);",
        (
            "  sfem::cooperative::pair_blocks_bsr<s_t, v_t, NS, NQ, NC, ND>(count, T, grad_ref, pos, values);"
            if bsr
            else "  sfem::cooperative::node_blocks_sym<s_t, NS, NQ, NC, ND>(count, T, grad_ref, ev, values);"
        ),
    ]


def _sfem_soa_hessian_scatter_dispatch_lines(function_base, formats, indent, owner=False):
    """Call the scatter for the format this kernel was instantiated with.

    None of the scatters can fail any more.  They used to: each re-established
    per element that the sparsity pattern contained the entries it was about to
    write, which is a property of the mesh and the pattern together and cannot
    change between elements or between calls.  That check belongs where the
    graph is built -- the operator's setup -- and the kernels now assume it.

    Nothing survives to check at run time.  A kernel instantiated for a format
    it has no scatter for is a programming error, and ``FORMAT`` is a template
    parameter, so `_sfem_soa_matrix_format_assertion_lines` states it as a
    `static_assert` at the top of the kernel instead of as a flag reduced over
    the element loop.
    """
    lines = []
    first = True
    for matrix_format, format_id in _MATRIX_FORMAT_IDS:
        if matrix_format not in formats:
            continue
        keyword = "if" if first else "} else if"
        lines.append("%s%s constexpr (FORMAT == %d) {" % (indent, keyword, format_id))
        call = _MATRIX_FORMAT_SCATTERS[matrix_format] % function_base
        if owner and matrix_format == "bsr":
            call = call.replace("(ev, element_matrix, ", "(ev, element_matrix, owned, ")
        lines.append("%s  %s" % (indent, call))
        first = False
    if not first:
        lines.append("%s}" % indent)
    return lines


#: The matrix formats a scatter can be instantiated for, and the `FORMAT` value
#: that selects each.  Shared by the dispatch and the assertion below so the two
#: cannot disagree about which formats exist.
_MATRIX_FORMAT_IDS = (
    ("bsr", 1),
    ("crs", 0),
    ("block_diag_sym", 6),
)

_MATRIX_FORMAT_SCATTERS = {
    "bsr": "%s_scatter_bsr(ev, element_matrix, rowptr, colidx, values);",
    "crs": "%s_scatter_crs(ev, element_matrix, rowptr, colidx, values);",
    "block_diag_sym": "%s_scatter_block_diag_sym(ev, element_matrix, values);",
}


def _sfem_soa_matrix_format_assertion_lines(formats, indent):
    """Refuse, at compile time, a kernel instantiated for a format it cannot scatter.

    `FORMAT` is a template parameter, so which formats a kernel can scatter is a
    compile-time property and deserves a compile-time diagnostic.  It used to be
    a runtime flag -- `int unsupported_matrix_format` reduced over the element
    loop with `reduction(|:unsupported_matrix_format)` -- which made every thread
    carry and combine a copy of a value that a correctly instantiated kernel can
    never set, inside the hot loop, to catch a programming error.  A kernel is
    not the place to check what the compiler already knows.
    """
    ids = [format_id for name, format_id in _MATRIX_FORMAT_IDS if name in formats]
    if not ids:
        return []
    condition = " || ".join("FORMAT == %d" % format_id for format_id in sorted(ids))
    return [
        "%sstatic_assert(%s," % (indent, condition),
        '%s              "this kernel has no scatter for the requested matrix format");'
        % indent,
    ]


def _sfem_soa_hessian_matrix_public_function_base(prefix, quadrature_rule, geometry_mode):
    element = quadrature_rule.element_type.lower()
    # The geometry arrives as a value here, so the fragment is looked up rather
    # than spelled -- otherwise this site keeps emitting the long form after the
    # table moves, and the two halves of a name disagree.
    fragment = abi_mesh_fragment(geometry_mode)
    if _sfem_soa_prefix_has_element_suffix(prefix, element):
        return "%s_hessian_%s" % (prefix, fragment)
    return "%s_%s_hessian_%s" % (
        prefix,
        element,
        fragment,
    )


def _ordered_stream_names(name, dim, stream_shape_order):
    return tuple(
        "%s[%d]" % (name, shape * dim + d)
        for shape in stream_shape_order
        for d in range(dim)
    )


def _ordered_element_pointer_array_lines(pointer_type, array_name, source_name, stream_shape_order, indent):
    if tuple(stream_shape_order) == tuple(range(len(stream_shape_order))):
        return []
    return [
        "%sconst %s *const RSTR %s[NS] = {%s};"
        % (
            indent,
            pointer_type,
            array_name,
            ", ".join("%s[%d]" % (source_name, shape) for shape in stream_shape_order),
        )
    ]


def _ordered_stream_pointer_array_lines(pointer_type, array_name, storage_name, n_field_components, stream_shape_order, indent):
    #: The permutation is `fem.tensor_product.streams_in_shape_order`, asked for
    #: rather than rewritten.  Open-coding it here is what let the index stride
    #: by the spatial dimension while the array was declared `[NS * NC]`, which
    #: agree only for a vector field: a laplace QUAD4 (NS=4, NC=1) declared four
    #: pointers and supplied eight.  The tracked OpenMP tree never showed it,
    #: because a mesh-order element delegates to its PROTEUS twin and the twin's
    #: shape order is the identity, which takes the loop above.
    lines = [
        "%s%s%s[NS * NC];" % (indent, pointer_type, array_name),
    ]
    if tuple(stream_shape_order) == tuple(range(len(stream_shape_order))):
        lines.extend(
            [
                "%sfor (int stream = 0; stream < NS * NC; ++stream) {" % indent,
                # `&` where the tile has no work-item extent: its element is
                # then the value rather than the row, and a pointer array wants
                # the address of it.
                "%s  %s[stream] = %s%s[stream];"
                % (
                    indent,
                    array_name,
                    "" if current_target().work_item_extent() else "&",
                    storage_name,
                ),
                "%s}" % indent,
            ]
        )
        return lines

    return [
        "%s%sconst %s[NS * NC] = {%s};"
        % (
            indent,
            pointer_type,
            array_name,
            ", ".join(
                streams_in_shape_order(
                    tuple(
                        "%s[%d]" % (storage_name, stream)
                        for stream in range(len(stream_shape_order) * n_field_components)
                    ),
                    n_field_components,
                    stream_shape_order,
                )
            ),
        )
    ]


def _adjugate_input(dim):
    return sfem_soa_reference_input("adj", 1, 1, dim * dim)


def _sfem_soa_hessian_scatter_lines(function_base, dim, n_nodes, formats, n_field_components=None, owner=False):
    n_field_components = dim if n_field_components is None else n_field_components
    lines = ["namespace sfem {", "namespace codegen {", ""]
    if pattern_scattered_formats(formats):
        find_cols_lines = [
            "%s void %s_find_cols(" % (current_target().function_qualifier(), function_base),
            "    const idx_t *const RSTR targets,",
            "    const idx_t *const RSTR row,",
            "    const int lenrow,",
            "    idx_t *const RSTR ks) {",
        ]
        if n_nodes <= 10:
            find_cols_lines.append("#pragma unroll(%d)" % n_nodes)
        find_cols_lines.extend(
            [
                "  for (int d = 0; d < %d; ++d) {" % n_nodes,
                "    ks[d] = 0;",
                "  }",
                "  for (int k = 0; k < lenrow; ++k) {",
            ]
        )
        if n_nodes <= 10:
            find_cols_lines.append("#pragma unroll(%d)" % n_nodes)
        find_cols_lines.extend(
            [
                "    for (int d = 0; d < %d; ++d) {" % n_nodes,
                "      ks[d] += row[k] < targets[d];",
                "    }",
                "  }",
                "}",
                "",
            ]
        )
        lines.extend(find_cols_lines)
    for matrix_format in [f for f in _SCATTER_LINES_BY_FORMAT if f in formats]:
        lines.extend(
            _SCATTER_LINES_BY_FORMAT[matrix_format](
                function_base, dim, n_nodes, n_field_components=n_field_components,
                **({"owner": True} if owner and matrix_format == "bsr" else {}),
            )
        )
    return lines


SCATTER_LAYOUT = PrinterLayout(
    close_signature_on_last_param=True, atomic_pragma_at_column_zero=True
)


def _print_energy_kernel(node):
    """Render one energy local kernel.

    Default layout: these signatures close on their own line, unlike the
    scatter helpers.  The body rides along as RawLinesNode, so no pragma is
    needed -- it is already spelled in the text it carries.
    """
    return list(CLikeKernelASTPrinter().print_node(node))


def _print_scatter_function(node):
    """Render one scatter helper, in the layout the energy path already uses.

    The signature closes on its last parameter and the atomic pragma sits at
    column zero -- both different from the residual path, both facts about
    existing generated code rather than choices being made here.
    """
    target = current_target()
    printer = CLikeKernelASTPrinter(
        atomic_update_pragma=target.atomic_update_pragma() or "",
        layout=SCATTER_LAYOUT,
        atomic_add_lines=None if target.atomic_update_pragma() else target.scatter_add_lines,
    )
    return list(printer.print_node(node)) + [""]


def _counting_loop(name, begin, end, body):
    """``for (int <name> = <begin>; <name> < <end>; ++<name>)``."""
    index = iterator(name, "int")
    return LoopNode(
        LoopKind.SHAPE,
        index,
        iteration_range(begin, end),
        pre_increment(index),
        body=tuple(body),
    )


def _assembly_reduction_is_atomic(reduction_policy, format_name):
    """How an assembly plan's reduction policy is spelled for this target.

    Every format's plan currently says ``atomic_add`` and every scatter emits
    an atomic update, so this reads as a formality -- but it is the point of
    connecting the plan: a policy the emitter cannot spell stops generation
    instead of silently becoming a plain add.
    """
    if str(reduction_policy) != "atomic_add":
        raise ValueError(
            "unsupported %s reduction policy '%s'; the emitter can spell "
            "atomic_add only" % (format_name, reduction_policy)
        )
    return True


def _sfem_soa_hessian_scatter_bsr_lines(function_base, dim, n_nodes, assembly=None, n_field_components=None, owner=False):
    """Scatter one element block into a BSR matrix.

    The stream names and the reduction come from ``BSRAssemblyPlan``, which is
    where they are defined; this function spells them.  Its defaults are the
    names the generated kernels have always used, so the emitted text is
    unchanged.  That is the same arrangement
    ``_scalar_crs_matrix_scatter_lines`` has, and it is what takes
    BSRAssemblyPlan off the unread list -- with the same limit: the rename
    reaches this scatter's parameters and not the callers that pass the
    buffers in, which still name them as literals.

    The format vector problems use, so the one worth having in the IR.

    It no longer validates the matrix graph.  It used to: the locate loop tested
    each of the NS x NS candidate entries with a three-condition
    branch, kept a ``valid_block_graph`` flag, and reported the first failure
    through ``std::fprintf`` from inside whatever parallel region the caller had
    opened.  Whether the sparsity pattern contains this mesh's entries is a
    property of the mesh and the pattern together -- invariant across every
    element and across the whole call -- so re-deciding it per element cost
    O(elements x NS^2) to learn something that was already true or already
    false before the loop began.  It is the caller that builds the graph, and
    the caller that can establish it once.

    What is left is the locate loop itself, which is not validation: ``ks[j]``
    is the search result the scatter needs either way.  The check was fused into
    the search rather than sitting beside it, so removing it keeps the search
    and drops the test, the flag and the I/O.

    The function can no longer fail, so it returns void and its caller does not
    fold a status -- which is the arrangement ``_scatter_block_diag_sym`` has
    always had.

    The values are of their own type ``v_t``: a tangent stored in single
    precision is assembled in place from the element matrix in ``s_t``, each
    entry rounded once as it is added.

    A row without entries is skipped: a graph that leaves rows out -- a window
    of the rows, the others empty, which a stored tangent assembles and encodes
    one window at a time -- takes only the blocks of the rows it has. Every row
    of a full node graph holds at least its diagonal block, so on it nothing
    is skipped.

    With ``owner`` (the host, `owner_computes.hpp`) the scatter adds the rows the calling thread
    owns -- those ``owned`` says -- and no other thread writes them, so it adds without atomics.
    """
    # The block is the field's components, not the spatial dimension.
    n_field_components = dim if n_field_components is None else n_field_components
    assembly = BSRAssemblyPlan() if assembly is None else assembly
    row_pointer = assembly.row_pointer
    column_index = assembly.column_index
    value_stream = assembly.value_stream
    atomic = not owner and _assembly_reduction_is_atomic(assembly.reduction_policy, "BSR")

    locate = _counting_loop(
        "j",
        0,
        expr_ref("NS"),
        [
            AssignmentNode(
                expr_ref("entries[i * NS + j]"),
                expr_ref("row_begin + ks[j]"),
            )
        ],
    )
    accumulate = [
        BufferDeclNode("const int", "col", (), expr_ref("bj * NS + j")),
        ScatterNode(
            expr_ref("block[bi * NC + bj]"),
            expr_ref("v_t(element_matrix[row * (NC * NS) + col])"),
            "+=",
            atomic=atomic,
        ),
    ]
    body = [
        BufferDeclNode("static constexpr int", "NC", (), expr_ref(str(n_field_components))),
        BufferDeclNode("static constexpr int", "NS", (), expr_ref(str(n_nodes))),
        BufferDeclNode("count_t", "entries", ("NS * NS",)),
        BufferDeclNode("idx_t", "ks", ("NS",)),
        BufferDeclNode("bool", "has_row", ("NS",)),
        _counting_loop(
            "i",
            0,
            expr_ref("NS"),
            [
                BufferDeclNode("const idx_t", "dof_i", (), expr_ref("ev[i]")),
                BufferDeclNode(
                    "const count_t", "row_begin", (), expr_ref("%s[dof_i]" % row_pointer)
                ),
                BufferDeclNode(
                    "const int",
                    "lenrow",
                    (),
                    expr_ref("(int)(%s[dof_i + 1] - row_begin)" % row_pointer),
                ),
                BufferDeclNode(
                    "const idx_t *const RSTR",
                    "cols",
                    (),
                    expr_ref("&%s[row_begin]" % column_index),
                ),
                AssignmentNode(
                    expr_ref("has_row[i]"),
                    expr_ref("lenrow > 0 && owned(dof_i)" if owner else "lenrow > 0"),
                ),
                CallNode(
                    "%s_find_cols" % function_base, ("ev", "cols", "lenrow", "ks")
                ),
                locate,
            ],
        ),
        _counting_loop(
            "i",
            0,
            expr_ref("NS"),
            [
                IfNode(
                    expr_ref("has_row[i]"),
                    body=(
                        _counting_loop(
                            "j",
                            0,
                            expr_ref("NS"),
                            [
                                BufferDeclNode(
                                    "v_t *const",
                                    "block",
                                    (),
                                    expr_ref("&%s[(ptrdiff_t)entries[i * NS + j] * NC * NC]" % value_stream),
                                ),
                                _counting_loop(
                                    "bi",
                                    0,
                                    expr_ref("NC"),
                                    [
                                        BufferDeclNode(
                                            "const int", "row", (), expr_ref("bi * NS + i")
                                        ),
                                        _counting_loop("bj", 0, expr_ref("NC"), accumulate),
                                    ],
                                ),
                            ],
                        ),
                    ),
                ),
            ],
        ),
    ]
    return _print_scatter_function(
        FunctionDefNode(
            "%s_scatter_bsr" % function_base,
            params=(
                "const idx_t *const RSTR ev",
                "const s_t *const RSTR element_matrix",
                *(("const Owned &owned",) if owner else ()),
                "const count_t *const RSTR rowptr",
                "const idx_t *const RSTR colidx",
                "v_t *const RSTR values",
            ),
            body=tuple(body),
            qualifier=current_target().function_qualifier(),
            template_params=("typename s_t", "typename v_t", *(("typename Owned",) if owner else ())),
        )
    )


def _sfem_soa_hessian_scatter_crs_lines(function_base, dim, n_nodes, n_field_components=None):
    n_field_components = dim if n_field_components is None else n_field_components
    return [
        "template <typename s_t>",
        "static SFEM_INLINE void %s_scatter_crs(" % function_base,
        "    const idx_t *const RSTR ev,",
        "    const s_t *const RSTR element_matrix,",
        "    const count_t *const RSTR rowptr,",
        "    const idx_t *const RSTR colidx,",
        "    s_t *const RSTR values) {",
        kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
        kernel_constant("NS", n_nodes, indent="  "),
        "  count_t row_begin[NS];",
        "  int lenrow[NS];",
        "  int local_col[NS * NS];",
        "  idx_t ks[NS];",
        "  for (int i = 0; i < NS; ++i) {",
        "    row_begin[i] = rowptr[ev[i]];",
        "    lenrow[i] = (int)(rowptr[ev[i] + 1] - row_begin[i]);",
        "    const idx_t *const RSTR cols = &colidx[row_begin[i]];",
        "    %s_find_cols(ev, cols, lenrow[i], ks);" % function_base,
        "    for (int j = 0; j < NS; ++j) {",
        "      local_col[i * NS + j] = (int)ks[j];",
        "    }",
        "  }",
        "  for (int i = 0; i < NS; ++i) {",
        "    const count_t rb = row_begin[i];",
        "    const int lr = lenrow[i];",
        "    for (int j = 0; j < NS; ++j) {",
        "      const int lc = local_col[i * NS + j];",
        "      for (int bi = 0; bi < NC; ++bi) {",
        "        const int row = bi * NS + i;",
        "        s_t *const row_values = &values[rb * NC * NC + bi * lr * NC];",
        "        for (int bj = 0; bj < NC; ++bj) {",
        "          const int col = bj * NS + j;",
        "#pragma omp atomic update",
        "          row_values[lc * NC + bj] += element_matrix[row * (NC * NS) + col];",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "",
    ]


def _sfem_soa_hessian_packed_crs_helper_lines(function_base, dim, n_nodes, n_field_components=None):
    n_field_components = dim if n_field_components is None else n_field_components
    return [
        "static SFEM_INLINE idx_t %s_packed_global_node(" % function_base,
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
        "static SFEM_INLINE void %s_discover_packed_crs_entries(" % function_base,
        "    const idx_t *const RSTR ev,",
        "    const count_t *const RSTR rowptr,",
        "    const idx_t *const RSTR colidx,",
        "    count_t *const RSTR entries) {",
        kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
        kernel_constant("NS", n_nodes, indent="  "),
        kernel_constant("NDOFS", "NC * NS", indent="  "),
        "  idx_t ks[NS];",
        "  for (int i = 0; i < NS; ++i) {",
        "    const count_t row_begin = rowptr[ev[i]];",
        "    const int lenrow = (int)(rowptr[ev[i] + 1] - row_begin);",
        "    const idx_t *const RSTR cols = &colidx[row_begin];",
        "    %s_find_cols(ev, cols, lenrow, ks);" % function_base,
        "    for (int j = 0; j < NS; ++j) {",
        "      const int local_col = (int)ks[j];",
        "      for (int bi = 0; bi < NC; ++bi) {",
        "        const count_t row_value_offset = row_begin * NC * NC + bi * lenrow * NC;",
        "        for (int bj = 0; bj < NC; ++bj) {",
        "          const int row = bi * NS + i;",
        "          const int col = bj * NS + j;",
        "          entries[row * NDOFS + col] = row_value_offset + local_col * NC + bj;",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "",
        "template <typename s_t>",
        "static SFEM_INLINE void %s_scatter_packed_crs_entries(" % function_base,
        "    const s_t *const RSTR element_matrix,",
        "    const count_t *const RSTR entries,",
        "    s_t *const RSTR values) {",
        kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
        kernel_constant("NS", n_nodes, indent="  "),
        kernel_constant("NDOFS", "NC * NS", indent="  "),
        "  for (int row = 0; row < NDOFS; ++row) {",
        "    for (int col = 0; col < NDOFS; ++col) {",
        "#pragma omp atomic update",
        "      values[entries[row * NDOFS + col]] += element_matrix[row * NDOFS + col];",
        "    }",
        "  }",
        "}",
        "",
    ]


def _sfem_soa_hessian_scatter_block_diag_sym_lines(
    function_base, dim, n_nodes, assembly=None, n_field_components=None
):
    """Accumulate only the symmetric block diagonal.

    The simplest of the six: one value stream and a reduction, both from
    ``BlockDiagSymAssemblyPlan``, and no index structure of its own because the
    node index is the block index.
    """
    # The block is the field's components, not the spatial dimension.
    n_field_components = dim if n_field_components is None else n_field_components
    assembly = BlockDiagSymAssemblyPlan() if assembly is None else assembly
    value_stream = assembly.value_stream
    _assembly_reduction_is_atomic(assembly.reduction_policy, "block-diagonal-symmetric")
    node_body = [
        BufferDeclNode(
            "s_t *const",
            "block",
            (),
            expr_ref("&%s[(ptrdiff_t)ev[i] * SYM_DIM]" % value_stream),
        ),
        BufferDeclNode("int", "sym", (), expr_ref("0")),
        _counting_loop(
            "bi",
            0,
            expr_ref("NC"),
            [
                BufferDeclNode(
                    "const int", "row", (), expr_ref("bi * NS + i")
                ),
                _counting_loop(
                    "bj",
                    expr_ref("bi"),
                    expr_ref("NC"),
                    [
                        BufferDeclNode(
                            "const int", "col", (), expr_ref("bj * NS + i")
                        ),
                        ScatterNode(
                            expr_ref("block[sym++]"),
                            expr_ref("element_matrix[row * NDOFS + col]"),
                            "+=",
                            atomic=True,
                        ),
                    ],
                ),
            ],
        ),
    ]
    body = [
        BufferDeclNode("static constexpr int", "NC", (), expr_ref(str(n_field_components))),
        BufferDeclNode("static constexpr int", "NS", (), expr_ref(str(n_nodes))),
        BufferDeclNode("static constexpr int", "NDOFS", (), expr_ref("NC * NS")),
        BufferDeclNode(
            "static constexpr int", "SYM_DIM", (), expr_ref("(NC * (NC + 1)) / 2")
        ),
        _counting_loop(
            "i",
            0,
            expr_ref("NS"),
            node_body,
        ),
    ]
    return _print_scatter_function(
        FunctionDefNode(
            "%s_scatter_block_diag_sym" % function_base,
            params=(
                "const idx_t *const RSTR ev",
                "const s_t *const RSTR element_matrix",
                "s_t *const RSTR %s" % value_stream,
            ),
            body=tuple(body),
            qualifier=current_target().function_qualifier(),
            template_params=("typename s_t",),
        )
    )



#: What each matrix format's scatter is emitted from.  Iterated in this order
#: rather than asked for one `if "<fmt>" in formats` per format, so a format the
#: plan publishes reaches this site by being in the sequence instead of by
#: someone remembering to add a branch beside the others.
_SCATTER_LINES_BY_FORMAT = {
    "bsr": _sfem_soa_hessian_scatter_bsr_lines,
    "crs": _sfem_soa_hessian_scatter_crs_lines,
    "block_diag_sym": _sfem_soa_hessian_scatter_block_diag_sym_lines,
}


def _sfem_soa_hessian_matrix_public_wrappers(
    function_base,
    implementation_name,
    dim,
    formats,
    material_parameter_names,
    uses_current,
    packed_crs_passes=(),
    geometry_mode="isoparametric",
    quadrature_streams=(),
    projected_formats=(),
    cooperative_points=None,
        tensor_product_launch=None,
    owner=False,
):
    # The ids the `FORMAT` template parameter is instantiated with.  They are
    # sparse because DIA, COO and patch were removed; the remaining three keep
    # the numbers they had, so nothing already compiled changes meaning.
    format_tags = {"crs": 0, "bsr": 1, "block_diag_sym": 6}
    lines = []
    for matrix_format in formats:
        emitted_formats = (matrix_format,)
        for emitted_format in emitted_formats:
            public_name = function_base.replace(
                "_hessian_",
                "_hessian_%s_" % emitted_format,
            )
            lines.extend(
                _sfem_soa_hessian_matrix_public_wrapper(
                    public_name,
                    implementation_name,
                    dim,
                    emitted_format,
                    format_tags[emitted_format],
                    material_parameter_names,
                    uses_current,
                    geometry_mode=geometry_mode,
                    quadrature_streams=quadrature_streams,
                                        cooperative_points=cooperative_points,
                    tensor_product_launch=tensor_product_launch,
                    owner=owner,
                )
            )
    # The same BSR assembly on the projected tangent, under a verb of its
    # own (`hessian_bsr_psd`), so the exact entry point keeps its name and
    # its code.  The block diagonal follows when the plan carries it
    # (`hessian_block_diag_sym_psd`): a block-Jacobi preconditioner of a
    # projected Newton, or of an exact one whose diagonal blocks need not be
    # definite, reads it.
    for projected_format in projected_formats:
        lines.extend(
            _sfem_soa_hessian_matrix_public_wrapper(
                function_base.replace("_hessian_", "_hessian_%s_psd_" % projected_format),
                implementation_name,
                dim,
                projected_format,
                format_tags[projected_format],
                material_parameter_names,
                uses_current,
                geometry_mode=geometry_mode,
                quadrature_streams=quadrature_streams,
                projected=True,
                cooperative_points=cooperative_points,
                tensor_product_launch=tensor_product_launch,
                owner=owner,
            )
        )
    if "crs" in formats:
        if "one_pass" in packed_crs_passes:
            lines.extend(
                _sfem_soa_hessian_packed_crs_public_wrapper(
                    function_base.replace(
                        "_hessian_",
                        "_hessian_crs_packed_one_pass_",
                    ),
                    function_base,
                    dim,
                    material_parameter_names,
                    uses_current,
                    two_pass=False,
                    quadrature_streams=quadrature_streams,
                )
            )
        if "two_pass" in packed_crs_passes:
            lines.extend(
                _sfem_soa_hessian_packed_crs_public_wrapper(
                    function_base.replace(
                        "_hessian_",
                        "_hessian_crs_packed_two_pass_",
                    ),
                    function_base,
                    dim,
                    material_parameter_names,
                    uses_current,
                    two_pass=True,
                    quadrature_streams=quadrature_streams,
                )
            )
    return lines


def _sfem_soa_hessian_packed_crs_public_wrapper(
    public_name,
    function_base,
    dim,
    material_parameter_names,
    uses_current,
    two_pass,
    quadrature_streams=(),
):
    n_field_components = dim
    params = _hessian_packed_crs_public_params(
        dim,
        "s_t",
        material_parameter_names,
        uses_current,
        two_pass,
        quadrature_streams=quadrature_streams,
    )
    if True:
        common_args = [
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
        fill_args = common_args + [
            "points",
            *material_parameter_names,
            *(stream.name for stream in quadrature_streams),
        ]
        if uses_current:
            fill_args.append("u_stride")
            fill_args.extend("u%s" % _component_name(d) for d in range(n_field_components))
        fill_args.extend(("packed_element_entries", "values"))

    def body(scalar_type, arguments):
        discover_args = cast_arguments(
            params,
            common_args + ["rowptr", "colidx", "packed_element_entries"],
            scalar_type,
        )
        spelled = []
        if two_pass:
            spelled.append(
                "  const int graph_status = sfem::codegen::%s_packed_discover_impl<%s, geom_t>(%s);"
                % (function_base, scalar_type, ", ".join(discover_args))
            )
            spelled.append("  if (graph_status != SFEM_SUCCESS) return graph_status;")
        spelled.append(
            "  return sfem::codegen::%s_packed_fill_impl<%s, geom_t>(%s);"
            % (
                function_base,
                scalar_type,
                ", ".join(cast_arguments(params, fill_args, scalar_type)),
            )
        )
        return spelled

    return runtime_typed_entry_point_lines(
        public_name,
        params,
        body,
        parameter_lines=parameter_list_lines,
    )


def _sfem_soa_hessian_matrix_public_wrapper(
    public_name,
    implementation_name,
    dim,
    matrix_format,
    format_tag,
    material_parameter_names,
    uses_current,
    geometry_mode="isoparametric",
    quadrature_streams=(),
    projected=False,
    cooperative_points=None,
        tensor_product_launch=None,
    owner=False,
):
    # An owner-computes kernel (`owner`) takes the node-to-element map after the values: the BSR
    # entry point passes it on, the other formats' entry points pass nothing.
    params = _hessian_matrix_public_params(
        matrix_format,
        dim,
        "s_t",
        material_parameter_names,
        uses_current,
        geometry_mode=geometry_mode,
        quadrature_streams=quadrature_streams,
        n2e=owner and matrix_format == "bsr",
    )
    impl_args = _hessian_matrix_impl_args(
        matrix_format,
        dim,
        material_parameter_names,
        uses_current,
        geometry_mode=geometry_mode,
        quadrature_streams=quadrature_streams,
        n2e=(("n2e_ptr", "n2e_idx") if matrix_format == "bsr" else ("nullptr", "nullptr")) if owner else None,
    )
    return runtime_typed_entry_point_lines(
        public_name,
        params,
        # The target's launch: on the host the call itself, on a device the
        # kernel launch on the caller's stream.  Only BSR values have a type of
        # their own; the other formats store the scalar.
        # A cooperative kernel (`cooperative_points`, its points per element) is launched a block per
        # `sfem::cooperative::ELEMENTS` elements.
        lambda scalar_type, _positional, values_type=None: list(
            _tensor_product_bsr_launch_lines(
                tensor_product_launch,
                scalar_type,
                values_type or scalar_type,
                material_parameter_names,
                dim,
                uses_current=uses_current,
                projected=projected,
                streams=quadrature_streams,
            )
            if tensor_product_launch is not None
            else (
                current_target().mesh_launch_lines
                if cooperative_points is None
                else functools.partial(current_target().cooperative_mesh_launch_lines, n_qp=cooperative_points)
            )(
                implementation_name,
                "%s, %s, geom_t, %d%s"
                % (scalar_type, values_type or scalar_type, format_tag, ", true" if projected else ""),
                cast_arguments(params, impl_args, scalar_type, values_type),
                indent="  ",
            )
        ),
        parameter_lines=parameter_list_lines,
        # The library's assembly finds its rows in the graph.
        discards=("nnodes",) if tensor_product_launch is not None else (),
    )


def _hessian_matrix_public_params(
    matrix_format,
    dim,
    scalar_type,
    material_parameter_names,
    uses_current,
        geometry_mode="isoparametric",
    quadrature_streams=(),
    n2e=False,
):
    params = [
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR elements",
    ]
    params.extend(_hessian_matrix_geometry_params(dim, geometry_mode))
    params.extend(
        "const %s %s" % (scalar_type, parameter)
        for parameter in material_parameter_names
    )
    params.extend(quadrature_fields.mesh_parameters(quadrature_streams, scalar_type))
    if uses_current:
        params.append("const ptrdiff_t u_stride")
        params.extend(
            "const %s *const RSTR u%s" % (scalar_type, _component_name(d))
            for d in range(dim)
        )
    if matrix_format in ("crs", "bsr"):
        params.extend(
            [
                "const count_t *const RSTR rowptr",
                "const idx_t *const RSTR colidx",
                # A BSR tangent's values are a type of their own (v_t).
                                "%s *const RSTR values" % ("v_t" if matrix_format == "bsr" else scalar_type),
                *(
                    ["const count_t *const RSTR n2e_ptr", "const element_idx_t *const RSTR n2e_idx"]
                    if n2e
                    else []
                ),
            ]
        )
    elif matrix_format == "dia":
        params.extend(
            [
                "const int *const RSTR diag_offsets",
                "const ptrdiff_t ndiag",
                "%s *const RSTR values" % scalar_type,
            ]
        )
    elif matrix_format == "coo":
        params.extend(
            [
                "const ptrdiff_t nnz",
                "const idx_t *const RSTR rows",
                "const idx_t *const RSTR cols",
                "%s *const RSTR values" % scalar_type,
            ]
        )
    elif matrix_format == "coo_triplet":
        params.extend(
            [
                "idx_t *const RSTR rows",
                "idx_t *const RSTR cols",
                "%s *const RSTR values" % scalar_type,
            ]
        )
    elif matrix_format == "patch":
        params.extend(
            [
                "const count_t *const RSTR rowptr",
                "const idx_t *const RSTR colidx",
                "%s *const RSTR values" % scalar_type,
            ]
        )
    elif matrix_format == "block_diag_sym":
        params.append("%s *const RSTR values" % scalar_type)
    else:
        raise ValueError("unsupported matrix format '%s'" % matrix_format)
    return params


def _hessian_packed_crs_public_params(
    dim,
    scalar_type,
    material_parameter_names,
    uses_current,
    two_pass,
    quadrature_streams=(),
):
    params = [
        argument.declaration for argument in PACKED_MESH_CORE_ARGUMENTS
    ] + [
        "const geom_t *const *const RSTR points",
    ]
    params.extend(
        "const %s %s" % (scalar_type, parameter)
        for parameter in material_parameter_names
    )
    params.extend(quadrature_fields.mesh_parameters(quadrature_streams, scalar_type))
    if uses_current:
        params.append("const ptrdiff_t u_stride")
        params.extend(
            "const %s *const RSTR u%s" % (scalar_type, _component_name(d))
            for d in range(dim)
        )
    if two_pass:
        params.extend(
            [
                "const count_t *const RSTR rowptr",
                "const idx_t *const RSTR colidx",
                "count_t *const RSTR packed_element_entries",
            ]
        )
    else:
        params.append("const count_t *const RSTR packed_element_entries")
    params.append("%s *const RSTR values" % scalar_type)
    return params


def _hessian_matrix_geometry_params(dim, geometry_mode):
    """What an assembly entry point takes to place its element in space.

    The coordinates, or the cached Jacobian the element's every other kernel
    already reads.  The two are the same quantity, and an element whose
    Jacobian is constant should not have it computed both ways.
    """
    if geometry_mode != "affine":
        return ("const geom_t *const *const RSTR points",)
    return tuple(
        "const geom_t *const RSTR %s" % abi_geometry_name(stream)
        for array_input in _packed_affine_geometry_inputs(dim, None)
        for stream in _soa_array_stream_names(array_input)
    )


def _hessian_matrix_impl_args(
    matrix_format,
    dim,
    material_parameter_names,
    uses_current,
        geometry_mode="isoparametric",
    quadrature_streams=(),
    n2e=None,
):
    n_field_components = dim
    args = [
        "nelements",
        "nnodes",
        "elements",
        *(
            param.rsplit(" ", 1)[-1]
            for param in _hessian_matrix_geometry_params(dim, geometry_mode)
        ),
        *material_parameter_names,
        *(stream.name for stream in quadrature_streams),
    ]
    if uses_current:
        args.append("u_stride")
        args.extend("u%s" % _component_name(d) for d in range(n_field_components))
    if matrix_format in ("crs", "bsr"):
        args.extend(
            [
                "rowptr",
                "colidx",
                "values",
                "nullptr",
                "0",
                "0",
                "nullptr",
                "nullptr",
                "nullptr",
                "nullptr",
            ]
        )
    elif matrix_format == "dia":
        args.extend(
            [
                "nullptr",
                "nullptr",
                "values",
                "diag_offsets",
                "ndiag",
                "0",
                "nullptr",
                "nullptr",
                "nullptr",
                "nullptr",
            ]
        )
    elif matrix_format == "coo":
        args.extend(
            [
                "nullptr",
                "nullptr",
                "values",
                "nullptr",
                "0",
                "nnz",
                "rows",
                "cols",
                "nullptr",
                "nullptr",
            ]
        )
    elif matrix_format == "coo_triplet":
        args.extend(
            [
                "nullptr",
                "nullptr",
                "values",
                "nullptr",
                "0",
                "0",
                "nullptr",
                "nullptr",
                "rows",
                "cols",
            ]
        )
    elif matrix_format == "patch":
        args.extend(
            [
                "rowptr",
                "colidx",
                "values",
                "nullptr",
                "0",
                "0",
                "nullptr",
                "nullptr",
                "nullptr",
                "nullptr",
            ]
        )
    elif matrix_format == "block_diag_sym":
        args.extend(
            [
                "nullptr",
                "nullptr",
                "values",
                "nullptr",
                "0",
                "0",
                "nullptr",
                "nullptr",
                "nullptr",
                "nullptr",
            ]
        )
    else:
        raise ValueError("unsupported matrix format '%s'" % matrix_format)
    if n2e is not None:
        # The sparse arguments start after the mesh, geometry, material and state ones; the kernel
        # takes the map after its values, the third of them.
        sparse = len(args) - 10
        args[sparse + 3 : sparse + 3] = list(n2e)
    return tuple(args)


def _field_stream_names(prefix, dim, n_nodes):
    return tuple(
        "%s%s%d" % (prefix, _component_name(d), node)
        for node in range(n_nodes)
        for d in range(dim)
    )


def _coordinate_stream_names(dim, n_nodes):
    return tuple(
        "%s%d" % (_component_name(d), node)
        for node in range(n_nodes)
        for d in range(dim)
    )


def _soa_array_stream_names(array_input):
    return tuple("%s%d" % (array_input.name, i) for i in range(array_input.size))


def _sfem_soa_element_inputs(array_inputs):
    return tuple(array_input for array_input in array_inputs if not array_input.is_reference_qp_shape)


def _sfem_soa_reference_inputs(array_inputs):
    return tuple(array_input for array_input in array_inputs if array_input.is_reference_qp_shape)


def _sfem_soa_reference_param_name(array_input):
    return "%s_data" % array_input.name


def _sfem_soa_has_adjugate_geometry_inputs(array_inputs, dim):
    element_inputs = _sfem_soa_element_inputs(array_inputs)
    names_and_sizes = {(array_input.name, array_input.size) for array_input in element_inputs}
    return (
        ("adj", dim * dim) in names_and_sizes
        and ("det", 1) in names_and_sizes
    )


def _sfem_soa_diagnostics_header(
    header_guard_suffix="HPP",
    inline_qualifier="SFEM_INLINE",
    define_sfem_inline=True,
    host_qualifier=None,
):
    # `unsupported_dispatch` reports a dispatch, and dispatch happens on the
    # host; every caller is an `extern "C"` launcher.  It is the one thing in
    # this header that must not be compiled for a device.
    host_qualifier = inline_qualifier if host_qualifier is None else host_qualifier
    struct_name = _sfem_soa_diagnostics_struct_name()
    guard = "SFEM_CODEGEN_KERNEL_DIAGNOSTICS_%s" % header_guard_suffix
    lines = [
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        "#include <stddef.h>",
        "#include <cstdio>",
        # `launch_status` below names `cudaError_t` and `cudaGetLastError`, and
        # this header is read by the device `Op` wrapper too -- which is host
        # C++ compiled by the host compiler, where nvcc's implicit prelude does
        # not apply.  The target names its own runtime header.
        #
        # Guarded, because `CMakeLists.txt` globs every generated `.cpp` into
        # the build whether or not CUDA is enabled, so these wrappers are also
        # compiled where no CUDA include path exists.  Nothing in a `.cpp` calls
        # `launch_status` -- only the `.cu` entry points do, and those are built
        # only when CUDA is on -- so the declaration can simply be absent there.
        # This is the `__has_include` idiom the generated sources already use
        # for the optional SFEM headers.
        *_optional_device_runtime_include(),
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
    lines.extend(kernel_status_macro_lines())
    # A device target's qualifiers go behind a macro so a host compiler can read
    # this header: the Op wrapper's C ABI header names the struct below, and the
    # wrapper is host C++ under every target.
    device_inline, host_inline = inline_qualifier, host_qualifier
    if "__device__" in inline_qualifier or "__host__" in host_qualifier:
        lines.extend(inline_qualifier_prelude(inline_qualifier, host_qualifier))
        lines.append("")
        device_inline = INLINE_QUALIFIER_MACROS[0][0]
        host_inline = INLINE_QUALIFIER_MACROS[1][0]
    lines.extend([
        "namespace sfem {",
        "namespace codegen {",
        "",
        "//! Reports a dispatch that has no kernel for this combination.",
        "//!",
        "//! One function rather than the five-line `std::fprintf` every",
        "//! dispatch entry point used to carry: there were 248 copies of it,",
        "//! differing only in the name they print.",
        "static %s int unsupported_dispatch(" % host_inline,
        "    const char *const name,",
        "    const int element_type,",
        "    const int real_type) {",
        '  std::fprintf(stderr,',
        '      "%s does not support element type %d with real type %d\\n",',
        "      name, element_type, real_type);",
        "  return SFEM_FAILURE;",
        "}",
        "",
        "//! Reports matrix values of a width this real type is not stored in.",
        "static %s int unsupported_values_dispatch(" % host_inline,
        "    const char *const name,",
        "    const int real_type,",
        "    const int values_type) {",
        '  std::fprintf(stderr,',
        '      "%s cannot store real type %d in matrix values of type %d\\n",',
        "      name, real_type, values_type);",
        "  return SFEM_FAILURE;",
        "}",
        "",
        *_launch_status_lines(host_inline),
        *diagnostics_struct_lines(device_inline),
        "",
        "static %s double %s_total_flops(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements) {",
        "  const double n = nelements > 0 ? (double)nelements : 0.0;",
        "  return n * KernelOperations_flops(&d->isoparametric_operations);",
        "}",
        "",
        "static %s double %s_total_flops_affine_mesh(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements) {",
        "  const double n = nelements > 0 ? (double)nelements : 0.0;",
        "  return n * KernelOperations_flops(&d->affine_operations);",
        "}",
        "",
        "static %s double %s_total_flops_isoparametric_mesh(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements) {",
        "  const double n = nelements > 0 ? (double)nelements : 0.0;",
        "  return n * KernelOperations_flops(&d->isoparametric_operations);",
        "}",
        "",
        "static %s size_t %s_total_bytes(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t) {",
        "  const size_t n = nelements > 0 ? (size_t)nelements : (size_t)0;",
        "  const size_t geometry_bytes = n * (size_t)d->n_qp * (size_t)d->geometry_streams * scalar_bytes;",
        "  const size_t field_bytes = n * (size_t)(d->u_streams + d->h_streams + d->isoparametric_point_scalars) * real_bytes;",
        "  const size_t output_bytes = n * (size_t)(d->output_reads_per_element + d->output_writes_per_element) * real_bytes;",
        "  const size_t reference_bytes = ((size_t)d->reference_scalars + (size_t)d->quadrature_weight_scalars + (size_t)d->material_scalars) * scalar_bytes;",
        "  return geometry_bytes + field_bytes + output_bytes + reference_bytes;",
        "}",
        "",
        "static %s size_t %s_total_bytes_affine_mesh(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t) {",
        "  const size_t n = nelements > 0 ? (size_t)nelements : (size_t)0;",
        "  const size_t geometry_bytes = n * (size_t)(d->dim * d->dim + 1) * scalar_bytes;",
        "  const size_t field_bytes = n * (size_t)(d->u_streams + d->h_streams + d->affine_point_scalars) * real_bytes;",
        "  const size_t output_bytes = n * (size_t)(d->output_reads_per_element + d->output_writes_per_element) * real_bytes;",
        "  const size_t reference_bytes = ((size_t)d->reference_scalars + (size_t)d->quadrature_weight_scalars + (size_t)d->material_scalars) * scalar_bytes;",
        "  return geometry_bytes + field_bytes + output_bytes + reference_bytes;",
        "}",
        "",
        "static %s size_t %s_total_bytes_isoparametric_mesh(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t) {",
        "  const size_t n = nelements > 0 ? (size_t)nelements : (size_t)0;",
        "  const size_t geometry_bytes = n * (size_t)d->dim * (size_t)d->n_shape * scalar_bytes;",
        "  const size_t field_bytes = n * (size_t)(d->u_streams + d->h_streams + d->isoparametric_point_scalars) * real_bytes;",
        "  const size_t output_bytes = n * (size_t)(d->output_reads_per_element + d->output_writes_per_element) * real_bytes;",
        "  const size_t reference_bytes = ((size_t)d->reference_scalars + (size_t)d->quadrature_weight_scalars + (size_t)d->material_scalars) * scalar_bytes;",
        "  return geometry_bytes + field_bytes + output_bytes + reference_bytes;",
        "}",
        "",
        "static %s double %s_arithmetic_intensity(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t accumulator_bytes) {",
        "  const size_t bytes = %s_total_bytes(d, nelements, scalar_bytes, real_bytes, accumulator_bytes);" % struct_name,
        "  return bytes ? %s_total_flops(d, nelements) / (double)bytes : 0.0;" % struct_name,
        "}",
        "",
        "static %s double %s_arithmetic_intensity_affine_mesh(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t accumulator_bytes) {",
        "  const size_t bytes = %s_total_bytes_affine_mesh(d, nelements, scalar_bytes, real_bytes, accumulator_bytes);" % struct_name,
        "  return bytes ? %s_total_flops_affine_mesh(d, nelements) / (double)bytes : 0.0;" % struct_name,
        "}",
        "",
        "static %s double %s_arithmetic_intensity_isoparametric_mesh(" % (device_inline, struct_name),
        "    const %s *const d," % struct_name,
        "    const ptrdiff_t nelements,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t accumulator_bytes) {",
        "  const size_t bytes = %s_total_bytes_isoparametric_mesh(d, nelements, scalar_bytes, real_bytes, accumulator_bytes);" % struct_name,
        "  return bytes ? %s_total_flops_isoparametric_mesh(d, nelements) / (double)bytes : 0.0;" % struct_name,
        "}",
        "",
        "static %s void %s_print_rate_with_ai(" % (device_inline, struct_name),
        "    const char *const name,",
        "    const %s *const d," % struct_name,
        "    const double elapsed,",
        "    const ptrdiff_t nelements,",
        "    const ptrdiff_t ndofs,",
        "    const double ai,",
        "    const double total_flops) {",
        "  const double element_rate = elapsed > 0.0 ? 1e-6 * (double)nelements / elapsed : 0.0;",
        "  const double dof_rate = elapsed > 0.0 ? 1e-6 * (double)ndofs / elapsed : 0.0;",
        "  const double gflops = elapsed > 0.0",
        "      ? 1e-9 * total_flops / elapsed",
        "      : 0.0;",
        '  printf("%-72s %12.6e %16.3f %13.3f %10.3f %13.3f\\n",',
        "           name ? name : d->kernel_name,",
        "           elapsed, element_rate, dof_rate, ai, gflops);",
        "}",
        "",
        "static %s void %s_print_rate(" % (device_inline, struct_name),
        "    const char *const name,",
        "    const %s *const d," % struct_name,
        "    const double elapsed,",
        "    const ptrdiff_t nelements,",
        "    const ptrdiff_t ndofs,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t accumulator_bytes) {",
        "  const double ai = %s_arithmetic_intensity(" % struct_name,
        "      d, nelements, scalar_bytes, real_bytes, accumulator_bytes);",
        "  const double total_flops = %s_total_flops(d, nelements);" % struct_name,
        "  %s_print_rate_with_ai(name, d, elapsed, nelements, ndofs, ai, total_flops);" % struct_name,
        "}",
        "",
        "static %s void %s_print_rate_affine_mesh(" % (device_inline, struct_name),
        "    const char *const name,",
        "    const %s *const d," % struct_name,
        "    const double elapsed,",
        "    const ptrdiff_t nelements,",
        "    const ptrdiff_t ndofs,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t accumulator_bytes) {",
        "  const double ai = %s_arithmetic_intensity_affine_mesh(" % struct_name,
        "      d, nelements, scalar_bytes, real_bytes, accumulator_bytes);",
        "  const double total_flops = %s_total_flops_affine_mesh(d, nelements);" % struct_name,
        "  %s_print_rate_with_ai(name, d, elapsed, nelements, ndofs, ai, total_flops);" % struct_name,
        "}",
        "",
        "static %s void %s_print_rate_isoparametric_mesh(" % (device_inline, struct_name),
        "    const char *const name,",
        "    const %s *const d," % struct_name,
        "    const double elapsed,",
        "    const ptrdiff_t nelements,",
        "    const ptrdiff_t ndofs,",
        "    const size_t scalar_bytes,",
        "    const size_t real_bytes,",
        "    const size_t accumulator_bytes) {",
        "  const double ai = %s_arithmetic_intensity_isoparametric_mesh(" % struct_name,
        "      d, nelements, scalar_bytes, real_bytes, accumulator_bytes);",
        "  const double total_flops = %s_total_flops_isoparametric_mesh(d, nelements);" % struct_name,
        "  %s_print_rate_with_ai(name, d, elapsed, nelements, ndofs, ai, total_flops);" % struct_name,
        "}",
        "",
        "} // namespace codegen",
        "} // namespace sfem",
        "",
        "#endif",
    ])
    return lines


def _sfem_soa_diagnostics_lines(
    form,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    array_inputs,
    quadrature_rule,
    basis_family,
    affine_quadrature_rule,
    local_prefix,
):
    n_field_components = form_n_field_components(form, dim)
    public_name = _sfem_soa_public_function_name(prefix, form.name, quadrature_rule)
    uses_current = form_reads_current(form, default=True)
    uses_direction = form_reads_direction(form, default=form.has_direction)
    element_inputs = _sfem_soa_element_inputs(array_inputs)
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    geometry_streams = sum(array_input.size for array_input in element_inputs)
    reference_scalars, quadrature_weight_scalars = energy_reference_data_traffic(
        quadrature_rule, reference_inputs, n_qp
    )
    output_streams = len(_output_stream_names(form, n_field_components, n_nodes))
    output_reads = output_streams if output_is_accumulated(form) else 0
    output_writes = output_streams
    u_streams = n_field_components * n_nodes if uses_current else 0
    h_streams = n_field_components * n_nodes if uses_direction else 0
    point_components = sum(
        stream.n_components for stream in quadrature_fields.quadrature_field_streams(form)
    )
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
    ]
    lines.extend(
        diagnostics_record_lines(
            DiagnosticsRecord(
                public_name=public_name,
                element_type=quadrature_rule.element_type,
                dim=dim,
                n_qp=n_qp,
                n_shape=n_nodes,
                vector_size=vector_size,
                quadrature_order=quadrature_rule.order,
                geometry_streams=geometry_streams,
                reference_scalars=reference_scalars,
                quadrature_weight_scalars=quadrature_weight_scalars,
                material_scalars=len(form_material_parameter_names(form)),
                u_streams=u_streams,
                h_streams=h_streams,
                affine_point_scalars=point_components * (affine_quadrature_rule or quadrature_rule).n_qp,
                isoparametric_point_scalars=point_components * n_qp,
                output_reads_per_element=output_reads,
                output_writes_per_element=output_writes,
            )
        )
    )
    lines.extend(
        [
            "",
            "} // namespace codegen",
            "} // namespace sfem",
            "",
        ]
    )
    lines.extend(diagnostics_accessor_lines(public_name))
    return lines


def _optional_device_runtime_include():
    """The target's runtime header, where the compiler can find it.

    See the call site: the generated device wrappers are `.cpp` and are compiled
    even in a build without CUDA.
    """
    if not current_target().supports_device_kernels:
        return ()
    lines = []
    for include in current_target().includes():
        header = include.split()[-1].strip("<>\"")
        lines.extend(
            [
                "#if defined(__has_include)",
                "#if __has_include(<%s>)" % header,
                include,
                "#define SFEM_CODEGEN_HAS_DEVICE_RUNTIME",
                "#endif",
                "#endif",
            ]
        )
    return tuple(lines)


def _launch_status_lines(host_inline):
    """Whether the launch that just happened actually started, on targets that launch.

    A device kernel launch reports failure through `cudaGetLastError`, and the
    generated entry points did not ask: they issued the launch and returned
    `SFEM_SUCCESS` unconditionally.  A launch that never ran therefore looked
    like a successful call that computed nothing and -- because a launch failure
    is sticky -- every later CUDA call in the process returned garbage too.
    That is how a correct kernel and a correct cuBLAS came to disagree about a
    buffer both had read: the reduction ran in a context the refused launch had
    already poisoned, and `compute-sanitizer` reports nothing because there was
    no invalid access, only a launch that never happened.

    Host targets launch nothing and get nothing here.
    """
    if not current_target().supports_device_kernels:
        return ()
    return (
        "#ifdef SFEM_CODEGEN_HAS_DEVICE_RUNTIME",
        "//! Reports a kernel launch that did not start.",
        "//!",
        "//! Without this an entry point returns `SFEM_SUCCESS` for a launch it",
        "//! never checked, and the sticky error surfaces much later, somewhere",
        "//! unrelated, as a wrong number rather than as a failure.",
        "static %s int launch_status(const char *const name) {" % host_inline,
        "  const cudaError_t status = cudaGetLastError();",
        "  if (status != cudaSuccess) {",
        '    std::fprintf(stderr, "%s launch failed: %s\\n", name, cudaGetErrorString(status));',
        "    return SFEM_FAILURE;",
        "  }",
        "  return SFEM_SUCCESS;",
        "}",
        "#endif",
        "",
    )


def _sfem_soa_diagnostics_struct_name():
    return STRUCT_NAME


def _validate_sfem_soa_quadrature_rule(quadrature_rule, dim, n_nodes, n_qp, array_inputs):
    if quadrature_rule.dim != dim:
        raise ValueError(
            "quadrature rule dimension %d does not match dim=%d"
            % (quadrature_rule.dim, dim)
        )
    if quadrature_rule.n_shape != n_nodes:
        raise ValueError(
            "quadrature rule n_shape %d does not match n_nodes=%d"
            % (quadrature_rule.n_shape, n_nodes)
        )
    if quadrature_rule.n_qp != n_qp:
        raise ValueError(
            "quadrature rule n_qp %d does not match n_qp=%d"
            % (quadrature_rule.n_qp, n_qp)
        )
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    if len(reference_inputs) != 1 or reference_inputs[0].name != "grad_ref":
        raise ValueError("element-specialized wrappers currently require one grad_ref reference input")
    grad_ref = reference_inputs[0]
    if grad_ref.components != dim or grad_ref.n_shape != n_nodes or grad_ref.n_qp != n_qp:
        raise ValueError("grad_ref reference input does not match quadrature rule")


def _sfem_soa_specialized_wrapper_arguments(
    prefix,
    quadrature_rule,
    wrapper_params,
    reference_inputs,
    use_reference_gradient_vectors=False,
    basis_family=None,
):
    arguments = [_cpp_argument_name(param) for param in wrapper_params]
    if is_tensor_product_family(basis_family):
        offset = 1 + _sfem_soa_element_stream_count_from_params(wrapper_params)
        arguments.insert(
            offset,
            quadrature_reference_accessor(quadrature_rule, "shape_1d", "real_t"),
        )
        arguments.insert(
            offset + 1,
            quadrature_reference_accessor(quadrature_rule, "grad_1d", "real_t"),
        )
        arguments.insert(
            offset + 2,
            quadrature_reference_accessor(quadrature_rule, "q_weight_1d", "real_t"),
        )
        return tuple(arguments)
    if use_reference_gradient_vectors:
        offset = 1 + _sfem_soa_element_stream_count_from_params(wrapper_params)
        for component in range(quadrature_rule.dim):
            arguments.insert(
                offset + component,
                quadrature_reference_accessor(quadrature_rule, _sfem_reference_gradient_vector_name(component),
                    "real_t",
                ),
            )
        arguments.insert(
            offset + quadrature_rule.dim,
            quadrature_reference_accessor(quadrature_rule, "q_weight", "real_t"),
        )
        return tuple(arguments)
    for array_input in reference_inputs:
        arguments.insert(
            1 + _sfem_soa_element_stream_count_from_params(wrapper_params),
            quadrature_reference_accessor(quadrature_rule, array_input.name, "real_t"),
        )
    arguments.insert(
        1 + _sfem_soa_element_stream_count_from_params(wrapper_params) + len(reference_inputs),
        quadrature_reference_accessor(quadrature_rule, "q_weight", "real_t"),
    )
    return tuple(arguments)


def _sfem_soa_element_stream_count_from_params(params):
    count = 0
    for param in params[1:]:
        compact = " ".join(param.replace(",", "").split())
        if (
            "*" not in compact
            and (
                compact.startswith("const s_t ")
                or compact.startswith("const real_t ")
            )
        ):
            break
        count += 1
    return count


def _sfem_soa_public_wrapper_params(params):
    return tuple(param.replace("s_t", "real_t") for param in params)


def _sfem_soa_concrete_scalar_params(params, scalar_type):
    return tuple(
        param.replace("s_t", scalar_type)
        .replace("real_t", scalar_type)
        for param in params
    )


def _sfem_soa_element_api_header(
    forms,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    local_prefix,
    local_name,
    geometry_name,
    array_inputs,
    quadrature_rule,
    basis_family=None,
    source_builder=None,
    n_field_components=None,
):
    n_field_components = dim if n_field_components is None else n_field_components
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    if not _sfem_soa_has_adjugate_geometry_inputs(array_inputs, dim):
        guard = "%s_ELEMENT_API_%s" % (
            _cpp_macro_name(prefix),
            source_builder.header_guard_suffix(),
        )
        return "\n".join(["#ifndef %s" % guard, "#define %s" % guard, "", "#endif", ""])

    alias = _sfem_tensor_product_element_api_alias(prefix, dim, n_nodes)
    if alias is not None:
        return _sfem_soa_element_api_alias_header(
            forms,
            prefix,
            alias,
            dim,
            n_nodes,
            n_qp,
            vector_size,
            source_builder,
            n_field_components=n_field_components,
        )

    forms_by_name = {form.name: form for form in forms}
    guard = "%s_ELEMENT_API_%s" % (
        _cpp_macro_name(prefix),
        source_builder.header_guard_suffix(),
    )
    reference_inputs = _sfem_soa_reference_inputs(array_inputs)
    use_tensor_product_reference = _use_tensor_product_reference(
        quadrature_rule,
        reference_inputs,
        basis_family,
    )
    use_reference_gradient_vectors = (
        not use_tensor_product_reference
        and len(reference_inputs) == 1
        and reference_inputs[0].name == "grad_ref"
    )

    lines = [
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        "#include <stddef.h>",
        '#include "%s"' % local_name,
        '#include "%s"' % geometry_name,
        # An expanded element reads no reference table, so it includes none.
        # The tables it used to forward -- the shape values, the reference
        # gradients and the quadrature weights -- are all folded into the
        # kernels this header calls.
        *(
            line
            for line in reference_include_lines(
                quadrature_rule, sfem_mesh_reference_data(quadrature_rule)
            )
            if constant_p1_simplex_reference_gradients(quadrature_rule) is None
        ),
        "",
        "namespace sfem {",
        "namespace codegen {",
        "",
    ]
    lines.append("")
    for operation in ("objective", "gradient"):
        form = forms_by_name.get(operation)
        if form is None or form.weak_form is None:
            continue
        public = "energy" if operation == "objective" else "gradient"
        lines.extend(
            _sfem_soa_element_api_operation_lines(
                form,
                public,
                prefix,
                dim,
                n_nodes,
                n_qp,
                vector_size,
                local_prefix,
                quadrature_rule,
                reference_inputs,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                source_builder,
            )
        )
        lines.append("")
    apply_form = forms_by_name.get("apply")
    if apply_form is not None and apply_form.weak_form is not None:
        lines.extend(
            _sfem_soa_element_api_hessian_lines(
                apply_form,
                prefix,
                dim,
                n_nodes,
                n_qp,
                vector_size,
                local_prefix,
                quadrature_rule,
                reference_inputs,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                source_builder,
            )
        )
        lines.append("")
    lines.extend(["} // namespace codegen", "} // namespace sfem", "", "#endif", ""])
    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _sfem_tensor_product_element_api_alias(prefix, dim, n_nodes):
    aliases = (
        ("quad4", "proteus_quad4", 2, 4),
        ("hex8", "proteus_hex8", 3, 8),
        ("hex27", "proteus_hex27", 3, 27),
    )
    for element_name, proteus_name, alias_dim, alias_n_nodes in aliases:
        suffix = "_%s" % element_name
        proteus_suffix = "_%s" % proteus_name
        if dim == alias_dim and n_nodes == alias_n_nodes and prefix.endswith(suffix) and not prefix.endswith(proteus_suffix):
            return {
                "element_name": element_name,
                "proteus_name": proteus_name,
                "target_prefix": "%s_%s" % (prefix[: -len(suffix)], proteus_name),
                "include": generated_include(
                    current_target().header_name(
                        "%s_%s_element" % (prefix[: -len(suffix)], proteus_name)
                    )
                ),
                "shape_order": tensor_product_cartesian_shape_order(dim, n_nodes),
            }
    return None


def _sfem_soa_element_api_alias_header(
    forms,
    prefix,
    alias,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    source_builder,
    n_field_components=None,
):
    n_field_components = dim if n_field_components is None else n_field_components
    guard = "%s_ELEMENT_API_%s" % (
        _cpp_macro_name(prefix),
        source_builder.header_guard_suffix(),
    )
    forms_by_name = {form.name: form for form in forms}
    lines = [
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        '#include "%s"' % alias["include"],
        "",
        "namespace sfem {",
        "namespace codegen {",
        "",
    ]
    for operation in ("objective", "gradient"):
        form = forms_by_name.get(operation)
        if form is None or form.weak_form is None:
            continue
        public = "energy" if operation == "objective" else "gradient"
        output_param = "s_t *const RSTR values" if public == "energy" else "s_t *const *const RSTR out_streams"
        for suffix, include_coords in (("geometry", False), ("coords", True), ("", True)):
            name = "%s_%s_%s" % (prefix, public, abi_local_level(("%s_" % suffix) if suffix else ""))
            target_name = "%s_%s_%s" % (
                alias["target_prefix"],
                public,
                abi_local_level(("%s_" % suffix) if suffix else ""),
            )
            params = _sfem_soa_element_api_common_params(form, dim, include_coords)
            params.append(output_param)
            lines.extend(
                _sfem_soa_element_api_alias_function_lines(
                    name,
                    target_name,
                    params,
                    alias["shape_order"],
                    dim,
                    n_nodes,
                    n_qp,
                    vector_size,
                    n_field_components=n_field_components,
                    source_builder=source_builder,
                )
            )
            lines.append("")
    apply_form = forms_by_name.get("apply")
    if apply_form is not None and apply_form.weak_form is not None:
        for suffix, include_coords in (("geometry", False), ("coords", True), ("", True)):
            name = "%s_hessian_%s" % (prefix, abi_local_level(("%s_" % suffix) if suffix else ""))
            target_name = "%s_hessian_%s" % (alias["target_prefix"], abi_local_level(("%s_" % suffix) if suffix else ""))
            params = _sfem_soa_element_api_common_params(apply_form, dim, include_coords)
            params.append("s_t *const *const RSTR matrix_streams")
            lines.extend(
                _sfem_soa_element_api_alias_function_lines(
                    name,
                    target_name,
                    params,
                    alias["shape_order"],
                    dim,
                    n_nodes,
                    n_qp,
                    vector_size,
                    n_field_components=n_field_components,
                    source_builder=source_builder,
                )
            )
            lines.append("")
    lines.extend(["} // namespace codegen", "} // namespace sfem", "", "#endif", ""])
    return "\n".join(resolve_dead_parameters(resolve_kernel_constants(lines)))


def _sfem_soa_element_api_alias_function_lines(
    name,
    target_name,
    params,
    shape_order,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    n_field_components=None,
    source_builder=None,
):
    n_field_components = dim if n_field_components is None else n_field_components
    if source_builder is None:
        source_builder = _default_openmp_energy_source_builder()
    lines = [
        _ELEMENT_API_TEMPLATE_HEAD[_has_width()],
        "static %s int %s(" % (_inline_qualifier(source_builder), name),
    ]
    lines.extend(parameter_list_lines(params))
    lines.extend(
        [
            ") {",
            kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
            kernel_constant("NS", n_nodes, indent="  "),
            kernel_constant("NQ", n_qp, indent="  "),
            kernel_constant("NDOFS", "NC * NS", indent="  "),
        ]
    )
    param_names = [_cpp_argument_name(param) for param in params]
    if "matrix_streams" in param_names:
        # The matrix variant still walks a table: flat would be NDOFS * NDOFS
        # entries -- 576 for a three-component HEX8 -- which is not leaner than
        # the loop that fills it, only longer.
        lines.append(
            "  static constexpr int SHAPE_ORDER[NS] = {%s};"
            % ", ".join(str(i) for i in shape_order)
        )
    if "coords" in param_names:
        lines.extend(_sfem_soa_element_api_alias_stream_lines(
            "coords", "ordered_coords", "const s_t *", False, shape_order, n_field_components
        ))
    if "u_streams" in param_names:
        lines.extend(_sfem_soa_element_api_alias_stream_lines(
            "u_streams", "ordered_u_streams", "const s_t *", False, shape_order, n_field_components
        ))
    if "out_streams" in param_names:
        lines.extend(_sfem_soa_element_api_alias_stream_lines(
            "out_streams", "ordered_out_streams", "s_t *", False, shape_order, n_field_components
        ))
    if "matrix_streams" in param_names:
        lines.extend(_sfem_soa_element_api_alias_stream_lines("matrix_streams", "ordered_matrix_streams", "s_t *", True))

    args = []
    for name_ in param_names:
        if name_ == "coords":
            args.append("ordered_coords")
        elif name_ == "u_streams":
            args.append("ordered_u_streams")
        elif name_ == "out_streams":
            args.append("ordered_out_streams")
        elif name_ == "matrix_streams":
            args.append("ordered_matrix_streams")
        else:
            args.append(name_)
    # The delegation forwards whatever template arguments this element has,
    # which on a target without a width is the scalar type alone.
    lines.append(
        "  return %s<%s>(%s);"
        % (target_name, ", ".join(("s_t",) + _width_factors()), ", ".join(args))
    )
    lines.append("}")
    return lines


def _sfem_soa_element_api_alias_stream_lines(
    source_name,
    ordered_name,
    pointer_type,
    matrix,
    shape_order=None,
    n_field_components=None,
):
    if not matrix:
        # One flat initializer, the shape the C ABI wrappers already use for
        # `proteus_elements`.  A table plus a loop said the same thing with a
        # runtime indirection in between, and this is a pointer shuffle at the
        # element API boundary, not work a kernel should be doing.
        return [
            "  %sconst %s[NDOFS] = {%s};"
            % (
                pointer_type,
                ordered_name,
                ", ".join(
                    "%s[%d]" % (source_name, source * n_field_components + component)
                    for source in shape_order
                    for component in range(n_field_components)
                ),
            )
        ]
    lines = ["  %s%s[NDOFS%s];" % (pointer_type, ordered_name, " * NDOFS" if matrix else "")]
    if matrix:
        lines.extend(
            [
                "  for (int row_shape = 0; row_shape < NS; ++row_shape) {",
                "    const int source_row_shape = SHAPE_ORDER[row_shape];",
                "    for (int row_component = 0; row_component < NC; ++row_component) {",
                "      const int row = row_shape * NC + row_component;",
                "      const int source_row = source_row_shape * NC + row_component;",
                "      for (int col_shape = 0; col_shape < NS; ++col_shape) {",
                "        const int source_col_shape = SHAPE_ORDER[col_shape];",
                "        for (int col_component = 0; col_component < NC; ++col_component) {",
                "          const int col = col_shape * NC + col_component;",
                "          const int source_col = source_col_shape * NC + col_component;",
                "          %s[row * NDOFS + col] = %s[source_row * NDOFS + source_col];" % (ordered_name, source_name),
                "        }",
                "      }",
                "    }",
                "  }",
            ]
        )
    return lines


def _sfem_soa_element_api_common_params(form, dim, include_coords):
    params = ["const ptrdiff_t nelements"]
    if include_coords:
        params.append("const s_t *const *const RSTR coords")
    else:
        params.append("const s_t *const *const RSTR adj")
        params.append("const s_t *const RSTR det")
    params.extend(_form_material_parameter_declarations(form))
    # The integration-point fields the form reads, laid out like the mesh
    # kernels' -- [component][point][element], `nelements` apart -- so a caller
    # hands the element API the same arrays it hands the operator.
    params.extend(
        quadrature_fields.mesh_parameters(
            quadrature_fields.quadrature_read_streams(getattr(form, "dependencies", None))
        )
    )
    params.extend(
        "const s_t *const *const RSTR %s_streams" % stream_prefix
        for _role, stream_prefix in element_api_field_roles(form)
        if stream_prefix == "u"
    )
    return params


def _sfem_soa_element_api_reference_args(prefix, quadrature_rule, use_tensor_product_reference, use_reference_gradient_vectors):
    if use_tensor_product_reference:
        return (
            quadrature_reference_accessor(quadrature_rule, "shape_1d"),
            quadrature_reference_accessor(quadrature_rule, "grad_1d"),
            quadrature_reference_accessor(quadrature_rule, "q_weight_1d"),
        )
    if use_reference_gradient_vectors:
        return tuple(
            quadrature_reference_accessor(quadrature_rule, _sfem_reference_gradient_vector_name(component),
            )
            for component in range(quadrature_rule.dim)
        ) + (quadrature_reference_accessor(quadrature_rule, "q_weight"),)
    return (
        quadrature_reference_accessor(quadrature_rule, "grad_ref"),
        quadrature_reference_accessor(quadrature_rule, "q_weight"),
    )


#: The stride a mesh call passes between quadrature points, per geometry mode.
#: `affine` has one point of cached geometry per element, so the stride is zero.
_MESH_GEOMETRY_STRIDE_ARGUMENT = {
    "affine": lambda: "0",
    "isoparametric": _work_item_block_stride,
}


#: Which weight name a call passes, per reference family.
_QUADRATURE_WEIGHT_ARGUMENT = {
    True: lambda tensor, scalar: tensor,
    False: lambda tensor, scalar: scalar,
}


#: What a block calls its quadrature weights, per reference family.  A table
#: because the two spellings are two values of one fact, not a decision.
_QUADRATURE_WEIGHT_PARAMETER = {
    True: "const s_t *const RSTR q_weight_1d",
    False: "const s_t *const RSTR q_weight",
}


#: The template head an element-API entry opens with, the step its mesh loop
#: takes and the count it derives, keyed on whether the target has a width.  A
#: work item that is one element walks the mesh one element at a time and has
#: nothing to take a minimum against.
_ELEMENT_API_TEMPLATE_HEAD = {
    True: "template <typename s_t, int VS>",
    False: "template <typename s_t>",
}

_ELEMENT_API_TILE_STEP = {True: "evb += VS", False: "++evb"}

_ELEMENT_API_TILE_COUNT = {
    True: lambda: kernel_local(
        "ne", "(int)MIN((ptrdiff_t)VS, nelements - evb)", "const int", indent="    "
    ),
    # A work item that is one element counts one, and every kernel it hands the
    # tile to has stopped taking a count -- so this is a `kernel_local`, dropped
    # by the same liveness pass as the constants above it wherever the body that
    # follows never mentions it.
    False: lambda: kernel_local("ne", "1", "const int", indent="    "),
}


def _has_width():
    return current_target().kernel_vector_width() is not None


#: A local kernel's work-item count, as a parameter and as a call argument.
#: There is nothing to count where a work item *is* the element: the count was
#: read only by the lane loop that spelling does not open, and naming it anyway
#: left 138 device kernels with a parameter their bodies never mention.  One
#: table serves both ends so a signature and its call cannot disagree.
_COUNT = {True: ("ne",), False: ()}


def _count_params():
    return tuple("const int %s" % name for name in _COUNT[_has_width()])


def _unnamed_count_params():
    """The same parameters for an overload that never reads the count."""
    return tuple("const int" for _ in _COUNT[_has_width()])


def _count_args():
    return list(_COUNT[_has_width()])


def _sfem_soa_element_api_geometry_args(dim):
    return tuple("badj%d" % component for component in range(dim * dim)) + (
        "bdet0",
    )


def _sfem_soa_element_api_block_call(
    form,
    local_prefix,
    dim,
    n_qp,
    prefix,
    quadrature_rule,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    output_arg,
):
    # A lowest-order simplex has a kernel of its own: the basis gradients are
    # constant over the cell, so they are folded into the body and there is no
    # reference gradient to read.  `_local_header` has selected it at the mesh
    # entry points for a long time; this call site never asked, so every P1
    # element header went through the generic `NQ`-templated kernel and carried
    # the reference tables to it -- the quadrature loop had been removed from
    # the header while all of its data was still being passed one level down.
    #
    # A comprehension rather than an `if`: which kernel exists for this element
    # is a fact to be walked, and emission printing a test on it is what the
    # printer discipline forbids.
    specialized = [
        candidate
        for candidate in (
            _constant_p1_specialized_local_prefix(local_prefix, quadrature_rule),
        )
        if candidate is not None and form.weak_form is not None
    ]
    block_name = "%s_%s_block" % ((specialized or [local_prefix])[0], form.name)
    reference_args = [
        args
        for args in (
            _sfem_soa_element_api_reference_args(
                prefix,
                quadrature_rule,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
            ),
        )
        if not specialized
    ]
    # The expanded kernel carries no quadrature argument at all now: its weight
    # is a folded constant and its geometry offset is the work item, so the
    # stride it used to multiply is gone with the index.
    specialized_reference_args = [() for _ in specialized]
    args = [
        *_count_args(),
        # The stride between quadrature points of one work item's geometry.
        # It is the width where there is one, and one element otherwise.
        *(
            name
            for name in (_work_item_block_stride(),)
            if not specialized
        ),
        *_sfem_soa_element_api_geometry_args(dim),
        *(reference_args + specialized_reference_args)[0],
        *form_material_parameter_names(form),
    ]
    # Each read stream at the tile's first element, strided by the block.
    args.extend(
        quadrature_fields.block_call_arguments(
            quadrature_fields.quadrature_read_streams(getattr(form, "dependencies", None)),
            "evb",
            "nelements",
        )
    )
    args.extend(
        "b%s_streams" % stream_prefix
        for _role, stream_prefix in element_api_field_roles(form)
    )
    args.extend(_plain_objective_step_arguments(form, "bu_streams", "0"))
    args.append(output_arg)
    return "%s%s(%s);" % (
        block_name,
        _block_template_arguments(specialized, _width_factors()),
        ", ".join(args),
    )


def _element_api_lane_loop(source_builder, indent):
    """The element API's work-item scope, as its target lowers it.

    Six sites here wrote `#pragma omp simd` as a literal beside a hand-written
    lane `for`, which is why the CUDA and HIP backends rejected their own
    output.  Two contract violations came from that -- an OpenMP pragma in a
    CUDA file, and vector-lane lowering in one -- and both are the same mistake:
    asserting the CPU shape instead of asking the target for its own.

    `_work_item_loop_lines` already answers this.  A target whose policy says
    `emits_lane_loop` gets the pragma and the loop; one that maps a lane to a
    thread gets a bare scope, because on a GPU the lane is the thread and there
    is nothing to iterate.  The caller closes the brace either way.
    """
    return list(_work_item_loop_lines(source_builder, indent))


def _sfem_soa_element_api_tile_setup_lines(form, dim, n_nodes, output_kind, source_builder):
    item = _work_item_index(source_builder)
    lines = [
        _ELEMENT_API_TILE_COUNT[_has_width()](),
    ]
    for _role, stream_prefix in element_api_field_roles(form):
        if stream_prefix != "u":
            continue
        lines.append("    const s_t *b%s_streams[NDOFS];" % stream_prefix)
        lines.append("    for (int stream = 0; stream < NDOFS; ++stream) {")
        lines.append(
            "      b%s_streams[stream] = %s_streams[stream] + evb;"
            % (stream_prefix, stream_prefix)
        )
        lines.append("    }")
    if output_kind == "value":
        lines.append("    s_t *const bvalue = values + evb;")
        lines.extend(_element_api_lane_loop(source_builder, "    "))
        lines.append("      bvalue[%s] = s_t(0);" % item)
        lines.append("    }")
        lines.extend(_PLAIN_OBJECTIVE_STEP_DECLARATION[publishes_objective_steps(form)])
    elif output_kind == "vector":
        lines.append("    s_t *bout_streams[NDOFS];")
        lines.append("    for (int stream = 0; stream < NDOFS; ++stream) {")
        lines.append("      bout_streams[stream] = out_streams[stream] + evb;")
        lines.extend(_element_api_lane_loop(source_builder, "      "))
        lines.append("        bout_streams[stream][%s] = s_t(0);" % item)
        lines.append("      }")
        lines.append("    }")
    return lines


#: How a tile sizes and slices its geometry buffers, keyed on whether the
#: element carries a single quadrature point.  With one point the extent is the
#: work item's own, both strides vanish, and there is no `q` to stride with --
#: the reference gradients having been folded, nothing declares one any more.
#:
#: A tile holds one slot per work item per point, so its extent is the target's:
#: `[VS]` and `[NQ * VS]` where a work item is a lane of a block, and nothing and
#: `[NQ]` where a work item *is* the element.  With one point and no width the
#: buffer is a scalar, so the slice that used to be the array's own name is its
#: address instead.
#: A single-point element's tile, keyed on whether the target has a width to
#: fold the point dimension into.  With one, the extent is that width.  With
#: none there is nothing to fold it into, so the tile keeps the quadrature
#: extent every other element carries -- `NQ`, which is one for this element --
#: and stays an array, which is what the pointer arrays above it take.
_SINGLE_POINT_TILE_EXTENT = {
    True: lambda width: width,
    False: lambda width: "[NQ]",
}

_GEOMETRY_TILE_EXTENT = {
    True: lambda: _SINGLE_POINT_TILE_EXTENT[bool(current_target().work_item_extent())](
        current_target().work_item_extent()
    ),
    False: lambda: "[%s]" % c_product("NQ", *_width_factors()),
}

_GEOMETRY_TILE_LOCAL_SLICE = {
    True: lambda name: name,
    False: lambda name: "&%s[%s]" % (name, c_product("q", *_width_factors())),
}

_GEOMETRY_TILE_MESH_SLICE = {
    True: lambda source: "%s + evb" % source,
    False: lambda source: "%s + q * nelements + evb" % source,
}


def _sfem_soa_element_api_geometry_tile_lines(dim, quadrature_rule, source_builder):
    item = _work_item_index(source_builder)
    single_point = constant_p1_simplex_reference_gradients(quadrature_rule) is not None
    extent = _GEOMETRY_TILE_EXTENT[single_point]()
    local_slice = _GEOMETRY_TILE_LOCAL_SLICE[single_point]
    mesh_slice = _GEOMETRY_TILE_MESH_SLICE[single_point]
    lines = []
    for component in range(dim * dim):
        lines.append("    s_t badj%d%s;" % (component, extent))
    lines.append("    s_t bdet0%s;" % extent)
    # The element API tiles are per element, so the scope the
    # element calls for can be printed here without the shared
    # local header disagreeing with itself about it.
    lines.extend(
        quadrature_scope_lines(quadrature_rule.element_type, "    ")
    )
    # Both sides of this copy are indexed by the quadrature point and the lane,
    # and the point is fixed for the whole loop, so name both slices out here.
    for component in range(dim * dim):
        lines.append(
            "      s_t *const RSTR badj%d_q = %s;"
            % (component, local_slice("badj%d" % component))
        )
        lines.append(
            "      const s_t *const RSTR adj%d_q = %s;"
            % (component, mesh_slice("adj[%d]" % component))
        )
    lines.append("      s_t *const RSTR bdet0_q = %s;" % local_slice("bdet0"))
    lines.append("      const s_t *const RSTR det_q = %s;" % mesh_slice("det"))
    lines.extend(_element_api_lane_loop(source_builder, "      "))
    for component in range(dim * dim):
        lines.append(
            "        badj%d_q[%s] = adj%d_q[%s];" % (component, item, component, item)
        )
    lines.append("        bdet0_q[%s] = det_q[%s];" % (item, item))
    lines.append("      }")
    lines.append("    }")
    return lines


def _sfem_soa_element_api_coords_tile_lines(
    prefix,
    dim,
    n_nodes,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    source_builder,
):
    lines = [
        "    s_t bcoordinate_data[NDOFS]%s;" % _wi_extent(),
        "    for (int stream = 0; stream < NDOFS; ++stream) {",
        *_element_api_lane_loop(source_builder, "      "),
        "        bcoordinate_data[stream]%s = coords[stream][evb + %s];"
        % (_wi_slot(), _work_item_index(source_builder)),
        "      }",
        "    }",
    ]
    extent = _GEOMETRY_TILE_EXTENT[
        constant_p1_simplex_reference_gradients(quadrature_rule) is not None
    ]()
    for component in range(dim * dim):
        lines.append("    s_t badj%d%s;" % (component, extent))
    lines.append("    s_t bdet0%s;" % extent)
    if use_tensor_product_reference:
        lines.extend(
            [
                "    s_t coordinate_grad_ref[%s];"
                % c_product("ND", "NQ", "ND", *_width_factors()),
            ]
        )
        for d in range(dim):
            lines.append(
                "    %s%s(%s%s, %s, bcoordinate_data, %d, coordinate_grad_ref + %s);"
                % (
                    _micro_kernel("tensor_gradient_contiguous"),
                    _micro_kernel_template(dim),
                    _micro_kernel_count(),
                    quadrature_reference_accessor(quadrature_rule, "shape_1d"),
                    quadrature_reference_accessor(quadrature_rule, "grad_1d"),
                    d,
                    c_product(d, "NQ", "ND", *_width_factors()),
                )
            )
        lines.append(
            "    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {%s};"
            % ", ".join("badj%d" % component for component in range(dim * dim))
        )
        lines.append(
            "    %s<%s>(%scoordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);"
            % (
                _micro_kernel("geometry_jacobian_adjugate_and_determinant"),
                ", ".join(("s_t", "ND", "NQ") + _width_factors()),
                _micro_kernel_count(),
            )
        )
        return lines
    reference_declarations = []
    if use_reference_gradient_vectors:
        for component in range(dim):
            reference_name = _sfem_reference_gradient_vector_name(component)
            reference_declarations.append(
                "    const s_t *const %s = %s;"
                % (
                    reference_name,
                    quadrature_reference_accessor(quadrature_rule, reference_name),
                )
            )
    else:
        reference_declarations.append(
            "    const s_t *const grad_ref = %s;"
            % quadrature_reference_accessor(quadrature_rule, "grad_ref")
        )
    # An affine simplex folded these into its Jacobian, so the aliases would
    # name a table nothing reads -- which is the shape `test_kernels_are_lean`
    # exists to forbid, and the last reference to quadrature data in a P1
    # element header.
    lines.extend(
        declaration
        for declaration in reference_declarations
        if constant_p1_simplex_reference_gradients(quadrature_rule) is None
    )
    # The element API tiles are per element, so the scope the
    # element calls for can be printed here without the shared
    # local header disagreeing with itself about it.
    lines.extend(
        quadrature_scope_lines(quadrature_rule.element_type, "    ")
    )
    lines.extend(
        _sfem_soa_isoparametric_geometry_lines(
            dim,
            n_nodes,
            quadrature_rule,
            use_tensor_product_reference,
            use_reference_gradient_vectors,
            reference_inputs,
            q_major=True,
            source_builder=source_builder,
            coordinate_streams="bcoordinate_data",
        )
    )
    lines.append("    }")
    return lines


def _sfem_soa_element_api_operation_lines(
    form,
    public,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    local_prefix,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    source_builder,
):
    n_field_components = form_n_field_components(form, dim)
    output_kind = "value" if public == "energy" else "vector"
    output_param = "s_t *const RSTR values" if public == "energy" else "s_t *const *const RSTR out_streams"
    lines = []
    for suffix, include_coords in (("geometry", False), ("coords", True), ("", True)):
        name = "%s_%s_%s" % (prefix, public, abi_local_level(("%s_" % suffix) if suffix else ""))
        params = _sfem_soa_element_api_common_params(form, dim, include_coords)
        params.append(output_param)
        lines.extend(
            [
                _ELEMENT_API_TEMPLATE_HEAD[_has_width()],
                "static %s int %s(" % (_inline_qualifier(source_builder), name),
            ]
        )
        lines.extend(parameter_list_lines(params))
        lines.extend(
            [
                ") {",
                kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
                kernel_constant("NS", n_nodes, indent="  "),
                kernel_constant("NQ", n_qp, indent="  "),
                kernel_constant("NDOFS", "NC * NS", indent="  "),
                "  if (nelements <= 0) return SFEM_SUCCESS;",
                "  for (ptrdiff_t evb = 0; evb < nelements; %s) {"
                % _ELEMENT_API_TILE_STEP[_has_width()],
            ]
        )
        lines.extend(_sfem_soa_element_api_tile_setup_lines(form, dim, n_nodes, output_kind, source_builder))
        if include_coords:
            lines.extend(
                _sfem_soa_element_api_coords_tile_lines(
                    prefix,
                    dim,
                    n_nodes,
                    quadrature_rule,
                    reference_inputs,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    source_builder,
                )
            )
        else:
            lines.extend(_sfem_soa_element_api_geometry_tile_lines(dim, quadrature_rule, source_builder))
        lines.append(
            "    %s"
            % _sfem_soa_element_api_block_call(
                form,
                local_prefix,
                dim,
                n_qp,
                prefix,
                quadrature_rule,
                use_tensor_product_reference,
                use_reference_gradient_vectors,
                "bvalue" if public == "energy" else "bout_streams",
            )
        )
        lines.extend(["  }", "  return SFEM_SUCCESS;", "}", ""])
    return lines


def _sfem_soa_element_api_hessian_lines(
    form,
    prefix,
    dim,
    n_nodes,
    n_qp,
    vector_size,
    local_prefix,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    source_builder,
):
    n_field_components = form_n_field_components(form, dim)
    lines = []
    for suffix, include_coords in (("geometry", False), ("coords", True), ("", True)):
        name = "%s_hessian_%s" % (prefix, abi_local_level(("%s_" % suffix) if suffix else ""))
        params = _sfem_soa_element_api_common_params(form, dim, include_coords)
        params.append("s_t *const *const RSTR matrix_streams")
        lines.extend(
            [
                _ELEMENT_API_TEMPLATE_HEAD[_has_width()],
                "static %s int %s(" % (_inline_qualifier(source_builder), name),
            ]
        )
        lines.extend(parameter_list_lines(params))
        lines.extend(
            [
                ") {",
                kernel_constant("NC", n_field_components, indent="  "),
                kernel_constant("ND", dim, indent="  "),
                kernel_constant("NS", n_nodes, indent="  "),
                kernel_constant("NQ", n_qp, indent="  "),
                kernel_constant("NDOFS", "NC * NS", indent="  "),
                "  if (nelements <= 0) return SFEM_SUCCESS;",
                "  for (ptrdiff_t evb = 0; evb < nelements; %s) {"
                % _ELEMENT_API_TILE_STEP[_has_width()],
                _ELEMENT_API_TILE_COUNT[_has_width()](),
            ]
        )
        for _role, stream_prefix in element_api_field_roles(form):
            if stream_prefix != "u":
                continue
            lines.append("    const s_t *b%s_streams[NDOFS];" % stream_prefix)
            lines.append(
                "    for (int stream = 0; stream < NDOFS; ++stream) "
                "b%s_streams[stream] = %s_streams[stream] + evb;"
                % (stream_prefix, stream_prefix)
            )
        if include_coords:
            lines.extend(
                _sfem_soa_element_api_coords_tile_lines(
                    prefix,
                    dim,
                    n_nodes,
                    quadrature_rule,
                    reference_inputs,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    source_builder,
                )
            )
        else:
            lines.extend(_sfem_soa_element_api_geometry_tile_lines(dim, quadrature_rule, source_builder))
        lines.extend(
            [
                "    s_t bh_data[NDOFS]%s;" % _wi_extent(),
                "    s_t bout_data[NDOFS]%s;" % _wi_extent(),
                "    const s_t *bh_streams[NDOFS];",
                "    s_t *bout_streams[NDOFS];",
                "    for (int stream = 0; stream < NDOFS; ++stream) {",
                "      bh_streams[stream] = %s;"
                % current_target().staged_buffer_address("bh_data[stream]"),
                "      bout_streams[stream] = %s;"
                % current_target().staged_buffer_address("bout_data[stream]"),
                "    }",
                "    for (int col = 0; col < NDOFS; ++col) {",
                "      for (int stream = 0; stream < NDOFS; ++stream) {",
                *_element_api_lane_loop(source_builder, "        "),
                "          bh_data[stream]%s = stream == col ? s_t(1) : s_t(0);"
                % _wi_slot(),
                "          bout_data[stream]%s = s_t(0);" % _wi_slot(),
                "        }",
                "      }",
                "      %s" % _sfem_soa_element_api_block_call(
                    form,
                    local_prefix,
                    dim,
                    n_qp,
                    prefix,
                    quadrature_rule,
                    use_tensor_product_reference,
                    use_reference_gradient_vectors,
                    "bout_streams",
                ),
                "      for (int row = 0; row < NDOFS; ++row) {",
                "        s_t *const matrix_stream = matrix_streams[row * NDOFS + col] + evb;",
                *_element_api_lane_loop(source_builder, "        "),
                "          matrix_stream[%s] = bout_data[row]%s;"
                % (_work_item_index(source_builder), _wi_slot()),
                "        }",
                "      }",
                "    }",
                "  }",
                "  return SFEM_SUCCESS;",
                "}",
                "",
            ]
        )
    return lines


def _sfem_soa_mesh_reference_alias_lines(*arguments, reads_point_tables=False, **keywords):
    """What a mesh operator names of the reference tables, per evaluation strategy.

    A constant-P1 simplex evaluates in closed form: its kernel has the basis
    gradients and the quadrature weight folded in as constants and takes no
    table at all, so the operator that calls it has nothing to name.  It was
    naming them anyway -- `affine_grad_ref_x`, `affine_grad_ref_y`,
    `affine_grad_ref_z` and `affine_q_weight`, declared and never read, in every
    TET4 and TRI3 operator of every energy material, with the reference header
    included for them.  `plans.evaluation_strategy` already says this element
    needs no reference-basis data; this is the mesh operator consuming that
    answer, as the kernel signature does.

    A pointwise block folds nothing and reads the tables on every element.
    """
    rule = arguments[1] if len(arguments) > 1 else keywords["quadrature_rule"]
    return _MESH_REFERENCE_ALIASES[
        not reads_point_tables and constant_p1_simplex_reference_gradients(rule) is not None
    ](*arguments, **keywords)


def _quadrature_mesh_reference_alias_lines(
    prefix,
    quadrature_rule,
    reference_inputs,
    use_tensor_product_reference,
    use_reference_gradient_vectors,
    geometry_mode,
    emit_reference_basis=True,
    integrated=True,
):
    lines = []
    reference_prefix = "%s_" % geometry_mode
    # A quadrature output writes at the points and weights nothing, so its
    # kernel takes no weights (`form_is_integrated`) and the operator names none.
    weights = ("q_weight",) if integrated else ()
    if not emit_reference_basis:
        # A kernel without a rule: neither the basis nor the weights.
        return lines
    if use_tensor_product_reference:
        for name in ("shape_1d", "grad_1d") + tuple("%s_1d" % weight for weight in weights):
            lines.append(
                "  const s_t *const %s = %s;"
                % (
                    "%s%s" % (reference_prefix, name),
                    quadrature_reference_accessor(quadrature_rule, name),
                )
            )
        return lines
    if use_reference_gradient_vectors:
        for component in range(quadrature_rule.dim):
            reference_name = _sfem_reference_gradient_vector_name(component)
            lines.append(
                "  const s_t *const %s%s = %s;"
                % (
                    reference_prefix,
                    reference_name,
                    quadrature_reference_accessor(quadrature_rule, reference_name),
                )
            )
        for name in weights:
            lines.append(
                "  const s_t *const %s%s = %s;"
                % (
                    reference_prefix,
                    name,
                    quadrature_reference_accessor(quadrature_rule, name),
                )
            )
        return lines
    for array_input in reference_inputs:
        if array_input.name != "grad_ref":
            raise ValueError("mesh reference aliases require grad_ref")
        lines.append(
            "  const s_t *const %s%s = %s;"
            % (
                reference_prefix,
                array_input.name,
                quadrature_reference_accessor(quadrature_rule, array_input.name),
            )
        )
    for name in weights:
        lines.append(
            "  const s_t *const %s%s = %s;"
            % (
                reference_prefix,
                name,
                quadrature_reference_accessor(quadrature_rule, name),
            )
        )
    return lines


#: The two answers, keyed on whether this element evaluates in closed form.
_MESH_REFERENCE_ALIASES = {
    True: lambda *arguments, **keywords: [],
    False: _quadrature_mesh_reference_alias_lines,
}


def _sfem_soa_public_function_name(prefix, form_name, quadrature_rule):
    element = quadrature_rule.element_type.lower()
    if _sfem_soa_prefix_has_element_suffix(prefix, element):
        return "%s_%s_soa" % (prefix, form_name)
    return "%s_%s_%s_soa" % (
        prefix,
        element,
        form_name,
    )


def _sfem_soa_isoparametric_public_function_name(prefix, form_name, quadrature_rule):
    element = quadrature_rule.element_type.lower()
    if _sfem_soa_prefix_has_element_suffix(prefix, element):
        return "%s_%s_i_soa" % (prefix, form_name)
    return "%s_%s_%s_i_soa" % (
        prefix,
        element,
        form_name,
    )


def _sfem_soa_mesh_public_function_name(prefix, form_name, quadrature_rule, geometry_mode):
    element = quadrature_rule.element_type.lower()
    fragment = abi_mesh_fragment(geometry_mode)
    if _sfem_soa_prefix_has_element_suffix(prefix, element):
        return "%s_%s_%s" % (prefix, form_name, fragment)
    return "%s_%s_%s_%s" % (
        prefix,
        element,
        form_name,
        fragment,
    )


def _sfem_soa_prefix_has_element_suffix(prefix, element):
    return str(prefix).lower().endswith("_%s" % str(element).lower())


def _cpp_scalar_initializer_list(values, scalar_type="real_t"):
    return ", ".join(_cpp_scalar_literal(value, scalar_type) for value in values)


def _cpp_scalar_literal(value, scalar_type="real_t"):
    value = float(value)
    if value == 0.0:
        return "%s(0)" % scalar_type
    return "%s(%.17g)" % (scalar_type, value)


#: The output parameter a block kernel declares, per body shape.  A scalar body
#: is handed one accumulator; a per-shape body is handed the stream array.
_BLOCK_OUTPUT_PARAMETER = {
    FormAccumulation.SCALAR: lambda n_field_components: ("s_t *const RSTR value",),
    FormAccumulation.PER_SHAPE: (
        lambda n_field_components: ("s_t *const RSTR out_streams[NS * %d]"
        % n_field_components,)
    ),
    # Its outputs are integration-point streams, declared with the inputs.
    FormAccumulation.PER_POINT: lambda n_field_components: (),
}

#: The per-point buffers a body needs beyond its gradients.  A scalar body forms
#: no loperand, so the sequence is empty and nothing is declared.
_POINT_BUFFERS = {
    FormAccumulation.SCALAR: (),
    FormAccumulation.PER_SHAPE: ("loperand_q",),
    FormAccumulation.PER_POINT: (),
}

#: The same, per component, for the bodies that keep the loperand in lane-major
#: scalars rather than one block.
_LOPERAND_COMPONENTS = {
    FormAccumulation.SCALAR: lambda n_field_components, dim: (),
    FormAccumulation.PER_POINT: lambda n_field_components, dim: (),
    FormAccumulation.PER_SHAPE: (
        lambda n_field_components, dim: range(n_field_components * dim)
    ),
}


def _zero_fill_lines(output, source_builder, work_item, indent="    "):
    """Clear the block's output staging, whatever shape the plan gives it.

    `MeshOutputShape.extents` is the buffer's extents inside the lane: empty for
    a scalar accumulator, one entry for a per-shape output.  Emission opens a
    loop per extent and the lane loop inside them, so the two shapes are the
    same text at two depths rather than two texts.
    """
    lines = []
    if not output.block:
        # Nothing is staged, so nothing is cleared: a per-point output writes
        # its streams in place.
        return lines
    subscripts = ""
    for depth, extent in enumerate(output.extents):
        index = "stream" if depth == 0 else "stream%d" % depth
        lines.append(
            "%sfor (int %s = 0; %s < %s; ++%s) {"
            % (indent + "  " * depth, index, index, extent, index)
        )
        subscripts += "[%s]" % index
    inner = indent + "  " * len(output.extents)
    lines.extend(_work_item_loop_lines(source_builder, inner))
    lines.append(
        "%s  %s%s%s = s_t(0);" % (inner, output.block, subscripts, _wi_slot())
    )
    lines.append("%s}" % inner)
    lines.extend(
        "%s}" % (indent + "  " * depth)
        for depth in reversed(range(len(output.extents)))
    )
    return lines


#: Whether the mesh kernel's block call sits inside a quadrature loop, and
#: everything that follows from it.  `plans.form_emission.form_contraction`
#: decides: a pointwise form is contracted at each point and its block is called
#: inside a loop this file opens, indents and closes; a deferred-flux form is
#: handed the whole element and opens nothing.
#:
#: Six sites in `_sfem_soa_mesh_operator_function` asked `form.weak_form is
#: None` separately -- the buffer extent, the loop, the geometry argument, the
#: weight, the indent and the closing brace.  `form_contraction`'s own docstring
#: named this function as where eight of its twenty-three copies lived.
_BLOCK_BUFFER_EXTENT = {
    FormContraction.DEFERRED_FLUX: lambda: "[%s]" % c_product("NQ", *_width_factors()),
    FormContraction.POINTWISE: _wi_extent,
}

_MESH_BLOCK_CALL_INDENT = {
    FormContraction.DEFERRED_FLUX: "    ",
    FormContraction.POINTWISE: "      ",
}

_MESH_QUADRATURE_SCOPE_CLOSE = {
    FormContraction.DEFERRED_FLUX: (),
    FormContraction.POINTWISE: ("    }",),
}


def _pointwise_mesh_quadrature_scope(quadrature_rule, dim, use_tensor_product_reference,
                                     tensor_weight_name):
    # A pointwise block reads the tables at `q` whatever the element's strategy.
    lines = ["", "    for (int q = 0; q < NQ; ++q) {"]
    if use_tensor_product_reference:
        lines.extend(tensor_product_q_index_lines(dim, "      "))
        lines.append(
            "      const s_t tensor_q_weight = %s;"
            % tensor_product_quadrature_weight_expr(dim, tensor_weight_name)
        )
    return lines


_MESH_QUADRATURE_SCOPE = {
    FormContraction.DEFERRED_FLUX: (
        lambda rule, dim, tensor, weight_name: []
    ),
    FormContraction.POINTWISE: _pointwise_mesh_quadrature_scope,
}

_MESH_GEOMETRY_CALL_ARGUMENT = {
    FormContraction.DEFERRED_FLUX: (
        lambda geometry_mode: _MESH_GEOMETRY_STRIDE_ARGUMENT[geometry_mode]()
    ),
    FormContraction.POINTWISE: lambda geometry_mode: "q",
}

_MESH_WEIGHT_CALL_ARGUMENT = {
    FormContraction.DEFERRED_FLUX: (
        lambda tensor, tensor_name, scalar_name: tensor_name if tensor else scalar_name
    ),
    FormContraction.POINTWISE: (
        lambda tensor, tensor_name, scalar_name: "tensor_q_weight"
        if tensor
        else "%s[q]" % scalar_name
    ),
}


#: How the two output shapes cross the C boundary.  A scalar is one pointer; a
#: per-shape output is one pointer per field component beside its stride.  The
#: shape is `plans.form_emission.mesh_output`; this is only the spelling.
_OUTPUT_ABI_BUFFERS = {
    FormAccumulation.SCALAR: lambda n_field_components, component_name: ("value",),
    FormAccumulation.PER_SHAPE: lambda n_field_components, component_name: tuple(
        "out%s" % component_name(d) for d in range(n_field_components)
    ),
    # Written in place through its integration-point streams.
    FormAccumulation.PER_POINT: lambda n_field_components, component_name: (),
}

#: What the block kernel is handed.  The scalar accumulator is one buffer; the
#: per-shape output is the pointer array built above it; a per-point output is
#: handed its streams with the inputs.
_OUTPUT_CALL_ARGUMENT = {
    FormAccumulation.SCALAR: ("bvalue",),
    FormAccumulation.PER_SHAPE: ("bout_streams",),
    FormAccumulation.PER_POINT: (),
}


def _output_stream_names(form, n_field_components, n_nodes):
    """The streams this kernel writes, named by `plans.form_emission`."""
    return mesh_output_streams(form, n_field_components, n_nodes, _component_name)
