"""The kernels of the nodes' own blocks of an element matrix, printed.

`plans/nodal_diagonal.py` decides which exist and what a point contributes.  A mesh of
elements is walked by the kernel that walks macro elements (`emitters/macro_traversal.py`):
an element is a macro element of level 1.
"""

import sympy as sp

from codegen.framework.emitters.device_walk import device_walk_lines, weights_lines
from codegen.framework.emitters.kernel_prologue import kernel_constant, work_item_lines
from codegen.framework.emitters.macro_traversal import (
    NODE_SHARING_ARGUMENTS,
    NODE_SHARING_PARAMETERS,
    macro_kernel_lines,
    mesh_entry_point_lines,
)
from codegen.framework.emitters.tensor_product_kernels import micro_kernel, micro_kernel_count, micro_kernel_template
from codegen.framework.plans import quadrature_fields
from codegen.framework.plans.nodal_diagonal import axis_pairs, pulled_back_tangent, tangent_entries
from codegen.framework.targets import current_target


def tensor_product_diagonal_header_source():
    """The contraction of a tensor-product element (`tensor_product_diagonal.hpp`)."""
    target = current_target()
    source = _TENSOR_PRODUCT_DIAGONAL
    for name, value in (
        ("$INLINE", "static %s" % target.inline_qualifier()),
        ("$KERNELS", target.header_name("tensor_product_kernels")),
        ("$ITEM", target.work_item_index()),
    ):
        source = source.replace(name, value)
    return "\n".join(work_item_lines(source.split("\n")))


_TENSOR_PRODUCT_DIAGONAL = """#pragma once

#include "$KERNELS"

namespace sfem {
namespace codegen {

// sum_q sum_{i <= j} d_i(phi_a)(q) d_j(phi_a)(q) m[q][o][ij] added to out[a][o], one direction at a time. Along a
// direction a pair of derivatives meets the square of the 1D basis functions, their product with the
// derivatives or the square of those: 0, 1 or 2 derivatives.
//
//   m[(q * NO + o) * NP + ij],  the pairs in the order (0, 0), (0, 1), .., (1, 1), ..

template <typename s_t, int NQ1, int NS1>
$INLINE void squares_1d(const s_t *const RSTR shape_1d, const s_t *const RSTR grad_1d, s_t (&square)[3][NQ1 * NS1]) {
  for (int i = 0; i < NQ1 * NS1; ++i) {
    square[0][i] = shape_1d[i] * shape_1d[i];
    square[1][i] = shape_1d[i] * grad_1d[i];
    square[2][i] = grad_1d[i] * grad_1d[i];
  }
}

template <typename s_t, int NQ, int NS${W}, int NO>
$INLINE void tensor_diagonal_3d(
    ${NE}const s_t *const RSTR shape_1d,
    const s_t *const RSTR grad_1d,
    const s_t (*const RSTR m)${E},
    s_t *const RSTR out_streams[NS * NO]) {
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static constexpr int NP = 6;
  static constexpr int along[NP][3] = {{2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
  s_t square[3][NQ1 * NS1];
  squares_1d<s_t, NQ1, NS1>(shape_1d, grad_1d, square);
  for (int o = 0; o < NO; ++o) {
    s_t in_y[3][NQ1 * NS1 * NS1]${E};
    for (int d = 0; d < 3; ++d) {
      for (int i = 0; i < NQ1 * NS1 * NS1; ++i) {
        ${LOOP}
          in_y[d][i]${L} = s_t(0);
        }
      }
    }
    for (int p = 0; p < NP; ++p) {
      for (int qz = 0; qz < NQ1; ++qz) {
        for (int qy = 0; qy < NQ1; ++qy) {
          for (int sx = 0; sx < NS1; ++sx) {
            s_t in_x${E};
            ${LOOP}
              in_x${L} = s_t(0);
            }
            for (int qx = 0; qx < NQ1; ++qx) {
              const s_t w = square[along[p][0]][qx * NS1 + sx];
              const int at_q = ((qx + NQ1 * (qy + NQ1 * qz)) * NO + o) * NP + p;
              ${LOOP}
                in_x${L} += w * m[at_q]${L};
              }
            }
            for (int sy = 0; sy < NS1; ++sy) {
              const s_t w = square[along[p][1]][qy * NS1 + sy];
              const int to = (qz * NS1 + sy) * NS1 + sx;
              ${LOOP}
                in_y[along[p][2]][to]${L} += w * in_x${L};
              }
            }
          }
        }
      }
    }
    for (int sz = 0; sz < NS1; ++sz) {
      for (int i = 0; i < NS1 * NS1; ++i) {
        s_t *const RSTR out = out_streams[(sz * NS1 * NS1 + i) * NO + o];
        for (int qz = 0; qz < NQ1; ++qz) {
          const s_t w0 = square[0][qz * NS1 + sz];
          const s_t w1 = square[1][qz * NS1 + sz];
          const s_t w2 = square[2][qz * NS1 + sz];
          const int from = qz * NS1 * NS1 + i;
          ${LOOP}
            out[$ITEM] += w0 * in_y[0][from]${L} + w1 * in_y[1][from]${L} + w2 * in_y[2][from]${L};
          }
        }
      }
    }
  }
}

template <typename s_t, int NQ, int NS${W}, int NO>
$INLINE void tensor_diagonal_2d(
    ${NE}const s_t *const RSTR shape_1d,
    const s_t *const RSTR grad_1d,
    const s_t (*const RSTR m)${E},
    s_t *const RSTR out_streams[NS * NO]) {
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static constexpr int NP = 3;
  s_t square[3][NQ1 * NS1];
  squares_1d<s_t, NQ1, NS1>(shape_1d, grad_1d, square);
  for (int o = 0; o < NO; ++o) {
    for (int qy = 0; qy < NQ1; ++qy) {
      for (int sx = 0; sx < NS1; ++sx) {
        // The pair (0, 0) has both derivatives along x, (0, 1) one and (1, 1) none.
        s_t in_x[NP]${E};
        for (int p = 0; p < NP; ++p) {
          ${LOOP}
            in_x[p]${L} = s_t(0);
          }
          for (int qx = 0; qx < NQ1; ++qx) {
            const s_t w = square[2 - p][qx * NS1 + sx];
            const int at_q = ((qx + NQ1 * qy) * NO + o) * NP + p;
            ${LOOP}
              in_x[p]${L} += w * m[at_q]${L};
            }
          }
        }
        for (int sy = 0; sy < NS1; ++sy) {
          const s_t w0 = square[0][qy * NS1 + sy];
          const s_t w1 = square[1][qy * NS1 + sy];
          const s_t w2 = square[2][qy * NS1 + sy];
          s_t *const RSTR out = out_streams[(sy * NS1 + sx) * NO + o];
          ${LOOP}
            out[$ITEM] += w0 * in_x[0]${L} + w1 * in_x[1]${L} + w2 * in_x[2]${L};
          }
        }
      }
    }
  }
}

}  // namespace codegen
}  // namespace sfem
"""


def affine_diagonal_block_lines(plan, program, bind, signature_lines, geometry_params, material_params, n_nodes, ccode):
    """The closed form (`AffineModeKernelPlan.diagonal`), in one loop over the lanes."""
    item = current_target().work_item_index()
    n_entries = len(plan.entries)
    return [
        *signature_lines(
            [
                *geometry_params,
                *material_params,
                "s_t *const RSTR out_streams[NS * %d]" % n_entries,
            ]
        ),
        '  static_assert(NS == %d, "NS does not match the element");' % n_nodes,
        *work_item_lines(["  ${LOOP}"]),
        *("    const s_t %s = %s;" % (symbol, ccode(bind(expression))) for symbol, expression in program.steps),
        *(
            "    out_streams[%d][%s] += %s;" % (index, item, ccode(bind(expression)))
            for index, expression in enumerate(program.outputs)
        ),
        "  }",
        "}",
        "",
    ]


def quadrature_diagonal_block_lines(
    plan,
    dim,
    n_components,
    tensor_product,
    uses_current,
    signature_lines,
    params,
    streams,
    weight_lines,
    push_forward_lines,
    tangent_lines,
    tangent,
    adjugate,
    determinant,
    ccode,
):
    """The tangent at every point, pulled back and contracted with the basis (`plan`).

    `tangent_lines` form the entries `tangent` names, from the gradient `push_forward_lines`
    form where the material reads the state.
    """
    item = current_target().work_item_index()
    n_entries, pairs = len(plan.entries), axis_pairs(dim)
    lines = [
        *signature_lines(params),
        kernel_constant("NC", n_components, indent="  "),
        kernel_constant("ND", dim, indent="  "),
        kernel_constant("NQ1", "integer_root(NQ, %d)" % dim, indent="  "),
        kernel_constant("NO", n_entries, indent="  "),
        kernel_constant("NP", len(pairs), indent="  "),
    ]
    lines.extend(_STATE_AT_THE_POINTS[bool(tensor_product), bool(uses_current)](dim, n_components))
    lines.extend(work_item_lines(["  s_t pulled_back[%sNO * NP]${E};" % ("NQ * " if tensor_product else "")]))
    lines.append("  for (int q = 0; q < NQ; ++q) {")
    lines.extend("    %s" % line for line in weight_lines)
    lines.extend(quadrature_fields.point_base_lines(streams, "    "))
    lines.extend(_STATE_AT_A_POINT[bool(tensor_product), bool(uses_current)](dim, n_components, item))
    lines.extend(
        work_item_lines(
            ["    s_t (*const RSTR to)${E} = &pulled_back[%s];" % ("q * NO * NP" if tensor_product else "0"), "    ${LOOP}"]
        )
    )
    lines.append("      const ptrdiff_t goff = q * geometry_stride + %s;" % item)
    lines.extend(
        _pulled_back_tangent_lines(
            plan,
            dim,
            quadrature_fields.load_lines(streams, "      ", item),
            [_STATE_VALUE[bool(tensor_product)](k, dim, item) for k in range(n_components * dim) if uses_current],
            push_forward_lines,
            tangent_lines,
            tangent,
            adjugate,
            determinant,
            ccode,
            lambda index: "to[%d]%s" % (index, current_target().work_item_subscript()),
        )
    )
    lines.append("    }")
    lines.extend(_SIMPLEX_CONTRACTION[bool(tensor_product)](dim, pairs, item))
    lines.append("  }")
    lines.extend(_TENSOR_CONTRACTION[bool(tensor_product)](dim))
    lines.extend(["}", ""])
    return lines


def _pulled_back_tangent_lines(
    plan, dim, load_lines, state, push_forward_lines, tangent_lines, tangent, adjugate, determinant, ccode, target
):
    """One lane at one point: its geometry, the state's gradient, the tangent and that pulled back,
    into `target(index)`."""
    steps, outputs = pulled_back_tangent(plan, tangent, adjugate, dim)
    return [
        *("      const s_t %s = adj%d[goff];" % (adjugate(k // dim, k % dim), k) for k in range(dim * dim)),
        "      const s_t %s = det0[goff];" % determinant,
        "      const s_t idet = s_t(1) / %s;" % determinant,
        *load_lines,
        *("      const s_t gu_ref%d = %s;" % (k, value) for k, value in enumerate(state)),
        *(line for line in push_forward_lines if state),
        *tangent_lines,
        "      const s_t weight1 = qw * idet;",
        "      const s_t weight2 = s_t(2) * weight1;",
        *("      const s_t %s = %s;" % (symbol, ccode(expression)) for symbol, expression in steps),
        *(
            "      %s = weight%d * (%s);" % (target(index), factor, ccode(expression))
            for index, (factor, expression) in enumerate(outputs)
        ),
    ]


def constant_p1_diagonal_block_lines(
    plan,
    dim,
    signature_lines,
    params,
    streams,
    weight,
    state,
    gradients,
    push_forward_lines,
    tangent_lines,
    tangent,
    adjugate,
    determinant,
    ccode,
):
    """The same on a simplex whose basis has constant gradients, `gradients[node][axis]`: one point,
    no tables, and one loop over the lanes.  `state` are the values of the state's gradient."""
    item = current_target().work_item_index()
    pairs, n_entries = axis_pairs(dim), len(plan.entries)

    def contraction(node, entry):
        factors = [gradients[node][i] * gradients[node][j] for i, j in pairs]
        return sp.Add(
            *(factor * sp.Symbol("pulled_back%d" % (entry * len(pairs) + p)) for p, factor in enumerate(factors))
        )

    return [
        *signature_lines(params),
        "  const s_t qw = %s;" % ccode(weight),
        *quadrature_fields.point_base_lines(streams, "  ", quadrature_fields.SINGLE_POINT),
        *work_item_lines(["  ${LOOP}"]),
        "      const ptrdiff_t goff = %s;" % item,
        *_pulled_back_tangent_lines(
            plan,
            dim,
            quadrature_fields.load_lines(streams, "      ", item, quadrature_fields.SINGLE_POINT),
            state,
            push_forward_lines,
            tangent_lines,
            tangent,
            adjugate,
            determinant,
            ccode,
            lambda index: "const s_t pulled_back%d" % index,
        ),
        *(
            "      out_streams[%d][%s] += %s;" % (node * n_entries + entry, item, ccode(contraction(node, entry)))
            for node in range(len(gradients))
            for entry in range(n_entries)
        ),
        "  }",
        "}",
        "",
    ]


#: The gradient of the state in the reference element: at all the points at once on a
#: tensor product, a point at a time on a simplex.  By (tensor product, reads the state).
_STATE_AT_THE_POINTS = {
    (True, True): lambda dim, components: work_item_lines([
        "  s_t gu_ref_q[NC * NQ * ND]${E};",
        "  for (int c = 0; c < NC; ++c) {",
        "    %s%s(%sshape_1d, grad_1d, u_streams, c, reinterpret_cast<s_t *>(gu_ref_q + c * NQ * ND));"
        % (micro_kernel("tensor_gradient"), micro_kernel_template(dim, components), micro_kernel_count()),
        "  }",
    ]),
    (True, False): lambda dim, components: [],
    (False, True): lambda dim, components: [],
    (False, False): lambda dim, components: [],
}
_STATE_AT_A_POINT = {
    (True, True): lambda dim, components, item: [
        "    const int gu_at%d = ND * (%d * NQ + q) + %d;" % (k, k // dim, k % dim) for k in range(components * dim)
    ],
    (True, False): lambda dim, components, item: [],
    (False, False): lambda dim, components, item: [],
    (False, True): lambda dim, components, item: work_item_lines([
        "    s_t gu_ref_values[NC * ND]${E};",
        "    for (int k = 0; k < NC * ND; ++k) {",
        "      ${LOOP}",
        "        gu_ref_values[k]${L} = s_t(0);",
        "      }",
        "    }",
        "    for (int shape = 0; shape < NS; ++shape) {",
        "      const s_t gref[ND] = {%s};" % ", ".join("grad_ref_%s[q * NS + shape]" % "xyz"[d] for d in range(dim)),
        "      for (int c = 0; c < NC; ++c) {",
        "        const s_t *const RSTR u = u_streams[shape * NC + c];",
        "        for (int d = 0; d < ND; ++d) {",
        "          const int cd = c * ND + d;",
        "          ${LOOP}",
        "            gu_ref_values[cd]${L} += u[%s] * gref[d];" % item,
        "          }",
        "        }",
        "      }",
        "    }",
    ]),
}
_STATE_VALUE = {
    True: lambda k, dim, item: "gu_ref_q[gu_at%d]%s" % (k, current_target().work_item_subscript()),
    False: lambda k, dim, item: "gu_ref_values[%d]%s" % (k, current_target().work_item_subscript()),
}

_SIMPLEX_CONTRACTION = {
    True: lambda dim, pairs, item: [],
    False: lambda dim, pairs, item: work_item_lines([
        "    for (int shape = 0; shape < NS; ++shape) {",
        *("      const s_t gref%d = grad_ref_%s[q * NS + shape];" % (d, "xyz"[d]) for d in range(dim)),
        *("      const s_t w%d = gref%d * gref%d;" % (p, i, j) for p, (i, j) in enumerate(pairs)),
        "      for (int o = 0; o < NO; ++o) {",
        "        s_t *const RSTR out = out_streams[shape * NO + o];",
        *("        const int at%d = o * NP + %d;" % (p, p) for p in range(len(pairs))),
        "        ${LOOP}",
        "          out[%s] += %s;" % (item, " + ".join("w%d * pulled_back[at%d]${L}" % (p, p) for p in range(len(pairs)))),
        "        }",
        "      }",
        "    }",
    ]),
}
_TENSOR_CONTRACTION = {
    False: lambda dim: [],
    True: lambda dim: work_item_lines(
        ["  tensor_diagonal_%dd<s_t, NQ, NS${V}, NO>(${NA}shape_1d, grad_1d, pulled_back, out_streams);" % dim]
    ),
}


def _host_diagonal_lines(
    plan,
    traversal,
    walk_name,
    public_name,
    public_params,
    components,
    dim,
    n_nodes,
    n_qp,
    geometry_streams,
    geometry_parameter,
    material_parameters,
    streams,
    reference_lines,
    block_geometry_lines,
    block_call,
    shape_order,
    source_builder,
    _weights,
):
    """The walk over macro elements, its entry point where the element has a lattice, and the
    mesh's: the walk at level 1.

    `shape_order` is the place in the mesh's connectivity of each node of the block.
    """
    entries = tuple("%d" % index for index in range(len(plan.entries)))
    lines = macro_kernel_lines(
        traversal,
        walk_name,
        components,
        dim,
        n_nodes,
        n_qp,
        geometry_streams,
        geometry_parameter,
        material_parameters,
        reference_lines,
        block_geometry_lines,
        block_call,
        source_builder,
        block_outputs=entries,
        streams=streams,
        entry_points=traversal.macro_entries,
    )
    return lines + list(
        mesh_entry_point_lines(
            traversal,
            walk_name,
            public_name,
            (*public_params, *NODE_SHARING_PARAMETERS),
            shape_order,
            geometry_streams,
            material_parameters,
            streams,
            components,
            lambda scalar_type: [
                "%d" % len(entries),
                *("(%s *)values + %s" % (scalar_type, entry) for entry in entries),
                *NODE_SHARING_ARGUMENTS,
            ],
        )
    )


def _device_diagonal_lines(
    plan,
    traversal,
    walk_name,
    public_name,
    public_params,
    components,
    dim,
    n_nodes,
    n_qp,
    geometry_streams,
    geometry_parameter,
    material_parameters,
    streams,
    reference_lines,
    block_geometry_lines,
    block_call,
    shape_order,
    _source_builder,
    weights,
):
    entries = tuple("%d" % index for index in range(len(plan.entries)))
    return device_walk_lines(
        traversal,
        walk_name,
        public_name,
        public_params,
        components,
        dim,
        n_nodes,
        n_qp,
        geometry_streams,
        geometry_parameter,
        material_parameters,
        reference_lines,
        block_geometry_lines,
        block_call,
        shape_order,
        block_outputs=entries,
        streams=streams,
        weights=weights_lines(weights, geometry_streams),
        weight_entries=tuple(i * len(components) + j for i, j in plan.entries),
        mesh_outputs=lambda scalar_type: (
            "%d" % len(entries),
            *("(%s *)values + %s" % (scalar_type, entry) for entry in entries),
        ),
    )


_DIAGONAL_BY_DEVICE = {False: _host_diagonal_lines, True: _device_diagonal_lines}


def nodal_diagonal_mesh_lines(plan, traversal, *arguments):
    """The kernel of `plan` on one element, by the walk of the target."""
    return _DIAGONAL_BY_DEVICE[traversal.on_device](plan, traversal, *arguments)
