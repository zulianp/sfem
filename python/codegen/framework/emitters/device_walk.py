"""The device's walks over macro elements, as the runtime header their kernels include (`macro_walk.cuh`).

`plans/macro_traversal.py` decides which kernels exist and where one walk gives way to the next; what is here
is the walks themselves, the same for every material, and what a form gives them: its kernel, a structure that
reads the fields, calls the element's block and adds what comes out.
"""

import re

import sympy as sp

from codegen.framework.emitters.cprinter import _sfem_ccode, parameter_list_lines
from codegen.framework.emitters.device_points import add_modes_lines, by_point_lines, dual_modes_lines, modes_lines
from codegen.framework.emitters.kernel_prologue import kernel_constant
from codegen.framework.emitters.macro_traversal import macro_lattice_header_source
from codegen.framework.emitters.runtime_typed_abi import forwarding_entry_point_lines, runtime_typed_entry_point_lines
from codegen.framework.plans.conventions import ABI_ORDER_TAIL, NODE_ORDER_PARAMETER, abi_geometry_name
from codegen.framework.targets import current_target

#: What only the host's batches of elements need.
_HOST_ONLY = (
    r"// The n entries at `from`.*?\n}\n\n",
    r"//\n// BLOCK_BYTES is what.*?(?=\n\n)",
    r"  static constexpr int BLOCK_BYTES = \d+;\n",
    r"#\w+ omp simd\n",
)

#: The lattice's functions on a device: the host's source with a device's qualifiers.
_DEVICE_QUALIFIERS = (
    ("static SFEM_INLINE", "static __host__ __device__ __forceinline__"),
    ("  static constexpr Corner corner(", "  static __host__ __device__ constexpr Corner corner("),
    ("  static constexpr int x0(", "  static __host__ __device__ constexpr int x0("),
    ("  static constexpr int y0(", "  static __host__ __device__ constexpr int y0("),
    ("  static constexpr int edge(", "  static __host__ __device__ constexpr int edge("),
    ("  static constexpr int inverse(", "  static __host__ __device__ constexpr int inverse("),
    ("#ifndef SFEM_INLINE\n#define SFEM_INLINE inline\n#endif\n\n", ""),
)


def device_lattice_header_source():
    """`macro_lattice.cuh`: the lattice the host walks, for device code."""
    source = macro_lattice_header_source("item")
    for host, device in _DEVICE_QUALIFIERS:
        if host not in source:
            raise ValueError("the lattice's header has no '%s'" % host)
        source = source.replace(host, device)
    for pattern in _HOST_ONLY:
        source, found = re.subn(pattern, "", source, flags=re.DOTALL)
        if not found:
            raise ValueError("the lattice's header has no '%s'" % pattern)
    return source


def device_walk_header_source():
    """`macro_walk.cuh`: how a device's threads share out the macro elements of a mesh."""
    return _WALK



def _walk_parameters(plan, components, outputs, material_parameters, geometry_parameter):
    """The arguments of a macro-element kernel, as the host's (`macro_kernel_lines`)."""
    return [
        "const int level",
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR macro_elements",
        "const geom_t *const *const RSTR %s" % geometry_parameter,
        *("const s_t %s" % name for name in material_parameters),
        *(
            param
            for field, _slot in plan.fields
            for param in (
                "const ptrdiff_t %s_stride" % field,
                *("const s_t *const RSTR %s%s" % (field, component) for component in components),
            )
        ),
        *(
            param
            for _output in plan.nodal_outputs
            for param in (
                "const ptrdiff_t out_stride",
                *("s_t *const RSTR out%s" % component for component in outputs),
            )
        ),
        *(param for _output in plan.steps_outputs for param in ENERGY_PARAMETERS),
    ]


#: What an energy is asked and where it goes: `value` has room for `nelements` numbers of each step and
#: is the kernels' own, `sums` gets the energy of each.
ENERGY_SUMS_PARAMETER = "s_t *const RSTR sums"
ENERGY_PARAMETERS = (
    "const int nsteps",
    "const s_t *const RSTR steps",
    "s_t *const RSTR value",
    ENERGY_SUMS_PARAMETER,
)


def _pointer_streams(name, declared, n_nodes, n_numbers, entry):
    """`<name>[NS * n]`: where the block finds number `d` of its node `shape`."""
    return [
        "    %s *%s[%d];" % (declared, name, n_nodes * n_numbers),
        "#pragma unroll",
        "    for (int shape = 0; shape < NS; ++shape) {",
        "#pragma unroll",
        "      for (int d = 0; d < %d; ++d) %s[shape * %d + d] = %s;" % (n_numbers, name, n_numbers, entry),
        "    }",
    ]


def _node_block_lines(plan, n_components, dim, n_nodes, reference_lines, geometry_lines, call, n_outputs, _reference_prefix, _scale, _stored_fields):
    """A block that holds all its points: its streams are the nodes' numbers."""
    slots = _field_slots(plan, n_components, dim)
    lines = ["  %s" % line if line else line for line in reference_lines]
    for field, slot in slots:
        lines += _pointer_streams("b%s_streams" % field, "const s_t", n_nodes, n_components, "&in[shape][%s + d]" % slot)
    for _output in plan.nodal_outputs:
        lines += _pointer_streams("bout_streams", "s_t", n_nodes, n_outputs, "&out[shape][d]")
    for _geometry in plan.computed_geometry:
        lines += [
            "    s_t bcoordinate_data[NS * ND];",
            "#pragma unroll",
            "    for (int shape = 0; shape < NS; ++shape) {",
            "#pragma unroll",
            "      for (int d = 0; d < ND; ++d) bcoordinate_data[shape * ND + d] = in[shape][d];",
            "    }",
        ]
    return [*lines, *geometry_lines, call]


def _point_block_lines(plan, n_components, dim, n_nodes, _reference_lines, geometry_lines, call, n_outputs, reference_prefix, scale, stored_fields):
    """A block of one point at a time: its streams are the modes of the nodes' numbers."""
    slots = _field_slots(plan, n_components, dim)
    lines = []
    for field, slot in slots:
        lines += modes_lines("%s_modes" % field, n_components, slot)
        lines += _pointer_streams("b%s_streams" % field, "const s_t", n_nodes, n_components, "&%s_modes[shape * NC + d]" % field)
    for _geometry in plan.computed_geometry:
        lines += modes_lines("bcoordinate_data", dim, "0")
    for _output in plan.nodal_outputs:
        lines += dual_modes_lines("out_modes", n_outputs)
        lines += _pointer_streams("bout_streams", "s_t", n_nodes, n_outputs, "&out_modes[shape * NO + d]")
    lines += by_point_lines(reference_prefix, [*geometry_lines, call], stored_fields)
    for _output in plan.nodal_outputs:
        lines += add_modes_lines("out_modes", n_outputs, scale)
    return lines


#: What a block is told of the steps: the state alone is one of length zero; a quadratic's are the walk's.
_STEPS_ARGUMENTS = {
    False: ("ALONG ? nsteps : 1", "ALONG ? steps : at_the_state", "ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1"),
    True: ("ALONG ? 2 : 1", "at_the_state", "(ptrdiff_t)1"),
}

#: The kernel of an energy at the state alone is the one along a direction without that.
_ALONG = {False: "", True: ", bool ALONG = true"}

_BLOCK_LINES = {False: _node_block_lines, True: _point_block_lines}

#: What a block's modes are of the duals of the nodes' numbers: a derivative is four modes over 4, and a node's
#: own block (`TrilinearPoint::diagonal`) is the modes themselves.
_MODES_SCALE = {
    "gradient": "s_t(0.25)",
    "apply": "s_t(0.25)",
    "hessian_diag": "s_t(1)",
    "hessian_block_diag_sym": "s_t(1)",
    "objective_steps": "",
}


#: The mesh kernels' names of the tables they hand a block, by the geometry they are of.
_REFERENCE_PREFIX = {True: "affine_", False: "isoparametric_"}


def _field_slots(plan, n_components, dim):
    """Where the numbers of each field are among those read at a node, after the coordinates.  Of an energy at
    the state alone there is no direction to read: the block, which does not, is handed the state twice."""
    first = dim * len(plan.computed_geometry)
    slots = [(field, first + index * n_components) for index, (field, _slot) in enumerate(plan.fields)]
    return [
        (field, _SLOT[bool(plan.steps_outputs) and field in plan.optional_fields] % {"slot": slot, "state": first})
        for field, slot in slots
    ]


_SLOT = {False: "%(slot)d", True: "(ALONG ? %(slot)d : %(state)d)"}


def _element_body(
    plan,
    n_components,
    dim,
    n_nodes,
    geometry_streams,
    reference_lines,
    block_geometry_lines,
    block_call,
    n_outputs,
    reference_prefix,
    stored_fields,
):
    """One micro element: the block on what the walk has read, its geometry the shape's."""
    lines = []
    for _geometry in plan.cached_geometry:
        lines += [
            "    s_t of_other[NG][1];",
            "    const auto &of_shape = Lattice::geometry(shape_of, reinterpret_cast<const s_t(&)[NG][1]>(g), of_other);",
            *("    const s_t *const b%s = of_shape[%d];" % (stream, k) for k, stream in enumerate(geometry_streams)),
        ]
    geometry_lines = [
        line
        for _geometry in plan.computed_geometry
        for line in (
            *("    s_t badj%d[NQ];" % component for component in range(dim * dim)),
            "    s_t bdet0[NQ];",
            *(line[4:] if line.startswith("        ") else line for line in block_geometry_lines),
        )
    ]
    outputs = [
        *("b%s_streams" % field for field, _slot in plan.fields),
        *("bout_streams" for _output in plan.nodal_outputs),
        *(
            argument
            for _output in plan.steps_outputs
            for argument in (*_STEPS_ARGUMENTS[plan.energy_numbers > 0], "to")
        ),
    ]
    lines += ["    const s_t at_the_state[2] = {s_t(0), s_t(0)};" for _output in plan.steps_outputs]
    return lines + _BLOCK_LINES[plan.by_points](
        plan,
        n_components,
        dim,
        n_nodes,
        reference_lines,
        geometry_lines,
        "    %s" % block_call(outputs),
        n_outputs,
        reference_prefix,
        _MODES_SCALE[plan.form_name],
        stored_fields,
    )


def closed_form_lines(program, geometry_streams, number):
    """The lines that leave the outputs of a program in ``w``: `number` spells its ``a``, the geometry is ``g``."""
    bound = {
        **{sp.Symbol("a%d" % k): sp.Symbol(number % k) for k in range(9)},
        **{sp.Symbol(stream): sp.Symbol("g[%d]" % k) for k, stream in enumerate(geometry_streams)},
    }
    return [
        *(
            "    const s_t %s = %s;" % (symbol, _sfem_ccode(sp.sympify(expression).xreplace(bound)))
            for symbol, expression in program.steps
        ),
        *(
            "    w[%d] = %s;" % (index, _sfem_ccode(sp.sympify(expression).xreplace(bound)))
            for index, expression in enumerate(program.outputs)
        ),
    ]


_CPP_BOOL = {True: "true", False: "false"}

#: The signature of a micro element, by whether the form leaves energies.
_ELEMENT_SIGNATURE = {
    False: "  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, "
    "const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {",
    True: "  __device__ __forceinline__ void energies(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, "
    "const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const to) const {",
}


def _kernel_structure_lines(
    plan, name, components, dim, n_nodes, n_qp, n_geometry, material_parameters, streams, body, n_outputs, shape_order, weights,
    weight_entries,
):
    """The structure a walk is handed (`macro_walk.cuh` says what it asks of it)."""
    n_components = len(components)
    n_read = len(plan.fields) * n_components + len(plan.computed_geometry) * dim
    is_energy = bool(plan.steps_outputs)

    def of_the_fields(number):
        """A number of the kernel's, by how many it reads per node: an energy at the state alone reads fewer."""
        return "ALONG ? %d : %d" % (number(n_read), number(n_read - n_components)) if is_energy else "%d" % number(n_read)

    return [
        "",
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename Lattice, typename s_t%s>" % _ALONG[is_energy],
        "struct %s {" % name,
        "  using scalar = s_t;",
        "  using lattice = Lattice;",
        kernel_constant("NC", n_components, indent="  "),
        kernel_constant("ND", dim, indent="  "),
        kernel_constant("NQ", n_qp, indent="  "),
        # The walk reads these, whether the structure does or not: no `kernel_constant`, dropped where unread.
        "  static constexpr int NS = %d;" % n_nodes,
        "  static constexpr int NI = %s;" % of_the_fields(lambda n: n),
        "  static constexpr int NO = %d;" % (0 if is_energy else n_outputs),
        *("  static constexpr int NE = ALONG ? %d : 1;" % plan.energy_numbers for _output in plan.steps_outputs),
        "  static constexpr int NG = %d;" % n_geometry,
        "  static constexpr int SINGLE_LEVEL = %s;"
        % of_the_fields(lambda n: plan.single_level(n, 0 if is_energy else n_outputs)),
        "  static constexpr int NW = %d;" % sum(n_weight for n_weight, _lines in weights),
        "  static constexpr bool UNIFORM = %s;" % _CPP_BOOL[plan.is_uniform],
        "  static constexpr bool BY_CELLS = %s;" % _CPP_BOOL[plan.by_points],
        "  static constexpr bool FIXED_LEVELS = %s;" % _CPP_BOOL[plan.fixed_levels],
        "",
        "  ptrdiff_t nelements;",
        "  idx_t *const *elements;",
        *("  const geom_t *geometries[NG];" for _geometry in plan.cached_geometry),
        *("  const geom_t *const *points;" for _geometry in plan.computed_geometry),
        *("  s_t %s;" % parameter for parameter in material_parameters),
        *("  const s_t *%s;" % stream.name for stream in streams),
        *(
            line
            for field, _slot in plan.fields
            for line in ("  ptrdiff_t %s_stride;" % field, "  const s_t *%s[NC];" % field)
        ),
        *(line for _output in plan.nodal_outputs for line in ("  ptrdiff_t out_stride;", "  s_t *out_components[NO];")),
        *(
            line
            for _output in plan.steps_outputs
            for line in ("  int nsteps;", "  const s_t *steps;", "  s_t *value;", "  s_t *sums;")
        ),
        "",
        "  // The place of a micro element's node k in the connectivity of a mesh of elements.",
        "  int place[NS] = {%s};" % ", ".join("%d" % s for s in shape_order),
        "",
        "  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {",
        *(
            line
            for _geometry in plan.cached_geometry
            for line in ("#pragma unroll", "    for (int k = 0; k < NG; ++k) g[k] = s_t(geometries[k][e]);")
        ),
        "  }",
        "",
        "  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {",
        *(
            line
            for _geometry in plan.computed_geometry
            for line in ("#pragma unroll", "    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);")
        ),
        *(
            line
            for field, slot in _field_slots(plan, n_components, dim)
            for line in (
                *("    if constexpr (ALONG) {" for _optional in range(is_energy and field in plan.optional_fields)),
                "#pragma unroll",
                "    for (int d = 0; d < NC; ++d) in[%s + d] = %s[d][node * %s_stride];" % (slot, field, field),
                *("    }" for _optional in range(is_energy and field in plan.optional_fields)),
            )
        ),
        "  }",
        "",
        "  template <int S>",
        _ELEMENT_SIGNATURE[is_energy],
        *body,
        "  }",
        *(
            line
            for n_weight, lines in weights
            for line in (
                *(
                    line
                    for _uniform in range(plan.is_uniform)
                    for line in (
                        "",
                        "  static __host__ __device__ constexpr int entry(const int c) {",
                        "    constexpr int at[NO] = {%s};" % ", ".join("%d" % (c * (n_weight > 1)) for c in weight_entries),
                        "    return at[c];",
                        "  }",
                    )
                ),
                "",
                "  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, "
                "s_t (&w)[%d]) const {" % n_weight,
                *lines,
                "  }",
            )
        ),
        *(
            line
            for _output in plan.nodal_outputs
            for line in (
                "",
                "  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {",
                "    s_t *const to = out_components[c] + node * out_stride;",
                "    atomicAdd(to, x);",
                "  }",
            )
        ),
        "};",
        "",
        "}  // namespace codegen",
        "}  // namespace sfem",
        "",
    ]


def _launch_lines(plan, name, lattice, public_name, components, outputs, material_parameters, streams, geometries, connectivity, level):
    """The lines of an entry point for one scalar: the kernel filled in, and its walk.  `outputs` gives where the
    numbers of a node go: their stride, then the address of each."""

    def of_a_kernel(scalar_type, along):
        out_stride, *addresses = outputs(scalar_type)
        return [
            "  sfem::codegen::%s<sfem::codegen::%s, %s%s> kernel{};" % (name, lattice, scalar_type, along),
            "  kernel.nelements = nelements;",
            "  kernel.elements = %s;" % connectivity,
            *("  %s" % line for line in geometries),
            *("  kernel.%s = %s;" % (parameter, parameter) for parameter in material_parameters),
            *("  kernel.%s = (const %s *)%s;" % (stream.name, scalar_type, stream.name) for stream in streams),
            *(
                line
                for field, _slot in plan.fields
                for line in (
                    "  kernel.%s_stride = %s_stride;" % (field, field),
                    *(
                        "  kernel.%s[%d] = (const %s *)%s%s;" % (field, d, scalar_type, field, component)
                        for d, component in enumerate(components)
                    ),
                )
            ),
            *(
                line
                for _output in plan.nodal_outputs
                for line in (
                    "  kernel.out_stride = %s;" % out_stride,
                    *("  kernel.out_components[%d] = %s;" % entry for entry in enumerate(addresses)),
                )
            ),
            *(
                line
                for _output in plan.steps_outputs
                for line in (
                    "  kernel.nsteps = nsteps;",
                    "  kernel.steps = (const %s *)steps;" % scalar_type,
                    "  kernel.value = (%s *)value;" % scalar_type,
                    "  kernel.sums = (%s *)sums;" % scalar_type,
                )
            ),
            "  sfem::codegen::walk(kernel, nelements, %s, (cudaStream_t)stream);" % level,
            '  return sfem::codegen::launch_status("%s");' % public_name,
        ]

    def lines(scalar_type, _arguments):
        return [
            *(
                line
                for _output in plan.steps_outputs
                for line in (
                    "  if (!steps) {  // the state alone",
                    *("  %s" % line for line in of_a_kernel(scalar_type, ", false")),
                    "  }",
                )
            ),
            *of_a_kernel(scalar_type, ""),
        ]

    return lines


def weights_lines(weights, geometry_streams):
    """The weights of a matrix's rows, as `device_walk_lines` prints them."""
    return tuple((len(weight.outputs), closed_form_lines(weight, geometry_streams, "s_t(integers[%d])")) for weight in weights)


def device_walk_lines(
    plan,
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
    block_outputs=(),
    streams=(),
    weights=(),
    weight_entries=(),
    mesh_outputs=None,
    launch_ahead=lambda scalar_type, order: (),
):
    """The kernel of one form on one element, and its entry points: that of macro elements where the element
    has a lattice, and that of a mesh of elements where the plan has no other for it.

    `weights` is what the rows of its matrix are formed with, where it has them: how many numbers a weight has,
    and the lines that give it (`weight` in `macro_walk.cuh`); `weight_entries` which of them the numbers of a
    node are, for a kernel that adds the matrix's diagonal.  `mesh_outputs` names where the numbers of a node
    go in a mesh's entry point, by the scalar: their stride, then the address of each.  `launch_ahead` gives the
    lines a mesh's entry point starts with, by the scalar and its name for the order of the nodes: the launch of
    another kernel, which returns where that one takes the mesh.
    """
    outputs = tuple(block_outputs) or tuple(components)

    def of_the_arguments(scalar_type):
        return ("out_stride", *("(%s *)out%s" % (scalar_type, component) for component in outputs))

    n_geometry = len(geometry_streams) * len(plan.cached_geometry)
    structure = "%s_kernel" % walk_name
    body = _element_body(
        plan, len(components), dim, n_nodes, geometry_streams, reference_lines, block_geometry_lines, block_call, len(outputs),
        _REFERENCE_PREFIX[plan.affine], streams,
    )
    lines = _kernel_structure_lines(
        plan, structure, components, dim, n_nodes, n_qp, n_geometry, material_parameters, streams, body, len(outputs), shape_order,
        tuple(weights) * bool(plan.macro_entries), weight_entries or tuple(range(len(outputs))),
    )
    for _macro in plan.macro_entries:
        lines += runtime_typed_entry_point_lines(
            walk_name,
            _walk_parameters(plan, components, outputs, material_parameters, geometry_parameter),
            _launch_lines(
                plan,
                structure,
                plan.lattice,
                walk_name,
                components,
                of_the_arguments,
                material_parameters,
                (),
                [
                    *("kernel.geometries[%d] = %s[%d];" % (k, geometry_parameter, k) for k in range(n_geometry)),
                    *("kernel.points = points;" for _geometry in plan.computed_geometry),
                ],
                "macro_elements",
                "level",
            ),
            discards=("nnodes",),
        )
    for _mesh in plan.mesh_entries:
        order = (NODE_ORDER_PARAMETER,) * plan.takes_order
        walk_lines = _launch_lines(
            plan,
            structure,
            "OneElement<%d>" % n_nodes,
            public_name,
            components,
            mesh_outputs or of_the_arguments,
            material_parameters,
            streams,
            [
                *(
                    "kernel.geometries[%d] = %s;" % (k, abi_geometry_name(stream))
                    for _geometry in plan.cached_geometry
                    for k, stream in enumerate(geometry_streams)
                ),
                *("kernel.points = points;" for _geometry in plan.computed_geometry),
                *("for (int k = 0; order && k < %d; ++k) kernel.place[k] = order[k];" % n_nodes for _order in order),
            ],
            "elements",
            "1",
        )
        lines += runtime_typed_entry_point_lines(
            public_name + ABI_ORDER_TAIL * plan.takes_order,
            (*public_params, *order),
            lambda scalar_type, arguments: [
                *launch_ahead(scalar_type, plan.node_order),
                *walk_lines(scalar_type, arguments),
            ],
            parameter_lines=parameter_list_lines,
            discards=("nnodes",),
        )
        for _order in order:
            lines += forwarding_entry_point_lines(
                public_name, public_name + ABI_ORDER_TAIL, public_params, ("nullptr",), parameter_list_lines
            )
    return lines


_WALK = """#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

#include "macro_lattice.cuh"

namespace sfem {
namespace codegen {

// The walks of a device over the macro elements of a mesh.  A kernel K gives them its element:
//
//   K::scalar, K::lattice, K::NS   the numbers it computes in, its lattice, the nodes of a micro element;
//   K::NI, K::NO, K::NG            how many numbers it reads and adds per node, and keeps per macro element;
//   K::SINGLE_LEVEL                up to which level a macro element is a thread's own;
//   elements                       the nodes of the macro elements, [node of the lattice][element];
//   geometry(e, g)                 what it keeps of macro element e;
//   read(node, in)                 what it reads at a node;
//   element(shape, e, g, in, out)  a micro element of e: in[k] and out[k] belong to its node k, and it adds
//                                  to out;
//   add(node, c, x)                adds x to number c of a node, atomically: faster than a load and a store even
//                                  where no other thread has the node (GH200, up to twice).
//
// or, for a kernel that leaves an energy per step instead, NO = 0 and
//
//   nsteps, steps, value, sums     the steps, room for nelements numbers of each, and where their sums go; no
//                                  steps, one energy at the state alone, whose kernel reads no direction;
//   NE                             how many numbers a thread adds up: 1 at the state alone, the 3 coefficients of
//                                  an energy quadratic in the step, or 0, an energy per step, however many;
//   energies(shape, e, g, in, to)  a micro element's, added to to[k], or with NE = 0 to to[s * blockDim.x].
//
//   K::UNIFORM                     whether the micro elements of a shape all add the same: they read no field;
//   K::NW, weight(g, a, w)         for a linear kernel on tetrahedra, the numbers of an entry of its matrix, and
//                                  that entry from the integers of `TetrahedronRows`; NW = 0 for the others;
//   entry(c)                       which of them number c of a UNIFORM kernel's node is.
//
// The threads of a block add up their energies in shared memory, and the blocks' are added up in their order:
// the same sums every time.
//
// One thread's own macro element is the fastest while its nodes fit the registers.  From there on a block
// takes whole macro elements, a thread per column of cells, and marches through the planes of nodes, of which
// it holds two: a node is read once per macro element, and written once.  Where two planes are more than a
// block may hold, a thread takes a cell at a time, as if the micro elements were a mesh.
//
// The rows of a macro tetrahedron's matrix are a stencil of 15 nodes, and few of their weights differ: where the
// kernel gives them, a block forms them once per macro element and a thread takes a node at a time.  Where the
// micro elements all add the same, so does every node of a class, by which sides of the macro element it is on.

struct WalkSize {
  static constexpr int THREADS = 128;        // of a block, about: whole macro elements up to it
  static constexpr int CELLS = 256;          // threads of a block that take a cell each, at most
  static constexpr int NODES = 16384;        // of a block that takes them one by one, about
  static constexpr int BLOCKS = 1024;        // at least, where the mesh is not too small: a device's worth
  static constexpr int PLAIN_SHARED = 48 * 1024;  // bytes a block may have without asking

  static __host__ __device__ constexpr int whole_warps(const int threads) { return 32 * ((threads + 31) / 32); }

  // The macro elements of a block whose threads take a cell each.
  static __host__ __device__ constexpr int whole_elements(const int n_cells) {
    return n_cells < CELLS ? CELLS / n_cells : 1;
  }
};

// The columns of a lattice's cells: a plane of nodes z is numbered as the plane z = 0.
template <class Lattice>
struct Columns;

template <class Lattice>
constexpr int n_columns(const int level) {
  return Lattice::N_SHAPES == 1 ? (level + 1) * (level + 1) : (level + 1) * (level + 2) / 2;
}

template <class Lattice>
struct has_columns : std::integral_constant<bool, (Lattice::N_NEIGHBORS > Lattice::NS)> {};

template <>
struct Columns<MacroHexahedron> {
  static constexpr int N_SHAPES = 1;

  static __host__ __device__ __forceinline__ int size(const int level) { return (level + 1) * (level + 1); }
  static __host__ __device__ __forceinline__ int n_nodes(const int level) { return size(level) * (level + 1); }

  static __device__ __forceinline__ void at(const int level, const int column, int &i, int &j) {
    j = column / (level + 1);
    i = column - j * (level + 1);
  }

  static __device__ __forceinline__ void position(const int level, const int node, int &i, int &j, int &z) {
    z = node / size(level);
    at(level, node - z * size(level), i, j);
  }

  // The classes of the nodes: along each axis at the start, inside or at the end.
  static constexpr int N_CLASSES = 27;

  static __device__ __forceinline__ int class_of(const int level, const int i, const int j, const int z) {
    const auto along = [&](const int x) { return x == 0 ? 0 : (x < level ? 1 : 2); };
    return along(i) + 3 * (along(j) + 3 * along(z));
  }

  // Whether a node of a class is node k of a micro element of the shape.
  static __device__ __forceinline__ bool has_element(const int, const int k, const int of_class) {
    const auto has = [](const int along, const int end) { return along != (end ? 0 : 2); };
    return has(of_class % 3, k & 1) && has(of_class / 3 % 3, (k >> 1) & 1) && has(of_class / 9, k >> 2);
  }

  // From a column to that of corner s of its cells' bottom, x + 2 y.
  static __device__ __forceinline__ int corner(const int level, const int, const int s) {
    return (s & 1) + (s >> 1) * (level + 1);
  }

  static __device__ __forceinline__ bool has_cells(const int level, const int i, const int j) { return i < level && j < level; }
  static __device__ __forceinline__ bool has_node(const int, const int, const int, const int) { return true; }

  static __device__ __forceinline__ int node(const int level, const int i, const int j, const int z) {
    return (z * (level + 1) + j) * (level + 1) + i;
  }

  // Whether shape S has a micro element in the cell of (i, j, z).
  template <int S>
  static __device__ __forceinline__ bool has_shape(const int level, const int i, const int j, const int z) {
    return i < level && j < level && z < level;
  }

  // The corner x + 2 y + 4 z of a cell that is node k of shape S.
  static __host__ __device__ constexpr int cell_corner(const int, const int k) { return k; }
};

template <>
struct Columns<MacroTetrahedron> {
  static constexpr int N_SHAPES = MacroTetrahedron::N_SHAPES;

  static __host__ __device__ __forceinline__ int size(const int level) { return (level + 1) * (level + 2) / 2; }
  static __host__ __device__ __forceinline__ int n_nodes(const int level) { return MacroTetrahedron::n_nodes(level); }

  static __device__ __forceinline__ void at(const int level, const int column, int &i, int &j) {
    i = column;
    for (j = 0; i > level - j; ++j) i -= level + 1 - j;
  }

  static __device__ __forceinline__ void position(const int level, const int node, int &i, int &j, int &z) {
    int in_plane = node;
    for (z = 0; in_plane >= size(level - z); ++z) in_plane -= size(level - z);
    at(level - z, in_plane, i, j);
  }

  // The classes of the nodes, a bit for each side: x = 0, y = 0, z = 0 and x + y + z = level.
  static constexpr int N_CLASSES = 16;

  static __device__ __forceinline__ int class_of(const int level, const int i, const int j, const int z) {
    return (i == 0) | (j == 0) << 1 | (z == 0) << 2 | (i + j + z == level) << 3;
  }

  // Whether a node of a class is node k of a micro element of the shape: its others are not beyond a side.
  static __host__ __device__ constexpr bool has_element(const int shape, const int k, const int of_class) {
    const MacroTetrahedron::Corner here = MacroTetrahedron::corner(shape, k);
    bool has = true;
    for (int b = 0; b < 4; ++b) {
      const MacroTetrahedron::Corner c = MacroTetrahedron::corner(shape, b);
      const int x = c.x - here.x, y = c.y - here.y, z = c.z - here.z;
      has = has && !((of_class & 1) && x < 0) && !((of_class & 2) && y < 0) && !((of_class & 4) && z < 0) &&
            !((of_class & 8) && x + y + z > 0);
    }
    return has;
  }

  static __device__ __forceinline__ int corner(const int level, const int j, const int s) {
    return (s & 1) + (s >> 1) * (level + 1 - j);
  }

  static __device__ __forceinline__ bool has_cells(const int level, const int i, const int j) { return i + j < level; }

  static __device__ __forceinline__ bool has_node(const int level, const int i, const int j, const int z) {
    return i + j + z <= level;
  }

  static __device__ __forceinline__ int node(const int level, const int i, const int j, const int z) {
    return MacroTetrahedron::node(level, i, j, z);
  }

  static __host__ __device__ constexpr int cell_corner(const int shape, const int k) {
    const MacroTetrahedron::Corner c = MacroTetrahedron::corner(shape, k);
    return c.x + MacroTetrahedron::x0(shape) + 2 * (c.y + MacroTetrahedron::y0(shape)) + 4 * c.z;
  }

  // The most planes x + y + z = const a shape reaches from its cell's origin.
  static __host__ __device__ constexpr int reach(const int shape) {
    int m = 0;
    for (int k = 0; k < 4; ++k) {
      const int c = cell_corner(shape, k);
      const int n = (c & 1) + ((c >> 1) & 1) + (c >> 2);
      m = n > m ? n : m;
    }
    return m;
  }

  template <int S>
  static __device__ __forceinline__ bool has_shape(const int level, const int i, const int j, const int z) {
    constexpr int n = reach(S);
    return i + j + z + n <= level;
  }
};

// The micro elements of one cell, whose corner c has in[c] and adds to out[c].
template <class K, int S = 0>
__device__ __forceinline__ void cell_elements(const K &kernel,
                                              const ptrdiff_t e,
                                              const int level,
                                              const int i,
                                              const int j,
                                              const int z,
                                              const typename K::scalar (&g)[K::NG + 1],
                                              const typename K::scalar *const (&in)[8],
                                              typename K::scalar *const (&out)[8]) {
  using C = Columns<typename K::lattice>;
  using s_t = typename K::scalar;
  if (C::template has_shape<S>(level, i, j, z)) {
    const s_t *from[K::NS];
    s_t *to[K::NS];
#pragma unroll
    for (int k = 0; k < K::NS; ++k) {
      constexpr int shape = S;
      from[k] = in[C::cell_corner(shape, k)];
      to[k] = out[C::cell_corner(shape, k)];
    }
    if constexpr (K::NO > 0) {
      kernel.element(std::integral_constant<int, S>{}, e, g, from, to);
    } else {
      kernel.energies(std::integral_constant<int, S>{}, e, g, from, out[0]);
    }
  }
  if constexpr (S + 1 < C::N_SHAPES) cell_elements<K, S + 1>(kernel, e, level, i, j, z, g, in, out);
}

// Adds a node's numbers, where the kernel has some.
template <class K>
__device__ __forceinline__ void add_to_node(const K &kernel, const idx_t node, const typename K::scalar (&x)[K::NO + 1]) {
  if constexpr (K::NO > 0) {
#pragma unroll
    for (int c = 0; c < K::NO; ++c) kernel.add(node, c, x[c]);
  }
}

// The sums of the block's threads' numbers per step, each thread's in sums[s * n + thread]: into sums[s * n].
template <typename s_t>
__device__ __forceinline__ void sum_over_block(s_t *const sums, const int n, const int nsteps) {
  for (int m = n; m > 1;) {
    const int half = (m + 1) / 2;
    if ((int)threadIdx.x + half < m) {
      for (int s = 0; s < nsteps; ++s) sums[s * n + threadIdx.x] += sums[s * n + threadIdx.x + half];
    }
    __syncthreads();
    m = half;
  }
}

// How many numbers a thread has in shared memory of the energies.
template <class K>
__host__ __device__ constexpr int n_energy_sums(const int nsteps) {
  if constexpr (K::NO > 0) {
    return 0;
  } else {
    return K::NE > 0 ? K::NE : nsteps;
  }
}

// Additions a warp makes together, atomic ones.  The N numbers of a place are next to each other in memory, and
// a warp whose threads each add the first number of a place, then the second, touches the lines of all its places
// every time.  The threads hand their numbers over instead, and add all of the warp's in the order of the places.
template <typename s_t, int N, typename place_t = idx_t>
struct WarpScatter {
  s_t *const numbers;     // [threads][N]
  place_t *const places;  // [threads]

  // In numbers of s_t.
  static __host__ __device__ constexpr int per_thread() {
    return N > 1 ? N + (int)((sizeof(place_t) + sizeof(s_t) - 1) / sizeof(s_t)) : 0;
  }

  __device__ __forceinline__ explicit WarpScatter(s_t *const shared)
      : numbers(shared), places(reinterpret_cast<place_t *>(shared + N * blockDim.x)) {}

  // `to.add(place, c, x)` adds one number.  Every thread of the warp calls it; `place` is negative where one has none.
  template <class To>
  __device__ __forceinline__ void add(const To &to, const place_t place, const s_t *const x) const {
    if constexpr (N > 1) {
      const int of_warp = threadIdx.x & 31, warp = threadIdx.x - of_warp;
#pragma unroll
      for (int c = 0; c < N; ++c) numbers[threadIdx.x * N + c] = x[c];
      places[threadIdx.x] = place;
      __syncwarp();
#pragma unroll
      for (int k = 0; k < N; ++k) {
        const int number = k * 32 + of_warp, from = number / N;
        if (places[warp + from] >= 0) to.add(places[warp + from], number - N * from, numbers[warp * N + number]);
      }
      __syncwarp();
    } else if constexpr (N > 0) {
      if (place >= 0) to.add(place, 0, x[0]);
    }
  }
};

template <class K>
using NodeScatter = WarpScatter<typename K::scalar, K::NO>;

// The energies a thread adds up: its own few numbers, or in shared memory, one per step.
template <class K>
struct EnergySums {
  using s_t = typename K::scalar;
  s_t *const sums;  // [n_energy_sums][threads]
  s_t own[4];

  __device__ __forceinline__ EnergySums(const K &kernel, s_t *const shared) : sums(shared), own() {
    if constexpr (n_energy_sums<K>(0) == 0 && K::NO == 0) {
      for (int s = 0; s < kernel.nsteps; ++s) sums[s * blockDim.x + threadIdx.x] = s_t(0);
    }
  }

  // Where a micro element adds its own.
  __device__ __forceinline__ s_t *to() { return n_energy_sums<K>(0) > 0 ? own : sums + threadIdx.x; }

  __device__ __forceinline__ void leave(const K &kernel) {
    if constexpr (K::NO == 0) {
      const int n = blockDim.x, n_sums = n_energy_sums<K>(kernel.nsteps);
      if constexpr (K::NE > 0) {
#pragma unroll
        for (int k = 0; k < K::NE; ++k) sums[k * n + threadIdx.x] = own[k];
      }
      __syncthreads();
      sum_over_block(sums, n, n_sums);
      for (int s = threadIdx.x; s < kernel.nsteps; s += n) {
        s_t energy = sums[K::NE > 0 ? 0 : s * n];
        if constexpr (K::NE == 3) energy += kernel.steps[s] * (sums[n] + kernel.steps[s] * sums[2 * n]);
        kernel.value[(ptrdiff_t)s * gridDim.x + blockIdx.x] = energy;
      }
    }
  }
};

// Adds what a thread has for N nodes: in the nodes' order with its warp, or on its own.  Every thread of the
// warp calls it; a node is negative where there is nothing to add.
template <class K, bool ORDERED, int N>
__device__ __forceinline__ void add_to_nodes(const K &kernel, void *const shared, const idx_t (&nodes)[N],
                                             const typename K::scalar (&x)[N][K::NO + 1]) {
  if constexpr (ORDERED) {
    const NodeScatter<K> scatter(reinterpret_cast<typename K::scalar *>(shared));
#pragma unroll
    for (int k = 0; k < N; ++k) scatter.add(kernel, nodes[k], x[k]);
  } else {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      if (nodes[k] >= 0) add_to_node(kernel, nodes[k], x[k]);
    }
  }
}

// A thread per macro element.
template <class K, int LEVEL, bool ORDERED>
__global__ void single_kernel(const K kernel, const ptrdiff_t nelements) {
  using s_t = typename K::scalar;
  using C = Columns<typename K::lattice>;
  static constexpr int NN = std::is_same<typename K::lattice, MacroHexahedron>::value
                                ? (LEVEL + 1) * (LEVEL + 1) * (LEVEL + 1)
                                : (LEVEL + 1) * (LEVEL + 2) * (LEVEL + 3) / 6;
  extern __shared__ __align__(8) char shared[];
  EnergySums<K> sums(kernel, reinterpret_cast<s_t *>(shared));
  const ptrdiff_t e = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
  s_t out[NN][K::NO + 1];
  idx_t nodes[NN];
#pragma unroll
  for (int k = 0; k < NN; ++k) nodes[k] = (idx_t)-1;
  if (e < nelements) {
    s_t g[K::NG + 1], in[NN][K::NI + 1];
    kernel.geometry(e, g);
#pragma unroll
    for (int k = 0; k < NN; ++k) {
      nodes[k] = kernel.elements[k][e];
      kernel.read(nodes[k], in[k]);
#pragma unroll
      for (int c = 0; c < K::NO; ++c) out[k][c] = s_t(0);
    }
#pragma unroll
    for (int z = 0; z < LEVEL; ++z) {
#pragma unroll
      for (int j = 0; j < LEVEL; ++j) {
#pragma unroll
        for (int i = 0; i < LEVEL; ++i) {
          const s_t *from[8];
          s_t *to[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int x = i + (c & 1), y = j + ((c >> 1) & 1), h = z + (c >> 2);
            const int k = C::has_node(LEVEL, x, y, h) ? C::node(LEVEL, x, y, h) : 0;
            from[c] = in[k];
            to[c] = K::NO > 0 ? out[k] : sums.to();
          }
          cell_elements(kernel, e, LEVEL, i, j, z, g, from, to);
        }
      }
    }
  }
  add_to_nodes<K, ORDERED>(kernel, shared, nodes, out);
  sums.leave(kernel);
}

// A block of macro elements, a thread per column.  LEVEL, BLOCK: 0 where they are arguments.
template <class K, int LEVEL, int BLOCK, bool ORDERED>
__global__ void march_kernel(const K kernel, const ptrdiff_t nelements, const int level_, const int block_) {
  using s_t = typename K::scalar;
  using C = Columns<typename K::lattice>;
  static constexpr int NI = K::NI, NO = K::NO;
  const int level = LEVEL ? LEVEL : level_, block = LEVEL ? BLOCK : block_;
  const int size = C::size(level), n = WalkSize::whole_warps(block * size);
  extern __shared__ __align__(8) char shared[];
  s_t *const planes = reinterpret_cast<s_t *>(shared);  // [2][NI][n]
  s_t *const added = planes + 2 * NI * n;               // [2][4][NO][n], or the energies
  const NodeScatter<K> warp(added + 8 * NO * n);
  const int t = threadIdx.x, b = t / size;
  int i, j;
  C::at(level, t - b * size, i, j);
  const ptrdiff_t e = (ptrdiff_t)blockIdx.x * block + b;
  const bool on = b < block && e < nelements, cells = on && C::has_cells(level, i, j);
  int corner[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) corner[s] = C::corner(level, j, s);
  // Whether corner s of a neighbouring cell's bottom is this node.
  const bool under[4] = {C::has_cells(level, i, j),
                         i > 0 && C::has_cells(level, i - 1, j),
                         j > 0 && C::has_cells(level, i, j - 1),
                         i > 0 && j > 0 && C::has_cells(level, i - 1, j - 1)};
  // Whether that corner of this column's own cells exists: the last cells of a tetrahedron's rows lack one.
  const bool has_last = C::has_cells(level, i, j) && C::has_node(level, i + 1, j + 1, 0);

  const auto gather = [&](const int z) {
    idx_t node = 0;
    if (on && C::has_node(level, i, j, z)) {
      node = kernel.elements[C::node(level, i, j, z)][e];
      s_t v[NI + 1];
      kernel.read(node, v);
#pragma unroll
      for (int c = 0; c < NI; ++c) planes[((z & 1) * NI + c) * n + t] = v[c];
    }
    return node;
  };
  const auto scatter = [&](const int z, const idx_t node) {
    const bool has_node = on && C::has_node(level, i, j, z);
    if (!ORDERED && !has_node) return;
    s_t x[NO + 1];
#pragma unroll
    for (int c = 0; c < NO; ++c) {
      x[c] = 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (under[s]) x[c] += added[(((z & 1) * 4 + s) * NO + c) * n + t];
      }
    }
    if constexpr (ORDERED) {
      warp.add(kernel, has_node ? node : (idx_t)-1, x);
    } else {
      add_to_node(kernel, node, x);
    }
  };
  const auto hand_over = [&](const int z, const s_t(&v)[8][NO + 1], const int from) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      if (s == 3 && !has_last) continue;
#pragma unroll
      for (int c = 0; c < NO; ++c) added[(((z & 1) * 4 + s) * NO + c) * n + t + corner[s]] = v[from + s][c];
    }
  };
  const auto take = [&](const int z, s_t(&v)[8][NI + 1], const int to) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      if (s == 3 && !has_last) continue;
#pragma unroll
      for (int c = 0; c < NI; ++c) v[to + s][c] = planes[((z & 1) * NI + c) * n + t + corner[s]];
    }
  };

  EnergySums<K> sums(kernel, added);
  s_t g[K::NG + 1], in[8][NI + 1], out[8][NO + 1];
  const s_t *from[8];
  s_t *to[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    from[c] = in[c];
    to[c] = NO > 0 ? out[c] : sums.to();
#pragma unroll
    for (int k = 0; k < NI; ++k) in[c][k] = s_t(0);
#pragma unroll
    for (int k = 0; k < NO; ++k) out[c][k] = s_t(0);
  }
  if (cells) kernel.geometry(e, g);

  idx_t node = gather(0), below = 0;
  __syncthreads();
  if (cells) take(0, in, 0);
  for (int z = 0; z < level; ++z) {
    const idx_t before = below;
    below = node;
    node = gather(z + 1);
    __syncthreads();
    if (NO > 0 && z > 0) scatter(z - 1, before);
    if (cells) {
      take(z + 1, in, 4);
      cell_elements(kernel, e, level, i, j, z, g, from, to);
      if constexpr (NO > 0) hand_over(z, out, 0);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int c = 0; c < NI; ++c) in[s][c] = in[4 + s][c];
#pragma unroll
        for (int c = 0; c < NO; ++c) {
          out[s][c] = out[4 + s][c];
          out[4 + s][c] = s_t(0);
        }
      }
    }
  }
  if constexpr (NO > 0) {
    __syncthreads();
    scatter(level - 1, below);
    if (cells) hand_over(level, out, 0);
    __syncthreads();
    scatter(level, node);
  }
  sums.leave(kernel);
}

// A thread per cell, of whole macro elements, `block` of them, so that there are no more blocks than room for
// their energies.  GATHER: the block reads every node once per macro element, into shared memory; otherwise
// every cell reads its own.  A cell adds to its nodes itself.
template <class K, int LEVEL, bool GATHER, bool ORDERED>
__global__ void cells_kernel(const K kernel, const ptrdiff_t nelements, const int asked_level, const int asked_block) {
  using s_t = typename K::scalar;
  using C = Columns<typename K::lattice>;
  static constexpr int NI = K::NI, NO = K::NO;
  extern __shared__ __align__(8) char shared[];
  EnergySums<K> sums(kernel, reinterpret_cast<s_t *>(shared));
  const int level = LEVEL > 0 ? LEVEL : asked_level, n_cells = C::n_nodes(level - 1), n_nodes = C::n_nodes(level);
  const int block = LEVEL > 0 ? WalkSize::whole_elements(n_cells) : asked_block;
  const int n = blockDim.x, t = threadIdx.x, all = block * n_nodes;
  const ptrdiff_t first = (ptrdiff_t)blockIdx.x * block;
  int n_sums = NodeScatter<K>::per_thread() * n;
  if constexpr (NO == 0) n_sums = n_energy_sums<K>(kernel.nsteps) * n;
  s_t *const field = reinterpret_cast<s_t *>(shared) + n_sums;  // [NI][block][n_nodes]
  if constexpr (GATHER) {
    for (int k = t; k < all; k += n) {
      const int b = k / n_nodes;
      if (first + b >= nelements) break;
      s_t v[NI + 1];
      kernel.read(kernel.elements[k - b * n_nodes][first + b], v);
#pragma unroll
      for (int c = 0; c < NI; ++c) field[c * all + k] = v[c];
    }
    __syncthreads();
  }
  // Every thread takes as many turns: the threads of a warp add together.
  for (int round = 0; round * n < block * n_cells; ++round) {
    const int of_block = round * n + t, b = of_block / n_cells;
    const ptrdiff_t e = first + b;
    const bool on = of_block < block * n_cells && e < nelements;
    s_t out[8][NO + 1];
    idx_t nodes[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) nodes[c] = (idx_t)-1;
    if (on) {
      s_t g[K::NG + 1], in[8][NI + 1];
      kernel.geometry(e, g);
      int i, j, z;
      C::position(level - 1, of_block - b * n_cells, i, j, z);
      const s_t *from[8];
      s_t *to[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int x = i + (c & 1), y = j + ((c >> 1) & 1), h = z + (c >> 2);
        const bool has_node = C::has_node(level, x, y, h);
        const int k = has_node ? C::node(level, x, y, h) : 0;
        if (has_node && !(GATHER && NO == 0)) nodes[c] = kernel.elements[k][e];
        if constexpr (GATHER) {
#pragma unroll
          for (int d = 0; d < NI; ++d) in[c][d] = field[d * all + b * n_nodes + k];
        } else {
          if (has_node) kernel.read(nodes[c], in[c]);
        }
        from[c] = in[c];
        to[c] = NO > 0 ? out[c] : sums.to();
#pragma unroll
        for (int d = 0; d < NO; ++d) out[c][d] = s_t(0);
      }
      cell_elements(kernel, e, level, i, j, z, g, from, to);
    }
    add_to_nodes<K, ORDERED>(kernel, shared, nodes, out);
  }
  sums.leave(kernel);
}

// What a node of each class gets from the micro elements of shape S and the later ones: added to w.
template <class K, int S = 0>
__device__ __forceinline__ void of_a_class(const K &kernel, const ptrdiff_t e, const typename K::scalar (&g)[K::NG + 1], const int of_class,
                                           typename K::scalar (&w)[K::NO + 1]) {
  using s_t = typename K::scalar;
  using C = Columns<typename K::lattice>;
  s_t none[1] = {s_t(0)}, out[K::NS][K::NO + 1];
  const s_t *from[K::NS];
  s_t *to[K::NS];
#pragma unroll
  for (int k = 0; k < K::NS; ++k) {
    from[k] = none;
    to[k] = out[k];
#pragma unroll
    for (int c = 0; c < K::NO; ++c) out[k][c] = s_t(0);
  }
  kernel.element(std::integral_constant<int, S>{}, e, g, from, to);
#pragma unroll
  for (int k = 0; k < K::NS; ++k) {
    if (!C::has_element(S, k, of_class)) continue;
#pragma unroll
    for (int c = 0; c < K::NO; ++c) w[c] += out[k][c];
  }
  if constexpr (S + 1 < C::N_SHAPES) of_a_class<K, S + 1>(kernel, e, g, of_class, w);
}

// The rows of a macro tetrahedron's matrix.  A node couples with 14 others and itself; the weight of a pair is
// the sum over the micro elements that have both, a combination of the tangent's entries with integers.  Which
// micro elements those are depends on the node's class, and few of the combinations differ.
template <bool SYMMETRIC>
struct TetrahedronRows {
  static constexpr int N_NEIGHBORS = 15, N_COMBINATIONS = 60;
  static constexpr int NONE = 255;

  struct Table {
    int n = 0;                              // of the combinations
    signed char combination[N_COMBINATIONS][9] = {};  // of T[i][j], by rows; SYMMETRIC: T[i][j] and T[j][i] in the upper half
    unsigned long long of_node[16][2] = {};  // the combination of each neighbor, a byte each, by the node's class
    unsigned char n_present[16] = {};             // the neighbors a class couples with,
    unsigned char present[16][N_NEIGHBORS] = {};  // one after the other,
    signed char step[N_NEIGHBORS][3] = {};        // and where they are from the node
  };

  // A neighbor's place from the node's.
  static __host__ __device__ constexpr int neighbor(const int d, const int axis) {
    constexpr int at[N_NEIGHBORS][3] = {{0, 0, 0},  {1, 0, 0},  {-1, 0, 0}, {0, 1, 0},  {0, -1, 0}, {0, 0, 1},  {0, 0, -1}, {-1, 1, 0},
                                        {1, -1, 0}, {-1, 0, 1}, {1, 0, -1}, {0, -1, 1}, {0, 1, -1}, {1, -1, 1}, {-1, 1, -1}};
    return at[d][axis];
  }

  // Where the neighbors are in the numbering of a macro element's nodes, from the node at (., y, z).
  static __device__ __forceinline__ void places(const int level, const int y, const int z, int (&from)[N_NEIGHBORS]) {
    const int m = level - z, up = m * (m + 1) / 2;
    const int r = m - y, down = up + m + 1;
    const int at[N_NEIGHBORS] = {0,      1,      -1,         r + 1, -r - 2,   r + 1 + up, -r - 2 - down, r,
                                 -r - 1, r + up, -r - 1 - down, up,    -down, up + 1,     -down - 1};
#pragma unroll
    for (int d = 0; d < N_NEIGHBORS; ++d) from[d] = at[d];
  }

  // d phi_k / d x_i in the lattice's axes, of node k of a shape.
  static __host__ __device__ constexpr int derivative(const int shape, const int k, const int i) {
    using M = MacroTetrahedron;
    return k > 0 ? M::inverse(shape, k - 1, i) : -(M::inverse(shape, 0, i) + M::inverse(shape, 1, i) + M::inverse(shape, 2, i));
  }

  static __host__ __device__ constexpr Table table() {
    using M = MacroTetrahedron;
    Table t{};
    for (int d = 0; d < N_NEIGHBORS; ++d) {
      for (int axis = 0; axis < 3; ++axis) t.step[d][axis] = (signed char)neighbor(d, axis);
    }
    for (int of_class = 0; of_class < 16; ++of_class) {
      for (int d = 0; d < N_NEIGHBORS; ++d) {
        int sum[9] = {};
        for (int shape = 0; shape < M::N_SHAPES; ++shape) {
          for (int a = 0; a < 4; ++a) {
            if (!Columns<M>::has_element(shape, a, of_class)) continue;
            for (int b = 0; b < 4; ++b) {
              const M::Corner from = M::corner(shape, a), to = M::corner(shape, b);
              if (to.x - from.x != neighbor(d, 0) || to.y - from.y != neighbor(d, 1) || to.z - from.z != neighbor(d, 2)) continue;
              for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                  sum[SYMMETRIC && j < i ? j * 3 + i : i * 3 + j] += derivative(shape, a, i) * derivative(shape, b, j);
                }
              }
            }
          }
        }
        bool is_zero = true;
        for (int k = 0; k < 9; ++k) is_zero = is_zero && sum[k] == 0;
        int found = NONE;
        for (int w = 0; w < t.n && !is_zero && found == NONE; ++w) {
          bool same = true;
          for (int k = 0; k < 9; ++k) same = same && t.combination[w][k] == sum[k];
          if (same) found = w;
        }
        if (!is_zero && found == NONE) {
          found = t.n++;
          for (int k = 0; k < 9; ++k) t.combination[found][k] = (signed char)sum[k];
        }
        t.of_node[of_class][d / 8] |= (unsigned long long)found << (8 * (d % 8));
        if (found != NONE) t.present[of_class][t.n_present[of_class]++] = (unsigned char)d;
      }
    }
    return t;
  }

  // The combinations as integrals over the reference tetrahedron: a kernel that forms them converts and divides nine
  // integers per entry.
  template <typename s_t>
  struct Integrals {
    s_t of[N_COMBINATIONS][9] = {};
  };

  template <typename s_t>
  static __host__ __device__ constexpr Integrals<s_t> integrals() {
    const Table t = table();
    Integrals<s_t> integrals{};
    for (int w = 0; w < t.n; ++w) {
      for (int k = 0; k < 9; ++k) integrals.of[w][k] = s_t(t.combination[w][k]) / 6;
    }
    return integrals;
  }
};

template <class K>
__host__ __device__ constexpr int n_combinations() {
  return TetrahedronRows<K::NW == 1>::table().n;
}

// What a node of a class gets, where the micro elements all add the same: added to w.  On tetrahedra a linear
// kernel's is the node's own entry of the matrix.
template <class K>
__device__ __forceinline__ void of_a_node(const K &kernel, const ptrdiff_t e, const int of_class, typename K::scalar (&w)[K::NO + 1]) {
  using s_t = typename K::scalar;
  s_t g[K::NG + 1];
  kernel.geometry(e, g);
  if constexpr (K::NW > 0) {
    using Rows = TetrahedronRows<K::NW == 1>;
    static constexpr __constant__ typename Rows::Table table = Rows::table();
    s_t entry[K::NW];
    kernel.weight(g, table.combination[table.of_node[of_class][0] & 255], entry);
#pragma unroll
    for (int d = 0; d < K::NO; ++d) w[d] += entry[K::entry(d)];
  } else {
    of_a_class(kernel, e, g, of_class, w);
  }
}

// The nodes one by one, where the micro elements all add the same: a node's sum is its class's, formed once per
// macro element where that has more nodes than there are classes and the sum is more than one entry.  A thread
// takes the same node of one macro element after the other, whose places in memory follow one another.
template <class K, bool ORDERED>
__global__ void nodes_kernel(const K kernel, const ptrdiff_t nelements, const int level, const int block) {
  using s_t = typename K::scalar;
  using C = Columns<typename K::lattice>;
  static constexpr int NO = K::NO, N_CLASSES = C::N_CLASSES;
  extern __shared__ __align__(8) char shared[];
  const NodeScatter<K> warp(reinterpret_cast<s_t *>(shared));
  s_t *const of_class = reinterpret_cast<s_t *>(shared) + NodeScatter<K>::per_thread() * blockDim.x;  // [N_CLASSES][NO][block]
  const ptrdiff_t first = (ptrdiff_t)blockIdx.x * block;
  const int n = nelements - first < block ? (int)(nelements - first) : block, n_nodes = C::n_nodes(level);
  const bool by_class = K::NW != 1 && n_nodes > N_CLASSES;
  if (by_class) {
    for (int k = threadIdx.x; k < N_CLASSES * n; k += blockDim.x) {
      const int c = k / n, b = k - c * n;
      s_t w[NO + 1] = {};
      of_a_node(kernel, first + b, c, w);
#pragma unroll
      for (int d = 0; d < NO; ++d) of_class[(c * NO + d) * block + b] = w[d];
    }
    __syncthreads();
  }
  for (int start = 0; start < n_nodes * n; start += blockDim.x) {
    const int k = start + threadIdx.x, i = k / n, b = k - i * n;
    const bool on = k < n_nodes * n;
    if (!ORDERED && !on) break;
    idx_t node = -1;
    s_t w[NO + 1] = {};
    if (on) {
      int x, y, z;
      C::position(level, i, x, y, z);
      const int c = C::class_of(level, x, y, z);
      if (by_class) {
#pragma unroll
        for (int d = 0; d < NO; ++d) w[d] = of_class[(c * NO + d) * block + b];
      } else {
        of_a_node(kernel, first + b, c, w);
      }
      node = kernel.elements[i][first + b];
    }
    if constexpr (ORDERED) {
      warp.add(kernel, node, w);
    } else {
      add_to_node(kernel, node, w);
    }
  }
}

// A block of macro tetrahedra, a thread per node: the weights once per macro element, then the rows.  An energy
// is half the state's product with its row, and along a direction h
//
//   E(u + s h) = u.Au / 2 + s u.Ah + s^2 h.Ah / 2,
//
// two rows for any number of steps.  The rows add up to zero: the fields count from their value at the macro
// element's first node, so that a translation does not cost the energy its digits.
template <class K, bool ORDERED>
__global__ void rows_kernel(const K kernel, const ptrdiff_t nelements, const int level, const int block) {
  using s_t = typename K::scalar;
  using C = Columns<typename K::lattice>;
  using Rows = TetrahedronRows<K::NW == 1>;
  static constexpr __constant__ typename Rows::Table table = Rows::table();
  static constexpr int NI = K::NI, NO = K::NO, NW = K::NW, N_WEIGHTS = n_combinations<K>(), N_NEIGHBORS = Rows::N_NEIGHBORS;
  static constexpr int NC = K::NC, N_FIELDS = NI / NC;
  const int n_nodes = C::n_nodes(level), all = n_nodes * block;
  extern __shared__ __align__(8) char shared[];
  EnergySums<K> sums(kernel, reinterpret_cast<s_t *>(shared));
  const NodeScatter<K> warp(reinterpret_cast<s_t *>(shared));
  s_t *const field = reinterpret_cast<s_t *>(shared) +
                     (n_energy_sums<K>(0) + NodeScatter<K>::per_thread()) * blockDim.x;  // [NI][block][n_nodes]
  s_t *const weights = field + NI * all;                                 // [NW][N_WEIGHTS][block]
  idx_t *const nodes = reinterpret_cast<idx_t *>(weights + NW * N_WEIGHTS * block);  // [block][n_nodes]
  const ptrdiff_t first = (ptrdiff_t)blockIdx.x * block;
  const int n = nelements - first < block ? (int)(nelements - first) : block;
  for (int k = threadIdx.x; k < n_nodes * n; k += blockDim.x) {
    const int b = k / n_nodes;
    s_t v[NI + 1];
    const idx_t node = kernel.elements[k - b * n_nodes][first + b];
    if constexpr (NO > 0) nodes[k] = node;
    kernel.read(node, v);
#pragma unroll
    for (int c = 0; c < NI; ++c) field[c * all + k] = v[c];
  }
  for (int k = threadIdx.x; k < N_WEIGHTS * n; k += blockDim.x) {
    const int id = k / n, b = k - id * n;
    s_t g[K::NG + 1], w[NW];
    kernel.geometry(first + b, g);
    kernel.weight(g, table.combination[id], w);
#pragma unroll
    for (int c = 0; c < NW; ++c) weights[(c * N_WEIGHTS + id) * block + b] = w[c];
  }
  __syncthreads();
  s_t work[3] = {};  // u.Au, u.Ah, h.Ah
  for (int start = 0; start < n_nodes * n; start += blockDim.x) {
    const int k = start + threadIdx.x, b = k / n_nodes;
    if (k >= n_nodes * n) {
      if constexpr (!ORDERED) break;
      const s_t none[NO + 1] = {};
      if constexpr (NO > 0) warp.add(kernel, (idx_t)-1, none);
      continue;
    }
    int x, y, z;
    C::position(level, k - b * n_nodes, x, y, z);
    int from[N_NEIGHBORS];
    Rows::places(level, y, z, from);
    const int of_class = C::class_of(level, x, y, z);
    const unsigned long long ids[2] = {table.of_node[of_class][0], table.of_node[of_class][1]};
#pragma unroll
    for (int f = 0; f < N_FIELDS; ++f) {
      s_t sum[NC + 1] = {}, origin[NC] = {};
      if constexpr (NO == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) origin[c] = field[(f * NC + c) * all + b * n_nodes];
      }
#pragma unroll
      for (int d = 0; d < N_NEIGHBORS; ++d) {
        const int id = (int)(ids[d / 8] >> (8 * (d % 8))) & 255;
        if (id == Rows::NONE) continue;
        s_t v[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = field[(f * NC + c) * all + k + from[d]] - origin[c];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
          for (int e = 0; e < NC; ++e) sum[c] += weights[((c * NC + e) * N_WEIGHTS + id) * block + b] * v[e];
        }
      }
      if constexpr (ORDERED) {
        warp.add(kernel, nodes[k], sum);
      } else if constexpr (NO > 0) {
        add_to_node(kernel, nodes[k], sum);
      } else {
#pragma unroll
        for (int other = 0; other <= f; ++other) {
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            work[f + other] += sum[c] * (field[(other * NC + c) * all + k] - field[(other * NC + c) * all + b * n_nodes]);
          }
        }
      }
    }
  }
  sums.own[0] = s_t(0.5) * work[0];
  sums.own[1] = work[1];
  sums.own[2] = s_t(0.5) * work[2];
  sums.leave(kernel);
}

// A mesh of elements without a lattice, or of level 1: a thread per element.
template <class K, bool ORDERED>
__global__ void element_kernel(const K kernel, const ptrdiff_t nelements) {
  using s_t = typename K::scalar;
  extern __shared__ __align__(8) char shared[];
  EnergySums<K> sums(kernel, reinterpret_cast<s_t *>(shared));
  const ptrdiff_t e = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
  s_t out[K::NS][K::NO + 1];
  idx_t nodes[K::NS];
#pragma unroll
  for (int k = 0; k < K::NS; ++k) nodes[k] = (idx_t)-1;
  if (e < nelements) {
    s_t g[K::NG + 1], in[K::NS][K::NI + 1];
    const s_t *from[K::NS];
    s_t *to[K::NS];
    kernel.geometry(e, g);
#pragma unroll
    for (int k = 0; k < K::NS; ++k) {
      nodes[k] = kernel.elements[kernel.place[k]][e];
      kernel.read(nodes[k], in[k]);
      from[k] = in[k];
      to[k] = out[k];
#pragma unroll
      for (int c = 0; c < K::NO; ++c) out[k][c] = s_t(0);
    }
    if constexpr (K::NO > 0) {
      kernel.element(std::integral_constant<int, 0>{}, e, g, from, to);
    } else {
      kernel.energies(std::integral_constant<int, 0>{}, e, g, from, sums.to());
    }
  }
  add_to_nodes<K, ORDERED>(kernel, shared, nodes, out);
  sums.leave(kernel);
}

// The sums of n numbers of each step, a block each.
template <typename s_t>
__global__ void add_up_kernel(const s_t *const value, const ptrdiff_t n, s_t *const sums) {
  __shared__ s_t of_thread[256];
  const s_t *const from = value + (ptrdiff_t)blockIdx.x * n;
  s_t sum = 0;
  for (ptrdiff_t k = threadIdx.x; k < n; k += blockDim.x) sum += from[k];
  of_thread[threadIdx.x] = sum;
  __syncthreads();
  sum_over_block(of_thread, blockDim.x, 1);
  if (threadIdx.x == 0) sums[blockIdx.x] = of_thread[0];
}

// How the walk of a kernel over a mesh of macro elements of one level is launched.
struct Walk {
  enum Kind { ELEMENT, SINGLE, NODES, ROWS, MARCH, CELLS } kind;
  int threads, block;
  bool gather;  // CELLS: into shared memory
  ptrdiff_t blocks;
  std::size_t shared;
};

// Whether a block marches through the planes of the cells' columns: a hexahedron's, with a block of closed form.  Of
// a tetrahedron's columns most are short, and a block that integrates is most of the work.
template <class K>
constexpr bool marches() {
  return K::lattice::N_SHAPES == 1 && !K::BY_CELLS;
}

// Whether the warps of a walk add in the order of the nodes.  Not where a thread has all the nodes of a macro
// element beside a point's work: handing them over costs more than it saves (GH200, elasticity on HEX8 at level
// 2: 8.1 GDOF/s against 11.4; everywhere else as fast or faster, up to 3 times).
template <class K>
constexpr bool adds_in_order(const typename Walk::Kind kind) {
  return K::NO > 1 && !(kind == Walk::SINGLE && K::BY_CELLS);
}

// Whether a block of a kernel may have so many threads: their registers have to fit, up to 256 threads' always do.
template <class Kernel>
bool takes(Kernel *const kernel, const int threads) {
  if (threads <= 256) return true;
  cudaFuncAttributes of{};
  return cudaFuncGetAttributes(&of, kernel) == cudaSuccess && threads <= of.maxThreadsPerBlock;
}

// What a thread of the march has in shared memory.
template <class K>
constexpr int march_numbers(const int n_sums) {
  return 2 * K::NI + 8 * K::NO + n_sums + NodeScatter<K>::per_thread();
}

template <class K>
Walk walk_of(const int level, const ptrdiff_t nelements, const int n_sums) {
  using s_t = typename K::scalar;
  Walk w{};
  w.block = 1;
  if constexpr (!has_columns<typename K::lattice>::value) {
    w.kind = Walk::ELEMENT;
    w.threads = WalkSize::THREADS;
    w.blocks = (nelements + w.threads - 1) / w.threads;
    w.shared = (std::size_t)w.threads * (n_sums + NodeScatter<K>::per_thread()) * sizeof(s_t);
    return w;
  } else {
  int device = 0, most = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  // As many macro elements as give the threads work, in the memory a block has without asking.
  const auto by_nodes = [&](const typename Walk::Kind kind, const std::size_t bytes, const int threads, const int nodes,
                            const ptrdiff_t blocks) {
    const int n_nodes = Columns<typename K::lattice>::n_nodes(level);
    w.kind = kind;
    w.threads = threads;
    while ((w.block + 1) * n_nodes <= nodes && (w.block + 1) * bytes <= (std::size_t)WalkSize::PLAIN_SHARED &&
           (w.block + 1) * blocks <= nelements) {
      ++w.block;
    }
    if (kind == Walk::NODES && w.block > 32) w.block -= w.block % 32;  // a warp takes the same node of 32 of them
    w.blocks = (nelements + w.block - 1) / w.block;
    w.shared = w.block * bytes;
    return w;
  };
  if constexpr (K::UNIFORM) {
    by_nodes(Walk::NODES, Columns<typename K::lattice>::N_CLASSES * K::NO * sizeof(s_t), 256, WalkSize::NODES, WalkSize::BLOCKS);
    w.shared += (std::size_t)w.threads * NodeScatter<K>::per_thread() * sizeof(s_t);
    return w;
  }
  if (level <= K::SINGLE_LEVEL) {
    w.kind = Walk::SINGLE;
    w.threads = WalkSize::THREADS;
    w.blocks = (nelements + w.threads - 1) / w.threads;
    w.shared = (std::size_t)w.threads * (n_sums + NodeScatter<K>::per_thread()) * sizeof(s_t);
    return w;
  }
  if constexpr (K::NW > 0) {
    const std::size_t of_rows = Columns<typename K::lattice>::n_nodes(level) * (K::NI * sizeof(s_t) + sizeof(idx_t)) +
                                n_combinations<K>() * K::NW * sizeof(s_t);
    if (of_rows <= (std::size_t)most) {
      by_nodes(Walk::ROWS, of_rows, 192, K::NW == 1 ? 825 : 495, 0);
      w.shared += (std::size_t)w.threads * (n_sums + NodeScatter<K>::per_thread()) * sizeof(s_t);
      return w;
    }
  }
  const int size = Columns<typename K::lattice>::size(level);
  const std::size_t bytes = (std::size_t)size * march_numbers<K>(n_sums) * sizeof(s_t);
  bool march = marches<K>() && bytes <= (std::size_t)most;
  if constexpr (marches<K>()) {
    march = march && takes(march_kernel<K, 0, 0, adds_in_order<K>(Walk::MARCH)>, WalkSize::whole_warps(size));
  }
  if (march) {
    w.kind = Walk::MARCH;
    while ((w.block + 1) * size <= WalkSize::THREADS && (w.block + 1) * bytes <= (std::size_t)WalkSize::PLAIN_SHARED) ++w.block;
    w.threads = WalkSize::whole_warps(w.block * size);
    w.blocks = (nelements + w.block - 1) / w.block;
    w.shared = (std::size_t)w.threads * march_numbers<K>(n_sums) * sizeof(s_t);
    return w;
  }
  w.kind = Walk::CELLS;
  int n_cells = Columns<typename K::lattice>::n_nodes(level - 1);  // the cells' first nodes
  w.block = WalkSize::whole_elements(n_cells);
  n_cells *= w.block;
  const int rounds = (n_cells + WalkSize::CELLS - 1) / WalkSize::CELLS;
  w.threads = WalkSize::whole_warps((n_cells + rounds - 1) / rounds);
  w.blocks = (nelements + w.block - 1) / w.block;
  w.shared = (std::size_t)w.threads * (n_sums + NodeScatter<K>::per_thread()) * sizeof(s_t);
  const std::size_t field = (std::size_t)w.block * Columns<typename K::lattice>::n_nodes(level) * K::NI * sizeof(s_t);
  w.gather = w.shared + field <= (std::size_t)WalkSize::PLAIN_SHARED;
  if (w.gather) w.shared += field;
  return w;
  }
}

// Asks for the shared memory of a block where that is more than it may have without.
template <class Kernel>
bool may_share(Kernel *const kernel, const std::size_t bytes) {
  return bytes <= (std::size_t)WalkSize::PLAIN_SHARED ||
         cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

template <class K, int LEVEL>
void launch_single(const Walk &w, const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  if constexpr (LEVEL > 1) {
    if (level < LEVEL) return launch_single<K, LEVEL - 1>(w, kernel, nelements, level, stream);
  }
  constexpr bool ORDERED = adds_in_order<K>(Walk::SINGLE);
  if (may_share(single_kernel<K, LEVEL, ORDERED>, w.shared)) {
    single_kernel<K, LEVEL, ORDERED><<<(unsigned)w.blocks, w.threads, w.shared, stream>>>(kernel, nelements);
  }
}

template <class K, int LEVEL, int BLOCK>
void launch_march(const Walk &w, const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  constexpr bool ORDERED = adds_in_order<K>(Walk::MARCH);
  if (may_share(march_kernel<K, LEVEL, BLOCK, ORDERED>, w.shared)) {
    march_kernel<K, LEVEL, BLOCK, ORDERED><<<(unsigned)w.blocks, w.threads, w.shared, stream>>>(kernel, nelements, level, w.block);
  }
}

// The march at a level the compiler knows, where the kernel asks for those and this is one: 4 and 8.
template <class K, int LEVEL>
bool launch_fixed_march(const Walk &w, const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  if constexpr (LEVEL > K::SINGLE_LEVEL) {
    constexpr int size = n_columns<typename K::lattice>(LEVEL);
    constexpr int bytes = size * march_numbers<K>(0) * (int)sizeof(typename K::scalar);
    constexpr int by_threads = WalkSize::THREADS / size, by_bytes = WalkSize::PLAIN_SHARED / bytes;
    constexpr int at_most = by_threads < by_bytes ? by_threads : by_bytes, block = at_most > 1 ? at_most : 1;
    if (level == LEVEL && w.block == block) {
      launch_march<K, LEVEL, block>(w, kernel, nelements, level, stream);
      return true;
    }
  }
  return false;
}

template <class K>
void launch_nodes(const Walk &w, const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  constexpr bool ORDERED = adds_in_order<K>(Walk::NODES);
  if (may_share(nodes_kernel<K, ORDERED>, w.shared)) {
    nodes_kernel<K, ORDERED><<<(unsigned)w.blocks, w.threads, w.shared, stream>>>(kernel, nelements, level, w.block);
  }
}

template <class K, int LEVEL, bool GATHER>
void launch_cells(const Walk &w, const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  constexpr bool ORDERED = adds_in_order<K>(Walk::CELLS);
  if (may_share(cells_kernel<K, LEVEL, GATHER, ORDERED>, w.shared)) {
    cells_kernel<K, LEVEL, GATHER, ORDERED><<<(unsigned)w.blocks, w.threads, w.shared, stream>>>(kernel, nelements, level, w.block);
  }
}

// The cells' walk at a level the compiler knows, where this is one, 4 or 8, and the march is not for the kernel.
template <class K, bool GATHER>
void launch_cells_of(const Walk &w, const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  if constexpr (!marches<K>()) {
    if (level == 4) return launch_cells<K, 4, GATHER>(w, kernel, nelements, level, stream);
    if (level == 8) return launch_cells<K, 8, GATHER>(w, kernel, nelements, level, stream);
  }
  launch_cells<K, 0, GATHER>(w, kernel, nelements, level, stream);
}

template <class K>
void launch_macro_elements(const Walk &w, const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  if (w.kind == Walk::SINGLE) {
    if constexpr (K::SINGLE_LEVEL > 0) launch_single<K, K::SINGLE_LEVEL>(w, kernel, nelements, level, stream);
    return;
  }
  if constexpr (K::NW > 0) {
    if (w.kind == Walk::ROWS) {
      constexpr bool ORDERED = adds_in_order<K>(Walk::ROWS);
      if (may_share(rows_kernel<K, ORDERED>, w.shared)) {
        rows_kernel<K, ORDERED><<<(unsigned)w.blocks, w.threads, w.shared, stream>>>(kernel, nelements, level, w.block);
      }
      return;
    }
  }
  if (w.kind == Walk::CELLS) {
    return w.gather ? launch_cells_of<K, true>(w, kernel, nelements, level, stream)
                    : launch_cells_of<K, false>(w, kernel, nelements, level, stream);
  }
  if constexpr (marches<K>()) {
    if constexpr (K::FIXED_LEVELS) {
      if (launch_fixed_march<K, 4>(w, kernel, nelements, level, stream)) return;
      if (launch_fixed_march<K, 8>(w, kernel, nelements, level, stream)) return;
    }
    launch_march<K, 0, 0>(w, kernel, nelements, level, stream);
  }
}

// The walk of a kernel over a mesh of macro elements of one level, or of elements (level 1).
template <class K>
void walk(const K &kernel, const ptrdiff_t nelements, const int level, cudaStream_t stream) {
  if (nelements <= 0) return;
  int nsteps = 0;
  if constexpr (K::NO == 0) nsteps = kernel.nsteps;
  const Walk w = walk_of<K>(level, nelements, n_energy_sums<K>(nsteps));
  if constexpr (has_columns<typename K::lattice>::value && K::UNIFORM) {
    launch_nodes(w, kernel, nelements, level, stream);
  } else if constexpr (has_columns<typename K::lattice>::value) {
    launch_macro_elements(w, kernel, nelements, level, stream);
  } else {
    constexpr bool ORDERED = adds_in_order<K>(Walk::ELEMENT);
    if (may_share(element_kernel<K, ORDERED>, w.shared)) {
      element_kernel<K, ORDERED><<<(unsigned)w.blocks, w.threads, w.shared, stream>>>(kernel, nelements);
    }
  }
  if constexpr (K::NO == 0) {
    add_up_kernel<typename K::scalar><<<nsteps, 256, 0, stream>>>(kernel.value, w.blocks, kernel.sums);
  }
}

}  // namespace codegen
}  // namespace sfem
"""
