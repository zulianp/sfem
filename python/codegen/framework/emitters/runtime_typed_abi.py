"""One C entry point per kernel, carrying its scalar type at run time.

SFEM's C ABI names the scalar with a `smesh::PrimitiveType` and passes buffers
as `void *`, rather than publishing one symbol per precision.  The public
dispatch entry points already do that; everything below them did not.

Every generated kernel published a `double` entry point and a `_float` twin --
1597 thin `extern "C"` forwarders across the shipped tree, 1.18 MB, each one a
full parameter list restated twice over -- and each pair was then reached
through a `switch (resolved_real_type)` in the dispatch source, which also
carried a forward declaration of both.  Counting the prototypes and the inner
switches, that layer was about 2.1 MB, 18% of the tree, for a boundary with
exactly one caller.

Collapsing the pair moves the type test one level down, from the dispatch into
the entry point, and leaves the same single branch on the same call path.  What
disappears is the second signature, the second prototype and the switch.

The functions here are the spelling half: given a parameter list written in
terms of `s_t`, they say how the merged entry point declares it and how each
concrete instantiation casts back.  `package/op_wrappers.py` performs the same
transformation on the public boundary by diffing an already-emitted pair; both
now go through this module so the two boundaries cannot disagree about what a
runtime-typed parameter looks like.
"""

from codegen.framework.plans.conventions import (
    ABI_TEAM_TAIL,
    TEAM_ELEMENT_RANGE_PARAMETERS,
    WHOLE_MESH_ELEMENT_RANGE,
)
from codegen.framework.targets import current_target

import re

#: The parameter that names the scalar, and the argument that forwards it.
#: First in the list, immediately after any `element_type`: one fixed slot, so
#: a call site never has to work out where the scalar-carrying group begins.
#:
#: An `int` width rather than `smesh::PrimitiveType`, because these entry
#: points live in the operator sources, which include no smesh header and
#: should not start to.  `smesh::PrimitiveType` numbers its scalars by their
#: width -- `SMESH_FLOAT32 = 4`, `SMESH_FLOAT64 = 8` -- so the dispatch source,
#: which does see smesh, forwards the enum unchanged and asserts the
#: correspondence rather than translating it.  The entry point's own case
#: labels are `sizeof` of the types it instantiates, so nothing here is a
#: number copied from somewhere else.
RUNTIME_TYPE_PARAMETER = "const int scalar_bytes"
RUNTIME_TYPE_ARGUMENT = "scalar_bytes"

#: The concrete scalars an entry point instantiates.  A table rather than a
#: pair of branches: adding a precision is a row here and nothing else.
RUNTIME_SCALAR_TYPES = ("double", "float")

#: The second width an assembled matrix's entry point takes: its values, spelled
#: `v_t` in the parameter list, are a type of their own.  A tangent may be
#: stored in single precision while the state it is computed from, and the
#: element matrix, stay in double -- assembled in place, rather than copied
#: and narrowed afterwards, so that there is one matrix and its traffic is
#: halved.  It follows the scalar's slot, with the same width convention.
VALUES_TYPE_PARAMETER = "const int values_bytes"
VALUES_TYPE_ARGUMENT = "values_bytes"

#: The value types each scalar's matrix may be stored in: its own, or a
#: narrower one.  A wider store would only spend memory on digits the element
#: matrix never had.
RUNTIME_VALUES_TYPES = {"double": ("double", "float"), "float": ("float",)}


def runtime_type_correspondence_lines():
    """Proof, where both are visible, that the widths and the enum agree."""
    return [
        "static_assert((int)smesh::SMESH_FLOAT64 == (int)sizeof(double),",
        '              "the generated kernels select their scalar by width");',
        "static_assert((int)smesh::SMESH_FLOAT32 == (int)sizeof(float),",
        '              "the generated kernels select their scalar by width");',
        "",
    ]

_SCALAR_SPELLINGS = r"\b(s_t|real_t|double|float)\b"


def carries_scalar(param):
    """Whether this parameter's type is the scalar being dispatched.

    `geom_t` is not on this axis -- SFEM keeps geometry at one precision -- and
    neither are the strides, the connectivity or the counts.
    """
    return bool(re.search(r"\b(s_t|real_t)\b", param)) or bool(
        re.search(r"\b(double|float)\b", param)
    )


def carries_values(param):
    """Whether this parameter is an assembled matrix's values (`v_t`)."""
    return bool(re.search(r"\bv_t\b", param))


def runtime_typed_parameter(param):
    """One parameter as the merged entry point declares it.

    A pointer to the dispatched scalar crosses as `void *`; a scalar passed by
    value crosses as `real_t` and is converted on the way in, which is what the
    public entry points already do with material parameters.  Matrix values
    (`v_t`) cross as `void *` too, typed by their own width.
    """
    if carries_values(param):
        return re.sub(r"\bv_t\b", "void", param, count=1)
    if not carries_scalar(param):
        return param
    if "*" in param:
        return re.sub(_SCALAR_SPELLINGS, "void", param, count=1)
    return re.sub(_SCALAR_SPELLINGS, "real_t", param, count=1)


def has_values(params):
    """Whether an entry point stores matrix values of a type of their own."""
    return any(carries_values(param) for param in params)


def runtime_typed_parameters(params):
    """The whole list, with the type parameters first."""
    values = (VALUES_TYPE_PARAMETER,) if has_values(params) else ()
    return (RUNTIME_TYPE_PARAMETER,) + values + tuple(
        runtime_typed_parameter(param) for param in params
    )


def parameter_name(param):
    """The name a parameter declares, ignoring any array extent."""
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$", param.strip())
    if not match:
        raise ValueError("could not read a parameter name from %r" % param)
    return match.group(1)


def runtime_typed_argument(param, scalar_type, values_type=None):
    """One argument at a concrete instantiation, cast back from `void *`.

    Two shapes reach here.  A plain buffer is one pointer and casts to one.  A
    field handed as an array of pointers -- `const s_t *const u_data[3]` --
    decays to a pointer-to-pointer, so it casts to `const float *const *`.
    Matrix values cast to `values_type`.
    """
    name = parameter_name(param)
    if carries_values(param):
        if values_type is None:
            raise ValueError("%r is matrix values, but no values type was given" % param)
        return "(%s *)%s" % (values_type, name)
    if not carries_scalar(param) or "*" not in param:
        return name
    const = "const " if param.lstrip().startswith("const ") else ""
    if re.search(r"\[\s*\d+\s*\]\s*$", param):
        return "(%s%s *const *)%s" % (const, scalar_type, name)
    return "(%s%s *)%s" % (const, scalar_type, name)


def runtime_typed_arguments(params, scalar_type, values_type=None):
    """Every argument for one instantiation, in declaration order."""
    return tuple(
        runtime_typed_argument(param, scalar_type, values_type) for param in params
    )


def cast_arguments(params, argument_names, scalar_type, values_type=None):
    """Cast a call's arguments back from `void *`, matched to the parameters.

    The emitters build a call's argument list by name rather than from the
    signature, so the cast is applied by looking each name up rather than by
    position -- a positional match would silently mis-cast a signature whose
    argument order drifted from its parameter order.  A name with no matching
    parameter is passed through, which is what the counts and strides are.
    """
    by_name = {parameter_name(param): param for param in params}
    return tuple(
        runtime_typed_argument(by_name[name], scalar_type, values_type)
        if name in by_name
        else name
        for name in argument_names
    )


def entry_point_name(public_name):
    """What the bound target calls this `extern "C"` symbol.

    SFEM's own device kernels are `cu_`-prefixed to the last one --
    `cu_laplacian_apply`, `cu_laplacian_crs`, `cu_linear_elasticity_apply` --
    and that prefix is the whole reason a host and a device implementation of
    the same operator can sit in one library.  A generated device tree that
    reused the host names could not be linked beside the host tree at all,
    whatever else was right about it.
    """
    return current_target().entry_point_name(public_name)


def _entry_point_head(name, declared, parameter_lines):
    lines = ['extern "C" int %s(' % entry_point_name(name)]
    if parameter_lines is None:
        lines.extend(
            "    %s%s" % (param, "," if index + 1 < len(declared) else "")
            for index, param in enumerate(declared)
        )
    else:
        lines.extend(parameter_lines(declared))
    lines.append(") {")
    return lines


def forwarding_entry_point_lines(public_name, target_name, params, more, parameter_lines=None):
    """The entry point `public_name(params)` as a call of `target_name(params, more)`."""
    suffix = current_target().entry_point_suffix_parameters()
    declared = runtime_typed_parameters(params) + suffix
    names = [parameter_name(param) for param in declared]
    at = len(names) - len(suffix)
    return [
        "",
        *_entry_point_head(public_name, declared, parameter_lines),
        "  return %s(%s);" % (entry_point_name(target_name), ", ".join([*names[:at], *more, *names[at:]])),
        "}",
    ]


def _team_region_entry_point_lines(public_name, declared, indent, parameter_lines):
    """The plain entry point of a team kernel: its scalar checked, then one region
    in which every thread calls the `_team` twin.  The check comes first so a bad
    scalar is reported once rather than by every thread."""
    target = current_target()
    # The twin of a kernel walking the mesh takes an element range; this name takes the mesh.
    whole = dict(zip(TEAM_ELEMENT_RANGE_PARAMETERS, WHOLE_MESH_ELEMENT_RANGE))
    forwarded = [whole.get(param, parameter_name(param)) for param in declared]
    declared = [param for param in declared if param not in whole]
    lines = _entry_point_head(public_name, declared, parameter_lines)
    lines.append("%sswitch (%s) {" % (indent, RUNTIME_TYPE_ARGUMENT))
    for scalar_type in RUNTIME_SCALAR_TYPES:
        lines.append("%s  case (int)sizeof(%s):" % (indent, scalar_type))
    lines.extend(
        [
            "%s    break;" % indent,
            "%s  default:" % indent,
            '%s    return sfem::codegen::unsupported_dispatch("%s", -1, (int)%s);'
            % (indent, public_name, RUNTIME_TYPE_ARGUMENT),
            "%s}" % indent,
            "%sint ret = SFEM_SUCCESS;" % indent,
            target.team_region_pragma(),
            "%s{" % indent,
            "%s  const int err = %s(%s);"
            % (
                indent,
                entry_point_name(public_name + ABI_TEAM_TAIL),
                ", ".join(forwarded),
            ),
            "%s  if (err != SFEM_SUCCESS) {" % indent,
            target.atomic_write_pragma(),
            "%s    ret = err;" % indent,
            "%s  }" % indent,
            "%s}" % indent,
            "%sreturn ret;" % indent,
            "}",
            "",
        ]
    )
    return lines


def runtime_typed_entry_point_lines(
    public_name, params, call, indent="  ", parameter_lines=None, team=None, discards=()
):
    """One `extern "C"` entry point that selects its scalar at run time.

    `call(scalar_type, arguments)` returns the body lines that reach the
    template for that scalar -- the emitters differ in how they spell it, some
    forwarding to one implementation and some to a pair, so the call is the
    caller's to write and only the shape around it is here.  An entry point
    with matrix values (`v_t`) selects their type too, in a switch inside each
    scalar's arm, and calls `call(scalar_type, arguments, values_type)`.

    `parameter_lines` formats the declaration, defaulting to one parameter per
    line at four spaces; a caller with its own indentation passes its own.

    `team`: the template is a team body (`TargetPlatform.team_body`), by default
    when the bound target says so.  The selection is then published as the
    `_team` twin (ABI_TEAM_TAIL), the call from inside a region, and the plain
    name opens the region around it -- on a target that has regions; elsewhere
    the plain entry point is the only one.

    `discards`: parameters of `params` no arm's `call` reads, declared all the same
    because the ABI carries them.  A plain `(void)name;`, not `kernel_prologue.discard_unused`:
    an entry point keeps its parameters' names, which the C ABI recovery reads back.
    """
    declared = runtime_typed_parameters(params) + current_target().entry_point_suffix_parameters()
    team = current_target().team_body if team is None else team
    team = team and current_target().team_region_pragma() is not None
    if team and has_values(params):
        raise ValueError("%s: a team entry point selects one scalar, not a matrix value type" % public_name)
    # The `_team` twin first: the region-opening name calls it, and not every
    # source that defines both includes the header declaring them.
    lines = _entry_point_head(public_name + ABI_TEAM_TAIL if team else public_name, declared, parameter_lines)
    lines.extend("%s(void)%s;" % (indent, name) for name in discards)
    lines.append("%sswitch (%s) {" % (indent, RUNTIME_TYPE_ARGUMENT))
    values = has_values(params)
    for scalar_type in RUNTIME_SCALAR_TYPES:
        # Each arm gets its own scope.  A body that declares anything -- the
        # two-pass packed assembly declares a graph status before it fills --
        # otherwise redefines that name in the next arm, and C++ refuses to
        # jump past an initialisation into a later case.
        lines.append("%s  case (int)sizeof(%s): {" % (indent, scalar_type))
        if not values:
            for line in call(scalar_type, runtime_typed_arguments(params, scalar_type)):
                lines.append("%s    %s" % (indent, line))
            lines.append("%s  }" % indent)
            continue
        lines.append("%s    switch (%s) {" % (indent, VALUES_TYPE_ARGUMENT))
        for values_type in RUNTIME_VALUES_TYPES[scalar_type]:
            lines.append("%s      case (int)sizeof(%s): {" % (indent, values_type))
            for line in call(
                scalar_type,
                runtime_typed_arguments(params, scalar_type, values_type),
                values_type,
            ):
                lines.append("%s        %s" % (indent, line))
            lines.append("%s      }" % indent)
        lines.extend(
            [
                "%s      default:" % indent,
                "%s        break;" % indent,
                "%s    }" % indent,
                "%s    break;" % indent,
                "%s  }" % indent,
            ]
        )
    lines.extend(
        [
            "%s  default:" % indent,
            "%s    break;" % indent,
            "%s}" % indent,
            (
                '%sreturn sfem::codegen::unsupported_values_dispatch("%s", (int)%s, (int)%s);'
                % (indent, public_name, RUNTIME_TYPE_ARGUMENT, VALUES_TYPE_ARGUMENT)
                if values
                else '%sreturn sfem::codegen::unsupported_dispatch("%s", -1, (int)%s);'
                % (indent, public_name, RUNTIME_TYPE_ARGUMENT)
            ),
            "}",
            "",
        ]
    )
    if team:
        lines.extend(_team_region_entry_point_lines(public_name, declared, indent, parameter_lines))
    return lines
