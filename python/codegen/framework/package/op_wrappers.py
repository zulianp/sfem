from codegen.framework.targets import current_target, target_for_name, use_target
from codegen.framework.emitters.runtime_typed_abi import (
    runtime_type_correspondence_lines,
)
from codegen.framework.plans.conventions import (
    generated_include,
    sfem_scalar_type_fallback,
    sfem_scalar_type_prelude,
    diagnostics_tail,
    ABI_TRAVERSAL_UNIT,
    abi_geometry,
    abi_qualifier,
    abi_local_level,
    abi_with_geometry_qualifier,
    ABI_TRAVERSAL_SPELLING,
    classify_abi_name,
    dimension_markers,
    restrict_prelude,
    ABI_TEAM_TAIL,
)
import collections
import json
import os
import re

from codegen.framework.emitters.cprinter import parameter_list_lines
from codegen.framework.emitters.kernel_prologue import (
    kernel_local,
    resolve_kernel_constants,
)
from codegen.framework.forms.equations import quadrature_output_dependencies, total_residual_collection
from codegen.framework.symbolic.fields import is_time_rate_shift
from codegen.framework.symbolic.relaxation import (
    is_relaxation_gamma,
    is_relaxation_history,
    relaxation_group_of_gamma,
)
from codegen.framework.plans.quadrature_fields import quadrature_read_streams
from codegen.framework.plans.form_transformations import (
    symmetric_metric_component_count,
)


def generate_op_registration_files(manifests, function_name="register_generated_ops"):
    """The aggregate unit that calls every material's registration function.

    The file is named after the function it defines, because there is one of
    these per target now -- the host's `register_generated_ops` beside the
    device's `register_generated_device_ops` -- and both folders are on the
    include path.  A fixed name would have let the device unit's own header
    include resolve to the host one.
    """
    entries = _registration_entries_from_manifests(manifests)
    stem = "sfem_%s_registration" % function_name.replace("register_", "", 1)
    header_name = "%s.hpp" % stem
    source_name = "%s.cpp" % stem
    return {
        header_name: _registration_aggregate_header(function_name),
        source_name: _registration_aggregate_source(header_name, function_name, entries),
    }


def generate_op_files(material, elements, kernel_sources=None, quadrature_points=None):
    c_abi_header = "sfem_%s_c_abi.hpp" % _op_file_stem(material) if kernel_sources else None
    kernel_sources = dict(kernel_sources or {})
    dispatch_sources, declared_signatures = (
        _dispatch_sources(material, elements, c_abi_header, kernel_sources)
        if c_abi_header
        else ({}, {})
    )
    element_api_sources = _element_api_sources(material, elements, kernel_sources)
    abi_sources = dict(kernel_sources)
    abi_sources.update(dispatch_sources)
    systems_by_dim = _systems_by_dim(material, elements)
    equations = _representative_equations(systems_by_dim)
    if len(equations) > 1 and _uses_mixed_field_arrays(elements):
        # A mixed-order element has no combined unit: `_total_residual_unit`
        # refuses one, because `total_residual_collection` would sum forms
        # living on two different spaces.  Its parts therefore still publish,
        # and the wrapper that forwards to them is still the right one.
        header, source = _coupled_energy_residual_op(
            material, elements, c_abi_header, systems_by_dim, abi_sources
        )
    elif len(equations) > 1:
        # A material written as several units exports from the one carrying its
        # whole residual and from none of its parts, so its wrapper is an
        # ordinary residual wrapper over that unit's forms.  It used to be a
        # shape of its own, forwarding two calls per operation -- one per unit,
        # two traversals of the data -- which is what ISSUES.md item 6 objects
        # to.  The forms were always summable; what was missing was letting the
        # sum be the thing that is published.
        form_collections = {
            dim: total_residual_collection(
                system,
                # The same three orders a hand-written residual material
                # arrives with.  The 0-form is what tells the wrapper its
                # merit is a norm over the assembled residual rather than a
                # potential; without it `value` falls back to the stub that
                # says the material has no scalar at all.
                orders=(
                    _form_order_zero(),
                    _form_order_one(),
                    _form_order_two(),
                ),
            )
            for dim, system in systems_by_dim.items()
        }
        header, source = _residual_op(
            material, elements, c_abi_header, form_collections, abi_sources
        )
    elif not equations:
        raise ValueError("generated Op wrappers require at least one equation")
    elif equations[0].name:
        raise ValueError("single-equation generated Op wrappers require an unnamed equation")
    elif equations[0].is_energy:
        # An energy system and a residual system take their merit from
        # different places, and a scheme's separable term has to arrive by the
        # matching route.  A residual system reduces node-wise, so
        # `Function::value` is `0.5*||gradient||^2` and the term is already in
        # it through the gradient the coupled wrapper forwards -- adding a
        # potential there would be adding a potential to a norm.  An energy
        # system reduces element-wise, so `Function::value` sums potentials and
        # the term has to contribute *its* potential, through `value_steps`,
        # which is what a line search evaluates at each trial step.
        #
        # The coupled wrapper forwards gradient, apply and hessian_bsr but no
        # potential, because it is always node-wise and has none to forward.
        # This wrapper would need that forwarding and does not have it yet, so
        # the case is refused here rather than generated half-applied: the
        # residual would carry the scheme and the energy would not, and a line
        # search would minimise a merit that is not the residual's.
        if _has_time_rate(material):
            raise ValueError(
                "%s is an energy system carrying a time rate, which is not "
                "supported yet: the scheme's separable term contributes a "
                "potential that this wrapper does not add to `value_steps`, so "
                "the energy merit would be missing what the residual has. "
                "Model it as a coupled energy/residual system, which takes the "
                "node-wise merit and forwards the term through the gradient."
                % material.name
            )
        form_collections = _single_equation_form_collections(systems_by_dim, equations[0])
        header, source = _hyperelastic_op(
            material, elements, c_abi_header, form_collections, abi_sources,
            quadrature_points=quadrature_points,
        )
    elif equations[0].is_residual:
        form_collections = _single_equation_form_collections(systems_by_dim, equations[0])
        measures = {collection.measure for collection in form_collections.values()}
        if measures == {"ds"}:
            header, source = _boundary_residual_op(
                material, elements, c_abi_header, form_collections
            )
        elif "ds" in measures:
            raise ValueError("generated residual Op wrappers cannot mix dx and ds forms yet")
        else:
            header, source = _residual_op(
                material, elements, c_abi_header, form_collections, abi_sources
            )
    else:
        raise ValueError("unsupported generated Op equation form")
    source = _drop_uncalled_helpers(source)
    wrapper_header = _op_path("sfem_%s.hpp" % _op_file_stem(material))
    wrapper_source = _op_path("sfem_%s.cpp" % _op_file_stem(material))
    registration_source = _op_path("sfem_%s_registration.cpp" % _op_file_stem(material))
    files = {
        wrapper_header: header,
        wrapper_source: source,
        registration_source: _registration_source(material, wrapper_header),
    }
    files.update(dispatch_sources)
    files.update(element_api_sources)
    if c_abi_header:
        c_abi_path = _op_path(c_abi_header)
        files[c_abi_path] = _c_abi_header(material, abi_sources)
        files[_op_path("sfem_%s_manifest.json" % _op_file_stem(material))] = _op_manifest(
            material,
            abi_sources,
            wrapper_header,
            wrapper_source,
            registration_source,
            c_abi_path,
            element_api_sources,
        )
    _verify_generated_calls(files, abi_sources, declared_signatures)
    return files


def _call_argument_count(source, start):
    """How many top-level arguments the call beginning at ``start`` passes.

    ``start`` indexes the opening parenthesis.  Returns ``None`` if the call is
    unterminated, which means this was not a call at all.
    """
    depth = 0
    for index in range(start, len(source)):
        char = source[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return len(_split_c_parameters(source[start + 1 : index]))
    return None


def _verify_declaration_matches_recovery(declared_signatures, recovered):
    """The extraction, checked against signatures whose shape is known.

    Not the whole parser: see the note at the call site for what this does and
    does not establish.
    """
    disagreements = []
    for name, declared in sorted((declared_signatures or {}).items()):
        parsed = recovered.get(name)
        if parsed is None or parsed.declaration is None:
            continue
        declared_names = [parameter.name for parameter in declared.parameters]
        parsed_names = [parameter.name for parameter in parsed.parameters]
        if declared_names != parsed_names:
            disagreements.append(
                "%s: declared %s, recovered %s"
                % (name, declared_names, parsed_names)
            )
            continue
        declared_extents = [parameter.extent for parameter in declared.parameters]
        parsed_extents = [parameter.extent for parameter in parsed.parameters]
        if declared_extents != parsed_extents:
            disagreements.append(
                "%s: array extents declared %s, recovered %s"
                % (name, declared_extents, parsed_extents)
            )
    if disagreements:
        raise ValueError(
            "the C ABI recovery disagrees with what was declared:\n    %s"
            % "\n    ".join(disagreements)
        )


def _verify_generated_calls(files, abi_sources, declared_signatures=None):
    """Every call the wrapper makes must match the kernel it calls.

    The wrapper and the kernels are written by different layers that derive the
    ABI separately, so a wrapper can be emitted that cannot possibly compile --
    and for Stokes and poro-hyperelasticity, one was, on every generation, for
    as long as those materials have existed.  Nothing noticed because nothing
    in the framework compiles a generated wrapper: the byte-identity snapshot
    and the reproducibility gate both operate on kernels, and the wrapper
    syntax check in run_m9_regression.sh skips itself whenever ryml.hpp is
    absent, which in a bare worktree is always.

    Arity is a weaker statement than the compiler's, and it is available here,
    now, with no build tree and no dependencies -- which is what makes it worth
    having.  It is checked at generation rather than in a test because a
    wrapper that cannot compile should not reach disk: the failure belongs
    where the mistake is, not three steps downstream in somebody's build.

    See ARCHITECTURE.html OP 16 for why the two layers disagree in the first
    place and what would make the disagreement unrepresentable.
    """
    # Both views, because they cover different files.  The private view skips
    # everything under `op/`, and the public entry points a wrapper actually
    # calls are defined in the generated `_dispatch.cpp` sources, which live
    # there -- so checking only the private view silently checks nothing for
    # the mixed-order materials, which is how this check first passed while the
    # defect it exists to catch was still present.
    signatures = dict(_c_abi_signatures(abi_sources))
    signatures.update(_c_abi_signatures(abi_sources, public_only=True))
    # Where both exist they must agree.  The dispatch entry points are authored
    # here from `group["params"]` and also recovered from the text they were
    # printed as, so this compares the recovery against a known answer, on
    # fifty to a hundred signatures per material, every generation.
    #
    # What it covers is the extraction: locating a declaration in the emitted
    # source and splitting its parameter list back out.  Verified by injection
    # -- dropping a parameter during extraction is caught.  What it does not
    # cover is `_parse_c_parameter`, because both sides go through it, so a
    # defect there moves declared and recovered together and cancels; dropping
    # every array extent is not caught.  That half is only covered by the
    # arity check downstream and by the compile spike.
    _verify_declaration_matches_recovery(declared_signatures, signatures)
    # What was declared then outranks what was parsed back.
    signatures.update(declared_signatures or {})
    if not signatures:
        return
    mismatches = []
    for path, source in sorted(files.items()):
        if not path.endswith(".cpp"):
            continue
        for name, signature in signatures.items():
            expected = len(signature.parameters)
            marker = "%s(" % name
            index = source.find(marker)
            while index >= 0:
                before = source[index - 1] if index else " "
                # Skip a longer name that merely ends with this one.
                if before.isalnum() or before == "_":
                    index = source.find(marker, index + len(marker))
                    continue
                actual = _call_argument_count(source, index + len(name))
                if actual is not None and actual != expected:
                    mismatches.append(
                        "%s calls %s with %d argument(s); it takes %d"
                        % (path, name, actual, expected)
                    )
                index = source.find(marker, index + len(marker))
    if mismatches:
        raise ValueError(
            "generated wrapper does not match the kernels it calls:\n    %s"
            % "\n    ".join(sorted(set(mismatches)))
        )


def _registration_entries_from_manifests(manifests):
    entries = []
    seen_operators = set()
    for manifest in manifests:
        if isinstance(manifest, str):
            manifest = json.loads(manifest)
        with use_target(target_for_name(manifest.get("target"))):
            _validate_op_manifest(manifest)
        registration = manifest["registration"]
        operator_name = registration["operator_name"]
        if operator_name in seen_operators:
            raise ValueError(
                "generated Op manifest registration operator '%s' is duplicated"
                % operator_name
            )
        seen_operators.add(operator_name)
        entries.append(
            (
                operator_name,
                registration["function"].replace("sfem::", ""),
            )
        )
    return tuple(sorted(entries))


def _validate_op_manifest(manifest):
    if not isinstance(manifest, dict):
        raise TypeError("generated Op manifest must be a JSON object")
    if manifest.get("schema") != "sfem.generated_op_manifest.v1":
        raise ValueError("generated Op manifest has unsupported schema")

    material = manifest.get("material")
    op_name = manifest.get("op_name")
    if not _nonempty_string(material):
        raise ValueError("generated Op manifest requires a material name")
    if not _nonempty_string(op_name):
        raise ValueError("generated Op manifest requires an op_name")

    wrapper = _required_mapping(manifest, "wrapper")
    _required_string(wrapper, "header", "generated Op manifest wrapper")
    _required_string(wrapper, "source", "generated Op manifest wrapper")
    _required_string(wrapper, "c_abi_header", "generated Op manifest wrapper")

    registration = _required_mapping(manifest, "registration")
    _required_string(registration, "source", "generated Op manifest registration")
    function = _required_string(registration, "function", "generated Op manifest registration")
    operator_name = _required_string(
        registration,
        "operator_name",
        "generated Op manifest registration",
    )
    if operator_name != op_name:
        raise ValueError("generated Op manifest registration operator_name must match op_name")
    if not function.startswith("sfem::"):
        raise ValueError("generated Op manifest registration function must be namespace-qualified")

    factory = _required_mapping(manifest, "factory")
    _required_string(factory, "class", "generated Op manifest factory")
    _required_string(factory, "create", "generated Op manifest factory")
    _required_string(factory, "create_from_yaml", "generated Op manifest factory")

    include_paths = manifest.get("generated_include_paths")
    if not isinstance(include_paths, (list, tuple)) or not include_paths:
        raise ValueError("generated Op manifest requires generated_include_paths")
    if not all(_nonempty_string(path) for path in include_paths):
        raise ValueError("generated Op manifest include paths must be strings")

    c_abi = manifest.get("c_abi")
    if not isinstance(c_abi, (list, tuple)) or not c_abi:
        raise ValueError("generated Op manifest requires c_abi declarations")
    c_abi_names = _validate_manifest_c_abi(c_abi)
    _validate_manifest_runtime_operations(manifest.get("runtime_operations"), c_abi_names)


def _validate_manifest_c_abi(c_abi):
    names = set()
    for index, entry in enumerate(c_abi):
        if not isinstance(entry, dict):
            raise ValueError("generated Op manifest c_abi entry %d must be an object" % index)
        name = _required_string(entry, "name", "generated Op manifest c_abi entry")
        declaration = _required_string(
            entry,
            "declaration",
            "generated Op manifest c_abi entry",
        )
        if name in names:
            raise ValueError("generated Op manifest c_abi function '%s' is duplicated" % name)
        if 'extern "C"' not in declaration or not declaration.rstrip().endswith(";"):
            raise ValueError(
                "generated Op manifest c_abi function '%s' must be an extern C declaration"
                % name
            )
        if _c_abi_function_name(declaration) != name:
            raise ValueError(
                "generated Op manifest c_abi function '%s' does not match its declaration"
                % name
            )
        names.add(name)
    return names


def _validate_manifest_runtime_operations(runtime_operations, c_abi_names):
    if not isinstance(runtime_operations, (list, tuple)) or not runtime_operations:
        raise ValueError("generated Op manifest requires runtime_operations")
    for operation in runtime_operations:
        if not isinstance(operation, dict):
            raise ValueError("generated Op manifest runtime operation must be an object")
        _required_string(operation, "name", "generated Op manifest runtime operation")
        variants = operation.get("variants")
        if not isinstance(variants, (list, tuple)) or not variants:
            raise ValueError("generated Op manifest runtime operation requires variants")
        for variant in variants:
            if not isinstance(variant, dict):
                raise ValueError("generated Op manifest runtime variant must be an object")
            _required_string(variant, "variant", "generated Op manifest runtime variant")
            _required_string(variant, "scalar_type", "generated Op manifest runtime variant")
            function = _required_string(
                variant,
                "function",
                "generated Op manifest runtime variant",
            )
            _required_string(variant, "target", "generated Op manifest runtime variant")
            # `runtime_operations` names the symbol a caller dials, which is
            # the emitted one; `c_abi` keys on the logical name, because that is
            # what `plans/conventions` can parse.  The two sections are the same
            # set through the target, not by string equality.
            if _logical_entry_point_name(function) not in c_abi_names:
                raise ValueError(
                    "generated Op manifest runtime function '%s' is not declared in c_abi"
                    % function
                )


def _required_mapping(mapping, key):
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise ValueError("generated Op manifest requires %s metadata" % key)
    return value


def _required_string(mapping, key, context):
    value = mapping.get(key)
    if not _nonempty_string(value):
        raise ValueError("%s requires %s" % (context, key))
    return value


def _nonempty_string(value):
    return isinstance(value, str) and bool(value)


def _registration_aggregate_header(function_name):
    return """#pragma once

namespace sfem {
  void %(function)s();
}  // namespace sfem
""" % {
        "function": function_name,
    }


def _registration_aggregate_source(header_name, function_name, entries):
    declarations = "\n".join("  void %s();" % function for _, function in entries)
    calls = "\n".join("    %s();" % function for _, function in entries)
    if declarations:
        declarations += "\n"
    if calls:
        calls += "\n"
    return """#include "%(header)s"

namespace sfem {
%(declarations)s
  void %(function)s() {
%(calls)s  }
}  // namespace sfem
""" % {
        "header": header_name,
        "declarations": declarations,
        "function": function_name,
        "calls": calls,
    }


def _systems_by_dim(material, elements):
    systems = getattr(material, "systems", None)
    if systems is None:
        raise TypeError("generated Op wrappers require a CodeGenerator with equation systems")
    return {
        dim: systems.for_dim(dim)
        for dim in sorted({_element_dim(element) for element in elements})
    }


def _representative_equations(systems_by_dim):
    first_dim = next(iter(sorted(systems_by_dim)))
    return tuple(systems_by_dim[first_dim].equations)


def _single_equation_form_collections(systems_by_dim, representative_equation):
    orders = _equation_form_orders(representative_equation)
    collections = {}
    for dim, system in systems_by_dim.items():
        equations = tuple(system.equations)
        if len(equations) != 1:
            raise ValueError("single-equation generated Op wrappers require one equation per dimension")
        collections[dim] = system.form_collection(equations[0], orders=orders)
    return collections


def _equation_form_orders(equation):
    if equation.is_energy:
        orders = [_form_order_zero()]
        for kernel in equation.kernels:
            if kernel == "objective":
                orders.append(_form_order_zero())
            elif kernel == "gradient":
                orders.append(_form_order_one())
            elif kernel == "apply":
                orders.append(_form_order_two())
        return tuple(dict.fromkeys(orders))
    if equation.is_residual:
        return (_form_order_zero(), _form_order_one(), _form_order_two())
    raise ValueError("unsupported equation form")


def _emits_inexact_apply(material):
    """Whether this generation publishes the inexact-apply family at all.

    The material has to want it and the target has to be able to lower it.  The
    declaration used to ask only the first, so a device `Op` declared three
    overrides whose definitions the backend never emitted.
    """
    return bool(getattr(material, "inexact_apply", False)) and current_target().supports_inexact_apply()


#: The products on the threads of a caller's region (`Op::team_supported`), where the
#: operator's kernels have `_team` twins (`_team_product`).
_HEADER_TEAM_METHODS = {
    False: "",
    True: """
    bool team_supported() const override;
    int team_prepare() override;
    int team_apply(const Team &team,
                   const real_t *const x,
                   const real_t *const h,
                   real_t *const out,
                   const ElementScope scope) override;""",
}


def _hyperelastic_apply_head(op, team, publishes_inexact):
    """The pieces of the hyperelastic `apply` that differ for a team: the method's head, how it
    reaches the inertia (and waits for it: the kernels write other threads' rows), and the
    methods a team operator adds -- the plain `apply` one region around `team_apply`."""
    if not team:
        return {
            "apply_head": """  int %s::apply(const real_t *const x,
                      const real_t *const h,
                      real_t *const out) {
    SFEM_TRACE_SCOPE("%s::apply");""" % (op, op),
            "apply_term_condition": "auto term = time_scheme_term(impl_->time_scheme)",
            "apply_term_call": "term->apply(x, h, out)",
            "apply_term_barrier": "",
            "apply_domain_range": "",
            "apply_team_methods": "",
        }
    prepare_inexact = _TEAM_PREPARE_INEXACT[bool(publishes_inexact)]
    return {
        "apply_head": """  int %s::team_apply(const Team &team,
                      const real_t *const x,
                      const real_t *const h,
                      real_t *const out,
                      const ElementScope scope) {""" % op,
        # The inertia is nodal: applied once, with the elements away from the interface.
        "apply_term_condition": (
            "auto term = time_scheme_term(impl_->time_scheme); term && scope != ElementScope::SHARED_AND_AURA"
        ),
        "apply_term_call": "term->team_apply(team, x, h, out, scope)",
        "apply_term_barrier": "\n      team.barrier();",
        "apply_domain_range": "\n      const ElementRange range = element_range(*mesh, *domain.block, scope);",
        "apply_team_methods": """
  int %(op)s::apply(const real_t *const x,
                      const real_t *const h,
                      real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::apply");
    return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
      return team_apply(team, x, h, out, ElementScope::ALL);
    });
  }

  bool %(op)s::team_supported() const {
    auto term = time_scheme_term(impl_->time_scheme);
    return !term || term->team_supported();
  }

  int %(op)s::team_prepare() {
    impl_->domains->prepare_views();
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->team_prepare() != SFEM_SUCCESS) return SFEM_FAILURE;
    }
%(prepare_inexact)s    return SFEM_SUCCESS;
  }
""" % {"op": op, "prepare_inexact": prepare_inexact},
    }


#: The packed views the stored-tangent traversal reads, made before the region: making
#: one allocates its ghost buffer.
_TEAM_PREPARE_INEXACT = {
    False: "",
    True: """    if (!impl_->inexact.assembled() && impl_->space->has_packed_mesh()) {
      auto mesh = impl_->space->packed_mesh();
      impl_->domains->iterate([&](const OpDomain &domain) {
        const int block = packed_block_id_for_domain(*mesh, domain);
        if (block >= 0) impl_->inexact.packed_view(*mesh, block, 3);
        return SFEM_SUCCESS;
      });
    }
""",
}


#: What a team product adds to the plain one's calls: the domain's elements in the scope it
#: was asked for (`ElementScope`), after the element count of a kernel walking the mesh;
#: the packed traversal, which walks packs, only for the whole mesh.
_TEAM_RANGE_ARGUMENTS = ("range.begin", "range.end")
_TEAM_PACKED_GUARD = "scope == ElementScope::ALL && "


def _bind_team_views(source, op):
    """The team bodies of `op` (`team_apply`, `team_inexact_apply`) bind what they read by
    reference: every thread of the region runs them, and a copied shared pointer or buffer is
    a reference count all of them contend on (+25 us per product measured on a 1 ms operator).
    The plain bodies run on one thread and keep their copies."""
    for method in ("team_apply", "team_inexact_apply"):
        start = source.find("  int %s::%s(" % (op, method))
        if start < 0:
            continue
        end = source.index("\n  }\n", start)
        body = source[start:end]
        body = re.sub(
            r"\bauto (\w+) = impl_->space->(mesh|packed_mesh)\(\);",
            r"const auto &\1 = impl_->space->\2();",
            body,
        )
        body = re.sub(
            r"\bauto (\w+) = packed->(\w+)\(packed_block\);",
            r"const auto &\1 = packed->\2(packed_block);",
            body,
        )
        body = re.sub(
            r"\bauto (\w+) = std::static_pointer_cast<([\w:]+)>\(\s*domain\.user_data\);",
            r"auto *const \1 = static_cast<\2 *>(domain.user_data.get());",
            body,
        )
        source = source[:start] + body + source[end:]
    return source


def _team_product(plain, team, what):
    """Whether an operator's product is published for a team: its body with the `_team`
    twins (`team`) against the plain one.  The twins are found by name, and a missing name
    sends a dispatch body quietly down another path (`_c_abi_function_exists`), so the team
    body must be the plain one call for call: anything else is a generator defect.  Asked on
    a target that has team regions only; elsewhere there are no twins to call."""
    if team == plain:
        return False
    stripped = team.replace(ABI_TEAM_TAIL + "(", "(")
    stripped = stripped.replace(", %s" % ", ".join(_TEAM_RANGE_ARGUMENTS), "").replace(_TEAM_PACKED_GUARD, "")
    if stripped != plain:
        import difflib

        raise ValueError(
            "%s: the team product does not call the plain one's kernels:\n%s"
            % (what, "\n".join(difflib.unified_diff(plain.splitlines(), stripped.splitlines(), lineterm="", n=1)))
        )
    return True


def _inexact_declarations(material, publishes_inexact, team=False):
    """The stored-tangent methods, where the material generates the kernels for them.

    `Op` declares them with defaults that refuse, so an Op that does not
    generate the split simply does not override them and callers see
    `inexact_supported() == false`.  Nothing else changes shape.

    Declared exactly where they are defined: a material that asks for the split
    but generates no element that has one (a TRI3-only generation) declares
    nothing, rather than overrides no source defines.
    """
    if not (_emits_inexact_apply(material) and publishes_inexact):
        return ""
    return """
    bool inexact_supported() const override;
    bool tangent_is_symmetric() const override;
    void set_inexact_options(const InexactOptions &options) override;
    int inexact_update(const real_t *const x) override;
    int inexact_apply(const real_t *const h, real_t *const out) override;
    std::size_t inexact_bytes() const override;
    int inexact_diag(real_t *const diag) override;
    bool set_inexact_extra(const inexact::DiagonalExtra *extra, const bool overwrite) override;""" + _INEXACT_TEAM_DECLARATION[bool(team)]


_INEXACT_TEAM_DECLARATION = {
    False: "",
    True: """
    int team_inexact_apply(const Team &team,
                           const real_t *const h,
                           real_t *const out,
                           const ElementScope scope) override;""",
}


#: The projected tangent's switch (`Op::set_tangent_projection`), where the
#: material publishes the projected BSR assembly (`_projected_tangent_elements`).
_HEADER_TANGENT_PROJECTION_METHODS = {
    False: "",
    True: """
    bool tangent_projection_supported() const override;
    void set_tangent_projection(const bool on) override;""",
}


#: The cached geometry's bytes (`Op::geometry_bytes`), where the Op keeps an
#: `AffineGeometryCache`.
_HEADER_GEOMETRY_BYTES_METHODS = {
    False: "",
    True: """
    std::size_t geometry_bytes() const override;""",
}


def _geometry_bytes_definition(op_name):
    """The cached geometry's bytes over the Op's domains."""
    return """
  std::size_t %(op)s::geometry_bytes() const {
    std::size_t bytes = 0;
    for (const auto &entry : impl_->domains->domains()) {
      if (auto cache = std::static_pointer_cast<AffineGeometryCache>(entry.second.user_data)) bytes += cache->bytes();
    }
    return bytes;
  }
""" % {"op": op_name}


def _projected_tangent_elements(material, kernel_sources):
    """The mesh elements whose BSR assembly is also published on the tangent
    projected to positive semidefinite (`MatrixFormatPlan.tangent_projection`):
    those the `hessian_bsr_psd` dispatches switch on, none where it was not asked
    for."""
    return tuple(
        sorted(
            {
                element
                for dim in (2, 3)
                for geometry in ("i", "a")
                for element in _c_abi_public_dispatch_case_elements(
                    kernel_sources, "%s_hessian_bsr_psd_%dd_%s_msoa" % (material.name, dim, geometry)
                )
            }
        )
    )


def _tangent_projection_definitions(op_name, elements):
    """The switch's definitions: supported where every element of the space has
    the projected assembly; on, the BSR assembly takes it."""
    if not elements:
        return ""
    return """
  bool %(op)s::tangent_projection_supported() const {
    for (auto type : impl_->space->element_types()) {
      if (!(%(condition)s)) return false;
    }
    return true;
  }

  void %(op)s::set_tangent_projection(const bool on) { impl_->project_tangent = on; }
""" % {"op": op_name, "condition": _element_condition("type", elements)}


def _tangent_is_constant(form_collections):
    """Whether the material is linear: its tangent, the 2-form, reads no state.

    The 2-form is written in the directions and the parameters, and in the
    state wherever the material is nonlinear -- the variables the form layer
    derives from the fields (the deformation gradient) or the field components
    themselves.  A tangent free of both is the same at every state, so the
    residual is affine in it, which is what `Op::is_linear` promises: one
    linear solve is the whole of a solve.  No 2-form, no claim.
    """
    import sympy as sp

    from codegen.framework.forms.forms import FormOrder

    if not form_collections:
        return False
    for collection in form_collections.values():
        state = {str(symbol) for symbol in getattr(collection, "variables", ())}
        for field in collection.fields:
            components = int(getattr(field, "components", 1) or 1)
            for component in range(components):
                state.add("%s%d" % (field.name, component))
                state.add("%s[%d]" % (field.name, component))
        tangents = [form for form in getattr(collection, "forms", ()) if getattr(form, "order", None) is FormOrder.TWO]
        if not tangents:
            return False
        for form in tangents:
            if any(str(symbol) in state for symbol in sp.sympify(form.expression).free_symbols):
                return False
    return True


def _header(material, residual, publishes_value_steps=None, node_wise=False,
            holds_time_scheme=None, relaxes=False, state_independent=False, linear=False,
            publishes_inexact=False, team=False, projects_tangent=False, caches_geometry=False,
            point_fields=False, caches_load=False, assembles_block_diagonal=False,
            scalar_field=False):
    """The Op's declared interface.

    ``publishes_value_steps`` says whether this Op offers the Newton
    line-search 0-form.  It used to be spelled ``not residual``, which is true
    for the two single-equation paths -- an energy has an objective, a residual
    was never given one -- and false for a coupled Op, which has an energy
    equation and therefore a perfectly good objective, generates the
    ``objective_steps`` kernels for it, and then did not declare the method
    that would call them.  Adding a residual block to an energy material
    silently removed its line search.

    Whether the method is published is a question about the forms the material
    lowered to, not about which ``add_*`` call produced them, so it is asked
    separately here.  The default keeps the two single-equation paths spelling
    it the way they always have.
    """
    # `node_wise` replaces the line-search method with the declaration that
    # says why there is none: the operator's 0-form is a norm, `Function`
    # reduces it over the residual it assembles, and an operator that answered
    # `value_steps` here would be norming its own residual instead.
    if publishes_value_steps is None:
        publishes_value_steps = not residual
    extra = """
    int update(const real_t *const x) override;
    int update(const real_t *const previous, const real_t *const current) override;
    void set_field(const char *name,
                       const std::shared_ptr<Buffer<real_t>> &values,
                       int component) override;""" if residual else ""
    value_steps = """
    int value_steps(const real_t *x,
            const real_t *h,
            const int nsteps,
            const real_t *const steps,
            real_t *const out) override;""" if publishes_value_steps else ""
    # Every operator answers, because `Op::energy_or_potential_based` is pure:
    # both answers are common and a wrong one is silent.  A system whose 0-form
    # is a norm has no potential to add to anyone's sum; every other kind does.
    value_steps += """
    bool energy_or_potential_based() const override { return %s; }""" % (
        "false" if node_wise else "true"
    )
    # A residual that does not read the state -- a forcing, linear work -- says
    # so, as the boundary forcings do: its Jacobian is zero, and the line search
    # assembles it once instead of at every trial step.
    if state_independent:
        value_steps += """
    bool residual_depends_on_state() const override { return false; }"""
    # A material with a rate must hold a scheme, because its kernels cannot be
    # evaluated without the shift and the history.  An energy material may hold
    # one without having a rate at all: the scheme's separable term is a
    # potential, and adding it here is what makes `f->add_operator(material)`
    # the whole of a dynamic problem instead of the half that forgets the
    # inertia.
    holds_scheme = _has_time_rate(material) if holds_time_scheme is None else holds_time_scheme
    matrix_methods = """
    int hessian_bsr(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            real_t *const values) override;
    int hessian_bsr_typed(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            const enum smesh::PrimitiveType values_type,
            void *const values) override;
""" if residual else """
    int hessian_bsr(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            real_t *const values) override;
    int hessian_bsr_typed(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            const enum smesh::PrimitiveType values_type,
            void *const values) override;
    int hessian_block_diag_sym(const real_t *const x,
                                   real_t *const values) override;"""
    # The method is declared for every energy; the kernels behind it exist where the material asked.
    if assembles_block_diagonal:
        matrix_methods += """
    bool hessian_block_diag_sym_supported() const override { return true; }"""
        # A scalar field's blocks are the diagonal, what a Jacobi smoother asks for.
        if scalar_field:
            matrix_methods += """
    int hessian_diag(const real_t *const x, real_t *const values) override {
      return hessian_block_diag_sym(x, values);
    }"""
    return """#pragma once

#include "sfem_Op.hpp"
#include "sfem_NeumannConditions.hpp"
%(time_scheme_include)s%(relaxation_include)s%(point_fields_include)s
namespace sfem {
  class %(op)s final : public Op%(time_scheme_base)s%(relaxation_base)s%(point_fields_base)s {
  public:
    static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space);

    explicit %(op)s(const std::shared_ptr<FunctionSpace> &space);
    ~%(op)s() override;

    const char *name() const override { return "%(op)s"; }
    //! Where this `Op` runs, which the `Function` above it needs in order to
    //! allocate anything the `Op` will write.  `Op::execution_space` defaults
    //! to the host and the device wrapper did not override it, so
    //! `Function::execution_space` reported the host for a device `Op` and
    //! `Function::node_wise_merit` allocated its residual there -- which the
    //! device `gradient` then `atomicAdd`ed into.  `compute-sanitizer`:
    //! "Invalid __global__ atomic of size 8 bytes ... Address 0x3aa240f8 is
    //! out of bounds".
    ExecutionContext execution_context() const override { return %(execution_context)s; }%(gradient_recordable)s
    bool is_linear() const override { return %(linear)s; }
    ptrdiff_t n_dofs_domain() const override;
    ptrdiff_t n_dofs_image() const override;
    double flops_value() const override;
    double flops_gradient() const override;
    double flops_apply() const override;
    size_t memory_traffic_bytes_value() const override;
    size_t memory_traffic_bytes_gradient() const override;
    size_t memory_traffic_bytes_apply() const override;

    int initialize(const std::vector<std::string> &block_names = {}) override;%(extra)s%(time_scheme_declaration)s
    int gradient(const real_t *const x, real_t *const out) override;
    int apply(const real_t *const x,
                  const real_t *const h,
                  real_t *const out) override;%(team_methods)s
    int value(const real_t *x, real_t *const out) override;%(value_steps)s%(inexact_methods)s%(tangent_projection_methods)s%(relaxation_declarations)s%(point_fields_declarations)s
    int hessian_crs(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            real_t *const values) override;%(matrix_methods)s
    void set_option(const std::string &name, bool val) override;
    void set_value_in_block(const std::string &block_name,
                const std::string &var_name,
                real_t value) override;
    std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &space) override;
#ifdef SFEM_ENABLE_RYAML
    std::shared_ptr<Op> create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                             const ryml::ConstNodeRef             &node) override;
#endif  // SFEM_ENABLE_RYAML

    //! The scalar type the kernels are asked for at run time.
    //!
    //! Mirrors GPULaplacian, which declares the same member with the same
    //! default and hands it to every kernel call.  SMESH_DEFAULT resolves
    //! to the build's real_t, so the default costs a caller nothing and is
    //! the common path rather than a fallback.  The Op interface itself is
    //! unchanged: its methods still take real_t*, which converts to void*
    //! at the call, exactly as gpu_laplacian_block_vector relies on.
    enum smesh::PrimitiveType real_type{smesh::SMESH_DEFAULT};
%(stream_member)s
  private:
%(load_methods)s    class Impl;
    std::unique_ptr<Impl> impl_;
  };
}  // namespace sfem
""" % {
        "op": _op_class_name(material),
        "execution_space": current_target().execution_space(),
        "execution_context": _op_execution_context(),
        "linear": "true" if linear else "false",
        "header_stem": _op_file_stem(material),
        "load_methods": _CACHED_LOAD_METHODS if caches_load else "",
        "stream_member": _op_stream_member(),
        "gradient_recordable": _gradient_recordable_declaration(holds_scheme),
        "extra": extra,
        "time_scheme_declaration": _HEADER_TIME_SCHEME_DECLARATION[holds_scheme],
        "time_scheme_base": _HEADER_TIME_SCHEME_BASE[holds_scheme],
        "time_scheme_include": _HEADER_TIME_SCHEME_INCLUDE[holds_scheme],
        "value_steps": value_steps,
        "matrix_methods": matrix_methods,
        "inexact_methods": _inexact_declarations(material, publishes_inexact, team),
        "tangent_projection_methods": _HEADER_TANGENT_PROJECTION_METHODS[bool(projects_tangent)]
        + _HEADER_GEOMETRY_BYTES_METHODS[bool(caches_geometry)],
        "team_methods": _HEADER_TEAM_METHODS[bool(team)],
        "relaxation_include": _HEADER_RELAXATION_INCLUDE[bool(relaxes)],
        "relaxation_base": _HEADER_RELAXATION_BASE[bool(relaxes)],
        "relaxation_declarations": _HEADER_RELAXATION_DECLARATIONS[bool(relaxes)],
        "point_fields_include": _HEADER_POINT_FIELDS_INCLUDE[bool(point_fields)],
        "point_fields_base": _HEADER_POINT_FIELDS_BASE[bool(point_fields)],
        "point_fields_declarations": _HEADER_POINT_FIELDS_DECLARATIONS[bool(point_fields)],
    }


#: A per-element stored-tangent header, `d3/<element>/<unit>_<element>_inexact.hpp`, or its
#: device twin in the element's `cuda/` folder.
_INEXACT_UNIT_HEADER = re.compile(r"^d3/([a-z0-9_]+)/(?:cuda/)?([a-z0-9_]+_inexact)\.(?:hpp|cuh)$")


def _inexact_units(kernel_sources):
    """`[(element label, struct, symmetric)]`, from the headers this generation emitted."""
    units = []
    for path, source in sorted((kernel_sources or {}).items()):
        match = _INEXACT_UNIT_HEADER.match(str(path).replace(os.sep, "/"))
        if not match:
            continue
        struct = re.search(r"^struct (?:__attribute__\(\(.*\)\) )?(\w+) \{", source, re.M)
        if struct is None or struct.group(1) != match.group(2):
            raise ValueError("%s does not define struct %s" % (path, match.group(2)))
        symmetric = "static constexpr bool symmetric = true;" in source
        units.append((match.group(1), match.group(2), symmetric))
    return units


def _inexact_includes(material, kernel_sources):
    """The library store and every element's unit header, where the split is generated."""
    if not _emits_inexact_apply(material):
        return ""
    units = _inexact_units(kernel_sources)
    if not units:
        return ""
    lines = ['#include "sfem_InexactStore.hpp"']
    lines.extend(_INEXACT_UNIT_ACCESS[_runs_on_device()](units))
    return "\n".join(lines) + "\n"


def _host_unit_includes(units):
    return ['#include "%s.hpp"' % struct for _label, struct, _symmetric in units]


def _device_unit_declarations(units):
    """A device operator is host code: it reaches each unit's stores through the
    factory its generated source defines (`emitters/inexact_codegen.py`)."""
    from codegen.framework.emitters.inexact_codegen import device_store_factory

    return (
        ["", "namespace sfem {", "  namespace codegen {"]
        + ["    %s;" % device_store_factory(struct) for _label, struct, _symmetric in units]
        + ["  }  // namespace codegen", "}  // namespace sfem"]
    )


#: How the operator reaches a unit's stores: their templates on the host, their
#: compiled factory on the device.
_INEXACT_UNIT_ACCESS = {False: _host_unit_includes, True: _device_unit_declarations}


def _inexact_impl_field(material, kernel_sources):
    """The stored tangents, one per domain, and the options they are built with."""
    if not _emits_inexact_apply(material) or not _inexact_units(kernel_sources):
        return ""
    return _INEXACT_STATE_FIELD[_runs_on_device()]


#: A device operator's stores are the device's.
_INEXACT_STATE_FIELD = {
    False: "    inexact::OpState inexact;\n",
    True: "    inexact::OpState inexact{EXECUTION_SPACE_DEVICE};\n",
}


def _inexact_parameter_value(name, holds_scheme):
    """Where one material constant of the stored tangent comes from, per domain.

    A rate's shift is the scheme's when one is attached, as in every other
    kernel of the operator; a relaxation group's step weight is the relaxation
    object's.
    """
    if holds_scheme and is_time_rate_shift(name):
        return (
            "impl_->time_scheme ? impl_->time_scheme->shift() : "
            'domain.parameters->require_real_value("%s")' % name
        )
    return _domain_parameter_value(name)


def _inexact_definitions(
    material,
    form_collections,
    kernel_sources,
    affine_condition,
    affine_cache,
    holds_scheme,
    previous_state,
    team=False,
    projects=False,
):
    """The stored-tangent methods, delegating to the library's stores.

    Everything material-specific is the generated unit header of each element
    (`emitters/inexact_codegen.py`): the operator only picks the unit for a
    domain's element, fills the material constants in the order the unit takes
    them, and hands the state, the geometry and the previous state over.  The
    store and the traversal are `src/frontend/ops/inexact/`'s.

    `affine_condition` and `affine_cache` say when this operator's exact apply
    reads the cached affine geometry and where it keeps it, so the stored
    tangent is evaluated on the geometry the exact one is.

    `projects`: the material publishes the projected tangent
    (`set_tangent_projection`); the stores take it too, projected per point at
    their set-up, so their applies are unchanged.
    """
    from codegen.framework.plans.point_tangent import (
        flux_form_for_collection,
        point_tangent_parameters,
        point_tangent_quadrature_fields,
    )

    if not _emits_inexact_apply(material):
        return ""
    units = _inexact_units(kernel_sources)
    if not units:
        return ""
    collection = (form_collections or {}).get(3)
    built = flux_form_for_collection(collection, 3) if collection is not None else None
    if built is None:
        raise ValueError(
            "%s emitted stored-tangent headers but has no three-dimensional flux" % material.name
        )
    parameters = point_tangent_parameters((built[0],))
    symmetric = {unit_symmetric for _label, _struct, unit_symmetric in units}
    if len(symmetric) != 1:
        raise ValueError("%s: the elements disagree on the tangent's symmetry" % material.name)
    if projects and not next(iter(symmetric)):
        raise ValueError("%s: a projected tangent is symmetric, the stored one is not" % material.name)
    op = _op_class_name(material)

    device = _runs_on_device()
    cases = "\n".join(
        "        case smesh::%s:\n"
        "          return %s;" % (label.upper(), _INEXACT_STORE_CALL[device] % struct)
        for label, struct, _symmetric in units
    )
    supported = "\n".join("        case smesh::%s:" % label.upper() for label, _struct, _symmetric in units)
    if parameters:
        parameter_lines = "      const real_t parameters[%d] = {\n%s};\n" % (
            len(parameters),
            ",\n".join(
                "          %s" % _inexact_parameter_value(name, holds_scheme) for name in parameters
            ),
        )
        parameter_pointer = "parameters"
    else:
        parameter_lines = ""
        parameter_pointer = "nullptr"
    inertia = (
        """    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->apply(impl_->inexact.state, h, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
"""
        if holds_scheme
        else ""
    )
    inertia_diagonal = (
        """    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_diag(impl_->inexact.state, diag) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
"""
        if holds_scheme
        else ""
    )
    previous = "      input.z = %s;\n" % previous_state if previous_state else ""
    fields = point_tangent_quadrature_fields((built[0],))
    if fields:
        previous += (
            "      const real_t *const quadrature[%d] = {%s};\n"
            "      input.quadrature = quadrature;\n"
            "      input.quadrature_stride = domain.block->n_elements();\n"
            % (
                len(fields),
                ", ".join(_quadrature_stream_source(name) for name, _c in fields),
            )
        )

    return """

  namespace {
    //! The store for a domain's element: the generated unit of that element, the
    //! library's container for the options' encoding.
    std::unique_ptr<InexactStore> create_inexact_store(const smesh::ElemType element_type,
                                                       const ptrdiff_t nelements,
                                                       const InexactOptions &options%(stream_parameter)s) {
      switch (element_type) {
%(cases)s
        default:
          return nullptr;
      }
    }

    bool inexact_element(const smesh::ElemType element_type) {
      switch (element_type) {
%(supported)s
          return true;
        default:
          return false;
      }
    }
  }  // namespace

  bool %(op)s::inexact_supported() const {
    if (impl_->space->mesh()->spatial_dimension() != 3) return false;
    for (const auto &entry : impl_->domains->domains()) {
      if (!inexact_element(entry.second.element_type)) return false;
    }
    return true;
  }

  bool %(op)s::tangent_is_symmetric() const { return %(symmetric)s; }

  void %(op)s::set_inexact_options(const InexactOptions &options) {
    options.validate();
    impl_->inexact.options = options;
    impl_->inexact.stores.clear();
    impl_->inexact.bsr.reset();
  }

  std::size_t %(op)s::inexact_bytes() const { return impl_->inexact.bytes(); }

  int %(op)s::inexact_diag(real_t *const diag) {
    SFEM_TRACE_SCOPE("%(op)s::inexact_diag");
%(inertia_diagonal)s    if (impl_->inexact.assembled()) return impl_->inexact.diagonal_bsr(diag);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      auto store = impl_->inexact.stores.find(domain.block.get());
      if (store == impl_->inexact.stores.end() || !store->second) {
        SFEM_ERROR("%(op)s::inexact_diag requires inexact_update first\\n");
        return SFEM_FAILURE;
      }
      store->second->diagonal(domain.block->n_elements(), element_connectivity(domain), 3, diag);
      return SFEM_SUCCESS;
    });
  }

  bool %(op)s::set_inexact_extra(const inexact::DiagonalExtra *extra, const bool overwrite) {
    return impl_->inexact.set_extra(extra, overwrite);
  }

  int %(op)s::inexact_update(const real_t *const x) {
    SFEM_TRACE_SCOPE("%(op)s::inexact_update");
    auto mesh = impl_->space->mesh();
    impl_->inexact.state = x;
%(stream_binding)s    if (impl_->inexact.assembled()) {
      // The material's tangent alone: the inertia is applied beside the store (inexact_apply).
      impl_->inexact.assembles_window_rows = %(bsr_window_rows)s;
%(bsr_inertia)s      return impl_->inexact.update_bsr(
          impl_->space->element_node_graph(),
          tangent_is_symmetric(),
          [&](const count_t *rowptr, const idx_t *colidx, smesh::PrimitiveType type, void *values) {
            const InertiaLeftOut material_only;
            return hessian_bsr_typed(x, rowptr, colidx, type, values);
          }%(bsr_inertia_argument)s);
    }
    return impl_->domains->iterate([&](const OpDomain &domain) {
      auto &store = impl_->inexact.stores[domain.block.get()];
      if (!store) {
        store = create_inexact_store(domain.element_type, domain.block->n_elements(), impl_->inexact.options%(stream_argument)s);
        if (!store) {
          SFEM_ERROR("%(op)s::inexact_update has no stored tangent for element %%d\\n", (int)domain.element_type);
          return SFEM_FAILURE;
        }
      }
%(parameter_lines)s      inexact::SetupInput input;
      input.nelements = domain.block->n_elements();
      input.elements = element_connectivity(domain);
      auto cache = std::static_pointer_cast<AffineGeometryCache>(domain.user_data);
      if ((%(affine_condition)s) && cache && cache->%(affine_cache)s) {
        input.adjugate = reinterpret_cast<const geom_t *const *>(cache->%(affine_cache)s->adjugate_components());
        input.determinant = reinterpret_cast<const geom_t *>(cache->%(affine_cache)s->jacobian_determinant()->data());
      } else {
        input.points = element_points(mesh);
      }
      input.parameters = %(parameter_pointer)s;
      input.u_stride = 3;
      input.u = x;
%(previous)s%(projection)s      store->update(input);
      return SFEM_SUCCESS;
    });
  }

%(inexact_apply_methods)s""" % {
        "op": op,
        "cases": cases,
        "supported": supported,
        "symmetric": "true" if symmetric.pop() else "false",
        "parameter_lines": parameter_lines,
        "parameter_pointer": parameter_pointer,
        "affine_condition": affine_condition,
        "affine_cache": affine_cache,
        "previous": previous,
        "projection": "      input.project = impl_->project_tangent;\n" if projects else "",
        "inertia": inertia,
        "inertia_diagonal": inertia_diagonal,
        "bsr_inertia": _INEXACT_BSR_INERTIA[bool(holds_scheme)],
        # Whether the BSR assembly visits only the rows of a window's graph (owner computes on the host):
        # then the host store assembles by windows, otherwise in one piece.
        "bsr_window_rows": "true"
        if any(
            _node_to_element_args(kernel_sources, "%s_hessian_bsr_%dd_%s_msoa" % (material.name, dim, geometry))
            for dim in (2, 3)
            for geometry in ("i", "a")
        )
        else "false",
        "bsr_inertia_argument": ", inertia" if holds_scheme else "",
        "stream_parameter": _INEXACT_STREAM_PARAMETER[device],
        "stream_argument": _INEXACT_STREAM_ARGUMENT[device],
        "stream_binding": _INEXACT_STREAM_BINDING[device],
        "packed_view": _INEXACT_PACKED_VIEW[device],
        "inexact_apply_methods": _INEXACT_APPLY_METHODS[bool(team) and not device] % {
            "op": op,
            "inertia": inertia,
            "team_inertia": _INEXACT_TEAM_INERTIA[bool(holds_scheme)],
            "inertia_after_bsr": "".join("  " + line + "\n" for line in inertia.splitlines()),
            "team_inertia_before_bsr": "".join("  " + line + "\n" for line in _INEXACT_TEAM_INERTIA[bool(holds_scheme)].splitlines()),
            "packed_view": _INEXACT_PACKED_VIEW[device],
        },
    }


#: `inexact_apply`: the stores applied in turn, or -- for an operator published for a team
#: -- by the threads of the caller's region (`team_inexact_apply`), the plain method one region
#: around it.  A domain's store writes other threads' rows, so it waits for the one before;
#: the inertia writes the thread's own and goes first, as it does in the plain order.
_INEXACT_APPLY_METHODS = {
    False: """  int %(op)s::inexact_apply(const real_t *const h, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::inexact_apply");
    // The assembled store holds the material's tangent, a diagonal inertia in its pass
    // (inertia_fused); any other inertia comes after it, as the store may overwrite out.
    if (impl_->inexact.assembled()) {
      if (impl_->inexact.apply_bsr(h, out) != SFEM_SUCCESS) return SFEM_FAILURE;
      if (impl_->inexact.inertia_fused) return SFEM_SUCCESS;
%(inertia_after_bsr)s      return SFEM_SUCCESS;
    }
%(inertia)s    return impl_->domains->iterate([&](const OpDomain &domain) {
      auto store = impl_->inexact.stores.find(domain.block.get());
      if (store == impl_->inexact.stores.end() || !store->second) {
        SFEM_ERROR("%(op)s::inexact_apply requires inexact_update first\\n");
        return SFEM_FAILURE;
      }
%(packed_view)s      store->second->apply(domain.block->n_elements(), element_connectivity(domain), packed, 3, h, out);
      return SFEM_SUCCESS;
    });
  }""",
    True: """  int %(op)s::team_inexact_apply(const Team &team,
                      const real_t *const h,
                      real_t *const out,
                      const ElementScope scope) {
    // The assembled store holds the material's tangent, a diagonal inertia in its pass
    // (inertia_fused); any other inertia goes first, as in the stores' order. Its rows read every
    // column, so the halves of a distributed product take it with the interface, once the
    // halo is in.
    if (impl_->inexact.assembled()) {
      if (!impl_->inexact.inertia_fused) {
%(team_inertia_before_bsr)s      }
      if (scope != ElementScope::OWNED_NOT_SHARED) impl_->inexact.team_apply_bsr(team, h, out);
      return SFEM_SUCCESS;
    }
%(team_inertia)s    auto mesh = impl_->space->mesh();
    int domain_index = 0;
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const ElementRange range = element_range(*mesh, *domain.block, scope);
      auto store = impl_->inexact.stores.find(domain.block.get());
      if (store == impl_->inexact.stores.end() || !store->second) {
        SFEM_ERROR("%(op)s::inexact_apply requires inexact_update first\\n");
        return SFEM_FAILURE;
      }
      if (domain_index++ > 0) team.barrier();
%(packed_view)s      store->second->team_apply(
          team, domain.block->n_elements(), range.begin, range.end, element_connectivity(domain), packed, 3, h, out);
      return SFEM_SUCCESS;
    });
  }

  int %(op)s::inexact_apply(const real_t *const h, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::inexact_apply");
    return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
      return team_inexact_apply(team, h, out, ElementScope::ALL);
    });
  }""",
}

#: The `bsr` store's view of the scheme's inertia (OpState::Inertia): whether it is its diagonal
#: (fused into the store's pass) and how to add that diagonal.
_INEXACT_BSR_INERTIA = {
    False: "",
    True: """      inexact::OpState::Inertia inertia;
      if (auto term = time_scheme_term(impl_->time_scheme)) {
        inertia.diagonal = term->hessian_is_diagonal();
        inertia.add_diagonal = [term, x](real_t *const d) { return term->hessian_diag(x, d); };
      }
""",
}

_INEXACT_TEAM_INERTIA = {
    False: "",
    True: """    if (auto term = time_scheme_term(impl_->time_scheme); term && scope != ElementScope::SHARED_AND_AURA) {
      if (term->team_apply(team, impl_->inexact.state, h, out, scope) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
      team.barrier();
    }
""",
}


#: How a domain's store is made: the unit's host templates, or its device factory
#: on the operator's stream.
_INEXACT_STORE_CALL = {
    False: "inexact::create_store<codegen::%s>(nelements, options)",
    True: "codegen::%s_store(nelements, options, stream)",
}
_INEXACT_STREAM_PARAMETER = {False: "", True: ",\n                                                       void *const stream"}
_INEXACT_STREAM_ARGUMENT = {False: "", True: ", stream"}
_INEXACT_STREAM_BINDING = {False: "", True: "    impl_->inexact.stream = stream;\n"}

#: The host stores traverse the packed mesh when the space has one; the device
#: stores choose their own traversal.
_INEXACT_PACKED_VIEW = {
    False: """      inexact::PackedView view;
      const inexact::PackedView *packed = nullptr;
      if (impl_->space->has_packed_mesh()) {
        auto mesh = impl_->space->packed_mesh();
        const int block = packed_block_id_for_domain(*mesh, domain);
        if (block >= 0) {
          view = impl_->inexact.packed_view(*mesh, block, 3);
          packed = &view;
        }
      }
""",
    True: "      const inexact::PackedView *const packed = nullptr;\n",
}


def _append_inexact_definitions(source, definitions):
    """The stored-tangent methods, appended before the namespace closes.

    Appended rather than woven into the templates: they are additive, reached
    only through their own entry points, and absent entirely for a material
    that does not ask for them.
    """
    if not definitions:
        return source
    # The last close: a device operator declares its units' store factories in a
    # namespace block of their own above the operator.
    marker = "\n}  // namespace sfem"
    head, found, tail = source.rpartition(marker)
    return head + definitions + found + tail


def _hyperelastic_op(
    material, elements, c_abi_header=None, form_collections=None, kernel_sources=None,
    quadrature_points=None,
):
    if form_collections is None:
        raise ValueError("energy generated Op requires form collections")
    n_field_components_by_dim = {}
    if kernel_sources is None:
        kernel_sources = {}
    parameters = tuple(str(name) for name, _ in material.parameter_defaults)
    defaults = _seed_lines(material.parameter_defaults)
    declarations = []
    gradient_cases = []
    apply_cases = []
    objective_cases = []
    objective_steps_cases = []
    hessian_crs_cases = []
    hessian_bsr_cases = []
    generated_packed_apply = any("_packed_" in source for source in kernel_sources.values())
    packed_scratch_include = '#include "packed_thread_scratch.hpp"\n#include "smesh_env.hpp"' if generated_packed_apply else ""
    packed_scratch_prealloc = (
        """        impl_->use_packed_two_pass = smesh::Env::read("SFEM_PACKED_TWO_PASS", false);
    if (impl_->space->has_packed_mesh()) {
      auto packed = impl_->space->packed_mesh();
      const ptrdiff_t max_nodes_per_pack = packed->max_nodes_per_pack();
      const int dim = impl_->space->mesh()->spatial_dimension();
      const size_t scratch_size = (size_t)dim * (size_t)max_nodes_per_pack;
      sfem::codegen::prealloc_thread_scratch<real_t>(0, scratch_size);
      sfem::codegen::prealloc_thread_scratch<real_t>(1, scratch_size);
      sfem::codegen::prealloc_thread_scratch<real_t>(2, scratch_size);
      sfem::codegen::prealloc_thread_scratch<real_t>(3, scratch_size);
      impl_->packed_ghost_buf.resize((size_t)packed->n_blocks());
      for (int b = 0; b < packed->n_blocks(); ++b) {
        const ptrdiff_t n_ghost = packed->n_ghost_entries(b);
        const ptrdiff_t n_slots = (n_ghost > 0 ? n_ghost : 1) * (ptrdiff_t)dim;
        impl_->packed_ghost_buf[b] = create_host_buffer<real_t>(n_slots);
      }
    }"""
        if generated_packed_apply
        else ""
    )
    performance_cases = {"value": [], "gradient": [], "apply": []}
    dependencies_by_dim = {}
    gradient_affine_aos_flags = []
    apply_affine_aos_flags = []
    # Whether any affine entry point this wrapper calls takes the gradient
    # metric rather than the Jacobian adjugate.  The kernels decide; the
    # wrapper reads their declarations and caches what they ask for.
    affine_metric_flags = []
    for element in elements:
        dim = _element_dim(element)
        # Per element, not per new dimension.  This used to live inside the
        # `if` below, so on the second element of a dimension it kept whatever
        # collection the previous iteration left behind -- and the auto-added
        # PROTEUS_QUAD4 is appended after the 3D elements, so the 2D field's
        # component count was read from the 3D collection.
        collection = form_collections[dim]
        dependencies = dependencies_by_dim.get(dim)
        if dependencies is None:
            dependencies = (
                collection.form_metadata(_form_order_zero()).dependencies,
                collection.form_metadata(_form_order_one()).dependencies,
                collection.form_metadata(_form_order_two()).dependencies,
            )
            dependencies_by_dim[dim] = dependencies
        objective_dependencies, gradient_dependencies, apply_dependencies = dependencies
        element_label = _element_name(element).lower()
        stem = "%s_%s" % (material.name, element_label)
        performance_cases["value"].append(
            _performance_case(
                element,
                ("%s_objective_soa_diagnostics" % stem,),
                affine_flags=("objective_uses_affine",),
            )
        )
        performance_cases["gradient"].append(
            _performance_case(
                element,
                ("%s_gradient_soa_diagnostics" % stem,),
                affine_flags=("gradient_uses_affine",),
            )
        )
        performance_cases["apply"].append(
            _performance_case(
                element,
                ("%s_apply_soa_diagnostics" % stem,),
                affine_flags=("apply_uses_affine",),
            )
        )
        n_field_components = _energy_field_component_count(collection, dim)
        n_field_components_by_dim[dim] = n_field_components
        components = _components(n_field_components)
        declarations.extend(
            _hyperelastic_declarations(stem, dim, parameters, dependencies, n_field_components_by_dim=n_field_components_by_dim)
        )
        objective_args = "".join(
            ", %s" % arg for arg in _dependency_domain_parameter_args(objective_dependencies)
        )
        gradient_args = "".join(
            ", %s" % arg for arg in _dependency_domain_parameter_args(gradient_dependencies)
        )
        apply_args = "".join(
            ", %s" % arg for arg in _dependency_domain_parameter_args(apply_dependencies)
        )
        gradient_common_isoparametric_args = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), points%s" % gradient_args
        )
        gradient_common_affine_args = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), %s%s"
            % (
                _affine_geometry_offsets_for(
                    kernel_sources, "%s_gradient_a_msoa" % stem, dim
                ),
                gradient_args,
            )
        )
        gradient_common_affine_aos_args = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), adjugate_aos, determinant%s"
            % gradient_args
        )
        apply_common_isoparametric_args = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), points%s" % apply_args
        )
        apply_common_affine_args = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), %s%s"
            % (
                _affine_geometry_offsets_for(
                    kernel_sources, "%s_apply_a_msoa" % stem, dim
                ),
                apply_args,
            )
        )
        apply_common_affine_aos_args = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), adjugate_aos, determinant%s"
            % apply_args
        )
        gradient_affine_uses_aos = _c_abi_function_exists(
            kernel_sources, "%s_gradient_a_msoa_aos_unit" % stem
        )
        apply_affine_uses_aos = _c_abi_function_exists(
            kernel_sources, "%s_apply_a_msoa_aos_unit" % stem
        )
        gradient_affine_aos_flags.append(gradient_affine_uses_aos)
        apply_affine_aos_flags.append(apply_affine_uses_aos)
        affine_metric_flags.extend(
            _affine_dispatch_uses_metric(kernel_sources, name)
            for name in (
                "%s_gradient_a_msoa" % stem,
                "%s_apply_a_msoa" % stem,
                "%s_objective_a_msoa" % stem,
                "%s_objective_steps_a_msoa" % stem,
                "%s_gradient_%dd_a_msoa" % (material.name, dim),
                "%s_apply_%dd_a_msoa" % (material.name, dim),
                "%s_objective_%dd_a_msoa" % (material.name, dim),
                "%s_objective_steps_%dd_a_msoa" % (material.name, dim),
            )
        )
        gradient_affine_args = ", ".join(
            _nonempty(
                gradient_common_affine_args,
                *_energy_field_args(gradient_dependencies, components, current="x"
                ),
                *_energy_output_args(components),
            )
        )
        gradient_isoparametric_args = ", ".join(
            _nonempty(
                gradient_common_isoparametric_args,
                *_energy_field_args(gradient_dependencies, components, current="x"
                ),
                *_energy_output_args(components),
            )
        )
        if gradient_affine_uses_aos:
            gradient_cases.append(
                _dual_aos_unit_case(
                    element,
                    "gradient_uses_affine",
                    "%s_gradient_a_msoa_aos_unit" % stem,
                    ", ".join(
                        _nonempty(
                            gradient_common_affine_aos_args,
                            *_energy_field_args(gradient_dependencies, components, current="x"
                            ),
                            *_energy_output_args(components),
                        )
                    ),
                    "%s_gradient_a_msoa" % stem,
                    gradient_affine_args,
                    "%s_gradient_i_msoa" % stem,
                    gradient_isoparametric_args,
                )
            )
        else:
            gradient_cases.append(
                _dual_case(
                    element,
                    "gradient_uses_affine",
                    "%s_gradient_a_msoa" % stem,
                    gradient_affine_args,
                    "%s_gradient_i_msoa" % stem,
                    gradient_isoparametric_args,
                )
            )
        apply_affine_args = ", ".join(
            _nonempty(
                apply_common_affine_args,
                *_energy_field_args(apply_dependencies, components,
                    current="x",
                    direction="h",
                ),
                *_energy_output_args(components),
            )
        )
        apply_isoparametric_args = ", ".join(
            _nonempty(
                apply_common_isoparametric_args,
                *_energy_field_args(apply_dependencies, components,
                    current="x",
                    direction="h",
                ),
                *_energy_output_args(components),
            )
        )
        if apply_affine_uses_aos:
            apply_cases.append(
                _dual_aos_unit_case(
                    element,
                    "apply_uses_affine",
                    "%s_apply_a_msoa_aos_unit" % stem,
                    ", ".join(
                        _nonempty(
                            apply_common_affine_aos_args,
                            *_energy_field_args(apply_dependencies, components,
                                current="x",
                                direction="h",
                            ),
                            *_energy_output_args(components),
                        )
                    ),
                    "%s_apply_a_msoa" % stem,
                    apply_affine_args,
                    "%s_apply_i_msoa" % stem,
                    apply_isoparametric_args,
                )
            )
        else:
            apply_cases.append(
                _dual_case(
                    element,
                    "apply_uses_affine",
                    "%s_apply_a_msoa" % stem,
                    apply_affine_args,
                    "%s_apply_i_msoa" % stem,
                    apply_isoparametric_args,
                )
            )
        objective_cases.append(
            _dual_status_case(
                element,
                "%s_objective_a_msoa" % stem,
                ", ".join(_nonempty(
                    "nelements, mesh->n_nodes(), element_connectivity(domain), %s, determinant%s"
                    % (
                        _affine_geometry_offsets_for(
                            kernel_sources,
                            "%s_objective_a_msoa" % stem,
                            dim,
                        ),
                        objective_args,
                    ),
                    *_energy_field_args(objective_dependencies, components, current="x"),
                    _element_values_pointer(),
                )),
                "%s_objective_i_msoa" % stem,
                ", ".join(_nonempty(
                    "nelements, mesh->n_nodes(), element_connectivity(domain), points%s"
                    % objective_args,
                    *_energy_field_args(objective_dependencies, components, current="x"),
                    _element_values_pointer(),
                )),
            )
        )
        objective_steps_cases.append(
            _dual_status_case(
                element,
                "%s_objective_steps_a_msoa" % stem,
                ", ".join(_nonempty(
                    "nelements, mesh->n_nodes(), element_connectivity(domain), %s, determinant%s"
                    % (
                        _affine_geometry_offsets_for(
                            kernel_sources,
                            "%s_objective_a_msoa" % stem,
                            dim,
                        ),
                        objective_args,
                    ),
                    *_energy_field_args(objective_dependencies, components, current="x"),
                    dim,
                    _offsets("h", components),
                    "nsteps",
                    _steps_pointer(),
                    _element_values_pointer(),
                )),
                "%s_objective_steps_i_msoa" % stem,
                ", ".join(_nonempty(
                    "nelements, mesh->n_nodes(), element_connectivity(domain), points%s"
                    % objective_args,
                    *_energy_field_args(objective_dependencies, components, current="x"),
                    dim,
                    _offsets("h", components),
                    "nsteps",
                    _steps_pointer(),
                    _element_values_pointer(),
                )),
            )
        )
        hessian_state_args = ", ".join(
            _nonempty(
                apply_common_isoparametric_args,
                *_energy_field_args(apply_dependencies, components,
                    current="current",
                ),
            )
        )
        hessian_crs_function = "%s_hessian_crs_i_msoa" % stem
        if _c_abi_function_exists(kernel_sources, hessian_crs_function):
            hessian_crs_cases.append(
                _case(
                    element,
                    hessian_crs_function,
                    ", ".join(
                        _nonempty(
                            hessian_state_args,
                            "rowptr",
                            "colidx",
                            "values",
                        )
                    ),
                )
            )
        hessian_bsr_function = "%s_hessian_bsr_i_msoa" % stem
        if _c_abi_function_exists(kernel_sources, hessian_bsr_function):
            hessian_bsr_cases.append(
                _case(
                    element,
                    hessian_bsr_function,
                    ", ".join(
                        _nonempty(
                            hessian_state_args,
                            "rowptr",
                            "colidx",
                            "values",
                        )
                    ),
                )
            )
    template = """#include "sfem_%(header_stem)s.hpp"
%(c_abi_include)s
%(packed_scratch_include)s

%(element_scratch_include)s#include "sfem_FunctionSpace.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_DerefinedTimeScheme.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_NodeToElementMaps.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"
%(inexact_include)s%(relaxation_include)s
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

%(declaration_block)s

namespace sfem {
  namespace {
    void seed_parameters(Parameters &parameters) {
%(defaults)s
    }
%(relaxation_helpers)s
    void seed_material(MultiDomainOp &domains) {
      for (auto &entry : domains.domains()) {
        seed_parameters(*entry.second.parameters);
      }
    }

    //! The part of the time discretisation that is not in this material's form:
    //! the inertia.  It is a *potential* here, because this operator's 0-form
    //! is one, so it reaches `value_steps` as well as `gradient` -- the energy
    //! merit and the residual have to describe the same problem, or a line
    //! search minimises something the Newton step is not solving.
    std::shared_ptr<Op> time_scheme_term(const std::shared_ptr<TimeScheme> &scheme) {
      return scheme && !InertiaLeftOut::active() ? scheme->inertia_op() : nullptr;
    }

%(yaml_helpers)s

    smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh,
                                               const smesh::Mesh::Block &block) {
      for (size_t i = 0; i < mesh.n_blocks(); ++i) {
        if (mesh.block(i).get() == &block) {
          return static_cast<smesh::block_idx_t>(i);
        }
      }
      SFEM_ERROR("%(op)s: mesh block pointer not found in mesh.blocks()\\n");
      return 0;
    }

    //! The packs of a domain, -1 if it has none.  A micro-element view carries the name of its
    //! semi-structured block, whose packs hold whole macro elements.
    int packed_block_id_for_domain(const FunctionSpace::PackedMesh &packed, const OpDomain &domain) {
      if (domain.micro_element >= 0) return -1;
      for (ptrdiff_t i = 0; i < packed.n_blocks(); ++i) {
        if (packed.block_name(i) == domain.block->name()) {
          return static_cast<int>(i);
        }
      }
      return -1;
    }

    struct AffineGeometryCache {
      std::shared_ptr<smesh::JacobianAdjugateAndDeterminant> jacobian_soa;
      std::shared_ptr<smesh::JacobianAdjugateAndDeterminant> jacobian_aos;
%(metric_cache_field)s
      //! The bytes of the layouts it built.
      std::size_t bytes() const {
        std::size_t total = 0;
        if (jacobian_soa) {
          total += jacobian_soa->jacobian_adjugate_SoA()->nbytes() + jacobian_soa->jacobian_determinant()->nbytes();
        }
        if (jacobian_aos) {
          total += jacobian_aos->jacobian_adjugate_AoS()->nbytes() + jacobian_aos->jacobian_determinant()->nbytes();
        }
%(metric_cache_bytes)s        return total;
      }
        };

    //! Whether this element leaves the operator no choice of geometry.
    //!
    //! A constant-P1 simplex publishes no isoparametric kernel -- its affine
    //! kernel computes the same numbers on a constant Jacobian -- so the
    //! operator takes the affine route for it whatever the caller asked, and
    //! has to have cached the adjugate it reads.  Every other element still
    //! caches only when asked, which is what keeps an isoparametric run from
    //! paying for geometry it never reads.
    bool geometry_is_forced_affine(const smesh::ElemType element_type) {
      switch (element_type) {
%(forced_affine_element_cases)s        default:
          return false;
      }
    }

    int cache_affine_geometry(const std::shared_ptr<FunctionSpace> &space,
                                  MultiDomainOp &domains,
                                  const bool requested) {
      auto mesh = space->mesh();
      const bool needs_jacobian_aos =
          %(gradient_affine_uses_jacobian_aos)s ||
          %(apply_affine_uses_jacobian_aos)s;
      for (auto &entry : domains.domains()) {
        if (!requested && !geometry_is_forced_affine(entry.second.element_type)) {
          continue;
        }
        const smesh::block_idx_t block_id =
            block_id_for_domain(*mesh, *entry.second.block);
        auto cache = std::make_shared<AffineGeometryCache>();
        cache->jacobian_soa = smesh::JacobianAdjugateAndDeterminant::create_SoA(
            mesh, %(geometry_memory_space)s, block_id);
        if (!cache->jacobian_soa) {
          return SFEM_FAILURE;
        }
        if (needs_jacobian_aos) {
          cache->jacobian_aos = smesh::JacobianAdjugateAndDeterminant::create_AoS(
              mesh, %(geometry_memory_space)s, block_id);
          if (!cache->jacobian_aos) {
            return SFEM_FAILURE;
          }
        }
%(metric_cache_setup)s                entry.second.user_data = std::static_pointer_cast<void>(cache);
      }
      return SFEM_SUCCESS;
    }

    //! Where this build's kernels read the connectivity from.
    //!
    //! One function rather than the same expression at every call site, because
    //! the host and the device differ only here: a device Op hands its kernels
    //! the block's device copy, which is what every `gpu:` Op in SFEM passes
    //! and what a `__global__` body can dereference.
    idx_t **element_connectivity(const OpDomain &domain) {
      return %(element_connectivity)s;
    }

    //! Where the kernels read the mesh geometry from.  The mesh's own array on
    //! the host; a device target reads smesh's device copy, because a
    //! `__global__` body cannot dereference a host pointer -- and on a Grace
    //! Hopper node it sometimes can, which is worse: the merit came out exact
    //! at one mesh size and nonsense at the next.
    const geom_t *const *element_points(const std::shared_ptr<smesh::Mesh> &mesh) {
      return const_cast<const geom_t *const *>(%(points_accessor)s);
    }

    ptrdiff_t block_size_for_dim(const int dim) {
%(block_size_lines)s
    }

    // The graphs an assembly was last handed and found well formed: a few, as a stored
    // tangent assembles window by window into graphs of its own (one per window of rows).
    struct CheckedGraph {
      struct Entry {
        const count_t *rowptr{nullptr};
        const idx_t *colidx{nullptr};
        ptrdiff_t n_rows{-1};
      };
      Entry entries[16];
      int next{0};
    };

    // Establish once per graph, at the first assembly into it, that the graph is well formed:
    // rows in order, every column in range, each row sorted and duplicate free.
    // The assembly kernels assume it -- they locate an entry and write to it
    // without re-checking that it is there -- so this is where the assumption
    // is earned.
    //
    // It used to be earned per element instead: every scatter walked its
    // NS x NS candidates, tested each with a three-condition branch
    // and reported through std::fprintf from inside the caller's parallel
    // region.  That paid O(elements x NS^2) on every assembly for a
    // property of the mesh and the graph together, which cannot change between
    // elements or between calls.  Here it is O(nnz), once.
    //
    // Not at setup: `initialize` built the space's scalar dof graph for this, which a
    // matrix-free solver never uses -- on a 76.6M-dof semi-structured mesh 6.2e9 entries,
    // past count_t -- while the block assembly writes into the node graph, which it never
    // checked.  `checked` remembers the last graphs that passed.
    //
    // Raw pointers rather than the graph type, so this does not depend on which
    // headers the generated wrapper happens to pull in.
    int check_graph(CheckedGraph &checked,
                    const count_t *const rowptr,
                    const idx_t *const colidx,
                    const ptrdiff_t n_rows) {
      for (const auto &entry : checked.entries) {
        if (rowptr == entry.rowptr && colidx == entry.colidx && n_rows == entry.n_rows) return SFEM_SUCCESS;
      }
      if (!rowptr || !colidx || n_rows < 0) {
        return SFEM_FAILURE;
      }
%(graph_host_view)s
      if (h_rowptr[0] != 0) {
        return SFEM_FAILURE;
      }
      const ptrdiff_t nnz = (ptrdiff_t)h_rowptr[n_rows];
      for (ptrdiff_t i = 0; i < n_rows; ++i) {
        const count_t begin = h_rowptr[i];
        const count_t end = h_rowptr[i + 1];
        if (end < begin || (ptrdiff_t)end > nnz) {
          return SFEM_FAILURE;
        }
        for (count_t k = begin; k < end; ++k) {
          if (h_colidx[k] < 0 || (ptrdiff_t)h_colidx[k] >= n_rows) {
            return SFEM_FAILURE;
          }
          if (k > begin && h_colidx[k] <= h_colidx[k - 1]) {
            return SFEM_FAILURE;
          }
        }
      }
      checked.entries[checked.next] = CheckedGraph::Entry{rowptr, colidx, n_rows};
      checked.next = (checked.next + 1) %% 16;
      return SFEM_SUCCESS;
    }
  }  // namespace

  class %(op)s::Impl {
  public:
    explicit Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    std::shared_ptr<FunctionSpace> space;
    std::shared_ptr<MultiDomainOp> domains;
    std::shared_ptr<TimeScheme> time_scheme;
%(relaxation_field)s%(element_scratch_fields)s
    bool objective_uses_affine{false};
    bool gradient_uses_affine{false};
    bool apply_uses_affine{false};
    bool use_packed_two_pass{false};
    std::vector<SharedBuffer<real_t>> packed_ghost_buf;
    CheckedGraph crs_graph;
    CheckedGraph bsr_graph;
    NodeToElementMaps node_to_element;  // the host's owner-computes BSR assembly
%(inexact_impl_field)s%(tangent_projection_impl_field)s  };

  std::unique_ptr<Op> %(op)s::create(const std::shared_ptr<FunctionSpace> &space) {
    const ptrdiff_t expected_block_size =
        block_size_for_dim(space->mesh()->spatial_dimension());
    if (space->block_size() != expected_block_size) {
      SFEM_ERROR("%(op)s requires block_size=%%ld\\n",
                       static_cast<long>(expected_block_size));
      return nullptr;
    }
    auto op = std::make_unique<%(op)s>(space);
    op->initialize();
    return op;
  }

  %(op)s::%(op)s(const std::shared_ptr<FunctionSpace> &space)
    : impl_(std::make_unique<Impl>(space)) {}
  %(op)s::~%(op)s() = default;

  ptrdiff_t %(op)s::n_dofs_domain() const { return impl_->space->n_dofs(); }
  ptrdiff_t %(op)s::n_dofs_image() const { return impl_->space->n_dofs(); }

%(performance_methods)s

  int %(op)s::initialize(const std::vector<std::string> &block_names) {
    SFEM_TRACE_SCOPE("%(op)s::initialize");
    impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
    // A micro-element space hands each semi-structured macro element over as its micro
    // elements, which these kernels assemble as HEX8.
    impl_->domains->set_micro_elements(impl_->space->micro_elements());
    // Not only what the caller asked for.  An element whose geometry is
    // constant by construction has no isoparametric kernel, so the operator
    // takes the affine route for it either way and needs the cache either way.
    const bool needs_affine_geometry =
        impl_->objective_uses_affine ||
        impl_->gradient_uses_affine ||
        impl_->apply_uses_affine;
    for (auto &entry : impl_->domains->domains()) {
      seed_parameters(*entry.second.parameters);
      impl_->element_capacity =
          std::max(impl_->element_capacity, entry.second.block->n_elements());
    }
    // One cache builder, shared with set_option.  This used to be a second
    // copy of the loop inlined here, and the copies drifted: the inlined
    // one never built the metric, so an operator whose affine kernels read
    // it worked when the option was set after initialize and failed when it
    // was set before.
    // Unconditionally, because the loop skips a domain that neither asked for
    // affine geometry nor is an element that forces it.  Gating the call on
    // the request alone left an operator meshing a constant-P1 simplex with no
    // cached adjugate and an affine kernel as its only route to that element.
    if (cache_affine_geometry(impl_->space, *impl_->domains, needs_affine_geometry) != SFEM_SUCCESS) {
      return SFEM_FAILURE;
    }
%(relaxation_setup)s%(element_scratch_alloc)s
%(packed_scratch_prealloc)s
    return SFEM_SUCCESS;
  }

  void %(op)s::set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) {
    SFEM_TRACE_SCOPE("%(op)s::set_time_scheme");
    if (impl_->time_scheme) {
      impl_->time_scheme->release(this);
    }
    impl_->time_scheme = scheme;
    if (scheme) {
      scheme->claim(this);
    }
  }
%(gradient_recordable_method)s%(relaxation_methods)s
  int %(op)s::gradient(const real_t *const x, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::gradient");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->gradient(x, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
%(gradient_adjugate_aos_declaration)s      const geom_t *determinant = nullptr;
%(metric_declaration)s            if (%(gradient_affine_condition)s) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("%(op)s affine gradient requires cached geometry\\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
        if (%(gradient_affine_uses_jacobian_aos)s) {
          if (!cache->jacobian_aos) {
            SFEM_ERROR("%(op)s affine gradient requires cached AoS geometry\\n");
            return SFEM_FAILURE;
          }
%(gradient_adjugate_aos_binding)s          determinant = reinterpret_cast<const geom_t *>(
              cache->jacobian_aos->jacobian_determinant()->data());
        }
%(gradient_metric_binding)s            }
%(gradient_packed_dispatch_body)s
%(gradient_dispatch_body)s
    });
  }

%(apply_head)s
    if (%(apply_term_condition)s) {
      if (%(apply_term_call)s != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }%(apply_term_barrier)s
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {%(apply_domain_range)s
      const geom_t *const *adjugate = nullptr;
%(apply_adjugate_aos_declaration)s      const geom_t *determinant = nullptr;
%(metric_declaration)s            if (%(apply_affine_condition)s) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("%(op)s affine hessian action requires cached geometry\\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
        if (%(apply_affine_uses_jacobian_aos)s) {
          if (!cache->jacobian_aos) {
            SFEM_ERROR("%(op)s affine hessian action requires cached AoS geometry\\n");
            return SFEM_FAILURE;
          }
%(apply_adjugate_aos_binding)s          determinant = reinterpret_cast<const geom_t *>(
              cache->jacobian_aos->jacobian_determinant()->data());
        }
%(apply_metric_binding)s            }
%(apply_dispatch_body)s
    });
  }
%(apply_team_methods)s
  int %(op)s::value(const real_t *x, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::value");
    // The objective is the 0-form at one step of length zero.  `value_steps`
    // evaluates at `x + alpha * h`, so alpha = 0 leaves the increment
    // unused and `x` itself can stand in for it -- `x + 0 * x` is `x`
    // exactly in IEEE arithmetic for any finite state, and the kernel then
    // calls the same block function the objective kernel called.
    //
    // Writing it this way is what keeps the two from disagreeing.  They
    // did: this method zeroed `*out` before accumulating while
    // `value_steps` only accumulated, so the same Op answered the same
    // question two ways depending on which entry point was used.  With one
    // implementation there is nothing left to diverge.
    //
    // The zeroing that used to sit here is gone too, which is the other half
    // of the same disagreement: `value_steps` accumulates, every hand-written
    // `Op` accumulates (`NeumannConditions::value` ends `*out += acc`), and
    // `Function::value` does not clear `out` before its loop -- so an `Op` that
    // zeroed discarded every contribution made before it.  With two generated
    // operators in one `Function`, the answer depended on their order.
    const real_t objective_step = 0;
    return value_steps(x, x, 1, &objective_step, out);
  }

  int %(op)s::value_steps(const real_t *x,
              const real_t *h,
              const int nsteps,
              const real_t *const steps,
              real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::value_steps");
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    if (nsteps <= 0) {
      return SFEM_SUCCESS;
    }
    // The scheme's potential, at every trial step the line search asks about.
    // `value` is `value_steps` at one step of length zero, so adding it here
    // covers both and cannot let them disagree.
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->value_steps(x, h, nsteps, steps, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
      const ptrdiff_t nvalues = (ptrdiff_t)nsteps * nelements;
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
%(metric_declaration)s            if (%(objective_affine_condition)s) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("%(op)s affine objective_steps requires cached geometry\\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
%(objective_steps_metric_binding)s            }
%(steps_staging)s
      if (nvalues > impl_->element_capacity) {
%(element_scratch_grow)s
        impl_->element_capacity = nvalues;
      }
%(element_scratch_zero)s
      int status = SFEM_FAILURE;
%(objective_steps_packed_dispatch_body)s
      if (status == SFEM_FAILURE) {
%(objective_steps_dispatch_body)s
      }
      if (status != SFEM_SUCCESS) return status;
%(element_scalar_reduction)s
      return SFEM_SUCCESS;
    });
  }

%(hessian_crs_method)s%(hessian_bsr_forwarder)s  int %(op)s::hessian_bsr_typed(%(hessian_bsr_current_parameter)s,
              const count_t *const rowptr,
              const idx_t *const colidx,
              const enum smesh::PrimitiveType values_type,
              void *const values) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_bsr");
%(hessian_bsr_graph_check)s    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_bsr_typed(x, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
%(hessian_bsr_current_prologue)s
    auto mesh = impl_->space->mesh();
%(hessian_bsr_points_alias)s    return impl_->domains->iterate([&](const OpDomain &%(hessian_bsr_domain_parameter)s) {
%(hessian_bsr_dispatch_body)s
    });
  }




  int %(op)s::hessian_block_diag_sym(%(hessian_block_diag_sym_current_parameter)s,
                                       real_t *const values) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_block_diag_sym");
    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_block_diag_sym(x, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
%(hessian_block_diag_sym_current_prologue)s
    auto mesh = impl_->space->mesh();
%(hessian_block_diag_sym_points_alias)s    return impl_->domains->iterate([&](const OpDomain &%(hessian_block_diag_sym_domain_parameter)s) {
%(hessian_block_diag_sym_dispatch_body)s
    });
  }

  void %(op)s::set_option(const std::string &name, const bool val) {
    SFEM_TRACE_SCOPE("%(op)s::set_option");
    if (name == "PACKED_TWO_PASS" || name == "two_pass") {
      impl_->use_packed_two_pass = val;
      return;
    }
    AffineOption options[] = {
%(affine_options)s
    };
    const bool matched = set_affine_option(name, val, options, sizeof(options) / sizeof(options[0]));
    if (matched && val && impl_->domains) {
      if (cache_affine_geometry(impl_->space, *impl_->domains, true) != SFEM_SUCCESS) {
        SFEM_ERROR("%(op)s failed to cache affine geometry\\n");
      }
    }
  }

  void %(op)s::set_value_in_block(const std::string &block_name,
                  const std::string &var_name,
                  const real_t value) {
    SFEM_TRACE_SCOPE("%(op)s::set_value_in_block");
    impl_->domains->set_value_in_block(block_name, var_name, value);
  }
%(derefine)s
#ifdef SFEM_ENABLE_RYAML
  std::shared_ptr<Op> %(op)s::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) {
    SFEM_TRACE_SCOPE("%(op)s::create_from_yaml");
    auto ret = std::make_shared<%(op)s>(space);

    std::vector<std::string> block_names;
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (block.has_child("name")) {
          block_names.push_back(yaml_read_string(block["name"]));
        }
      }
    }

    AffineOption options[] = {
%(yaml_affine_options)s
    };
    read_affine_options(node, options, sizeof(options) / sizeof(options[0]));

    if (ret->initialize(block_names) != SFEM_SUCCESS) {
      return nullptr;
    }

    real_t defaults[N_MATERIAL_PARAMETERS];
    material_defaults(defaults);
    real_t top_values[N_MATERIAL_PARAMETERS];
    copy_material_parameters(defaults, top_values);
    if (material_from_yaml(node, defaults, top_values)) {
      set_material(*ret->impl_->domains, top_values);
    }
%(relaxation_yaml_top)s
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (!block.has_child("name")) {
          continue;
        }
%(relaxation_yaml_block)s
        real_t block_values[N_MATERIAL_PARAMETERS];
        copy_material_parameters(top_values, block_values);
        if (!material_from_yaml(block, top_values, block_values)) {
          continue;
        }

        const std::string block_name = yaml_read_string(block["name"]);
        set_material_in_block(*ret->impl_->domains, block_name, block_values);
      }
    }

    return ret;
  }
#endif  // SFEM_ENABLE_RYAML
}  // namespace sfem
"""
    relaxation = _relaxation_declarations_by_dim(material, elements)
    relaxation_fragments = _relaxation_fragments(
        material,
        elements,
        relaxation,
        quadrature_points,
        kernel_sources,
        form_collections,
        n_field_components_by_dim,
    )
    point_fields = _point_fields_by_dim(form_collections, relaxation)
    relaxation_fragments = _merge_fragments(
        relaxation_fragments,
        _point_field_fragments(material, elements, point_fields, quadrature_points),
    )
    # The product is published for a team when its kernels have `_team` twins: the same
    # dispatch, the twins called (`_team_product`).
    apply_dispatch_bodies = tuple(
        _hyperelastic_apply_dispatch_body(
            material.name,
            kernel_sources,
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
            tail=tail,
        )
        for tail in ("", ABI_TEAM_TAIL)
    )
    team = current_target().team_region_pragma() is not None and _team_product(
        *apply_dispatch_bodies, what=material.name
    )
    apply_dispatch_body = apply_dispatch_bodies[team]
    projected_elements = _projected_tangent_elements(material, kernel_sources)
    substitutions = {
        "op": _op_class_name(material),
        "derefine": _derefine_op_source(_op_class_name(material), True, relaxes=relaxation),
        "header_stem": _op_file_stem(material),
        "stream_member": _op_stream_member(),
        "c_abi_include": '#include "%s"' % c_abi_header if c_abi_header else "",
        **relaxation_fragments,
        "gradient_recordable_method": _gradient_recordable_method(_op_class_name(material)),
        "packed_scratch_include": packed_scratch_include,
        "packed_scratch_prealloc": packed_scratch_prealloc,
        "element_scratch_include": _element_scratch_include() + _metric_include(any(affine_metric_flags)),
        "element_scratch_fields": "\n".join(_element_scratch_fields()),
        "element_scratch_alloc": _element_scratch_allocation("    ", "impl_->element_capacity"),
        "element_scratch_grow": _element_scratch_allocation("        ", "nvalues"),
        "element_scratch_zero": _element_scratch_zeroing("      ", "nvalues"),
        "steps_staging": _steps_staging("      "),
        "element_scalar_reduction": _element_scalar_reduction("      "),
        "declaration_block": (
            ""
            if c_abi_header
            else (
                'extern "C" {\n%s\n}' % "\n".join(declarations)
                if declarations
                else ""
            )
        ),
        "declarations": "\n".join(declarations),
        "defaults": defaults,
        "yaml_helpers": _yaml_helpers(material),
        "gradient_affine_uses_jacobian_aos": _cpp_bool(any(gradient_affine_aos_flags)),
        "apply_affine_uses_jacobian_aos": _cpp_bool(any(apply_affine_aos_flags)),
        "metric_cache_field": _metric_cache_field(any(affine_metric_flags)),
        "metric_cache_bytes": _metric_cache_bytes(any(affine_metric_flags)),
        "metric_cache_setup": _metric_cache_setup(any(affine_metric_flags)),
        # The Op's block size is the field's component count, which is `dim`
        # only for a displacement.  Laplace-as-an-energy has one component in
        # every dimension, and the hard-coded `spatial_dimension` rejected
        # every space it could legitimately be built on.
        "element_connectivity": _element_connectivity_expression(),
        "execution_space": current_target().execution_space(),
        "execution_context": _op_execution_context(),
        "points_accessor": _points_accessor_expression(),
        "graph_host_view": _graph_host_view(),
        "geometry_memory_space": _geometry_memory_space_expression(),
        "block_size_lines": _residual_block_size_lines(n_field_components_by_dim),
        "metric_declaration": _metric_declaration(any(affine_metric_flags)),
        "forced_affine_element_cases": _forced_affine_element_cases(
            operation_forced_affine_elements(
                kernel_sources,
                material.name,
                ("objective", "objective_steps", "gradient", "apply"),
            )
        ),
        "gradient_affine_condition": _affine_preamble_condition(
            kernel_sources, material.name, ("gradient",), "gradient_uses_affine"
        ),
        "apply_affine_condition": _affine_preamble_condition(
            kernel_sources, material.name, ("apply",), "apply_uses_affine"
        ),
        "objective_affine_condition": _affine_preamble_condition(
            kernel_sources,
            material.name,
            ("objective", "objective_steps"),
            "objective_uses_affine",
        ),
        "affine_geometry_is_required": _cpp_bool(
            bool(
                operation_forced_affine_elements(
                    kernel_sources,
                    material.name,
                    ("objective", "objective_steps", "gradient", "apply"),
                )
            )
        ),
        "gradient_metric_binding": _metric_binding(
            any(affine_metric_flags), _op_class_name(material), "gradient"
        ),
        "apply_metric_binding": _metric_binding(
            any(affine_metric_flags), _op_class_name(material), "hessian action"
        ),
        "objective_steps_metric_binding": _metric_binding(
            any(affine_metric_flags), _op_class_name(material), "objective_steps"
        ),
        "gradient_cases": "\n".join(gradient_cases),
        "apply_cases": "\n".join(apply_cases),
        "objective_cases": "\n".join(objective_cases),
        "objective_steps_cases": "\n".join(objective_steps_cases),
        "hessian_crs_cases": "\n".join(hessian_crs_cases),
        "hessian_bsr_cases": "\n".join(hessian_bsr_cases),
        "apply_dispatch_body": apply_dispatch_body,
        **_hyperelastic_apply_head(_op_class_name(material), team, bool(_inexact_units(kernel_sources))),
        "gradient_packed_dispatch_body": _hyperelastic_gradient_packed_dispatch_body(
            material.name,
            kernel_sources,
            {dim: deps[1] for dim, deps in dependencies_by_dim.items()},
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
        ),
        "gradient_dispatch_body": _hyperelastic_gradient_dispatch_body(
            material.name,
            kernel_sources,
            {dim: deps[1] for dim, deps in dependencies_by_dim.items()},
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
        ),
        "objective_dispatch_body": _hyperelastic_objective_dispatch_body(
            material.name,
            kernel_sources,
            {dim: deps[0] for dim, deps in dependencies_by_dim.items()},
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
        ),
        "objective_steps_packed_dispatch_body": _hyperelastic_objective_steps_packed_dispatch_body(
            material.name,
            kernel_sources,
            {dim: deps[0] for dim, deps in dependencies_by_dim.items()},
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
        ),
        "objective_steps_dispatch_body": _hyperelastic_objective_steps_dispatch_body(
            material.name,
            kernel_sources,
            {dim: deps[0] for dim, deps in dependencies_by_dim.items()},
            indent="        ",
            n_field_components_by_dim=n_field_components_by_dim,
        ),
        "hessian_crs_dispatch_body": _hyperelastic_hessian_dispatch_body(
            material.name,
            "hessian_crs",
            kernel_sources,
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
            ("rowptr", "colidx", "values"),
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
        ),
        "hessian_crs_graph_check": _graph_check_lines(_op_class_name(material), "crs"),
        "hessian_bsr_graph_check": _graph_check_lines(_op_class_name(material), "bsr"),
        "hessian_bsr_forwarder": _HESSIAN_BSR_FORWARDER % {"op": _op_class_name(material)},
        "hessian_crs_current_parameter": _hyperelastic_hessian_current_parameter(
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
        ),
        "hessian_crs_current_prologue": _hyperelastic_hessian_current_prologue(
            _op_class_name(material),
            "hessian_crs",
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
        ),
        "hessian_bsr_dispatch_body": _hyperelastic_hessian_dispatch_body(
            material.name,
            "hessian_bsr",
            kernel_sources,
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
            ("rowptr", "colidx", "values"),
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
            projected=bool(projected_elements),
        ),
        "hessian_bsr_current_parameter": _hyperelastic_hessian_current_parameter(
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
        ),
        "hessian_bsr_current_prologue": _hyperelastic_hessian_current_prologue(
            _op_class_name(material),
            "hessian_bsr",
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
        ),
        "hessian_block_diag_sym_dispatch_body": _hyperelastic_hessian_dispatch_body(
            material.name,
            "hessian_block_diag_sym",
            kernel_sources,
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
            ("values",),
            indent="      ",
            n_field_components_by_dim=n_field_components_by_dim,
            projected=bool(projected_elements),
        ),
        "hessian_block_diag_sym_current_parameter": _hyperelastic_hessian_current_parameter(
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
        ),
        "hessian_block_diag_sym_current_prologue": _hyperelastic_hessian_current_prologue(
            _op_class_name(material),
            "hessian_block_diag_sym",
            {dim: deps[2] for dim, deps in dependencies_by_dim.items()},
        ),
        "inexact_include": _inexact_includes(material, kernel_sources),
        "inexact_impl_field": _inexact_impl_field(material, kernel_sources),
        "tangent_projection_impl_field": "    bool project_tangent{false};\n" if projected_elements else "",
        "performance_methods": _performance_methods(_op_class_name(material), material.name, elements, performance_cases),
        "affine_options": _affine_option_entries(
            "objective_uses_affine",
            "gradient_uses_affine",
            "apply_uses_affine",
        ),
        "yaml_affine_options": _affine_option_entries(
            "objective_uses_affine",
            "gradient_uses_affine",
            "apply_uses_affine",
            owner="ret->impl_",
        ),
    }
    substitutions.update(_hyperelastic_signature_names(substitutions))
    kernels = _c_abi_signatures(kernel_sources)
    crs_from_bsr = (
        all(n == 1 for n in n_field_components_by_dim.values())
        and any("_hessian_bsr_" in name for name in kernels)
        and not any("_hessian_crs_" in name for name in kernels)
    )
    substitutions["hessian_crs_method"] = (
        _HESSIAN_CRS_FROM_BSR if crs_from_bsr else _HESSIAN_CRS_METHOD
    ) % substitutions
    source = template % substitutions
    # The inexact methods are appended rather than woven into the template: they
    # are additive, reached only through their own entry points, and absent
    # entirely for a material that does not ask for them.
    source = _append_inexact_definitions(
        source,
        _inexact_definitions(
            material,
            form_collections,
            kernel_sources,
            affine_condition="impl_->apply_uses_affine || geometry_is_forced_affine(domain.element_type)",
            affine_cache="jacobian_soa",
            holds_scheme=True,
            previous_state=None,
            team=team,
            projects=bool(projected_elements),
        ),
    )
    source = _append_inexact_definitions(
        source, _tangent_projection_definitions(_op_class_name(material), projected_elements)
    )
    source = _append_inexact_definitions(source, _geometry_bytes_definition(_op_class_name(material)))
    return (
        _header(
            material,
            False,
            holds_time_scheme=True,
            relaxes=bool(relaxation),
            point_fields=bool(point_fields),
            linear=_tangent_is_constant(form_collections),
            publishes_inexact=bool(_inexact_units(kernel_sources)),
            team=team,
            projects_tangent=bool(projected_elements),
            caches_geometry=True,
            assembles_block_diagonal=any(
                "_hessian_block_diag_sym_" in name for name in _c_abi_signatures(kernel_sources)
            ),
            scalar_field=all(n == 1 for n in n_field_components_by_dim.values()),
        ),
        _bind_team_views(source, _op_class_name(material)),
    )


def _residual_op(material, elements, c_abi_header=None, form_collections=None, kernel_sources=None):
    mixed_order = _uses_mixed_field_arrays(elements)
    if form_collections is None:
        raise ValueError("residual generated Op requires form collections")
    measures = {collection.measure for collection in form_collections.values()}
    if measures == {"ds"}:
        return _boundary_residual_op(material, elements, c_abi_header, form_collections)
    if "ds" in measures:
        raise ValueError("generated residual Op wrappers cannot mix dx and ds forms yet")

    # The dimension-generic entry points carry the unit's name too.  The
    # per-element kernels spell it -- `mooney_rivlin_kelvin_voigt_total_tet4_*`
    # -- and `_dispatch_mapping` keeps it when it splices the dimension in, so
    # the roll-up it publishes is `..._total_residual_3d_a_msoa`.  Rebuilding
    # that name from the material alone finds nothing, and the wrapper then
    # emits its "dispatch was not generated" arm for a dispatch that is sitting
    # right there in the generated source.
    # The same question the header asks: does this material carry a rate,
    # and so hold a scheme?  Until now only the coupled wrapper could
    # answer it, which is why its machinery lived only there.
    holds_scheme = _has_time_rate(material)
    # Where the history comes from.  A scheme owns it, so a wrapper holding
    # one has to ask the scheme rather than the buffer a caller set -- that
    # buffer is null for the whole run, and every body guarding on it refuses
    # before it computes anything.
    previous_state = _RESIDUAL_PREVIOUS_STATE[holds_scheme]
    dispatch_stem = "_".join(
        part
        for part in (
            material.name,
            str(
                next(iter(form_collections.values())).equation_name or ""
            ),
        )
        if part
    )

    # A residual whose 0-form is a merit can compute it here: it is half the
    # squared norm of what `gradient` already produces.  One whose 0-form is a
    # potential generally needs an element kernel this emitter cannot yet build,
    # and keeps the failing stub rather than being handed a different quantity.
    #
    # The exception is a potential that is the linear work `g . u` -- a forcing
    # term, linear in the test function and independent of the field -- which
    # `gradient` already determines and which needs no kernel at all.  That is
    # the identity the boundary path has used since the traction got its 0-form;
    # the measure was never part of it.
    emits_merit = _residual_zero_form_is_assembled_norm(form_collections)
    emits_linear_work = not emits_merit and _boundary_potential_is_linear_work(
        form_collections
    )

    defaults = _seed_lines(material.parameter_defaults)
    declarations = []
    residual_cases = []
    action_cases = []
    hessian_crs_cases = []
    hessian_bsr_cases = []
    performance_cases = {"value": [], "gradient": [], "apply": []}
    dependencies_by_dim = {}
    parameter_names_by_dim = {}
    fields_by_dim = {}
    block_size_by_dim = {}
    residual_affine_metric_flags = []
    action_affine_metric_flags = []
    residual_affine_metric_soa_flags = []
    action_affine_metric_soa_flags = []
    residual_affine_metric_aos_flags = []
    action_affine_metric_aos_flags = []
    residual_affine_metric_aos_elements_by_dim = {}
    action_affine_metric_aos_elements_by_dim = {}
    residual_affine_metric_aos_unit_elements_by_dim = {}
    action_affine_metric_aos_unit_elements_by_dim = {}
    for element in elements:
        dim = _element_dim(element)
        # Per element, not per new dimension.  This used to live inside the
        # `if` below, so on the second element of a dimension it kept whatever
        # collection the previous iteration left behind -- and the auto-added
        # PROTEUS_QUAD4 is appended after the 3D elements, so the 2D field's
        # component count was read from the 3D collection.
        collection = form_collections[dim]
        dependencies = dependencies_by_dim.get(dim)
        if dependencies is None:
            dependencies = (
                collection.form_metadata(_form_order_one()).dependencies,
                collection.form_metadata(_form_order_two()).dependencies,
            )
            dependencies_by_dim[dim] = dependencies
            parameter_names_by_dim[dim] = tuple(str(symbol) for symbol in collection.parameters)
            fields_by_dim[dim] = tuple(collection.fields)
            block_size_by_dim[dim] = sum(int(field.components) for field in collection.fields)
        residual_dependencies, action_dependencies = dependencies
        parameter_index = {
            name: index for index, name in enumerate(parameter_names_by_dim[dim])
        }
        # The unit's name sits between the material and the element, exactly
        # as the kernels spell it.  It is empty for a material written as one
        # unnamed equation, and `total` for one whose wrapper is built over the
        # unit carrying its whole residual -- which is what lets a mixed
        # material reach this path at all.
        stem = "_".join(
            part
            for part in (
                material.name,
                str(collection.equation_name or ""),
                _element_name(element).lower(),
            )
            if part
        )
        performance_cases["gradient"].append(
            _performance_case(
                element,
                ("%s_residual_esoa_diagnostics" % stem,),
                affine_flags=("residual_uses_affine",),
            )
        )
        performance_cases["apply"].append(
            _performance_case(
                element,
                ("%s_jacobian_action_esoa_diagnostics" % stem,),
                affine_flags=("jacobian_action_uses_affine",),
            )
        )
        residual_pointer_params = []
        if residual_dependencies.current:
            residual_pointer_params.append("const real_t *")
        if residual_dependencies.previous:
            residual_pointer_params.append("const real_t *")
        declarations.append(
            "int %s_residual_i_maos("
            "ptrdiff_t, ptrdiff_t, idx_t **, const geom_t *const *, "
            "const real_t *, %sreal_t *);"
            % (stem, "".join("%s, " % param for param in residual_pointer_params))
        )
        action_pointer_params = []
        if action_dependencies.current:
            action_pointer_params.append("const real_t *")
        if action_dependencies.previous:
            action_pointer_params.append("const real_t *")
        if action_dependencies.direction:
            action_pointer_params.append("const real_t *")
        declarations.append(
            "int %s_jacobian_action_i_maos("
            "ptrdiff_t, ptrdiff_t, idx_t **, const geom_t *const *, "
            "const real_t *, %sreal_t *);"
            % (stem, "".join("%s, " % param for param in action_pointer_params))
        )
        common_isoparametric = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), points"
        )
        residual_affine_uses_metric = _c_abi_function_uses_cached_metric(
            kernel_sources, "%s_residual_a_msoa" % stem
        )
        action_affine_uses_metric = _c_abi_function_uses_cached_metric(
            kernel_sources, "%s_jacobian_action_a_msoa" % stem
        )
        residual_affine_uses_metric_aos = _c_abi_function_exists(
            kernel_sources, "%s_residual_a_msoa_aos" % stem
        )
        action_affine_uses_metric_aos = _c_abi_function_exists(
            kernel_sources, "%s_jacobian_action_a_msoa_aos" % stem
        )
        residual_affine_uses_metric_aos_unit = _c_abi_function_exists(
            kernel_sources, "%s_residual_a_msoa_aos_unit" % stem
        )
        action_affine_uses_metric_aos_unit = _c_abi_function_exists(
            kernel_sources, "%s_jacobian_action_a_msoa_aos_unit" % stem
        )
        residual_affine_metric_flags.append(residual_affine_uses_metric)
        action_affine_metric_flags.append(action_affine_uses_metric)
        residual_affine_metric_soa_flags.append(
            residual_affine_uses_metric and not residual_affine_uses_metric_aos
        )
        action_affine_metric_soa_flags.append(
            action_affine_uses_metric and not action_affine_uses_metric_aos
        )
        residual_affine_metric_aos_flags.append(residual_affine_uses_metric_aos)
        action_affine_metric_aos_flags.append(action_affine_uses_metric_aos)
        mesh_element = _mesh_element_name(element)
        if residual_affine_uses_metric_aos:
            residual_affine_metric_aos_elements_by_dim.setdefault(dim, []).append(mesh_element)
        if action_affine_uses_metric_aos:
            action_affine_metric_aos_elements_by_dim.setdefault(dim, []).append(mesh_element)
        if residual_affine_uses_metric_aos_unit:
            residual_affine_metric_aos_unit_elements_by_dim.setdefault(dim, []).append(mesh_element)
        if action_affine_uses_metric_aos_unit:
            action_affine_metric_aos_unit_elements_by_dim.setdefault(dim, []).append(mesh_element)
        common_affine_residual = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), %s"
            % (
                _affine_metric_offsets(dim)
                if residual_affine_uses_metric
                # The geometry this kernel declares, not the geometry every
                # residual has happened to want.  A form that reads no gradient
                # -- a body force `-rho * g . v` needs the volume measure and
                # nothing else -- declares `g_det0` alone, and spelling the full
                # adjugate here hands it nine arguments it does not take.  This
                # is the `_for` variant the energy builder already uses, and
                # `_affine_metric_offsets` beside it records what deriving
                # geometry independently of the kernel cost the first time.
                else _affine_geometry_offsets_for(
                    kernel_sources, "%s_residual_a_msoa" % stem, dim
                )
            )
        )
        common_affine_residual_aos = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), geom_metric_aos"
        )
        common_affine_action = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), %s"
            % (
                _affine_metric_offsets(dim)
                if action_affine_uses_metric
                else "%s, determinant" % _affine_geometry_offsets(dim)
            )
        )
        common_affine_action_aos = (
            "domain.block->n_elements(), mesh->n_nodes(), "
            "element_connectivity(domain), geom_metric_aos"
        )
        residual_common_args = []
        residual_common_args.extend(
            _dependency_storage_args(residual_dependencies.parameters, parameter_index)
        )
        residual_setup = []
        if residual_dependencies.current:
            residual_setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "state",
                    "data",
                    "const real_t",
                )
            )
            residual_common_args.append("FIELD_STRIDE")
            residual_common_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "data", mixed_order)
            )
        if residual_dependencies.previous:
            residual_setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "previous",
                    "old_data",
                    "const real_t",
                )
            )
            residual_common_args.append("FIELD_STRIDE")
            residual_common_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "old_data", mixed_order)
            )
        residual_setup.extend(
            _residual_soa_view_declarations(
                fields_by_dim[dim],
                "out",
                "out",
                "real_t",
            )
        )
        residual_common_args.append("FIELD_STRIDE")
        residual_common_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "out", mixed_order))
        residual_unit_args = []
        if residual_dependencies.current:
            residual_unit_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "data", mixed_order)
            )
        residual_unit_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "out", mixed_order))
        residual_cases.append(
            _residual_dual_soa_case(
                element,
                "residual_uses_affine",
                (
                    "%s_residual_a_msoa_aos" % stem
                    if residual_affine_uses_metric_aos
                    else "%s_residual_a_msoa" % stem
                ),
                ", ".join(
                    (
                        common_affine_residual_aos
                        if residual_affine_uses_metric_aos
                        else common_affine_residual,
                        *residual_common_args,
                    )
                ),
                "%s_residual_i_msoa" % stem,
                ", ".join((common_isoparametric, *residual_common_args)),
                block_size_by_dim[dim],
                residual_setup,
                affine_unit_function=(
                    "%s_residual_a_msoa_aos_unit" % stem
                    if residual_affine_uses_metric_aos_unit
                    else None
                ),
                affine_unit_arguments=(
                    ", ".join((common_affine_residual_aos, *residual_unit_args))
                    if residual_affine_uses_metric_aos_unit
                    else None
                ),
                affine_unit_condition=(
                    "storage[0] == real_t(1)"
                    if residual_affine_uses_metric_aos_unit
                    else None
                ),
            )
        )
        action_common_args = []
        action_common_args.extend(
            _dependency_storage_args(action_dependencies.parameters, parameter_index)
        )
        action_setup = []
        if action_dependencies.current:
            action_setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "current",
                    "data",
                    "const real_t",
                )
            )
            action_common_args.append("FIELD_STRIDE")
            action_common_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "data", mixed_order)
            )
        if action_dependencies.previous:
            action_setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "previous",
                    "old_data",
                    "const real_t",
                )
            )
            action_common_args.append("FIELD_STRIDE")
            action_common_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "old_data", mixed_order)
            )
        if action_dependencies.direction:
            action_setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "direction",
                    "direction_data",
                    "const real_t",
                )
            )
            action_common_args.append("FIELD_STRIDE")
            action_common_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "direction_data", mixed_order)
            )
        action_setup.extend(
            _residual_soa_view_declarations(
                fields_by_dim[dim],
                "out",
                "out",
                "real_t",
            )
        )
        action_common_args.append("FIELD_STRIDE")
        action_common_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "out", mixed_order))
        action_unit_args = []
        if action_dependencies.direction:
            action_unit_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "direction_data", mixed_order)
            )
        action_unit_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "out", mixed_order))
        action_cases.append(
            _residual_dual_soa_case(
                element,
                "jacobian_action_uses_affine",
                (
                    "%s_jacobian_action_a_msoa_aos" % stem
                    if action_affine_uses_metric_aos
                    else "%s_jacobian_action_a_msoa" % stem
                ),
                ", ".join(
                    (
                        common_affine_action_aos
                        if action_affine_uses_metric_aos
                        else common_affine_action,
                        *action_common_args,
                    )
                ),
                "%s_jacobian_action_i_msoa" % stem,
                ", ".join((common_isoparametric, *action_common_args)),
                block_size_by_dim[dim],
                action_setup,
                affine_unit_function=(
                    "%s_jacobian_action_a_msoa_aos_unit" % stem
                    if action_affine_uses_metric_aos_unit
                    else None
                ),
                affine_unit_arguments=(
                    ", ".join((common_affine_action_aos, *action_unit_args))
                    if action_affine_uses_metric_aos_unit
                    else None
                ),
                affine_unit_condition=(
                    "storage[0] == real_t(1)"
                    if action_affine_uses_metric_aos_unit
                    else None
                ),
            )
        )
        hessian_common_args = []
        hessian_common_args.extend(
            _dependency_storage_args(action_dependencies.parameters, parameter_index)
        )
        hessian_setup = []
        if action_dependencies.current:
            hessian_setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "current",
                    "data",
                    "const real_t",
                )
            )
            hessian_common_args.append("FIELD_STRIDE")
            hessian_common_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "data", mixed_order)
            )
        if action_dependencies.previous:
            hessian_setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "previous",
                    "old_data",
                    "const real_t",
                )
            )
            hessian_common_args.append("FIELD_STRIDE")
            hessian_common_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "old_data", mixed_order)
            )
        # This list says whether the material assembles at all; the dispatch is
        # `_residual_hessian_dispatch_body`, which already reaches an element's
        # affine kernel through the cached adjugate.  So the question is whether
        # the element publishes *a* hessian, not an isoparametric one -- asking
        # only the latter left out every lowest-order simplex, and a material
        # whose elements are all lowest-order simplices got `return
        # SFEM_FAILURE;` for kernels it had generated.  `two_phase_flow` on TRI3
        # and TET4 is that material.
        hessian_crs_function = _residual_hessian_entry_point(
            kernel_sources, stem, "hessian_crs"
        )
        if hessian_crs_function is not None:
            hessian_crs_cases.append(
                _residual_soa_case(
                    element,
                    hessian_crs_function,
                    ", ".join(
                        (
                            common_isoparametric,
                            *hessian_common_args,
                            "rowptr",
                            "colidx",
                            "values",
                        )
                    ),
                    block_size_by_dim[dim],
                    hessian_setup,
                )
            )
        hessian_bsr_function = _residual_hessian_entry_point(
            kernel_sources, stem, "hessian_bsr"
        )
        if hessian_bsr_function is not None:
            hessian_bsr_cases.append(
                _residual_soa_case(
                    element,
                    hessian_bsr_function,
                    ", ".join(
                        (
                            common_isoparametric,
                            *hessian_common_args,
                            "rowptr",
                            "colidx",
                            "values",
                        )
                    ),
                    block_size_by_dim[dim],
                    hessian_setup,
                )
            )

    residual_uses_previous = any(
        dependencies[0].previous for dependencies in dependencies_by_dim.values()
    )
    action_uses_current = any(
        dependencies[1].current for dependencies in dependencies_by_dim.values()
    )
    # The load of a linear work is one vector, whatever the state: it is
    # assembled once and added from then on.  One that read a history would
    # change with it.
    caches_load = emits_linear_work and not residual_uses_previous
    action_uses_previous = any(
        dependencies[1].previous for dependencies in dependencies_by_dim.values()
    )
    hessian_state_alias = (
        "    const real_t *const current = state ? state : impl_->current;"
        if action_uses_current
        else ""
    )
    hessian_state_check = (
        "    if (%s) {\n"
        '      SFEM_ERROR("%s requires %s\\n");\n'
        "      return SFEM_FAILURE;\n"
        "    }"
        % (
            " || ".join(
                condition
                for condition in (
                    "!current" if action_uses_current else "",
                    "!%s" % previous_state if action_uses_previous else "",
                )
                if condition
            ),
            _op_class_name(material),
            (
                "current and previous states"
                if action_uses_current and action_uses_previous
                else (
                    "a current state"
                    if action_uses_current
                    else "a previous state"
                )
            ),
        )
        if action_uses_current or action_uses_previous
        else ""
    )
    hessian_previous_alias = (
        "      const real_t *const previous = %s;" % previous_state
        if action_uses_previous
        else ""
    )
    residual_affine_uses_metric = any(residual_affine_metric_flags)
    action_affine_uses_metric = any(action_affine_metric_flags)
    residual_affine_uses_metric_soa = any(residual_affine_metric_soa_flags)
    action_affine_uses_metric_soa = any(action_affine_metric_soa_flags)
    action_packed_affine_uses_metric_soa = any(
        _c_abi_function_uses_cached_metric(
            kernel_sources,
            "%s_jacobian_action_packed_%dd_a_msoa" % (dispatch_stem, dim),
        )
        for dim in (2, 3)
    )
    laplace_tet4_packed_affine_uses_metric_soa = (
        material.name == "laplace"
        and _c_abi_function_exists(
            kernel_sources,
            "laplace_tet4_jacobian_action_packed_a_msoa",
        )
    )
    laplace_proteus_hex8_packed_metric = (
        material.name == "laplace"
        and _c_abi_function_exists(
            kernel_sources,
            "laplace_proteus_hex8_private_metric_jacobian_action_packed_mesh_soa",
        )
    )
    laplace_tet10_packed_metric = (
        material.name == "laplace"
        and _c_abi_function_exists(
            kernel_sources,
            "laplace_tet10_private_metric_jacobian_action_packed_mesh_soa",
        )
    )
    action_affine_uses_metric_soa = (
        action_affine_uses_metric_soa
        or action_packed_affine_uses_metric_soa
        or laplace_tet4_packed_affine_uses_metric_soa
    )
    residual_affine_uses_metric_aos = any(residual_affine_metric_aos_flags)
    action_affine_uses_metric_aos = (
        any(action_affine_metric_aos_flags)
        or laplace_proteus_hex8_packed_metric
        or laplace_tet10_packed_metric
    )
    residual_affine_uses_jacobian = not all(residual_affine_metric_flags)
    action_affine_uses_jacobian = not all(action_affine_metric_flags)

    max_parameters = max(
        1,
        len(material.parameter_defaults),
        *(len(names) for names in parameter_names_by_dim.values()),
    )
    parameter_lines = _residual_parameter_array_lines(parameter_names_by_dim)
    laplace_packed_apply = material.name == "laplace"
    generated_packed_apply = any("_jacobian_action_packed_" in source for source in kernel_sources.values())
    use_laplace_packed_fast_path = laplace_packed_apply and not generated_packed_apply
    laplace_packed_include = '#include "sfem_PackedLaplacian.hpp"' if use_laplace_packed_fast_path else ""
    packed_scratch_include = '#include "packed_thread_scratch.hpp"' if generated_packed_apply else ""
    packed_scratch_prealloc = (
        """        if (impl_->space->has_packed_mesh()) {
      auto packed = impl_->space->packed_mesh();
      const ptrdiff_t max_nodes_per_pack = packed->max_nodes_per_pack();
      const int dim = impl_->space->mesh()->spatial_dimension();
      sfem::codegen::prealloc_thread_scratch<real_t>(
          0, (size_t)dim * (size_t)max_nodes_per_pack);
      sfem::codegen::prealloc_thread_scratch<real_t>(
          1, (size_t)max_nodes_per_pack);
      sfem::codegen::prealloc_thread_scratch<real_t>(
          2, (size_t)max_nodes_per_pack);
      sfem::codegen::prealloc_thread_scratch<real_t>(
          3, (size_t)max_nodes_per_pack);
    }"""
        if generated_packed_apply
        else ""
    )
    laplace_packed_helpers = (
        """
    bool packed_laplacian_apply_supported(const smesh::ElemType element_type) {
      switch (element_type) {
        case smesh::TET4:
        case smesh::TET10:
        case smesh::HEX8:
          return true;
        default:
          return false;
      }
    }

    bool can_use_packed_laplacian_apply(const FunctionSpace &space,
                      MultiDomainOp &domains) {
      if (!space.has_packed_mesh()) {
        return false;
      }

      for (auto &entry : domains.domains()) {
        const OpDomain &domain = entry.second;
        if (!packed_laplacian_apply_supported(domain.element_type)) {
          return false;
        }
        if (domain.parameters->require_real_value("kappa") != real_t(1)) {
          return false;
        }
      }

      return true;
    }
"""
        if laplace_packed_apply
        and use_laplace_packed_fast_path
        else ""
    )
    laplace_packed_member = (
        "    std::shared_ptr<Op> packed_affine_apply;"
        if use_laplace_packed_fast_path
        else ""
    )
    laplace_packed_apply_fast_path = (
        """
    if (impl_->jacobian_action_uses_affine &&
      can_use_packed_laplacian_apply(*impl_->space, *impl_->domains)) {
      if (!impl_->packed_affine_apply) {
        impl_->packed_affine_apply = std::make_shared<PackedLaplacian>(impl_->space);
        if (impl_->packed_affine_apply->initialize() != SFEM_SUCCESS) {
          SFEM_ERROR("%s failed to initialize packed affine apply backend\\n");
          return SFEM_FAILURE;
        }
      }
      return impl_->packed_affine_apply->apply(current, direction, out);
    }
"""
        % _op_class_name(material)
        if use_laplace_packed_fast_path
        else ""
    )
    private_declarations = []
    if laplace_tet4_packed_affine_uses_metric_soa:
        private_declarations.append(
            """int laplace_tet4_jacobian_action_packed_a_msoa(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const double kappa,
    const ptrdiff_t direction_stride,
    const double *const RSTR u_direction,
    const ptrdiff_t out_stride,
    double *const RSTR u_out
);"""
        )
    for private_name in (
        "laplace_proteus_hex8_private_metric_jacobian_action_packed_mesh_soa",
        "laplace_tet10_private_metric_jacobian_action_packed_mesh_soa",
    ):
        if material.name == "laplace" and _c_abi_function_exists(kernel_sources, private_name):
            private_declarations.append(
                """int %s(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const RSTR g_met,
    const double kappa,
    const ptrdiff_t direction_stride,
    const double *const RSTR u_direction,
    const ptrdiff_t out_stride,
    double *const RSTR u_out
);"""
                % private_name
            )
    if c_abi_header:
        declaration_block = (
            'extern "C" {\n%s\n}' % "\n".join(private_declarations)
            if private_declarations
            else ""
        )
    else:
        declaration_block = 'extern "C" {\n%s\n}' % "\n".join(
            [*declarations, *private_declarations]
        )
    residual_dispatch_body = _residual_apply_dispatch_body(
        dispatch_stem,
        "residual",
        "residual_uses_affine",
        "state",
        kernel_sources,
        {dim: deps[0] for dim, deps in dependencies_by_dim.items()},
        parameter_names_by_dim,
        fields_by_dim,
        block_size_by_dim,
        residual_affine_metric_aos_elements_by_dim,
        residual_affine_metric_aos_unit_elements_by_dim,
        "      ",
        mixed_order=mixed_order,
    )
    # The product is published for a team when its kernels have `_team` twins: the same
    # dispatch, the twins called (`_team_product`).  The packed Laplacian fast path applies
    # another operator, which opens its own region, so it has no team form.
    action_dispatch_bodies = tuple(
        _residual_apply_dispatch_body(
            dispatch_stem,
            "jacobian_action",
            "jacobian_action_uses_affine",
            "current",
            kernel_sources,
            {dim: deps[1] for dim, deps in dependencies_by_dim.items()},
            parameter_names_by_dim,
            fields_by_dim,
            block_size_by_dim,
            action_affine_metric_aos_elements_by_dim,
            action_affine_metric_aos_unit_elements_by_dim,
            "      ",
            mixed_order=mixed_order,
            tail=tail,
        )
        for tail in ("", ABI_TEAM_TAIL)
    )
    # A material whose kernels have no `_team` twins (navier_stokes) has no team form; one
    # that has them must call them all (`_team_product`).
    has_team_twins = any(
        _c_abi_function_exists(
            kernel_sources,
            "%s_jacobian_action_%dd_%s_msoa%s" % (dispatch_stem, dim, geometry, ABI_TEAM_TAIL),
            public_only=True,
        )
        for dim in dependencies_by_dim
        for geometry in ("a", "i")
    )
    team = (
        current_target().team_region_pragma() is not None
        and not use_laplace_packed_fast_path
        and has_team_twins
        and _team_product(*action_dispatch_bodies, what=material.name)
    )
    action_dispatch_body = action_dispatch_bodies[team]
    template = """#include "sfem_%(header_stem)s.hpp"
%(c_abi_include)s
%(laplace_packed_include)s
%(packed_scratch_include)s

#include "sfem_FunctionSpace.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_DerefinedTimeScheme.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"
%(inexact_include)s
#include <cstring>%(merit_include)s

%(declaration_block)s

namespace sfem {
  namespace {
%(scheme_term_helper)s    constexpr int MAX_PARAMETERS = %(max_parameters)d;

    void seed_parameters(Parameters &parameters) {
%(defaults)s
    }

    void seed_material(MultiDomainOp &domains) {
      for (auto &entry : domains.domains()) {
        seed_parameters(*entry.second.parameters);
      }
    }

%(yaml_helpers)s

    smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh,
                                               const smesh::Mesh::Block &block) {
      for (size_t i = 0; i < mesh.n_blocks(); ++i) {
        if (mesh.block(i).get() == &block) {
          return static_cast<smesh::block_idx_t>(i);
        }
      }
      SFEM_ERROR("%(op)s: mesh block pointer not found in mesh.blocks()\\n");
      return 0;
    }

    //! The packs of a domain, -1 if it has none.  A micro-element view carries the name of its
    //! semi-structured block, whose packs hold whole macro elements.
    int packed_block_id_for_domain(const FunctionSpace::PackedMesh &packed, const OpDomain &domain) {
      if (domain.micro_element >= 0) return -1;
      for (ptrdiff_t i = 0; i < packed.n_blocks(); ++i) {
        if (packed.block_name(i) == domain.block->name()) {
          return static_cast<int>(i);
        }
      }
      return -1;
    }

    struct AffineGeometryCache {
      std::shared_ptr<smesh::JacobianAdjugateAndDeterminant> jacobian;
      std::shared_ptr<smesh::FFF> metric_soa;
      std::shared_ptr<smesh::FFF> metric_aos;
    };

    //! Whether this element leaves the operator no choice of geometry.
    //!
    //! A constant-P1 simplex publishes no isoparametric residual or action
    //! kernel, and assembly takes the affine kernel of every element that has
    //! one, so the operator reads a cached adjugate for these elements
    //! whatever the caller asked.  Every other element still caches only when
    //! asked.
    bool geometry_is_forced_affine(const smesh::ElemType element_type) {
      switch (element_type) {
%(forced_affine_element_cases)s        default:
          return false;
      }
    }

    int cache_affine_geometry(const std::shared_ptr<FunctionSpace> &space,
                                  MultiDomainOp &domains,
                                  const bool requested_jacobian,
                                  const bool requested_metric_soa,
                                  const bool requested_metric_aos) {
      auto mesh = space->mesh();
      for (auto &entry : domains.domains()) {
        const bool forced = geometry_is_forced_affine(entry.second.element_type);
        const bool needs_jacobian = requested_jacobian || forced;
        const bool needs_metric_soa = requested_metric_soa || (forced && %(forced_affine_uses_metric_soa)s);
        const bool needs_metric_aos = requested_metric_aos || (forced && %(forced_affine_uses_metric_aos)s);
        if (!needs_jacobian && !needs_metric_soa && !needs_metric_aos) {
          continue;
        }
        auto cache = std::static_pointer_cast<AffineGeometryCache>(
            entry.second.user_data);
        if (!cache) {
          cache = std::make_shared<AffineGeometryCache>();
        }
        const smesh::block_idx_t block_id =
            block_id_for_domain(*mesh, *entry.second.block);
        if (needs_jacobian && !cache->jacobian) {
          cache->jacobian = smesh::JacobianAdjugateAndDeterminant::create_SoA(
              mesh, %(geometry_memory_space)s, block_id);
          if (!cache->jacobian) {
            return SFEM_FAILURE;
          }
        }
        if (needs_metric_soa && !cache->metric_soa) {
          cache->metric_soa = smesh::FFF::create_SoA(
              mesh, %(geometry_memory_space)s, block_id);
          if (!cache->metric_soa) {
            return SFEM_FAILURE;
          }
        }
        if (needs_metric_aos && !cache->metric_aos) {
          cache->metric_aos = smesh::FFF::create_AoS(
              mesh, %(geometry_memory_space)s, block_id);
          if (!cache->metric_aos) {
            return SFEM_FAILURE;
          }
        }
        entry.second.user_data = std::static_pointer_cast<void>(cache);
      }
      return SFEM_SUCCESS;
    }

    void parameter_array(const Parameters &parameters,%(scheme_parameter)s
                             const int dim,
                             real_t *const values) {
      int index = 0;
%(parameter_lines)s
    }

    //! Where this build's kernels read the connectivity from.
    //!
    //! One function rather than the same expression at every call site, because
    //! the host and the device differ only here: a device Op hands its kernels
    //! the block's device copy, which is what every `gpu:` Op in SFEM passes
    //! and what a `__global__` body can dereference.
    idx_t **element_connectivity(const OpDomain &domain) {
      return %(element_connectivity)s;
    }

    //! Where the kernels read the mesh geometry from.  The mesh's own array on
    //! the host; a device target reads smesh's device copy, because a
    //! `__global__` body cannot dereference a host pointer -- and on a Grace
    //! Hopper node it sometimes can, which is worse: the merit came out exact
    //! at one mesh size and nonsense at the next.
    const geom_t *const *element_points(const std::shared_ptr<smesh::Mesh> &mesh) {
      return const_cast<const geom_t *const *>(%(points_accessor)s);
    }

    ptrdiff_t block_size_for_dim(const int dim) {
%(block_size_lines)s
    }
%(laplace_packed_helpers)s

    // The graphs an assembly was last handed and found well formed: a few, as a stored
    // tangent assembles window by window into graphs of its own (one per window of rows).
    struct CheckedGraph {
      struct Entry {
        const count_t *rowptr{nullptr};
        const idx_t *colidx{nullptr};
        ptrdiff_t n_rows{-1};
      };
      Entry entries[16];
      int next{0};
    };

    // Establish once per graph, at the first assembly into it, that the graph is well formed:
    // rows in order, every column in range, each row sorted and duplicate free.
    // The assembly kernels assume it -- they locate an entry and write to it
    // without re-checking that it is there -- so this is where the assumption
    // is earned.
    //
    // It used to be earned per element instead: every scatter walked its
    // NS x NS candidates, tested each with a three-condition branch
    // and reported through std::fprintf from inside the caller's parallel
    // region.  That paid O(elements x NS^2) on every assembly for a
    // property of the mesh and the graph together, which cannot change between
    // elements or between calls.  Here it is O(nnz), once.
    //
    // Not at setup: `initialize` built the space's scalar dof graph for this, which a
    // matrix-free solver never uses -- on a 76.6M-dof semi-structured mesh 6.2e9 entries,
    // past count_t -- while the block assembly writes into the node graph, which it never
    // checked.  `checked` remembers the last graphs that passed.
    //
    // Raw pointers rather than the graph type, so this does not depend on which
    // headers the generated wrapper happens to pull in.
    int check_graph(CheckedGraph &checked,
                    const count_t *const rowptr,
                    const idx_t *const colidx,
                    const ptrdiff_t n_rows) {
      for (const auto &entry : checked.entries) {
        if (rowptr == entry.rowptr && colidx == entry.colidx && n_rows == entry.n_rows) return SFEM_SUCCESS;
      }
      if (!rowptr || !colidx || n_rows < 0) {
        return SFEM_FAILURE;
      }
%(graph_host_view)s
      if (h_rowptr[0] != 0) {
        return SFEM_FAILURE;
      }
      const ptrdiff_t nnz = (ptrdiff_t)h_rowptr[n_rows];
      for (ptrdiff_t i = 0; i < n_rows; ++i) {
        const count_t begin = h_rowptr[i];
        const count_t end = h_rowptr[i + 1];
        if (end < begin || (ptrdiff_t)end > nnz) {
          return SFEM_FAILURE;
        }
        for (count_t k = begin; k < end; ++k) {
          if (h_colidx[k] < 0 || (ptrdiff_t)h_colidx[k] >= n_rows) {
            return SFEM_FAILURE;
          }
          if (k > begin && h_colidx[k] <= h_colidx[k - 1]) {
            return SFEM_FAILURE;
          }
        }
      }
      checked.entries[checked.next] = CheckedGraph::Entry{rowptr, colidx, n_rows};
      checked.next = (checked.next + 1) %% 16;
      return SFEM_SUCCESS;
    }
  }  // namespace

  class %(op)s::Impl {
  public:
    explicit Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    std::shared_ptr<FunctionSpace> space;
    std::shared_ptr<MultiDomainOp> domains;
%(laplace_packed_member)s
%(time_scheme_member)s    std::shared_ptr<Buffer<real_t>> previous_buffer;
    const real_t *previous{nullptr};
    const real_t *current{nullptr};
    bool residual_uses_affine{false};
    bool jacobian_action_uses_affine{false};
    CheckedGraph crs_graph;
    CheckedGraph bsr_graph;
%(load_member)s%(inexact_impl_field)s%(previous_state_accessor)s  };

  std::unique_ptr<Op> %(op)s::create(const std::shared_ptr<FunctionSpace> &space) {
    const ptrdiff_t expected_block_size =
        block_size_for_dim(space->mesh()->spatial_dimension());
    if (space->block_size() != expected_block_size) {
      SFEM_ERROR("%(op)s requires block_size=%%ld\\n",
                       static_cast<long>(expected_block_size));
      return nullptr;
    }
    auto op = std::make_unique<%(op)s>(space);
    op->initialize();
    return op;
  }

  %(op)s::%(op)s(const std::shared_ptr<FunctionSpace> &space)
    : impl_(std::make_unique<Impl>(space)) {}
  %(op)s::~%(op)s() = default;

  ptrdiff_t %(op)s::n_dofs_domain() const { return impl_->space->n_dofs(); }
  ptrdiff_t %(op)s::n_dofs_image() const { return impl_->space->n_dofs(); }

%(performance_methods)s

  int %(op)s::initialize(const std::vector<std::string> &block_names) {
    SFEM_TRACE_SCOPE("%(op)s::initialize");
%(load_reset)s    impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
    // A micro-element space hands each semi-structured macro element over as its micro
    // elements, which these kernels assemble as HEX8.
    impl_->domains->set_micro_elements(impl_->space->micro_elements());
    seed_material(*impl_->domains);
    const bool needs_affine_jacobian =
        (impl_->residual_uses_affine && %(residual_affine_uses_jacobian)s) ||
        (impl_->jacobian_action_uses_affine && %(action_affine_uses_jacobian)s);
    const bool needs_a_met_soa =
        (impl_->residual_uses_affine && %(residual_affine_uses_metric_soa)s) ||
        (impl_->jacobian_action_uses_affine && %(action_affine_uses_metric_soa)s);
    const bool needs_affine_metric_aos =
        (impl_->residual_uses_affine && %(residual_affine_uses_metric_aos)s) ||
        (impl_->jacobian_action_uses_affine && %(action_affine_uses_metric_aos)s);
    // Unconditionally, because the builder skips a domain that neither asked
    // for affine geometry nor is an element that forces it.  Gating the call
    // on the request alone left a constant-P1 simplex with no cached adjugate
    // and an affine kernel as its only route.
    {
      const int status = cache_affine_geometry(impl_->space,
                                                     *impl_->domains,
                                                     needs_affine_jacobian,
                                                     needs_a_met_soa,
                                                     needs_affine_metric_aos);
      if (status != SFEM_SUCCESS) return status;
    }
%(packed_scratch_prealloc)s
    return SFEM_SUCCESS;
  }

  int %(op)s::update(const real_t *const x) {
    SFEM_TRACE_SCOPE("%(op)s::update");
    impl_->current = x;
    return SFEM_SUCCESS;
  }

  int %(op)s::update(const real_t *const previous,
                       const real_t *const current) {
    SFEM_TRACE_SCOPE("%(op)s::update");
    impl_->previous_buffer.reset();
    impl_->previous = previous;
    impl_->current = current;
    return SFEM_SUCCESS;
  }

%(gradient_head)s    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
%(gradient_affine_geometry)s      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters,%(scheme_argument)s
              mesh->spatial_dimension(),
              storage);
%(gradient_previous_alias)s
%(residual_dispatch_body)s
    });
  }

  int %(op)s::%(apply_method)s(%(apply_team_parameter)sconst real_t *const %(apply_state_parameter)s,
                      const real_t *const %(apply_direction_parameter)s,
                      real_t *const %(apply_out_parameter)s%(apply_scope_parameter)s) {
%(apply_trace)s
%(apply_current_alias)s%(apply_state_check)s%(scheme_apply_term)s
    auto mesh = impl_->space->mesh();
%(apply_points_alias)s%(laplace_packed_apply_fast_path)s
    return impl_->domains->iterate([&](const OpDomain &domain) {%(apply_domain_range)s
%(apply_affine_geometry)s      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters,%(scheme_argument)s
              mesh->spatial_dimension(),
              storage);
%(apply_previous_alias)s
%(action_dispatch_body)s
    });
  }
%(apply_team_methods)s
  void %(op)s::set_field(const char *name,
                           const std::shared_ptr<Buffer<real_t>> &values,
                           const int component) {
    SFEM_TRACE_SCOPE("%(op)s::set_field");
    if (component != 0 || std::strcmp(name, "previous") != 0) {
      SFEM_ERROR("%(op)s supports set_field(\\"previous\\", buffer, 0)\\n");
      return;
    }
    impl_->previous_buffer = values;
    impl_->previous = values->data();
  }

  void %(op)s::set_value_in_block(const std::string &block_name,
                  const std::string &var_name,
                  const real_t value) {
    SFEM_TRACE_SCOPE("%(op)s::set_value_in_block");
    impl_->domains->set_value_in_block(block_name, var_name, value);
%(load_reset)s  }
%(derefine)s
  void %(op)s::set_option(const std::string &name, const bool val) {
    SFEM_TRACE_SCOPE("%(op)s::set_option");
    AffineOption options[] = {
%(affine_options)s
    };
    const bool matched = set_affine_option(name, val, options, sizeof(options) / sizeof(options[0]));
%(load_reset)s    if (matched && val && impl_->domains) {
      const bool needs_affine_jacobian =
          (impl_->residual_uses_affine && %(residual_affine_uses_jacobian)s) ||
          (impl_->jacobian_action_uses_affine && %(action_affine_uses_jacobian)s);
      const bool needs_a_met_soa =
          (impl_->residual_uses_affine && %(residual_affine_uses_metric_soa)s) ||
          (impl_->jacobian_action_uses_affine && %(action_affine_uses_metric_soa)s);
      const bool needs_affine_metric_aos =
          (impl_->residual_uses_affine && %(residual_affine_uses_metric_aos)s) ||
          (impl_->jacobian_action_uses_affine && %(action_affine_uses_metric_aos)s);
      if (cache_affine_geometry(impl_->space,
                                      *impl_->domains,
                                      needs_affine_jacobian,
                                      needs_a_met_soa,
                                      needs_affine_metric_aos) != SFEM_SUCCESS) {
        SFEM_ERROR("%(op)s failed to cache affine geometry\\n");
      }
    }
  }
%(set_time_scheme_method)s
#ifdef SFEM_ENABLE_RYAML
  std::shared_ptr<Op> %(op)s::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) {
    SFEM_TRACE_SCOPE("%(op)s::create_from_yaml");
    auto ret = std::make_shared<%(op)s>(space);

    std::vector<std::string> block_names;
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (block.has_child("name")) {
          block_names.push_back(yaml_read_string(block["name"]));
        }
      }
    }

    AffineOption options[] = {
%(yaml_affine_options)s
    };
    read_affine_options(node, options, sizeof(options) / sizeof(options[0]));

    if (ret->initialize(block_names) != SFEM_SUCCESS) {
      return nullptr;
    }

    real_t defaults[N_MATERIAL_PARAMETERS];
    material_defaults(defaults);
    real_t top_values[N_MATERIAL_PARAMETERS];
    copy_material_parameters(defaults, top_values);
    if (material_from_yaml(node, defaults, top_values)) {
      set_material(*ret->impl_->domains, top_values);
    }

    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (!block.has_child("name")) {
          continue;
        }

        real_t block_values[N_MATERIAL_PARAMETERS];
        copy_material_parameters(top_values, block_values);
        if (!material_from_yaml(block, top_values, block_values)) {
          continue;
        }

        const std::string block_name = yaml_read_string(block["name"]);
        set_material_in_block(*ret->impl_->domains, block_name, block_values);
      }
    }

    return ret;
  }
#endif  // SFEM_ENABLE_RYAML

  int %(op)s::hessian_crs(const real_t *const %(hessian_crs_state_parameter)s,
              const count_t *const %(hessian_crs_rowptr_parameter)s,
              const idx_t *const %(hessian_crs_colidx_parameter)s,
              real_t *const %(hessian_crs_values_parameter)s) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_crs");
%(hessian_crs_body)s
  }

%(hessian_bsr_forwarder)s  int %(op)s::hessian_bsr_typed(const real_t *const %(hessian_bsr_state_parameter)s,
              const count_t *const %(hessian_bsr_rowptr_parameter)s,
              const idx_t *const %(hessian_bsr_colidx_parameter)s,
              const enum smesh::PrimitiveType %(hessian_bsr_values_type_parameter)s,
              void *const %(hessian_bsr_values_parameter)s) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_bsr");
%(hessian_bsr_body)s
  }

%(merit_methods)s}  // namespace sfem
"""
    substitutions = {
        "op": _op_class_name(material),
        "derefine": _derefine_op_source(_op_class_name(material), holds_scheme),
        "header_stem": _op_file_stem(material),
        "stream_member": _op_stream_member(),
        "c_abi_include": '#include "%s"' % c_abi_header if c_abi_header else "",
        "laplace_packed_include": laplace_packed_include,
        "packed_scratch_include": packed_scratch_include,
        "packed_scratch_prealloc": packed_scratch_prealloc,
        "element_scratch_include": _element_scratch_include(),
        "element_scratch_fields": "\n".join(_element_scratch_fields()),
        "element_scratch_alloc": _element_scratch_allocation("    ", "impl_->element_capacity"),
        "element_scratch_grow": _element_scratch_allocation("        ", "nvalues"),
        "element_scratch_zero": _element_scratch_zeroing("      ", "nvalues"),
        "steps_staging": _steps_staging("      "),
        "element_scalar_reduction": _element_scalar_reduction("      "),
        "declaration_block": (
            declaration_block
        ),
        "declarations": "\n".join(declarations),
        "max_parameters": max_parameters,
        "defaults": defaults,
        "yaml_helpers": _yaml_helpers(material),
        "parameter_lines": parameter_lines,
        "element_connectivity": _element_connectivity_expression(),
        "execution_space": current_target().execution_space(),
        "execution_context": _op_execution_context(),
        "points_accessor": _points_accessor_expression(),
        "graph_host_view": _graph_host_view(),
        "geometry_memory_space": _geometry_memory_space_expression(),
        "block_size_lines": _residual_block_size_lines(block_size_by_dim),
        "laplace_packed_helpers": laplace_packed_helpers,
        "laplace_packed_member": laplace_packed_member,
        # The time scheme, which used to reach only the coupled wrapper.
        # A material carrying a rate needs the same six hooks whichever
        # shape its wrapper has, and they were already factored into
        # tables keyed on exactly that question.
        "time_scheme_member": _COUPLED_SCHEME_MEMBER[holds_scheme],
        "previous_state_accessor": _RESIDUAL_PREVIOUS_STATE_ACCESSOR[holds_scheme],
        "scheme_term_helper": _COUPLED_SCHEME_TERM_HELPER[holds_scheme],
        "set_time_scheme_method": _COUPLED_SET_TIME_SCHEME[holds_scheme]
        % {"op": _op_class_name(material)}
        + (_gradient_recordable_method(_op_class_name(material)) if holds_scheme else ""),
        "scheme_apply_term": (_RESIDUAL_SCHEME_TEAM_APPLY if team else _RESIDUAL_SCHEME_APPLY)[holds_scheme],
        "scheme_parameter": _COUPLED_SCHEME_PARAMETER[holds_scheme],
        "scheme_argument": _RESIDUAL_SCHEME_ARGUMENT[holds_scheme],
        "laplace_packed_apply_fast_path": laplace_packed_apply_fast_path,
        **_residual_apply_head(
            _op_class_name(material), team, holds_scheme, bool(_inexact_units(kernel_sources))
        ),
        "inexact_include": _inexact_includes(material, kernel_sources),
        "inexact_impl_field": _inexact_impl_field(material, kernel_sources),
        "performance_methods": _performance_methods(_op_class_name(material), material.name, elements, performance_cases),
        # The merit and the linear work both use std::vector, so either brings
        # the header.
        "merit_include": (
            ("\n#include <vector>" if emits_merit or (emits_linear_work and not caches_load) else "")
            + (_linear_work_includes(_runs_on_device(), caches_load) if emits_linear_work and not emits_merit else "")
        ),
        "merit_methods": (
            _residual_merit_methods(_op_class_name(material))
            if emits_merit
            else _linear_work_value_method(_op_class_name(material), caches_load)
            if emits_linear_work
            else """    int %s::value(const real_t *, real_t *const) {
    SFEM_TRACE_SCOPE("%s::value");
    return SFEM_FAILURE;
  }
""" % (_op_class_name(material), _op_class_name(material))
        ),
        "residual_cases": "\n".join(residual_cases),
        "action_cases": "\n".join(action_cases),
        "residual_dispatch_body": residual_dispatch_body,
        "action_dispatch_body": action_dispatch_body,
        "gradient_affine_geometry": _residual_affine_geometry_lines(
            _op_class_name(material),
            "residual",
            "residual_uses_affine",
            {
                "jacobian": _cpp_bool(residual_affine_uses_jacobian),
                "metric_soa": _cpp_bool(residual_affine_uses_metric_soa),
                "metric_aos": _cpp_bool(residual_affine_uses_metric_aos),
            },
            residual_dispatch_body,
            operation_forced_affine_elements(kernel_sources, dispatch_stem, ("residual",)),
        ),
        "apply_affine_geometry": _residual_affine_geometry_lines(
            _op_class_name(material),
            "jacobian action",
            "jacobian_action_uses_affine",
            {
                "jacobian": _cpp_bool(action_affine_uses_jacobian),
                "metric_soa": _cpp_bool(action_affine_uses_metric_soa),
                "metric_aos": _cpp_bool(action_affine_uses_metric_aos),
            },
            action_dispatch_body,
            operation_forced_affine_elements(kernel_sources, dispatch_stem, ("jacobian_action",)),
        ),
        "forced_affine_element_cases": _forced_affine_element_cases(
            _residual_cached_geometry_elements(kernel_sources, dispatch_stem)
        ),
        "forced_affine_uses_metric_soa": _cpp_bool(
            residual_affine_uses_metric_soa or action_affine_uses_metric_soa
        ),
        "forced_affine_uses_metric_aos": _cpp_bool(
            residual_affine_uses_metric_aos or action_affine_uses_metric_aos
        ),
        "hessian_crs_body": (
            _graph_check_lines(_op_class_name(material), "crs") +
            "%s\n"
            "%s\n"
            # The inertia, as in the gradient and the apply: a tangent without
            # it is the static one, and Newton on it stalls once the mass
            # dominates (small dt).
            "%s"
            "    auto mesh = impl_->space->mesh();\n"
            "    auto points = element_points(mesh);\n"
            "    return impl_->domains->iterate([&](const OpDomain &domain) {\n"
            "      real_t storage[MAX_PARAMETERS];\n"
            # The scheme's shift arrives through the same parameter array the
            # gradient and the apply fill, so this call takes the same
            # argument.  Spelling it without the scheme compiled only while no
            # material reaching this path held one.
            "      parameter_array(*domain.parameters,%s\n"
            "              mesh->spatial_dimension(),\n"
            "              storage);\n"
            "%s\n"
            "%s\n"
            "    });"
            % (
                hessian_state_alias,
                hessian_state_check,
                _RESIDUAL_SCHEME_HESSIAN_CRS[holds_scheme].replace(
                    "(current,", "(current," if action_uses_current else "(nullptr,"
                ),
                _RESIDUAL_SCHEME_ARGUMENT[holds_scheme],
                hessian_previous_alias,
                _residual_hessian_dispatch_body(
                    dispatch_stem,
                    "hessian_crs",
                    kernel_sources,
                    {dim: deps[1] for dim, deps in dependencies_by_dim.items()},
                    parameter_names_by_dim,
                    fields_by_dim,
                    block_size_by_dim,
                    ("rowptr", "colidx", "values"),
                    "      ",
                    mixed_order=mixed_order,
                ),
            )
            if hessian_crs_cases
            else _residual_without_assembly(emits_linear_work)
        ),
        "hessian_bsr_body": (
            _graph_check_lines(_op_class_name(material), "bsr") +
            "%s\n"
            "%s\n"
            # The inertia, as in the gradient and the apply: a tangent without
            # it is the static one, and Newton on it stalls once the mass
            # dominates (small dt).
            "%s"
            "    auto mesh = impl_->space->mesh();\n"
            "    auto points = element_points(mesh);\n"
            "    return impl_->domains->iterate([&](const OpDomain &domain) {\n"
            "      real_t storage[MAX_PARAMETERS];\n"
            # The scheme's shift arrives through the same parameter array the
            # gradient and the apply fill, so this call takes the same
            # argument.  Spelling it without the scheme compiled only while no
            # material reaching this path held one.
            "      parameter_array(*domain.parameters,%s\n"
            "              mesh->spatial_dimension(),\n"
            "              storage);\n"
            "%s\n"
            "%s\n"
            "    });"
            % (
                hessian_state_alias,
                hessian_state_check,
                _RESIDUAL_SCHEME_HESSIAN_BSR[holds_scheme].replace(
                    "(current,", "(current," if action_uses_current else "(nullptr,"
                ),
                _RESIDUAL_SCHEME_ARGUMENT[holds_scheme],
                hessian_previous_alias,
                _residual_hessian_dispatch_body(
                    dispatch_stem,
                    "hessian_bsr",
                    kernel_sources,
                    {dim: deps[1] for dim, deps in dependencies_by_dim.items()},
                    parameter_names_by_dim,
                    fields_by_dim,
                    block_size_by_dim,
                    ("rowptr", "colidx", "values"),
                    "      ",
                    mixed_order=mixed_order,
                ),
            )
            if hessian_bsr_cases
            else _residual_without_assembly(emits_linear_work)
        ),
        "affine_options": _affine_option_entries(
            "residual_uses_affine",
            "jacobian_action_uses_affine",
        ),
        "residual_affine_uses_jacobian": _cpp_bool(residual_affine_uses_jacobian),
        "action_affine_uses_jacobian": _cpp_bool(action_affine_uses_jacobian),
        "residual_affine_uses_metric": _cpp_bool(residual_affine_uses_metric),
        "action_affine_uses_metric": _cpp_bool(action_affine_uses_metric),
        "residual_affine_uses_metric_soa": _cpp_bool(residual_affine_uses_metric_soa),
        "action_affine_uses_metric_soa": _cpp_bool(action_affine_uses_metric_soa),
        "residual_affine_uses_metric_aos": _cpp_bool(residual_affine_uses_metric_aos),
        "action_affine_uses_metric_aos": _cpp_bool(action_affine_uses_metric_aos),
        "yaml_affine_options": _affine_option_entries(
            "residual_uses_affine",
            "jacobian_action_uses_affine",
            owner="ret->impl_",
        ),
        "load_member": _LOAD_MEMBER if caches_load else "",
        "load_reset": "    impl_->load.reset();\n" if caches_load else "",
        "gradient_head": (_CACHED_LOAD_GRADIENT_HEAD if caches_load else _RESIDUAL_GRADIENT_HEAD)
        % {
            "op": _op_class_name(material),
            "gradient_previous_check": (
                "    if (!%s) {\n" % previous_state +
                '      SFEM_ERROR("%s requires a previous state\\n");\n'
                "      return SFEM_FAILURE;\n"
                "    }" % _op_class_name(material)
                if residual_uses_previous
                else ""
            ),
            "scheme_gradient_term": _RESIDUAL_SCHEME_GRADIENT[holds_scheme],
        },
        "gradient_previous_alias": (
            "      const real_t *const previous = %s;" % previous_state
            if residual_uses_previous
            else ""
        ),
        "apply_state_check": (
            "    if (%s) {\n"
            '      SFEM_ERROR("%s requires %s\\n");\n'
            "      return SFEM_FAILURE;\n"
            "    }"
            % (
                " || ".join(
                    condition
                    for condition in (
                        "!current" if action_uses_current else "",
                        "!%s" % previous_state if action_uses_previous else "",
                    )
                    if condition
                ),
                _op_class_name(material),
                (
                    "current and previous states"
                    if action_uses_current and action_uses_previous
                    else (
                        "a current state"
                        if action_uses_current
                        else "a previous state"
                    )
                ),
            )
            if action_uses_current or action_uses_previous
            else ""
        ),
        "apply_previous_alias": (
            "      const real_t *const previous = %s;" % previous_state
            if action_uses_previous
            else ""
        ),
    }
    substitutions.update(_residual_signature_names(substitutions))
    source = template % substitutions
    source = _append_inexact_definitions(
        source,
        _inexact_definitions(
            material,
            form_collections,
            kernel_sources,
            affine_condition="impl_->jacobian_action_uses_affine || domain.element_type == smesh::TET4",
            affine_cache="jacobian",
            holds_scheme=holds_scheme,
            previous_state="impl_->previous_state()" if holds_scheme else "impl_->previous",
            team=team,
        ),
    )
    # A volume forcing publishes the stepped 0-form too, now that the energy
    # merit asks every operator for it.
    # A potential this emitter cannot evaluate is no potential to the line
    # search: the operator reduces node-wise with the residual it assembles,
    # rather than declaring a 0-form whose `value` refuses.
    return _header(material, True, publishes_value_steps=emits_linear_work,
                   node_wise=not emits_linear_work, state_independent=emits_linear_work,
                   caches_load=caches_load,
                   linear=_tangent_is_constant(form_collections),
                   publishes_inexact=bool(_inexact_units(kernel_sources)), team=team), \
        _bind_team_views(source, _op_class_name(material))


_GRAPH_ROWS = {
    "crs": "impl_->space->n_dofs()",
    "bsr": "impl_->space->n_dofs() / impl_->space->block_size()",
}


def _graph_check_lines(op_name, fmt):
    """An assembly's refusal of a malformed graph (`check_graph`): CRS rows are dofs, BSR rows nodes."""
    return (
        "    if (check_graph(impl_->%s_graph, rowptr, colidx, %s) != SFEM_SUCCESS) {\n"
        '      SFEM_ERROR("%s::hessian_%s: the graph is malformed; the assembly kernels assume it is not\\n");\n'
        "      return SFEM_FAILURE;\n"
        "    }\n" % (fmt, _GRAPH_ROWS[fmt], op_name, fmt)
    )


def _residual_without_assembly(linear_work):
    """The assembled Jacobian of a residual material that publishes no kernel for it.

    Linear work has none because its Jacobian is identically zero, and adding
    nothing to the matrix is assembling it; refusing would fail every
    `Function::hessian_*` that holds a forcing. Any other residual without a
    kernel refuses.
    """
    if linear_work:
        return "    // Linear work: the Jacobian is zero.\n    return SFEM_SUCCESS;"
    return "    return SFEM_FAILURE;"


def _hyperelastic_signature_names(substitutions):
    """The energy wrapper's optional locals, declared where their body reads them.

    The AoS adjugate is bound only for an operation whose dispatch passes it,
    and a Hessian with no kernel to dispatch to names neither the coordinates
    nor the domain it is handed.
    """
    names = {}
    for operation, keys in (
        ("gradient", ("gradient_packed_dispatch_body", "gradient_dispatch_body")),
        ("apply", ("apply_dispatch_body",)),
    ):
        reads = _wrapper_reads(
            "\n".join(substitutions[key] for key in keys), "adjugate_aos"
        )
        names["%s_adjugate_aos_declaration" % operation] = (
            "      const geom_t *adjugate_aos = nullptr;\n" if reads else ""
        )
        names["%s_adjugate_aos_binding" % operation] = (
            "          adjugate_aos = reinterpret_cast<const geom_t *>(\n"
            "              cache->jacobian_aos->jacobian_adjugate_AoS()->data());\n"
            if reads
            else ""
        )
    for method in ("hessian_crs", "hessian_bsr", "hessian_block_diag_sym"):
        body = substitutions["%s_dispatch_body" % method]
        names["%s_points_alias" % method] = (
            "    auto points = element_points(mesh);\n"
            if _wrapper_reads(body, "points")
            else ""
        )
        names["%s_domain_parameter" % method] = _parameter_name(
            "domain", _wrapper_reads(body, "domain")
        )
    return names


_HELPER_NAME = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_NOT_A_FUNCTION = re.compile(r"^\s*(#|//|struct\b|class\b|using\b|enum\b|typedef\b)")


def _anonymous_namespace_entities(lines, opening):
    """The top-level entities of the anonymous namespace opened at `opening`.

    Each entity is `(first, last, name)`, inclusive line indices, with `name`
    set for a function definition and None for anything else.  A run of
    comment lines belongs to the entity it precedes, so a function and its
    documentation go together.
    """
    entities = []
    depth = 0
    start = None
    for index in range(opening + 1, len(lines)):
        line = lines[index]
        code = line.split("//", 1)[0]
        if depth == 0:
            stripped = line.strip()
            if stripped.startswith("}"):
                return entities, index
            if stripped.startswith("#") and start is not None:
                # A directive ends a run of comments: they do not document
                # what follows it, and must not be dropped with it.
                entities.append((start, index - 1, None))
                start = None
            if not stripped or stripped.startswith("#"):
                if start is None:
                    entities.append((index, index, None))
                continue
            if start is None:
                start = index
        depth += code.count("{") - code.count("}")
        if depth == 0 and start is not None and (
            code.rstrip().endswith("}") or code.rstrip().endswith(";")
        ):
            text = "\n".join(lines[start:index + 1])
            first_code = next(
                candidate
                for candidate in lines[start:index + 1]
                if candidate.strip() and not candidate.strip().startswith("//")
            )
            name = None
            # The name comes from code only: a documentation comment that says
            # "every element (HEX27, ...)" would otherwise name the helper
            # `element`, and liveness would then be judged on the wrong word.
            head = "\n".join(
                candidate.split("//", 1)[0] for candidate in lines[start:index + 1]
            ).split("{", 1)[0]
            match = _HELPER_NAME.search(head)
            if (
                match
                and "{" in text
                and "=" not in head
                and not _NOT_A_FUNCTION.match(first_code)
            ):
                name = match.group(1)
            entities.append((start, index, name))
            start = None
    return entities, len(lines)


def _drop_uncalled_helpers(source):
    """Remove the anonymous-namespace functions nothing in the wrapper calls.

    Every wrapper shape draws its file-local helpers from one shared set --
    seeding the material, reading YAML options, finding a packed block -- and
    which of them a given operator calls depends on which operations it
    publishes.  An uncalled one has internal linkage, so it is a
    `-Wunused-function` diagnostic rather than dead weight, and it is left out.
    Liveness is transitive: a helper called only by a dropped helper goes too.
    """
    lines = source.split("\n")
    opening = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip() == "namespace {"
        ),
        None,
    )
    if opening is None:
        return source
    entities, closing = _anonymous_namespace_entities(lines, opening)
    helpers = [entity for entity in entities if entity[2] is not None]
    if not helpers:
        return source
    owned = {}
    for first, last, name in helpers:
        for index in range(first, last + 1):
            owned[index] = name
    live = set()
    outside = "\n".join(
        line for index, line in enumerate(lines) if index not in owned
    )
    pending = [name for _, _, name in helpers if _wrapper_reads(outside, name)]
    while pending:
        name = pending.pop()
        if name in live:
            continue
        live.add(name)
        body = "\n".join(
            lines[index] for index, owner in owned.items() if owner == name
        )
        pending.extend(
            other
            for _, _, other in helpers
            if other not in live and other != name and _wrapper_reads(body, other)
        )
    dropped = set()
    for first, last, name in helpers:
        if name in live:
            continue
        dropped.update(range(first, last + 1))
        # The blank line that separated it from the next entity goes with it.
        if last + 1 < closing and not lines[last + 1].strip():
            dropped.add(last + 1)
    if not dropped:
        return source
    return "\n".join(
        line for index, line in enumerate(lines) if index not in dropped
    )


def _residual_signature_names(substitutions):
    """The residual wrapper's parameter and alias names, where their body reads them.

    A method with no kernel to dispatch to still has the signature its base
    class declares, so its parameters stay and only lose the names nothing
    reads; the state alias and the coordinates are declared only for a body
    that uses them.
    """
    apply_body = "\n".join(
        substitutions[key]
        for key in (
            "apply_state_check",
            "scheme_apply_term",
            "laplace_packed_apply_fast_path",
            "apply_affine_geometry",
            "apply_previous_alias",
            "action_dispatch_body",
        )
    )
    reads_current = _wrapper_reads(apply_body, "current")
    names = {
        "apply_current_alias": (
            "    const real_t *const current = state ? state : impl_->current;\n"
            if reads_current
            else ""
        ),
        "apply_points_alias": (
            "    auto points = element_points(mesh);\n"
            if _wrapper_reads(apply_body, "points")
            else ""
        ),
        "apply_state_parameter": _parameter_name(
            "state", reads_current or _wrapper_reads(apply_body, "state")
        ),
        "apply_direction_parameter": _parameter_name(
            "direction", _wrapper_reads(apply_body, "direction")
        ),
        "apply_out_parameter": _parameter_name(
            "out", _wrapper_reads(apply_body, "out")
        ),
    }
    for method in ("hessian_crs", "hessian_bsr"):
        body = substitutions["%s_body" % method]
        parameters = ("state", "rowptr", "colidx", "values")
        if method == "hessian_bsr":
            parameters += ("values_type",)
        for parameter in parameters:
            names["%s_%s_parameter" % (method, parameter)] = _parameter_name(
                parameter, _wrapper_reads(body, parameter)
            )
    names["hessian_bsr_forwarder"] = _HESSIAN_BSR_FORWARDER % {"op": substitutions["op"]}
    return names


def _parameter_name(name, read):
    """A parameter's name, or the name commented out where the body ignores it."""
    return name if read else "/*%s*/" % name


def _residual_affine_geometry_lines(op_name, label, affine_flag, uses, body, forced_elements=()):
    """The cached affine geometry an operation body reads, and only that.

    Each pointer is declared, and assigned out of the cache, only where `body`
    -- the dispatch it is handed to -- spells its name; a guard whose flag is
    set still checks that the cache holds what initialisation was asked for.
    `uses` maps each cache slot to the C++ boolean the template used to spell.
    """
    groups = (
        (
            "jacobian",
            "jacobian",
            "jacobian geometry",
            (
                ("adjugate", "const geom_t *const *",
                 "cache->jacobian->adjugate_components()"),
                ("determinant", "const geom_t *",
                 "cache->jacobian->jacobian_determinant()->data()"),
            ),
        ),
        (
            "metric_soa",
            "metric_soa",
            "SoA metric geometry",
            (
                ("geom_metric", "const geom_t *const *",
                 "cache->metric_soa->fff_SoA()->data()"),
            ),
        ),
        (
            "metric_aos",
            "metric_aos",
            "AoS metric geometry",
            (
                ("geom_metric_aos", "const geom_t *",
                 "cache->metric_aos->fff_AoS()->data()"),
            ),
        ),
    )
    read = {
        name
        for _, _, _, pointers in groups
        for name, _, _ in pointers
        if _wrapper_reads(body, name)
    }
    if "geom_metric" in read and current_target().geometry_tables_on_device():
        raise NotImplementedError(
            "%s: the metric's components need a table the host reads (_metric_cache_field)" % op_name
        )
    lines = [
        "      %s%s = nullptr;" % (pointer_type, name)
        for _, _, _, pointers in groups
        for name, pointer_type, _ in pointers
        if name in read
    ]
    lines.extend(
        [
            "      if (%s) {"
            % (
                "impl_->%s || %s"
                % (affine_flag, _element_condition("domain.element_type", forced_elements))
                if forced_elements
                else "impl_->%s" % affine_flag
            ),
            "        auto cache = std::static_pointer_cast<AffineGeometryCache>(",
            "            domain.user_data);",
            "        if (!cache) {",
            '          SFEM_ERROR("%s affine %s requires cached geometry\\n");' % (op_name, label),
            "          return SFEM_FAILURE;",
            "        }",
        ]
    )
    for key, slot, description, pointers in groups:
        assigned = [pointer for pointer in pointers if pointer[0] in read]
        if uses[key] != "true" and not assigned:
            continue
        lines.extend(
            [
                "        if (%s) {" % uses[key],
                "          if (!cache->%s) {" % slot,
                '            SFEM_ERROR("%s affine %s requires cached %s\\n");'
                % (op_name, label, description),
                "            return SFEM_FAILURE;",
                "          }",
            ]
        )
        for name, pointer_type, source in assigned:
            lines.extend(
                [
                    "          %s = reinterpret_cast<%s>(" % (name, pointer_type.strip()),
                    "              %s);" % source,
                ]
            )
        lines.append("        }")
    lines.append("      }")
    return "\n".join(lines) + "\n"


_STRING_OR_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*')


def _wrapper_reads(text, name):
    """Whether the wrapper code `text` mentions the identifier `name`.

    String literals and comments are not code: an error message that says
    "requires a previous state" does not read `state`.
    """
    code = _STRING_OR_COMMENT.sub(" ", text)
    return re.search(r"\b%s\b" % re.escape(name), code) is not None


_RESIDUAL_GRADIENT_HEAD = """  int %(op)s::gradient(const real_t *const state, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::gradient");
%(gradient_previous_check)s%(scheme_gradient_term)s
    impl_->current = state;
"""

#: The Op's load, and the methods that keep it.  The parameter of
#: `assemble_load` carries the member's name because the kernel calls name it.
_LOAD_MEMBER = """    //! The load, one vector at every state: assembled by the first call that
    //! needs it, dropped when a parameter, an option or the domains change.
    std::shared_ptr<Buffer<real_t>> load;
"""

_CACHED_LOAD_METHODS = """    int assemble_load(const enum smesh::PrimitiveType real_type, real_t *const out) const;
    const real_t *load() const;

"""

#: The gradient of a linear work adds the kept load; the assembly it opens is
#: the one every other operator has under `gradient`.
_CACHED_LOAD_GRADIENT_HEAD = """  int %(op)s::gradient(const real_t *const state, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::gradient");
%(scheme_gradient_term)s
    impl_->current = state;
    // The load is kept in real_t: another type is assembled straight into `out`.
    if (real_type != smesh::SMESH_DEFAULT && real_type != smesh::TypeToEnum<real_t>::value()) {
      return assemble_load(real_type, out);
    }
    const real_t *const g = load();
    if (!g) return SFEM_FAILURE;
    sfem::blas<real_t>(execution_context())->axpy(impl_->space->n_dofs(), 1, g, out);
    return SFEM_SUCCESS;
  }

  const real_t *%(op)s::load() const {
    if (!impl_->load) {
      const ptrdiff_t ndofs = impl_->space->n_dofs();
      auto load = create_buffer<real_t>(ndofs, execution_space());
      sfem::blas<real_t>(execution_context())->zeros(ndofs, load->data());
      if (assemble_load(smesh::SMESH_DEFAULT, load->data()) != SFEM_SUCCESS) return nullptr;
      impl_->load = load;
    }
    return impl_->load->data();
  }

  int %(op)s::assemble_load(const enum smesh::PrimitiveType real_type, real_t *const out) const {
    SFEM_TRACE_SCOPE("%(op)s::assemble_load");
"""


def _linear_work_dots(device, caches_load=False):
    """The dots a linear work's value needs, `g . x` and `g . h`, `g` the operator's own gradient.

    On the device `x`, `h` and the gradient are device memory: the work vector is a device
    buffer and the dots are the device BLAS's (a host loop over them read device pointers and
    crashed the first line search that asked a GPU body force for its energy). On the host the
    code is what it always was. An operator that keeps its load reads it, on either.
    """
    if caches_load:
        head = """    const real_t *const g = load();
    if (!g) return SFEM_FAILURE;
    const ptrdiff_t ndofs = impl_->space->n_dofs();
    auto blas = sfem::blas<real_t>(execution_context());
"""
        return {
            "steps_dots": head + """    const real_t gx = blas->dot(ndofs, g, x);
    const real_t gh = blas->dot(ndofs, g, h);
""",
            "value_dots": head + """    const real_t acc = blas->dot(ndofs, g, x);
""",
        }
    if not device:
        return {"steps_dots": """    const ptrdiff_t ndofs = impl_->space->n_dofs();
    std::vector<real_t> work(ndofs, 0);
    if (gradient(x, work.data()) != SFEM_SUCCESS) {
      return SFEM_FAILURE;
    }
    real_t gx = 0;
    real_t gh = 0;
#pragma omp parallel for reduction(+ : gx, gh)
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
      gx += work[i] * x[i];
      gh += work[i] * h[i];
    }
""", "value_dots": """    const ptrdiff_t ndofs = impl_->space->n_dofs();
    std::vector<real_t> work(ndofs, 0);
    if (gradient(x, work.data()) != SFEM_SUCCESS) {
      return SFEM_FAILURE;
    }
    real_t acc = 0;
#pragma omp parallel for reduction(+ : acc)
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
      acc += work[i] * x[i];
    }
"""}
    head = """    const ptrdiff_t ndofs = impl_->space->n_dofs();
    auto blas = sfem::blas<real_t>(EXECUTION_SPACE_DEVICE);
    auto work = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
    blas->zeros(ndofs, work->data());
    if (gradient(x, work->data()) != SFEM_SUCCESS) {
      return SFEM_FAILURE;
    }
"""
    return {
        "steps_dots": head + """    const real_t gx = blas->dot(ndofs, work->data(), x);
    const real_t gh = blas->dot(ndofs, work->data(), h);
""",
        "value_dots": head + """    const real_t acc = blas->dot(ndofs, work->data(), x);
""",
    }


def _linear_work_includes(device, caches_load=False):
    """The headers `_linear_work_dots` needs on the device (as `_element_scratch_include`)."""
    if caches_load and not device:
        return "\n#include \"sfem_blas_factory.hpp\""
    return "\n#include \"sfem_blas_factory.hpp\"\n#include \"sfem_BLAS_cuda.hpp\"" if device else ""


def _linear_work_value_method(op_name, caches_load=False):
    """A volume forcing operator's 0-form, by the same identity as a traction's.

    `_boundary_value_method` derives this for `ds`; the measure never entered
    the reasoning.  A residual linear in the test function and independent of
    the field -- a body force `-rho * g . v` -- has the potential `-rho * g . u`,
    and `gradient` already assembles `g` per node, so the value is `g . u` and
    needs no kernel of its own.

    Without it the volume template answered `SFEM_FAILURE` for every 0-form that
    is a potential rather than a merit, so a body force could be added to a
    `Function` and then refuse to contribute to its energy -- the same hole the
    Neumann operator had before it was given this identity.

    The stepped form comes with it now that a volume forcing needs it: the energy
    merit asks every operator for `value_steps`, so a body force in a line search
    used to reach `Op::value_steps` and abort.  One assembly and two dots serve
    every step, because the work splits exactly -- `g . (x + alpha*h)` is
    `g.x + alpha * g.h` -- which is the same identity the traction uses and the
    reason neither pays for `nsteps` assemblies.
    """
    return """
  int %(op)s::value_steps(const real_t *x,
              const real_t *h,
              const int nsteps,
              const real_t *const steps,
              real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::value_steps");
    // The work is linear in the state, so `g` is the same at every step and one
    // gradient serves all of them.
%(steps_dots)s    for (int step = 0; step < nsteps; ++step) {
      out[step] += gx + steps[step] * gh;
    }
    return SFEM_SUCCESS;
  }

  int %(op)s::value(const real_t *x, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::value");
    // `-rho * g . u`, from the load vector this operator's own gradient
    // assembles.  Linear in the state, so the identity is exact.
%(value_dots)s    *out += acc;
    return SFEM_SUCCESS;
  }
""" % {"op": op_name, **_linear_work_dots(_runs_on_device(), caches_load)}


def _boundary_value_method(op_name, linear_work):
    """The forcing operator's 0-form.

    It returned `SFEM_SUCCESS` having written nothing, so a Neumann traction
    contributed zero to `Function::value` and the objective was the interior
    energy alone -- not a potential of the assembled residual, whose gradient
    includes the traction.  A line search then minimised a scalar whose gradient
    was not the residual it was searching along.

    The potential is the linear work `-t . u`, and `gradient` already assembles
    `g = -t` per node, so the value is `g . u` and needs no kernel: the same
    identity `NeumannConditions::value` has always used.  `value_steps` follows
    from it, and because the work is linear in the state the step is exact
    rather than a re-evaluation -- `g` does not depend on `u`.
    """
    if not linear_work:
        return """
  int %(op)s::value(const real_t *, real_t *const) {
    SFEM_TRACE_SCOPE("%(op)s::value");
    // This boundary residual depends on the field, so its potential is not the
    // linear work and `g . u` would be twice it.  Refusing beats a factor of 2.
    return SFEM_FAILURE;
  }
""" % {"op": op_name}
    return """
  int %(op)s::value(const real_t *x, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::value");
    // `-t . u`, from the `g = -t` this operator's own gradient assembles.
%(value_dots)s    *out += acc;
    return SFEM_SUCCESS;
  }

  int %(op)s::value_steps(const real_t *x,
              const real_t *h,
              const int nsteps,
              const real_t *const steps,
              real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::value_steps");
    if (nsteps <= 0) {
      return SFEM_SUCCESS;
    }
    // The work is linear in the state, so `g` is the same at every step and one
    // gradient serves all of them: `g . (x + alpha * h)` splits exactly.
%(steps_dots)s    for (int step = 0; step < nsteps; ++step) {
      out[step] += gx + steps[step] * gh;
    }
    return SFEM_SUCCESS;
  }
""" % {"op": op_name, **_linear_work_dots(_runs_on_device())}


def _boundary_potential_is_linear_work(form_collections):
    """Whether this boundary system's potential is the linear work `g . u`.

    The form layer already derives the 0-form: a traction `-t . v` contains no
    field at all, its flux is the constant `-t`, and `_recovered_potential`
    returns `-t . u`.  When that potential is linear in the fields it equals
    `g . u` for the `g` this operator's own `gradient` assembles -- which is the
    identity the hand-written `NeumannConditions::value` uses, and it needs no
    kernel of its own.

    The linearity is what makes the identity exact, so it is checked rather than
    assumed.  A boundary residual that *does* depend on the field -- a Robin
    condition -- has a quadratic potential, `g . u` would be twice it, and this
    returns False so the caller refuses instead of shipping a factor of two.
    """
    import sympy as sp

    from codegen.framework.forms.forms import FormOrder

    # The state is every symbol the form layer derives from the fields -- their
    # gradients as well as their values, as `_tangent_is_constant` reads it.  A
    # potential written in the gradients (an elastic energy) is free of the
    # values themselves, and testing the values alone called it linear work.
    seen = False
    for collection in (form_collections or {}).values():
        state = {str(symbol) for symbol in getattr(collection, "variables", ())}
        for field in collection.fields:
            components = int(getattr(field, "components", 1) or 1)
            for component in range(components):
                state.add("%s%d" % (field.name, component))
                state.add("%s[%d]" % (field.name, component))
        for form in getattr(collection, "forms", ()):
            if getattr(form, "order", None) is not FormOrder.ZERO:
                continue
            seen = True
            expression = sp.sympify(form.expression)
            for symbol in expression.free_symbols:
                if str(symbol) not in state:
                    continue
                slope = sp.diff(expression, symbol)
                if any(str(other) in state for other in slope.free_symbols):
                    return False
    return seen


def _boundary_residual_op(material, elements, c_abi_header=None, form_collections=None):
    defaults = _seed_lines(material.parameter_defaults)
    if form_collections is None:
        raise ValueError("boundary residual generated Op requires form collections")

    # Whether the 0-form the form layer derived is the linear work, which is
    # what lets `value` be `g . u` over the gradient this Op already assembles.
    linear_work = _boundary_potential_is_linear_work(form_collections)

    material_parameter_index = {
        str(name): index
        for index, (name, _) in enumerate(material.parameter_defaults)
    }
    material_parameter_names = set(material_parameter_index)
    parameter_names_by_dim = {}
    fields_by_dim = {}
    block_size_by_dim = {}
    for dim, collection in form_collections.items():
        if collection.measure != "ds":
            raise ValueError("boundary residual generated Op requires ds measure")
        fields = tuple(collection.fields)
        if len(fields) != 1:
            raise ValueError("boundary residual generated Op currently supports one field")
        parameter_names_by_dim[dim] = _boundary_residual_parameter_names(
            collection, material_parameter_names
        )
        fields_by_dim[dim] = fields
        block_size_by_dim[dim] = sum(int(field.components) for field in fields)

    max_parameters = max(1, len(material.parameter_defaults))
    parameter_lines = _residual_parameter_array_lines(parameter_names_by_dim)
    gradient_cases = []
    for element in elements:
        dim = _element_dim(element)
        fields = fields_by_dim[dim]
        block_size = block_size_by_dim[dim]
        stem = "%s_%s_boundary_residual_%dd_ss_soa" % (
            material.name,
            _boundary_surface_name(element),
            dim,
        )
        setup = _residual_soa_view_declarations(fields, "out", "out", "real_t")
        parameter_args = ", ".join(
            "condition.values->data()[%d]" % material_parameter_index[name]
            for name in parameter_names_by_dim[dim]
        )
        output_args = _boundary_soa_component_argument_names(fields, "out")
        call_args = _nonempty(
            "domain.element_type",
            "real_type",
            "sideset->size()",
            "mesh->n_nodes()",
            "element_connectivity(domain)",
            "sideset->parent()->data()",
            "sideset->lfi()->data()",
            "points",
            parameter_args,
            "FIELD_STRIDE",
            *output_args,
        )
        gradient_cases.append(
            _boundary_residual_soa_case(
                element,
                stem,
                ", ".join(call_args),
                block_size,
                setup,
            )
        )

    source = """#include "sfem_%(header_stem)s.hpp"
%(c_abi_include)s

#include "sfem_aliases.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_NeumannConditions.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_mesh.hpp"
#include "smesh_sideset.hpp"%(value_include)s

#include <cstring>
#include <memory>
#include <vector>

%(declaration_block)s

namespace sfem {
  namespace {
    constexpr int MAX_PARAMETERS = %(max_parameters)d;

    void seed_parameters(Parameters &parameters) {
%(defaults)s
    }

    void seed_material(MultiDomainOp &domains) {
      for (auto &entry : domains.domains()) {
        seed_parameters(*entry.second.parameters);
      }
    }

%(yaml_helpers)s

    void parameter_array(const Parameters &parameters,
                             const int dim,
                             real_t *const values) {
      int index = 0;
%(parameter_lines)s
    }

    //! Where this build's kernels read the connectivity from.
    //!
    //! One function rather than the same expression at every call site, because
    //! the host and the device differ only here: a device Op hands its kernels
    //! the block's device copy, which is what every `gpu:` Op in SFEM passes
    //! and what a `__global__` body can dereference.
    idx_t **element_connectivity(const OpDomain &domain) {
      return %(element_connectivity)s;
    }

    //! Where the kernels read the mesh geometry from.  The mesh's own array on
    //! the host; a device target reads smesh's device copy, because a
    //! `__global__` body cannot dereference a host pointer -- and on a Grace
    //! Hopper node it sometimes can, which is worse: the merit came out exact
    //! at one mesh size and nonsense at the next.
    const geom_t *const *element_points(const std::shared_ptr<smesh::Mesh> &mesh) {
      return const_cast<const geom_t *const *>(%(points_accessor)s);
    }

    ptrdiff_t block_size_for_dim(const int dim) {
%(block_size_lines)s
    }

    smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh,
                                               const smesh::Mesh::Block &block) {
      for (size_t i = 0; i < mesh.n_blocks(); ++i) {
        if (mesh.block(i).get() == &block) {
          return static_cast<smesh::block_idx_t>(i);
        }
      }
      SFEM_ERROR("%(op)s: mesh block pointer not found in mesh.blocks()\\n");
      return 0;
    }

#ifdef SFEM_ENABLE_RYAML
    std::shared_ptr<smesh::Sideset> sideset_from_yaml(
        const std::shared_ptr<FunctionSpace> &space,
        const ryml::ConstNodeRef             &node) {
      const bool is_sideset = node["type"].readable() && node["type"].val() == "sideset";
      const bool is_file    = node["format"].readable() && node["format"].val() == "file";
      const bool is_expr    = node["format"].readable() && node["format"].val() == "expr";

      if (!is_sideset && node.has_child("type")) {
        SFEM_ERROR("%(op)s neumann condition requires type=sideset\\n");
        return nullptr;
      }

      if (is_file || node.has_child("path")) {
        if (!node.has_child("path")) {
          SFEM_ERROR("%(op)s file sideset condition requires path\\n");
          return nullptr;
        }
        const std::string path = yaml_read_string(node["path"]);
        return smesh::Sideset::create_from_file(
            space->mesh()->comm(), smesh::Path(path));
      }

      if (is_expr || (node.has_child("parent") && node.has_child("lfi"))) {
        if (!node["parent"].is_seq() || !node["lfi"].is_seq()) {
          SFEM_ERROR("%(op)s expr sideset condition requires parent/lfi sequences\\n");
          return nullptr;
        }

        const ptrdiff_t size = node["parent"].num_children();
        if ((ptrdiff_t)node["lfi"].num_children() != size) {
          SFEM_ERROR("%(op)s expr sideset parent/lfi length mismatch\\n");
          return nullptr;
        }

        auto parent = create_host_buffer<element_idx_t>(size);
        auto lfi    = create_host_buffer<int16_t>(size);

        ptrdiff_t parent_count = 0;
        for (auto p : node["parent"].children()) {
          p.load(&parent->data()[parent_count++]);
        }

        ptrdiff_t lfi_count = 0;
        for (auto p : node["lfi"].children()) {
          p.load(&lfi->data()[lfi_count++]);
        }

        return std::make_shared<smesh::Sideset>(
            space->mesh()->comm(), parent, lfi);
      }

      SFEM_ERROR("%(op)s neumann condition requires format=file or format=expr\\n");
      return nullptr;
    }
#endif  // SFEM_ENABLE_RYAML

    // The graphs an assembly was last handed and found well formed: a few, as a stored
    // tangent assembles window by window into graphs of its own (one per window of rows).
    struct CheckedGraph {
      struct Entry {
        const count_t *rowptr{nullptr};
        const idx_t *colidx{nullptr};
        ptrdiff_t n_rows{-1};
      };
      Entry entries[16];
      int next{0};
    };

    // Establish once per graph, at the first assembly into it, that the graph is well formed:
    // rows in order, every column in range, each row sorted and duplicate free.
    // The assembly kernels assume it -- they locate an entry and write to it
    // without re-checking that it is there -- so this is where the assumption
    // is earned.
    //
    // It used to be earned per element instead: every scatter walked its
    // NS x NS candidates, tested each with a three-condition branch
    // and reported through std::fprintf from inside the caller's parallel
    // region.  That paid O(elements x NS^2) on every assembly for a
    // property of the mesh and the graph together, which cannot change between
    // elements or between calls.  Here it is O(nnz), once.
    //
    // Not at setup: `initialize` built the space's scalar dof graph for this, which a
    // matrix-free solver never uses -- on a 76.6M-dof semi-structured mesh 6.2e9 entries,
    // past count_t -- while the block assembly writes into the node graph, which it never
    // checked.  `checked` remembers the last graphs that passed.
    //
    // Raw pointers rather than the graph type, so this does not depend on which
    // headers the generated wrapper happens to pull in.
    int check_graph(CheckedGraph &checked,
                    const count_t *const rowptr,
                    const idx_t *const colidx,
                    const ptrdiff_t n_rows) {
      for (const auto &entry : checked.entries) {
        if (rowptr == entry.rowptr && colidx == entry.colidx && n_rows == entry.n_rows) return SFEM_SUCCESS;
      }
      if (!rowptr || !colidx || n_rows < 0) {
        return SFEM_FAILURE;
      }
%(graph_host_view)s
      if (h_rowptr[0] != 0) {
        return SFEM_FAILURE;
      }
      const ptrdiff_t nnz = (ptrdiff_t)h_rowptr[n_rows];
      for (ptrdiff_t i = 0; i < n_rows; ++i) {
        const count_t begin = h_rowptr[i];
        const count_t end = h_rowptr[i + 1];
        if (end < begin || (ptrdiff_t)end > nnz) {
          return SFEM_FAILURE;
        }
        for (count_t k = begin; k < end; ++k) {
          if (h_colidx[k] < 0 || (ptrdiff_t)h_colidx[k] >= n_rows) {
            return SFEM_FAILURE;
          }
          if (k > begin && h_colidx[k] <= h_colidx[k - 1]) {
            return SFEM_FAILURE;
          }
        }
      }
      checked.entries[checked.next] = CheckedGraph::Entry{rowptr, colidx, n_rows};
      checked.next = (checked.next + 1) %% 16;
      return SFEM_SUCCESS;
    }
  }  // namespace

  class %(op)s::Impl {
  public:
    explicit Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    std::shared_ptr<FunctionSpace> space;
    std::shared_ptr<MultiDomainOp> domains;
    std::vector<NeumannConditions::Condition> conditions;
  };

  std::unique_ptr<Op> %(op)s::create(const std::shared_ptr<FunctionSpace> &space) {
    const ptrdiff_t expected_block_size =
        block_size_for_dim(space->mesh()->spatial_dimension());
    if (space->block_size() != expected_block_size) {
      SFEM_ERROR("%(op)s requires block_size=%%ld\\n",
                       static_cast<long>(expected_block_size));
      return nullptr;
    }
    auto op = std::make_unique<%(op)s>(space);
    op->initialize();
    return op;
  }

  %(op)s::%(op)s(const std::shared_ptr<FunctionSpace> &space)
    : impl_(std::make_unique<Impl>(space)) {}
  %(op)s::~%(op)s() = default;

  ptrdiff_t %(op)s::n_dofs_domain() const { return impl_->space->n_dofs(); }
  ptrdiff_t %(op)s::n_dofs_image() const { return impl_->space->n_dofs(); }

%(performance_methods)s

  int %(op)s::initialize(const std::vector<std::string> &block_names) {
    SFEM_TRACE_SCOPE("%(op)s::initialize");
    impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
    // A micro-element space hands each semi-structured macro element over as its micro
    // elements, which these kernels assemble as HEX8.
    impl_->domains->set_micro_elements(impl_->space->micro_elements());
    seed_material(*impl_->domains);
    return SFEM_SUCCESS;
  }

  void %(op)s::add_sideset(const std::shared_ptr<smesh::Sideset> &sideset) {
    real_t values[MAX_PARAMETERS];
    material_defaults(values);
    add_sideset(sideset, values);
  }

  void %(op)s::add_sideset(const std::shared_ptr<smesh::Sideset> &sideset,
                             const real_t *const parameters) {
    SFEM_TRACE_SCOPE("%(op)s::add_sideset");
    NeumannConditions::Condition condition;
    condition.sidesets = {sideset};
    condition.values = create_host_buffer<real_t>(MAX_PARAMETERS);
    for (int i = 0; i < MAX_PARAMETERS; ++i) {
      condition.values->data()[i] = parameters[i];
    }
    condition.value = parameters[0];
    condition.component = 0;
    add_condition(condition);
  }

  void %(op)s::add_condition(const NeumannConditions::Condition &condition) {
    SFEM_TRACE_SCOPE("%(op)s::add_condition");
    impl_->conditions.push_back(condition);
  }

  int %(op)s::gradient(const real_t *const, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::gradient");
    if (impl_->conditions.empty()) {
      return SFEM_SUCCESS;
    }
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const smesh::block_idx_t block_id = block_id_for_domain(*mesh, *domain.block);
      int status = SFEM_SUCCESS;
      for (const auto &condition : impl_->conditions) {
        const auto sideset = condition.sidesets.empty() ? nullptr : condition.sidesets[0];
        if (!sideset || !condition.values || sideset->block_id() != block_id) {
          continue;
        }
        switch (domain.element_type) {
%(gradient_cases)s
          default:
            SFEM_ERROR("%(op)s does not support element type %%d\\n",
                                   domain.element_type);
            return SFEM_FAILURE;
        }
      }
      return status;
    });
  }

  int %(op)s::apply(const real_t *const,
                      const real_t *const,
                      real_t *const) {
    SFEM_TRACE_SCOPE("%(op)s::apply");
    return SFEM_SUCCESS;
  }

%(boundary_value_method)s

  int %(op)s::hessian_crs(const real_t *const,
              const count_t *const,
              const idx_t *const,
              real_t *const) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_crs");
    return SFEM_SUCCESS;
  }

  void %(op)s::set_field(const char *,
                           const std::shared_ptr<Buffer<real_t>> &,
                           const int) {
    SFEM_TRACE_SCOPE("%(op)s::set_field");
  }

  void %(op)s::set_option(const std::string &, const bool) {
    SFEM_TRACE_SCOPE("%(op)s::set_option");
  }

  void %(op)s::set_value_in_block(const std::string &block_name,
                  const std::string &var_name,
                  const real_t value) {
    SFEM_TRACE_SCOPE("%(op)s::set_value_in_block");
    impl_->domains->set_value_in_block(block_name, var_name, value);
  }

#ifdef SFEM_ENABLE_RYAML
  std::shared_ptr<Op> %(op)s::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) {
    SFEM_TRACE_SCOPE("%(op)s::create_from_yaml");
    auto ret = std::make_shared<%(op)s>(space);

    std::vector<std::string> block_names;
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (block.has_child("name")) {
          block_names.push_back(yaml_read_string(block["name"]));
        }
      }
    }

    if (ret->initialize(block_names) != SFEM_SUCCESS) {
      return nullptr;
    }

    real_t defaults[MAX_PARAMETERS];
    material_defaults(defaults);
    real_t top_values[MAX_PARAMETERS];
    copy_material_parameters(defaults, top_values);
    material_from_yaml(node, defaults, top_values);

    const auto neumann_node =
        node.has_child("neumann_conditions") ? node["neumann_conditions"] :
                 ryml::ConstNodeRef();
    if (neumann_node.readable() && neumann_node.is_seq()) {
      for (auto condition_node : neumann_node.children()) {
        auto sideset = sideset_from_yaml(space, condition_node);
        if (!sideset) {
          return nullptr;
        }
        real_t condition_values[MAX_PARAMETERS];
        material_from_yaml(condition_node, top_values, condition_values);
        ret->add_sideset(sideset, condition_values);
      }
    }

    return ret;
  }
#endif  // SFEM_ENABLE_RYAML
}  // namespace sfem
""" % {
        "op": _op_class_name(material),
        "header_stem": _op_file_stem(material),
        "stream_member": _op_stream_member(),
        "c_abi_include": '#include "%s"' % c_abi_header if c_abi_header else "",
        "declaration_block": "",
        "max_parameters": max_parameters,
        "defaults": defaults,
        "yaml_helpers": _yaml_helpers(material),
        "parameter_lines": parameter_lines,
        "element_connectivity": _element_connectivity_expression(),
        "execution_space": current_target().execution_space(),
        "execution_context": _op_execution_context(),
        "points_accessor": _points_accessor_expression(),
        "graph_host_view": _graph_host_view(),
        "geometry_memory_space": _geometry_memory_space_expression(),
        "block_size_lines": _residual_block_size_lines(block_size_by_dim),
        "performance_methods": _performance_methods(_op_class_name(material), material.name, elements, {}),
        "gradient_cases": "\n".join(gradient_cases),
        "boundary_value_method": _boundary_value_method(
            _op_class_name(material), linear_work
        ),
        "value_include": _linear_work_includes(_runs_on_device()) if linear_work else "",
    }
    return _boundary_header(material, linear_work), source


def _boundary_header(material, linear_work=False):
    # A forcing operator that can report its potential also offers the
    # line-search form of it; one that cannot declares neither.
    value_steps = """
    int value_steps(const real_t *x,
            const real_t *h,
            const int nsteps,
            const real_t *const steps,
            real_t *const out) override;""" if linear_work else ""
    # The work a forcing does is linear in the state, so it is a potential; and
    # its `gradient` does not read the state at all, which is the promise that
    # keeps it out of the line search -- assembled once into the accumulator
    # rather than at every trial step.
    value_steps += """
    bool energy_or_potential_based() const override { return true; }
    bool residual_depends_on_state() const override { return false; }"""
    return """#pragma once

#include "sfem_NeumannConditions.hpp"
#include "sfem_Op.hpp"

namespace smesh {
  class Sideset;
}

namespace sfem {
  class %(op)s final : public Op {
  public:
    static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space);

    explicit %(op)s(const std::shared_ptr<FunctionSpace> &space);
    ~%(op)s() override;

    const char *name() const override { return "%(op)s"; }
    //! Where this `Op` runs, which the `Function` above it needs in order to
    //! allocate anything the `Op` will write.  `Op::execution_space` defaults
    //! to the host and the device wrapper did not override it, so
    //! `Function::execution_space` reported the host for a device `Op` and
    //! `Function::node_wise_merit` allocated its residual there -- which the
    //! device `gradient` then `atomicAdd`ed into.  `compute-sanitizer`:
    //! "Invalid __global__ atomic of size 8 bytes ... Address 0x3aa240f8 is
    //! out of bounds".
    ExecutionContext execution_context() const override { return %(execution_context)s; }
    bool is_linear() const override { return true; }
    ptrdiff_t n_dofs_domain() const override;
    ptrdiff_t n_dofs_image() const override;
    double flops_value() const override;
    double flops_gradient() const override;
    double flops_apply() const override;
    size_t memory_traffic_bytes_value() const override;
    size_t memory_traffic_bytes_gradient() const override;
    size_t memory_traffic_bytes_apply() const override;

    int initialize(const std::vector<std::string> &block_names = {}) override;
    void add_condition(const NeumannConditions::Condition &condition);
    void add_sideset(const std::shared_ptr<smesh::Sideset> &sideset);
    void add_sideset(const std::shared_ptr<smesh::Sideset> &sideset,
                         const real_t *parameters);
    int gradient(const real_t *const x, real_t *const out) override;
    int apply(const real_t *const x,
                  const real_t *const h,
                  real_t *const out) override;
    int value(const real_t *x, real_t *const out) override;%(value_steps)s
    int hessian_crs(const real_t *const x,
            const count_t *const rowptr,
            const idx_t *const colidx,
            real_t *const values) override;
    void set_field(const char *name,
                       const std::shared_ptr<Buffer<real_t>> &values,
                       int component) override;
    void set_option(const std::string &name, bool val) override;
    void set_value_in_block(const std::string &block_name,
                const std::string &var_name,
                real_t value) override;
#ifdef SFEM_ENABLE_RYAML
    std::shared_ptr<Op> create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                             const ryml::ConstNodeRef             &node) override;
#endif  // SFEM_ENABLE_RYAML

    //! The scalar type the kernels are asked for at run time.
    //!
    //! Mirrors GPULaplacian, which declares the same member with the same
    //! default and hands it to every kernel call.  SMESH_DEFAULT resolves
    //! to the build's real_t, so the default costs a caller nothing and is
    //! the common path rather than a fallback.  The Op interface itself is
    //! unchanged: its methods still take real_t*, which converts to void*
    //! at the call, exactly as gpu_laplacian_block_vector relies on.
    enum smesh::PrimitiveType real_type{smesh::SMESH_DEFAULT};
%(stream_member)s
  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
  };
}  // namespace sfem
""" % {
        "op": _op_class_name(material),
        "execution_space": current_target().execution_space(),
        "execution_context": _op_execution_context(),
        "value_steps": value_steps,
        "header_stem": _op_file_stem(material),
        "stream_member": _op_stream_member(),
    }


def _coupled_energy_residual_op(
    material,
    elements,
    c_abi_header=None,
    systems_by_dim=None,
    kernel_sources=None,
):
    if systems_by_dim is None:
        systems_by_dim = _systems_by_dim(material, elements)
    equations_by_dim = {
        dim: tuple(system.equations)
        for dim, system in systems_by_dim.items()
    }
    representative = next(iter(equations_by_dim.values()))
    energy_equations = tuple(equation for equation in representative if equation.is_energy)
    residual_equations = tuple(equation for equation in representative if equation.is_residual)
    if len(energy_equations) != 1 or len(residual_equations) != 1:
        raise ValueError(
            "generated coupled Op wrappers currently require one energy and one residual equation"
        )

    energy_name = energy_equations[0].name
    residual_name = residual_equations[0].name
    if not energy_name or not residual_name:
        raise ValueError("coupled generated Op equations must be named")

    defaults = _seed_lines(material.parameter_defaults)
    parameter_index = {
        str(name): index
        for index, (name, _) in enumerate(material.parameter_defaults)
    }
    cases = _coupled_cases(
        material,
        elements,
        systems_by_dim,
        energy_name,
        residual_name,
        parameter_index,
        kernel_sources or {},
    )
    dependency_flags = _coupled_dependency_flags(
        systems_by_dim,
        energy_name,
        residual_name,
    )
    declarations = _extract_c_abi_declarations(kernel_sources or {}, public_only=False)
    max_parameters = max(1, len(material.parameter_defaults))
    source = """#include "sfem_%(header_stem)s.hpp"
%(c_abi_include)s

%(element_scratch_include)s#include "sfem_FunctionSpace.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_DerefinedTimeScheme.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_NodeToElementMaps.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

%(declaration_block)s

namespace sfem {
  namespace {
    constexpr int MAX_PARAMETERS = %(max_parameters)d;

    void seed_parameters(Parameters &parameters) {
%(defaults)s
    }

    void seed_material(MultiDomainOp &domains) {
      for (auto &entry : domains.domains()) {
        seed_parameters(*entry.second.parameters);
      }
    }

%(yaml_helpers)s

    smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh,
                                               const smesh::Mesh::Block &block) {
      for (size_t i = 0; i < mesh.n_blocks(); ++i) {
        if (mesh.block(i).get() == &block) {
          return static_cast<smesh::block_idx_t>(i);
        }
      }
      SFEM_ERROR("%(op)s: mesh block pointer not found in mesh.blocks()\\n");
      return 0;
    }

    int cache_affine_geometry(const std::shared_ptr<FunctionSpace> &space,
                                  MultiDomainOp &domains) {
      auto mesh = space->mesh();
      for (auto &entry : domains.domains()) {
        if (entry.second.user_data) {
          continue;
        }
        const smesh::block_idx_t block_id =
            block_id_for_domain(*mesh, *entry.second.block);
        auto jacobian = smesh::JacobianAdjugateAndDeterminant::create_SoA(
            mesh, %(geometry_memory_space)s, block_id);
        if (!jacobian) {
          return SFEM_FAILURE;
        }
        entry.second.user_data = std::static_pointer_cast<void>(jacobian);
      }
      return SFEM_SUCCESS;
    }

    void parameter_array(const Parameters &parameters,%(scheme_parameter)s
                             real_t *const values) {
%(parameter_lines)s
    }
%(scheme_term_helper)s

    //! Where this build's kernels read the connectivity from.
    //!
    //! One function rather than the same expression at every call site, because
    //! the host and the device differ only here: a device Op hands its kernels
    //! the block's device copy, which is what every `gpu:` Op in SFEM passes
    //! and what a `__global__` body can dereference.
    idx_t **element_connectivity(const OpDomain &domain) {
      return %(element_connectivity)s;
    }

    //! Where the kernels read the mesh geometry from.  The mesh's own array on
    //! the host; a device target reads smesh's device copy, because a
    //! `__global__` body cannot dereference a host pointer -- and on a Grace
    //! Hopper node it sometimes can, which is worse: the merit came out exact
    //! at one mesh size and nonsense at the next.
    const geom_t *const *element_points(const std::shared_ptr<smesh::Mesh> &mesh) {
      return const_cast<const geom_t *const *>(%(points_accessor)s);
    }

    ptrdiff_t block_size_for_dim(const int dim) {
      switch (dim) {
%(block_size_lines)s
        default:
          SFEM_ERROR("unsupported spatial dimension %%d for generated coupled block size\\n", dim);
          return 0;
      }
    }

    // The graphs an assembly was last handed and found well formed: a few, as a stored
    // tangent assembles window by window into graphs of its own (one per window of rows).
    struct CheckedGraph {
      struct Entry {
        const count_t *rowptr{nullptr};
        const idx_t *colidx{nullptr};
        ptrdiff_t n_rows{-1};
      };
      Entry entries[16];
      int next{0};
    };

    // Establish once per graph, at the first assembly into it, that the graph is well formed:
    // rows in order, every column in range, each row sorted and duplicate free.
    // The assembly kernels assume it -- they locate an entry and write to it
    // without re-checking that it is there -- so this is where the assumption
    // is earned.
    //
    // It used to be earned per element instead: every scatter walked its
    // NS x NS candidates, tested each with a three-condition branch
    // and reported through std::fprintf from inside the caller's parallel
    // region.  That paid O(elements x NS^2) on every assembly for a
    // property of the mesh and the graph together, which cannot change between
    // elements or between calls.  Here it is O(nnz), once.
    //
    // Not at setup: `initialize` built the space's scalar dof graph for this, which a
    // matrix-free solver never uses -- on a 76.6M-dof semi-structured mesh 6.2e9 entries,
    // past count_t -- while the block assembly writes into the node graph, which it never
    // checked.  `checked` remembers the last graphs that passed.
    //
    // Raw pointers rather than the graph type, so this does not depend on which
    // headers the generated wrapper happens to pull in.
    int check_graph(CheckedGraph &checked,
                    const count_t *const rowptr,
                    const idx_t *const colidx,
                    const ptrdiff_t n_rows) {
      for (const auto &entry : checked.entries) {
        if (rowptr == entry.rowptr && colidx == entry.colidx && n_rows == entry.n_rows) return SFEM_SUCCESS;
      }
      if (!rowptr || !colidx || n_rows < 0) {
        return SFEM_FAILURE;
      }
%(graph_host_view)s
      if (h_rowptr[0] != 0) {
        return SFEM_FAILURE;
      }
      const ptrdiff_t nnz = (ptrdiff_t)h_rowptr[n_rows];
      for (ptrdiff_t i = 0; i < n_rows; ++i) {
        const count_t begin = h_rowptr[i];
        const count_t end = h_rowptr[i + 1];
        if (end < begin || (ptrdiff_t)end > nnz) {
          return SFEM_FAILURE;
        }
        for (count_t k = begin; k < end; ++k) {
          if (h_colidx[k] < 0 || (ptrdiff_t)h_colidx[k] >= n_rows) {
            return SFEM_FAILURE;
          }
          if (k > begin && h_colidx[k] <= h_colidx[k - 1]) {
            return SFEM_FAILURE;
          }
        }
      }
      checked.entries[checked.next] = CheckedGraph::Entry{rowptr, colidx, n_rows};
      checked.next = (checked.next + 1) %% 16;
      return SFEM_SUCCESS;
    }
  }  // namespace

  class %(op)s::Impl {
  public:
    explicit Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    std::shared_ptr<FunctionSpace> space;
    std::shared_ptr<MultiDomainOp> domains;
    std::shared_ptr<Buffer<real_t>> previous_buffer;
%(element_scratch_fields)s
    const real_t *previous{nullptr};
    const real_t *current{nullptr};
%(time_scheme_member)s    bool objective_uses_affine{false};
    bool gradient_uses_affine{false};
    bool apply_uses_affine{false};
    bool residual_uses_affine{false};
    bool jacobian_action_uses_affine{false};
    CheckedGraph bsr_graph;
    NodeToElementMaps node_to_element;  // the host's owner-computes BSR assembly
%(previous_state_accessor)s
  };

  std::unique_ptr<Op> %(op)s::create(const std::shared_ptr<FunctionSpace> &space) {
    const ptrdiff_t expected_block_size =
        block_size_for_dim(space->mesh()->spatial_dimension());
    if (space->block_size() != expected_block_size) {
      SFEM_ERROR("%(op)s requires block_size=%%ld\\n",
                       static_cast<long>(expected_block_size));
      return nullptr;
    }
    auto op = std::make_unique<%(op)s>(space);
    op->initialize();
    return op;
  }

  %(op)s::%(op)s(const std::shared_ptr<FunctionSpace> &space)
    : impl_(std::make_unique<Impl>(space)) {}
  %(op)s::~%(op)s() = default;

  ptrdiff_t %(op)s::n_dofs_domain() const { return impl_->space->n_dofs(); }
  ptrdiff_t %(op)s::n_dofs_image() const { return impl_->space->n_dofs(); }

%(performance_methods)s

  int %(op)s::initialize(const std::vector<std::string> &block_names) {
    SFEM_TRACE_SCOPE("%(op)s::initialize");
    impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
    // A micro-element space hands each semi-structured macro element over as its micro
    // elements, which these kernels assemble as HEX8.
    impl_->domains->set_micro_elements(impl_->space->micro_elements());
    seed_material(*impl_->domains);
    auto mesh = impl_->space->mesh();
    const bool needs_affine_geometry =
        impl_->objective_uses_affine ||
        impl_->gradient_uses_affine ||
        impl_->apply_uses_affine ||
        impl_->residual_uses_affine ||
        impl_->jacobian_action_uses_affine;
    for (auto &entry : impl_->domains->domains()) {
      impl_->element_capacity =
          std::max(impl_->element_capacity, entry.second.block->n_elements());
      if (needs_affine_geometry) {
        const smesh::block_idx_t block_id =
            block_id_for_domain(*mesh, *entry.second.block);
        auto jacobian = smesh::JacobianAdjugateAndDeterminant::create_SoA(
            mesh, %(geometry_memory_space)s, block_id);
        if (!jacobian) {
          return SFEM_FAILURE;
        }
        entry.second.user_data = std::static_pointer_cast<void>(jacobian);
      }
    }
%(element_scratch_alloc)s
    return SFEM_SUCCESS;
  }

  int %(op)s::update(const real_t *const x) {
    SFEM_TRACE_SCOPE("%(op)s::update");
    impl_->current = x;
    return SFEM_SUCCESS;
  }

  int %(op)s::update(const real_t *const previous,
                       const real_t *const current) {
    SFEM_TRACE_SCOPE("%(op)s::update");
    impl_->previous_buffer.reset();
    impl_->previous = previous;
    impl_->current = current;
    return SFEM_SUCCESS;
  }

  int %(op)s::gradient(const real_t *const state, real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::gradient");
%(gradient_previous_check)s
    impl_->current = state;
%(scheme_gradient)s    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (impl_->gradient_uses_affine || impl_->residual_uses_affine) {
        auto jacobian = std::static_pointer_cast<smesh::JacobianAdjugateAndDeterminant>(
            domain.user_data);
        if (!jacobian) {
          SFEM_ERROR("%(op)s affine gradient/residual requires cached geometry\\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            jacobian->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            jacobian->jacobian_determinant()->data());
      }
      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters, %(scheme_argument)sstorage);
%(gradient_previous_alias)s
      switch (domain.element_type) {
%(gradient_cases)s
        default:
          SFEM_ERROR("%(op)s does not support element type %%d\\n",
                               domain.element_type);
          return SFEM_FAILURE;
      }
    });
  }

  int %(op)s::apply(const real_t *const state,
                      const real_t *const direction,
                      real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::apply");
%(scheme_apply)s
    const real_t *const current = state ? state : impl_->current;
%(apply_state_check)s
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (impl_->apply_uses_affine || impl_->jacobian_action_uses_affine) {
        auto jacobian = std::static_pointer_cast<smesh::JacobianAdjugateAndDeterminant>(
            domain.user_data);
        if (!jacobian) {
          SFEM_ERROR("%(op)s affine hessian/jacobian action requires cached geometry\\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            jacobian->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            jacobian->jacobian_determinant()->data());
      }
      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters, %(scheme_argument)sstorage);
%(apply_previous_alias)s
      switch (domain.element_type) {
%(apply_cases)s
        default:
          SFEM_ERROR("%(op)s does not support element type %%d\\n",
                               domain.element_type);
          return SFEM_FAILURE;
      }
    });
  }

%(value_steps_method)s
  void %(op)s::set_field(const char *name,
                           const std::shared_ptr<Buffer<real_t>> &values,
                           const int component) {
    SFEM_TRACE_SCOPE("%(op)s::set_field");
    if (component != 0 || std::strcmp(name, "previous") != 0) {
      SFEM_ERROR("%(op)s supports set_field(\\"previous\\", buffer, 0)\\n");
      return;
    }
    impl_->previous_buffer = values;
    impl_->previous = values->data();
  }
%(set_time_scheme_method)s
  void %(op)s::set_option(const std::string &name, const bool val) {
    SFEM_TRACE_SCOPE("%(op)s::set_option");
    AffineOption options[] = {
%(affine_options)s
    };
    const bool matched = set_affine_option(name, val, options, sizeof(options) / sizeof(options[0]));
    if (matched && val && impl_->domains &&
      cache_affine_geometry(impl_->space, *impl_->domains) != SFEM_SUCCESS) {
      SFEM_ERROR("%(op)s failed to cache affine geometry\\n");
    }
  }

  void %(op)s::set_value_in_block(const std::string &block_name,
                  const std::string &var_name,
                  const real_t value) {
    SFEM_TRACE_SCOPE("%(op)s::set_value_in_block");
    impl_->domains->set_value_in_block(block_name, var_name, value);
  }
%(derefine)s
#ifdef SFEM_ENABLE_RYAML
  std::shared_ptr<Op> %(op)s::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) {
    SFEM_TRACE_SCOPE("%(op)s::create_from_yaml");
    auto ret = std::make_shared<%(op)s>(space);

    std::vector<std::string> block_names;
    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (block.has_child("name")) {
          block_names.push_back(yaml_read_string(block["name"]));
        }
      }
    }

    AffineOption options[] = {
%(yaml_affine_options)s
    };
    read_affine_options(node, options, sizeof(options) / sizeof(options[0]));

    if (ret->initialize(block_names) != SFEM_SUCCESS) {
      return nullptr;
    }

    real_t defaults[N_MATERIAL_PARAMETERS];
    material_defaults(defaults);
    real_t top_values[N_MATERIAL_PARAMETERS];
    copy_material_parameters(defaults, top_values);
    if (material_from_yaml(node, defaults, top_values)) {
      set_material(*ret->impl_->domains, top_values);
    }

    if (node.has_child("blocks")) {
      for (auto block : node["blocks"].children()) {
        if (!block.has_child("name")) {
          continue;
        }

        real_t block_values[N_MATERIAL_PARAMETERS];
        copy_material_parameters(top_values, block_values);
        if (!material_from_yaml(block, top_values, block_values)) {
          continue;
        }

        const std::string block_name = yaml_read_string(block["name"]);
        set_material_in_block(*ret->impl_->domains, block_name, block_values);
      }
    }

    return ret;
  }
#endif  // SFEM_ENABLE_RYAML

  int %(op)s::hessian_crs(const real_t *const,
              const count_t *const,
              const idx_t *const,
              real_t *const) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_crs");
    return SFEM_FAILURE;
  }

%(hessian_bsr_method)s}  // namespace sfem
""" % {
        "op": _op_class_name(material),
        "derefine": _derefine_op_source(_op_class_name(material), _has_time_rate(material)),
        "header_stem": _op_file_stem(material),
        "stream_member": _op_stream_member(),
        "hessian_bsr_method": _coupled_hessian_bsr_method(
            _op_class_name(material),
            _COUPLED_SCHEME_ARGUMENT[_has_time_rate(material)],
            _COUPLED_SCHEME_HESSIAN_BSR[_has_time_rate(material)],
            cases["hessian_bsr"],
        ),
        "c_abi_include": '#include "%s"' % c_abi_header if c_abi_header else "",
        "declaration_block": "" if c_abi_header else "\n".join(declarations),
        "max_parameters": max_parameters,
        "defaults": defaults,
        "yaml_helpers": _yaml_helpers(material),
        "parameter_lines": _coupled_parameter_array_lines(material.parameter_defaults),
        # Whether this material's form carries a time derivative decides five
        # spellings at once, so it is asked once and each of them is a lookup.
        "scheme_parameter": _COUPLED_SCHEME_PARAMETER[_has_time_rate(material)],
        "scheme_argument": _COUPLED_SCHEME_ARGUMENT[_has_time_rate(material)],
        "scheme_term_helper": _COUPLED_SCHEME_TERM_HELPER[_has_time_rate(material)],
        "scheme_gradient": _COUPLED_SCHEME_GRADIENT[_has_time_rate(material)],
        "scheme_apply": _COUPLED_SCHEME_APPLY[_has_time_rate(material)],
        "time_scheme_member": _COUPLED_SCHEME_MEMBER[_has_time_rate(material)],
        "previous_state_accessor": _COUPLED_PREVIOUS_STATE_ACCESSOR[_has_time_rate(material)],
        "set_time_scheme_method": _COUPLED_SET_TIME_SCHEME[_has_time_rate(material)]
        % {"op": _op_class_name(material)}
        + (_gradient_recordable_method(_op_class_name(material)) if _has_time_rate(material) else ""),
        "element_connectivity": _element_connectivity_expression(),
        "execution_space": current_target().execution_space(),
        "execution_context": _op_execution_context(),
        "points_accessor": _points_accessor_expression(),
        "graph_host_view": _graph_host_view(),
        "geometry_memory_space": _geometry_memory_space_expression(),
        "block_size_lines": _coupled_block_size_lines(systems_by_dim),
        "performance_methods": _performance_methods(_op_class_name(material), material.name, elements, cases["performance"]),
        "gradient_previous_check": (
            "    if (!impl_->previous_state()) {\n"
            '      SFEM_ERROR("%s requires a previous state\\n");\n'
            "      return SFEM_FAILURE;\n"
            "    }" % _op_class_name(material)
            if dependency_flags["gradient_previous"]
            else ""
        ),
        "gradient_previous_alias": (
            "      const real_t *const previous = impl_->previous_state();"
            if dependency_flags["gradient_previous"]
            else ""
        ),
        "apply_state_check": _coupled_apply_state_check(
            _op_class_name(material),
            dependency_flags["apply_current"],
            dependency_flags["apply_previous"],
        ),
        "apply_previous_alias": (
            "      const real_t *const previous = impl_->previous_state();"
            if dependency_flags["apply_previous"]
            else ""
        ),
        "gradient_cases": "\n".join(cases["gradient"]),
        "element_scratch_include": _element_scratch_include(),
        "element_scratch_fields": "\n".join(_element_scratch_fields()),
        "element_scratch_alloc": _element_scratch_allocation("    ", "impl_->element_capacity"),
        "element_scratch_grow": _element_scratch_allocation("        ", "nvalues"),
        "element_scratch_zero": _element_scratch_zeroing("      ", "nvalues"),
        "steps_staging": _steps_staging("      "),
        "element_scalar_reduction": _element_scalar_reduction("      "),
        "apply_cases": "\n".join(cases["apply"]),
        "objective_cases": "\n".join(cases["objective"]),
        "value_steps_method": _residual_merit_methods(_op_class_name(material)),
        "affine_options": _affine_option_entries(
            "objective_uses_affine",
            "gradient_uses_affine",
            "apply_uses_affine",
            "residual_uses_affine",
            "jacobian_action_uses_affine",
        ),
        "yaml_affine_options": _affine_option_entries(
            "objective_uses_affine",
            "gradient_uses_affine",
            "apply_uses_affine",
            "residual_uses_affine",
            "jacobian_action_uses_affine",
            owner="ret->impl_",
        ),
    }
    # A coupled Op always publishes the line-search 0-form: its merit is built
    # from `gradient`, which every operator has, rather than from the energy
    # block's objective kernels.
    return _header(material, True, node_wise=True), source


def _coupled_dependency_flags(systems_by_dim, energy_name, residual_name):
    from codegen.framework.forms.forms import FormOrder

    flags = {
        "gradient_previous": False,
        "apply_current": False,
        "apply_previous": False,
    }
    for system in systems_by_dim.values():
        energy_equation = next(equation for equation in system.equations if equation.name == energy_name)
        residual_equation = next(equation for equation in system.equations if equation.name == residual_name)
        energy_collection = system.form_collection(energy_equation)
        residual_collection = system.form_collection(
            residual_equation,
            orders=(FormOrder.ONE, FormOrder.TWO),
        )
        energy_apply = energy_collection.form_metadata(FormOrder.TWO).dependencies
        residual_gradient = residual_collection.form_metadata(FormOrder.ONE).dependencies
        residual_apply = residual_collection.form_metadata(FormOrder.TWO).dependencies
        flags["gradient_previous"] |= bool(getattr(residual_gradient, "previous", False))
        flags["apply_current"] |= bool(getattr(energy_apply, "current", False)) or bool(
            getattr(residual_apply, "current", False)
        )
        flags["apply_previous"] |= bool(getattr(residual_apply, "previous", False))
    return flags


def _coupled_apply_state_check(op_name, uses_current, uses_previous):
    conditions = []
    if uses_current:
        conditions.append("!current")
    if uses_previous:
        conditions.append("!impl_->previous_state()")
    if not conditions:
        return ""
    requirement = (
        "current and previous states"
        if uses_current and uses_previous
        else ("a current state" if uses_current else "a previous state")
    )
    return (
        "    if (%s) {\n"
        '      SFEM_ERROR("%s requires %s\\n");\n'
        "      return SFEM_FAILURE;\n"
        "    }"
        % (" || ".join(conditions), op_name, requirement)
    )


def _residual_zero_form_is_assembled_norm(form_collections):
    """Whether this residual system's 0-form is a merit over its assembled residual.

    The form layer answers this by the role it gave the 0-form: `merit` for a
    residual that is the gradient of nothing, `potential` for one that is.  A
    merit is computable here and now -- it is half the squared norm of what
    `gradient` already produces -- while a potential needs an element kernel
    the residual emitter cannot yet build, so the two cases are not
    interchangeable and only the first is emitted.
    """
    from codegen.framework.plans.form_emission import FormReduction, form_reduction
    from codegen.framework.forms.forms import FormOrder

    # Every 0-form the system publishes, not the first one found.  Both
    # branches used to return from inside the inner loop, so a material whose
    # 2D collection carried a merit and whose 3D collection carried a potential
    # was decided by whichever the dict yielded first.  They cannot disagree
    # legitimately -- the reduction follows from the role, and a system is one
    # kind or the other -- so disagreement is refused rather than resolved.
    reductions = set()
    for collection in (form_collections or {}).values():
        for form in getattr(collection, "forms", ()):
            if getattr(form, "order", None) is not FormOrder.ZERO:
                continue
            reductions.add(form_reduction(form))
    if len(reductions) > 1:
        raise ValueError(
            "this residual system's 0-forms do not agree on how they reduce: %s. "
            "A system is a potential or it is a merit; it cannot be both, and "
            "picking one by dictionary order is how that went unnoticed."
            % ", ".join(sorted(reduction.value for reduction in reductions))
        )
    return reductions == {FormReduction.NODE_WISE}

def _residual_merit_methods(op_name):
    """A residual system's 0-form: declared, not computed here.

    A material that declares a residual with no potential -- a Kelvin-Voigt
    viscous term is the case that matters -- has `1/2 * ||R||^2` as its 0-form,
    and the energy beside it contributes its *gradient* rather than a potential,
    because a potential is never added to a norm.

    This operator used to compute that merit itself, from its own `gradient`.
    That is the one thing it cannot do.  A norm is not additive over operators,
    so `1/2*||R_op||^2` is not the system's merit whenever anything else
    contributes to the residual -- and something almost always does: forcing is
    a separate `Op`, so a Neumann traction never appears in this operator's
    residual at all.  The scalar was then not zero at the solution of the
    combined system, and a line search minimised it.

    So the operator states how its 0-form reduces and `Function` does the
    reduction, over the residual it assembles from every operator.  Declaring
    `NODE_WISE` also promotes the whole `Function` to the node-wise merit, which
    is what stops an energy operator's element-wise potential being added to a
    squared residual norm.
    """
    return """
  int %(op)s::value(const real_t *, real_t *const) {
    SFEM_TRACE_SCOPE("%(op)s::value");
    // `Op::value` is pure virtual, so this has to exist -- but there is no
    // scalar this operator can correctly return.  Its 0-form is a norm, and a
    // norm of *its* residual is not the system's: whatever else contributes to
    // the residual, forcing included, is missing from it.  `Function::value`
    // sees the NODE_WISE declaration above and reduces over the residual it
    // assembles instead, so it never reaches here.  A direct caller gets told
    // rather than handed a number that is wrong by however much the rest of
    // the system contributes.
    return SFEM_FAILURE;
  }
""" % {"op": op_name}


def _coupled_cases(
    material,
    elements,
    systems_by_dim,
    energy_name,
    residual_name,
    parameter_index,
    kernel_sources=None,
):
    mixed_order = _uses_mixed_field_arrays(elements)
    from codegen.framework.forms.forms import FormOrder

    kernel_sources = kernel_sources or {}
    cases = {
        "gradient": [],
        "apply": [],
        "hessian_bsr": [],
        "objective": [],
        "objective_steps": [],
        "performance": {"value": [], "gradient": [], "apply": []},
    }
    for element in elements:
        dim = _element_dim(element)
        system = systems_by_dim[dim]
        energy_equation = next(equation for equation in system.equations if equation.name == energy_name)
        residual_equation = next(equation for equation in system.equations if equation.name == residual_name)
        energy_collection = system.form_collection(energy_equation)
        residual_collection = system.form_collection(
            residual_equation,
            orders=(FormOrder.ONE, FormOrder.TWO),
        )
        energy_field = energy_collection.fields[0]
        residual_fields = tuple(residual_collection.fields)
        block_size = sum(int(field.components) for field in residual_fields)
        energy_element = _compatible_element_for_field(element, energy_field)
        energy_label = energy_element.lower()
        mixed_label = _element_name(element).lower()
        energy_stem = "%s_%s_%s" % (material.name, energy_name, energy_label)
        residual_stem = "%s_%s_%s" % (material.name, residual_name, mixed_label)
        energy_dispatch_stem = "%s_%s" % (material.name, energy_name)
        residual_dispatch_stem = "%s_%s" % (material.name, residual_name)
        has_objective = _publishes_either_geometry(kernel_sources, energy_stem, "objective")
        has_objective_steps = _publishes_either_geometry(kernel_sources, energy_stem, "objective_steps")
        has_gradient = _publishes_either_geometry(
            kernel_sources, energy_stem, "gradient"
        ) and _publishes_either_geometry(
            kernel_sources, residual_stem, "residual"
        )
        has_apply = _publishes_either_geometry(
            kernel_sources, energy_stem, "apply"
        ) and _publishes_either_geometry(
            kernel_sources, residual_stem, "jacobian_action"
        )
        # Both units have to assemble or the matrix is not the operator: a
        # matrix holding only the elastic tangent is a different problem from
        # the one the apply solves, and it would converge quietly to it.
        has_hessian_bsr = _c_abi_function_defined(
            kernel_sources, "%s_hessian_bsr_i_msoa" % energy_stem
        ) and _c_abi_function_defined(
            kernel_sources, "%s_hessian_bsr_i_msoa" % residual_stem
        )
        if has_objective:
            cases["performance"]["value"].append(
                _performance_case(
                    element,
                    ("%s_objective_soa_diagnostics" % energy_stem,),
                    affine_flags=("objective_uses_affine",),
                )
            )
        if has_gradient:
            diagnostics = ["%s_gradient_soa_diagnostics" % energy_stem]
            affine_flags = ["gradient_uses_affine"]
            if getattr(residual_equation, "diagnostics", True):
                diagnostics.append("%s_residual_esoa_diagnostics" % residual_stem)
                affine_flags.append("residual_uses_affine")
            cases["performance"]["gradient"].append(
                _performance_case(
                    element,
                    tuple(diagnostics),
                    affine_flags=tuple(affine_flags),
                )
            )
        if has_apply:
            diagnostics = ["%s_apply_soa_diagnostics" % energy_stem]
            affine_flags = ["apply_uses_affine"]
            if getattr(residual_equation, "diagnostics", True):
                diagnostics.append("%s_jacobian_action_esoa_diagnostics" % residual_stem)
                affine_flags.append("jacobian_action_uses_affine")
            cases["performance"]["apply"].append(
                _performance_case(
                    element,
                    tuple(diagnostics),
                    affine_flags=tuple(affine_flags),
                )
            )
        energy_objective_dependencies = energy_collection.form_metadata(FormOrder.ZERO).dependencies
        energy_gradient_dependencies = energy_collection.form_metadata(FormOrder.ONE).dependencies
        energy_apply_dependencies = energy_collection.form_metadata(FormOrder.TWO).dependencies
        residual_dependencies = residual_collection.form_metadata(FormOrder.ONE).dependencies
        residual_apply_dependencies = residual_collection.form_metadata(FormOrder.TWO).dependencies
        energy_params = _metadata_parameter_args(energy_gradient_dependencies, parameter_index)
        energy_apply_params = _metadata_parameter_args(energy_apply_dependencies, parameter_index)
        energy_objective_params = _metadata_parameter_args(energy_objective_dependencies, parameter_index)
        residual_params = _dependency_parameter_args(
            residual_dependencies.parameters,
            parameter_index,
        )
        residual_apply_params = _dependency_parameter_args(
            residual_apply_dependencies.parameters,
            parameter_index,
        )

        field_offsets = _field_offsets(residual_fields)
        energy_components = tuple(range(int(energy_field.components)))
        energy_data = _component_offsets("state", field_offsets[energy_field.name], energy_components)
        energy_direction = _component_offsets("direction", field_offsets[energy_field.name], energy_components)
        energy_increment = _component_offsets("h", field_offsets[energy_field.name], energy_components)
        energy_out = _component_offsets("out", field_offsets[energy_field.name], energy_components)
        residual_state_setup = _residual_soa_view_declarations(residual_fields, "state", "data", "const real_t")
        residual_current_setup = _residual_soa_view_declarations(residual_fields, "current", "data", "const real_t")
        residual_previous_setup = _residual_soa_view_declarations(residual_fields, "previous", "old_data", "const real_t")
        residual_direction_setup = _residual_soa_view_declarations(residual_fields, "direction", "direction_data", "const real_t")
        residual_out_setup = _residual_soa_view_declarations(residual_fields, "out", "out", "real_t")
        residual_state_args = _residual_soa_field_argument_names(residual_fields, "data", mixed_order)
        residual_previous_args = _residual_soa_field_argument_names(residual_fields, "old_data", mixed_order)
        residual_direction_args = _residual_soa_field_argument_names(residual_fields, "direction_data", mixed_order)
        residual_out_args = _residual_soa_field_argument_names(residual_fields, "out", mixed_order)

        geometry_affine = _affine_geometry_offsets(dim) + ", determinant"
        common_iso = "domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), points"
        common_affine = "domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), %s" % geometry_affine
        common_iso_dispatch = "domain.element_type, real_type, %s" % common_iso
        # A BSR assembly's dispatchers also take the values' type.
        common_iso_values_dispatch = "domain.element_type, %s, %s" % (
            ", ".join(_runtime_type_arguments("hessian_bsr")),
            common_iso,
        )
        common_affine_dispatch = "domain.element_type, real_type, %s" % common_affine
        energy_grad_args = ", ".join(
            _nonempty(
                *_coupled_energy_field_args(
                    energy_gradient_dependencies,
                    block_size,
                    current=energy_data,
                ),
                block_size,
                energy_out,
            )
        )
        energy_grad_affine = _coupled_dispatch_call(
            energy_dispatch_stem, "gradient", dim, "a",
            "%s%s, %s" % (common_affine_dispatch, energy_params, energy_grad_args),
        )
        energy_grad_iso = _coupled_dispatch_call(
            energy_dispatch_stem, "gradient", dim, "i",
            "%s%s, %s" % (common_iso_dispatch, energy_params, energy_grad_args),
        )
        residual_gradient_args = []
        residual_gradient_setup = []
        if residual_dependencies.current:
            residual_gradient_setup.extend(residual_state_setup)
            residual_gradient_args.extend((str(block_size), *residual_state_args))
        if residual_dependencies.previous:
            residual_gradient_setup.extend(residual_previous_setup)
            residual_gradient_args.extend((str(block_size), *residual_previous_args))
        residual_gradient_setup.extend(residual_out_setup)
        residual_gradient_args.extend((str(block_size), *residual_out_args))
        residual_args_common = ", ".join(
            _nonempty(
                residual_params[2:] if residual_params.startswith(", ") else residual_params,
                *residual_gradient_args,
            )
        )
        residual_grad_affine = _coupled_dispatch_call(
            residual_dispatch_stem, "residual", dim, "a",
            "%s, %s" % (common_affine_dispatch, residual_args_common),
        )
        residual_grad_iso = _coupled_dispatch_call(
            residual_dispatch_stem, "residual", dim, "i",
            "%s, %s" % (common_iso_dispatch, residual_args_common),
        )
        if has_gradient:
            cases["gradient"].append(
                _coupled_case(
                    element,
                    block_size,
                    residual_gradient_setup,
                    (
                        "          int status = %s;\n"
                        "          if (status != SFEM_SUCCESS) return status;\n"
                        "          return %s;"
                    ) % (
                        _geometry_variant_expression(
                            kernel_sources, energy_stem, "gradient",
                            "impl_->gradient_uses_affine", energy_grad_affine, energy_grad_iso,
                        ),
                        _geometry_variant_expression(
                            kernel_sources, residual_stem, "residual",
                            "impl_->residual_uses_affine", residual_grad_affine, residual_grad_iso,
                        ),
                    ),
                )
            )

        energy_apply_args = ", ".join(
            _nonempty(
                *_coupled_energy_field_args(
                    energy_apply_dependencies,
                    block_size,
                    current=energy_data,
                    direction=energy_direction,
                ),
                block_size,
                energy_out,
            )
        )
        energy_apply_affine = _coupled_dispatch_call(
            energy_dispatch_stem, "apply", dim, "a",
            "%s%s, %s" % (common_affine_dispatch, energy_apply_params, energy_apply_args),
        )
        energy_apply_iso = _coupled_dispatch_call(
            energy_dispatch_stem, "apply", dim, "i",
            "%s%s, %s" % (common_iso_dispatch, energy_apply_params, energy_apply_args),
        )
        residual_apply_args = []
        residual_apply_setup = []
        if residual_apply_dependencies.current:
            residual_apply_setup.extend(residual_current_setup)
            residual_apply_args.extend((str(block_size), *residual_state_args))
        if residual_apply_dependencies.previous:
            residual_apply_setup.extend(residual_previous_setup)
            residual_apply_args.extend((str(block_size), *residual_previous_args))
        if residual_apply_dependencies.direction:
            residual_apply_setup.extend(residual_direction_setup)
            residual_apply_args.extend((str(block_size), *residual_direction_args))
        residual_apply_setup.extend(residual_out_setup)
        residual_apply_args.extend((str(block_size), *residual_out_args))
        residual_apply_args_common = ", ".join(
            _nonempty(
                residual_apply_params[2:] if residual_apply_params.startswith(", ") else residual_apply_params,
                *residual_apply_args,
            )
        )
        residual_apply_affine = _coupled_dispatch_call(
            residual_dispatch_stem, "jacobian_action", dim, "a",
            "%s, %s" % (common_affine_dispatch, residual_apply_args_common),
        )
        residual_apply_iso = _coupled_dispatch_call(
            residual_dispatch_stem, "jacobian_action", dim, "i",
            "%s, %s" % (common_iso_dispatch, residual_apply_args_common),
        )
        if has_apply:
            cases["apply"].append(
                _coupled_case(
                    element,
                    block_size,
                    residual_apply_setup,
                    (
                        "          int status = %s;\n"
                        "          if (status != SFEM_SUCCESS) return status;\n"
                        "          return %s;"
                    ) % (
                        _geometry_variant_expression(
                            kernel_sources, energy_stem, "apply",
                            "impl_->apply_uses_affine", energy_apply_affine, energy_apply_iso,
                        ),
                        _geometry_variant_expression(
                            kernel_sources, residual_stem, "jacobian_action",
                            "impl_->jacobian_action_uses_affine",
                            residual_apply_affine, residual_apply_iso,
                        ),
                    ),
                )
            )

        # The assembly is the apply without a direction and with the matrix graph
        # instead of an output vector.  It is emitted only isoparametrically,
        # because an element matrix reads the geometry per quadrature point.
        energy_hessian_args = ", ".join(
            _nonempty(
                *_coupled_energy_field_args(
                    energy_apply_dependencies,
                    block_size,
                    current=energy_data,
                ),
                "rowptr",
                "colidx",
                "values",
            )
        )
        residual_hessian_args = []
        residual_hessian_setup = []
        if residual_apply_dependencies.current:
            residual_hessian_setup.extend(residual_current_setup)
            residual_hessian_args.extend((str(block_size), *residual_state_args))
        if residual_apply_dependencies.previous:
            residual_hessian_setup.extend(residual_previous_setup)
            residual_hessian_args.extend((str(block_size), *residual_previous_args))
        residual_hessian_args.extend(("rowptr", "colidx", "values"))
        residual_hessian_args_common = ", ".join(
            _nonempty(
                residual_apply_params[2:] if residual_apply_params.startswith(", ") else residual_apply_params,
                *residual_hessian_args,
            )
        )
        if has_hessian_bsr:
            cases["hessian_bsr"].append(
                _coupled_case(
                    element,
                    block_size,
                    residual_hessian_setup,
                    (
                        "          int status = %s;\n"
                        "          if (status != SFEM_SUCCESS) return status;\n"
                        "          return %s;"
                    ) % (
                        _coupled_dispatch_call(
                            energy_dispatch_stem, "hessian_bsr", dim, "i",
                            ", ".join(
                                [
                                    "%s%s, %s" % (common_iso_values_dispatch, energy_apply_params, energy_hessian_args),
                                    *_node_to_element_args(
                                        kernel_sources, "%s_hessian_bsr_%dd_i_msoa" % (energy_dispatch_stem, dim)
                                    ),
                                ]
                            ),
                        ),
                        _coupled_dispatch_call(
                            residual_dispatch_stem, "hessian_bsr", dim, "i",
                            "%s, %s" % (common_iso_values_dispatch, residual_hessian_args_common),
                        ),
                    ),
                )
            )

        energy_objective_args = ", ".join(
            _nonempty(
                *_coupled_energy_field_args(
                    energy_objective_dependencies,
                    block_size,
                    current=energy_data,
                ),
                _element_values_pointer(),
            )
        )
        energy_objective_affine = _coupled_dispatch_call(
            energy_dispatch_stem, "objective", dim, "a",
            "%s%s, %s" % (common_affine_dispatch, energy_objective_params, energy_objective_args),
        )
        energy_objective_iso = _coupled_dispatch_call(
            energy_dispatch_stem, "objective", dim, "i",
            "%s%s, %s" % (common_iso_dispatch, energy_objective_params, energy_objective_args),
        )
        if has_objective:
            cases["objective"].append(
                """%(cases)s
          status = %(call)s;
          break;""" % {
                    "cases": _mesh_case_labels(element, "        "),
                    "call": _geometry_variant_expression(
                        kernel_sources, energy_stem, "objective",
                        "impl_->objective_uses_affine", energy_objective_affine, energy_objective_iso,
                    ),
                }
            )

        # The steps kernel is the objective's, with the increment and the step
        # lengths threaded in ahead of the output: the same energy evaluated at
        # `state + steps[s] * h` for every s in one traversal of the mesh.
        energy_objective_steps_args = ", ".join(
            _nonempty(
                *_coupled_energy_field_args(
                    energy_objective_dependencies,
                    block_size,
                    current=energy_data,
                ),
                str(block_size),
                energy_increment,
                "nsteps",
                _steps_pointer(),
                _element_values_pointer(),
            )
        )
        energy_objective_steps_affine = _coupled_dispatch_call(
            energy_dispatch_stem, "objective_steps", dim, "a",
            "%s%s, %s" % (common_affine_dispatch, energy_objective_params,
                          energy_objective_steps_args),
        )
        energy_objective_steps_iso = _coupled_dispatch_call(
            energy_dispatch_stem, "objective_steps", dim, "i",
            "%s%s, %s" % (common_iso_dispatch, energy_objective_params,
                          energy_objective_steps_args),
        )
        if has_objective_steps:
            cases["objective_steps"].append(
                """%(cases)s
          status = %(call)s;
          break;""" % {
                    "cases": _mesh_case_labels(element, "        "),
                    "call": _geometry_variant_expression(
                        kernel_sources, energy_stem, "objective_steps",
                        "impl_->objective_uses_affine", energy_objective_steps_affine, energy_objective_steps_iso,
                    ),
                }
            )
    return cases


_HESSIAN_CRS_METHOD = """\
  int %(op)s::hessian_crs(%(hessian_crs_current_parameter)s,
              const count_t *const rowptr,
              const idx_t *const colidx,
              real_t *const values) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_crs");
%(hessian_crs_graph_check)s    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_crs(x, rowptr, colidx, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
%(hessian_crs_current_prologue)s
    auto mesh = impl_->space->mesh();
%(hessian_crs_points_alias)s    return impl_->domains->iterate([&](const OpDomain &%(hessian_crs_domain_parameter)s) {
%(hessian_crs_dispatch_body)s
    });
  }

"""

#: One value per node: the matrix of blocks of one row is the CRS matrix, values and graph.
_HESSIAN_CRS_FROM_BSR = """\
  int %(op)s::hessian_crs(const real_t *const x,
              const count_t *const rowptr,
              const idx_t *const colidx,
              real_t *const values) {
    return hessian_bsr(x, rowptr, colidx, values);
  }

"""

#: `Op::hessian_bsr`, into values of the scalar: the typed assembly with the
#: values' type left to the scalar's.  One per op, before its typed method.
_HESSIAN_BSR_FORWARDER = """  int %(op)s::hessian_bsr(const real_t *const x,
              const count_t *const rowptr,
              const idx_t *const colidx,
              real_t *const values) {
    return hessian_bsr_typed(x, rowptr, colidx, smesh::SMESH_DEFAULT, values);
  }

"""


def _coupled_hessian_bsr_method(op_name, scheme_argument, scheme_hessian_bsr, hessian_bsr_cases):
    """The assembled Jacobian of a coupled material, or a refusal.

    Both units contribute to the same matrix and both accumulate into `values`,
    so the two calls are sequenced exactly the way `apply` sequences them.  A
    material where either unit publishes no assembly kernel gets the refusal,
    because half a Jacobian is worse than none: it assembles, it solves, and it
    converges to a different problem.
    """
    if not hessian_bsr_cases:
        return _HESSIAN_BSR_FORWARDER % {"op": op_name} + """  int %(op)s::hessian_bsr_typed(const real_t *const,
              const count_t *const,
              const idx_t *const,
              const enum smesh::PrimitiveType,
              void *const) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_bsr");
    return SFEM_FAILURE;
  }
""" % {"op": op_name}
    return _HESSIAN_BSR_FORWARDER % {"op": op_name} + """  int %(op)s::hessian_bsr_typed(const real_t *const state,
              const count_t *const rowptr,
              const idx_t *const colidx,
              const enum smesh::PrimitiveType values_type,
              void *const values) {
    SFEM_TRACE_SCOPE("%(op)s::hessian_bsr");
%(graph_check)s    const real_t *const current = state ? state : impl_->current;
    if (!current || !impl_->previous_state()) {
      SFEM_ERROR("%(op)s::hessian_bsr requires current and previous states\\n");
      return SFEM_FAILURE;
    }
%(scheme_hessian_bsr)s    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      real_t storage[MAX_PARAMETERS];
      parameter_array(*domain.parameters, %(scheme_argument)sstorage);
      const real_t *const previous = impl_->previous_state();
      switch (domain.element_type) {
%(cases)s
        default:
          SFEM_ERROR("%(op)s does not support element type %%d\\n",
                               domain.element_type);
          return SFEM_FAILURE;
      }
    });
  }
""" % {
        "op": op_name,
        "scheme_argument": scheme_argument,
        "scheme_hessian_bsr": scheme_hessian_bsr,
        "graph_check": _graph_check_lines(op_name, "bsr"),
        "cases": "\n".join(hessian_bsr_cases),
    }


def _coupled_case(element, block_size, setup_lines, body):
    return """%(cases)s {
          static constexpr ptrdiff_t FIELD_STRIDE = %(block_size)d;
%(setup)s
%(body)s
        }""" % {
        "cases": _mesh_case_labels(element, "        "),
        "block_size": block_size,
        "setup": "\n".join(setup_lines),
        "body": body,
    }


def _has_time_rate(material):
    """Whether this material's form carries a time derivative.

    A material may have several -- poroelasticity takes a rate of the
    displacement and of the pressure, so it declares `u_dt_shift` and
    `p_dt_shift` -- and every one of them is supplied by the same scheme, which
    is what makes them one time discretisation rather than two.  So the question
    the wrapper asks is whether there is any, not which one: a per-field shift
    would be a different scheme per field, and nothing expresses that.
    `symbolic.fields.is_time_rate_shift` owns which names count.
    """
    return any(is_time_rate_shift(name) for name, _default in material.parameter_defaults)


#: Where a material constant comes from.  Most are per-block parameters a caller
#: sets; a rate's shift is the weight the attached `TimeScheme` holds now, so it
#: is pulled from the scheme rather than pushed into the parameters ahead of
#: time -- which is what keeps the residual and the node-wise merit reading one
#: number, instead of agreeing only while nothing re-pushes between them.  The
#: parameter still answers when no scheme is attached, so a material carrying a
#: rate stays usable without one.
_COUPLED_PARAMETER_SOURCE = {
    False: lambda index, name: (
        '      values[%d] = parameters.require_real_value("%s");' % (index, name)
    ),
    True: lambda index, name: (
        "      values[%d] = time_scheme ? time_scheme->shift()\n"
        '                                : parameters.require_real_value("%s");'
        % (index, name)
    ),
}


def _coupled_parameter_array_lines(defaults):
    lines = []
    for index, (name, _) in enumerate(defaults):
        lines.append(_COUPLED_PARAMETER_SOURCE[is_time_rate_shift(name)](index, name))
    if not lines:
        lines.append("      values[0] = 0;")
    return "\n".join(lines)


#: How the residual wrapper's bodies name the history.  With a scheme attached
#: the scheme owns it and `previous` stays null for the whole run, so reading
#: the buffer makes every body guarding on it refuse before it computes
#: anything -- which is what `sfem_TimeSchemeIndependenceTest` saw.
_RESIDUAL_PREVIOUS_STATE = {
    False: "impl_->previous",
    True: "impl_->previous_state()",
}


#: The history accessor, for the residual wrapper.  Absent without a scheme:
#: its bodies read `impl_->previous` directly, and an accessor nothing calls is
#: what `test_kernels_are_lean` counts.
_RESIDUAL_PREVIOUS_STATE_ACCESSOR = {
    False: "",
    True: """
    //! The history the form reads: the scheme's when one is attached, and the
    //! buffer a caller set otherwise.
    const real_t *previous_state() const {
      return time_scheme ? time_scheme->history() : previous;
    }
""",
}


#: The scheme argument at a `parameter_array` call whose arguments continue on
#: the next line, spelled so that its absence leaves that line exactly as it
#: was rather than trailing a space.
_RESIDUAL_SCHEME_ARGUMENT = {False: "", True: " impl_->time_scheme.get(),"}


#: The scheme reaches `parameter_array` as an argument because that function is
#: a free one in an anonymous namespace and has no `impl_`.  It is declared only
#: when the material has a rate: a parameter no body reads is what
#: `test_kernels_are_lean` counts, and every other material's would go unread.
_COUPLED_SCHEME_PARAMETER = {
    False: "",
    True: "\n                             const TimeScheme *const time_scheme,",
}

_COUPLED_SCHEME_ARGUMENT = {False: "", True: "impl_->time_scheme.get(), "}

#: The part of the time discretisation that is not inside the material's form --
#: the inertia, for Newmark.  The operator holds the scheme, so the operator
#: contributes it, and `f->add_operator(material)` is then the whole of the
#: time-discrete residual.  Handing the term to the caller instead would let it
#: be forgotten, and a forgotten inertia is worse than a forgotten load: the
#: shift and the history would still be in the residual, so the scheme would be
#: half applied.
_COUPLED_SCHEME_TERM_HELPER = {
    False: "",
    True: """
    std::shared_ptr<Op> time_scheme_term(const std::shared_ptr<TimeScheme> &scheme) {
      return scheme && !InertiaLeftOut::active() ? scheme->inertia_op() : nullptr;
    }
""",
}

#: Each contribution accumulates into the same output the material writes, so
#: the order between them does not matter and is not chosen here.
_COUPLED_SCHEME_GRADIENT = {
    False: "",
    True: """    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->gradient(state, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
""",
}

_COUPLED_SCHEME_APPLY = {
    False: "",
    True: """    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->apply(state, direction, out) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
""",
}

#: The same two terms, for the residual template, which places them directly
#: after the state check rather than on a line of their own.  The check is
#: itself a hook and is empty for a material that needs no previous state, so
#: the separating newline has to travel with the term: putting it in the
#: template would leave a blank line in every wrapper that has neither.
_RESIDUAL_SCHEME_GRADIENT = {
    False: "",
    True: "\n" + _COUPLED_SCHEME_GRADIENT[True],
}

_RESIDUAL_SCHEME_APPLY = {
    False: "",
    True: "\n" + _COUPLED_SCHEME_APPLY[True],
}

#: The scheme's term in the residual template's team product.  It is nodal: applied once,
#: with the elements away from the interface, and waited for, since the kernels after it
#: write other threads' rows.
_RESIDUAL_SCHEME_TEAM_APPLY = {
    False: "",
    True: """
    if (auto term = time_scheme_term(impl_->time_scheme); term && scope != ElementScope::SHARED_AND_AURA) {
      if (term->team_apply(team, state, direction, out, scope) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
      team.barrier();
    }
""",
}


def _residual_apply_head(op, team, holds_scheme, publishes_inexact):
    """The pieces of the residual `apply` that differ for a team: the method's head, the
    domain's elements in the scope asked for, and the methods a team operator adds -- the
    plain `apply` one region around `team_apply` (`_hyperelastic_apply_head`)."""
    if not team:
        return {
            "apply_method": "apply",
            "apply_team_parameter": "",
            "apply_scope_parameter": "",
            "apply_trace": '    SFEM_TRACE_SCOPE("%s::apply");' % op,
            "apply_domain_range": "",
            "apply_team_methods": "",
        }
    term_supported = (
        """    auto term = time_scheme_term(impl_->time_scheme);
    return !term || term->team_supported();"""
        if holds_scheme
        else "    return true;"
    )
    term_prepare = (
        """    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->team_prepare() != SFEM_SUCCESS) return SFEM_FAILURE;
    }
"""
        if holds_scheme
        else ""
    )
    return {
        "apply_method": "team_apply",
        "apply_team_parameter": "const Team &team,\n                      ",
        "apply_scope_parameter": ",\n                      const ElementScope scope",
        "apply_trace": "    (void)team;",
        "apply_domain_range": "\n      const ElementRange range = element_range(*mesh, *domain.block, scope);",
        "apply_team_methods": """
  int %(op)s::apply(const real_t *const x,
                      const real_t *const h,
                      real_t *const out) {
    SFEM_TRACE_SCOPE("%(op)s::apply");
    return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
      return team_apply(team, x, h, out, ElementScope::ALL);
    });
  }

  bool %(op)s::team_supported() const {
%(term_supported)s
  }

  int %(op)s::team_prepare() {
    impl_->domains->prepare_views();
%(term_prepare)s%(prepare_inexact)s    return SFEM_SUCCESS;
  }
""" % {
            "op": op,
            "term_supported": term_supported,
            "term_prepare": term_prepare,
            "prepare_inexact": _TEAM_PREPARE_INEXACT[bool(publishes_inexact)],
        },
    }

_COUPLED_SCHEME_HESSIAN_BSR = {
    False: "",
    True: """    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_bsr_typed(current, rowptr, colidx, values_type, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
""",
}

#: The scheme's term in the residual template's assembled tangents, after the
#: state check as in the gradient and the apply.  Where the material's tangent
#: reads no state there is no `current`, and the term gets none: the inertia's
#: tangent is the mass whatever the state.
_RESIDUAL_SCHEME_HESSIAN_CRS = {
    False: "",
    True: """    if (auto term = time_scheme_term(impl_->time_scheme)) {
      if (term->hessian_crs(current, rowptr, colidx, values) != SFEM_SUCCESS) {
        return SFEM_FAILURE;
      }
    }
""",
}

_RESIDUAL_SCHEME_HESSIAN_BSR = _COUPLED_SCHEME_HESSIAN_BSR

_COUPLED_SCHEME_MEMBER = {
    False: "",
    True: "    std::shared_ptr<TimeScheme> time_scheme;\n",
}

#: Reading the history through one accessor is the same argument as reading the
#: shift through the scheme: the residual and the merit assemble the same
#: quantity twice, and they can only agree if both ask the same object.
_COUPLED_PREVIOUS_STATE_ACCESSOR = {
    False: """
    const real_t *previous_state() const { return previous; }
""",
    True: """
    //! The history the form reads: the scheme's when one is attached, and the
    //! buffer a caller set otherwise.
    const real_t *previous_state() const {
      return time_scheme ? time_scheme->history() : previous;
    }
""",
}

_COUPLED_SET_TIME_SCHEME = {
    False: "",
    True: """
  void %(op)s::set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) {
    SFEM_TRACE_SCOPE("%(op)s::set_time_scheme");
    if (impl_->time_scheme) {
      impl_->time_scheme->release(this);
    }
    impl_->time_scheme = scheme;
    if (scheme) {
      scheme->claim(this);
    }
  }
""",
}

#: The declaration, and the header it needs.  A material without a rate declares
#: neither, so no `Op` in the tree grows a method that answers nothing.
_HEADER_TIME_SCHEME_DECLARATION = {
    False: "",
    True: """
    //! The integration scheme this material's time derivative reads.
    //!
    //! The scheme is held rather than pushed into: `gradient` and the
    //! node-wise merit assemble the same residual twice, so both ask this one
    //! object for the shift and the history instead of agreeing only while
    //! nothing re-set a parameter between them.
    void set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) override;""",
}

_HEADER_TIME_SCHEME_INCLUDE = {False: "", True: '#include "sfem_TimeScheme.hpp"\n'}

#: A coarser level of a semi-structured hierarchy (SSMGC, SSGMG) asks every operator of the
#: Function for itself on the coarse space.  The same material on the same blocks, its parameters by
#: block, and a held scheme seen from that level (`derefine_time_scheme`: the fine shift and
#: weights, the inertia rediscretised).  Affine options are not carried: they are a speed choice,
#: and a micro-element view reads its geometry isoparametrically.
_DEREFINE_OP = """
  std::shared_ptr<Op> %(op)s::derefine(const std::shared_ptr<FunctionSpace> &space) {
    SFEM_TRACE_SCOPE("%(op)s::derefine");
    auto ret = std::make_shared<%(op)s>(space);%(scheme)s
    if (ret->initialize(impl_->domains->block_names()) != SFEM_SUCCESS) return nullptr;
    for (const auto &entry : impl_->domains->domains()) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        ret->set_value_in_block(entry.first,
                                MATERIAL_PARAMETER_NAMES[i],
                                entry.second.parameters->require_real_value(MATERIAL_PARAMETER_NAMES[i]));
      }
    }
%(relaxation)s    return ret;
  }
"""

#: The coarse operator's tangent relaxes with the step the fine one is in (`RelaxationGroups::follow`).
_DEREFINE_RELAXATION = {
    False: "",
    True: "    ret->impl_->relaxation->follow(impl_->relaxation);\n",
}

_DEREFINE_SCHEME = {
    False: "",
    True: """
    if (impl_->time_scheme) {
      auto coarse_scheme = derefine_time_scheme(impl_->time_scheme, space);
      if (!coarse_scheme) return nullptr;
      ret->set_time_scheme(coarse_scheme);
    }""",
}


def _derefine_op_source(op_name, holds_scheme, relaxes=False):
    return _DEREFINE_OP % {
        "op": op_name,
        "scheme": _DEREFINE_SCHEME[holds_scheme],
        "relaxation": _DEREFINE_RELAXATION[bool(relaxes)],
    }


#: `TimeSteppable` is what a caller casts to in order to attach a scheme, so an
#: operator inherits it exactly when its form has a rate to discretise.
_HEADER_TIME_SCHEME_BASE = {False: "", True: ", public TimeSteppable"}

#: A material whose energy relaxes carries integration-point history, so its
#: operator is `HistoryDependent` and holds the material-independent relaxation
#: state (`frontend/ops/prony`).  The rest of the wrapper does not change shape.
_HEADER_RELAXATION_INCLUDE = {
    False: "",
    True: '#include "sfem_HistoryDependent.hpp"\n#include "sfem_RelaxationGroups.hpp"\n',
}
_HEADER_RELAXATION_BASE = {False: "", True: ", public HistoryDependent"}
_HEADER_RELAXATION_DECLARATIONS = {
    False: "",
    True: """
    void begin_step(const real_t t, const real_t dt, const real_t *const x_n) override;
    void advance(const real_t *const x_n, const real_t *const x) override;
    void reset_history(const real_t *const x) override;
    //! The relaxation state: spectra, time-temperature shift, storage.
    RelaxationGroups &relaxation_groups();
    RelaxationGroups *relaxation_state() override { return &relaxation_groups(); }
    //! Evaluate the material's integration-point outputs at `x` into workspace
    //! slot `slot` of the relaxation, which has to be holding one.
    int quadrature_output(const real_t *const x, const int slot);""",
}


#: A material that reads an integration-point field no relaxation evolves -- the
#: history of a rate written on C, say -- leaves it to the caller to set, so its
#: operator is `PointFields` and holds the field per block.
_HEADER_POINT_FIELDS_INCLUDE = {False: "", True: '#include "sfem_PointFields.hpp"\n'}
_HEADER_POINT_FIELDS_BASE = {False: "", True: ", public PointFields"}
_HEADER_POINT_FIELDS_DECLARATIONS = {
    False: "",
    True: """
    int point_field(const std::string &name, const std::string &block, PointFields::View &out) override;""",
}


def _op_stream_member():
    """The stream this Op hands every kernel, where the target has one.

    `GPULaplacian` declares `void *stream{nullptr}` and passes it to
    each call; a host Op has nothing to declare, so it declares nothing rather
    than a member that means nothing.
    """
    if not current_target().op_stream_arguments():
        return ""
    return """
    //! The stream every kernel call is issued on.
    //!
    //! Mirrors GPULaplacian, which declares the same member with the same
    //! default.  A launch that ignored it would serialise onto the default
    //! stream and silently undo the caller's ordering.
    void *stream{nullptr};
"""


def _gradient_recordable_declaration(holds_scheme):
    """`Op::gradient_recordable` in the header of an `Op` with a stream: its `gradient` only launches
    kernels on it, so what is left to ask is the term of the scheme it holds."""
    if not current_target().op_stream_arguments():
        return ""
    if holds_scheme:
        return "\n    bool gradient_recordable() const override;"
    return "\n    bool gradient_recordable() const override { return true; }"


def _gradient_recordable_method(op):
    """The definition beside `set_time_scheme`, for an `Op` that holds a scheme."""
    if not current_target().op_stream_arguments():
        return ""
    return """
  bool %(op)s::gradient_recordable() const {
    auto term = time_scheme_term(impl_->time_scheme);
    return !term || term->gradient_recordable();
  }
""" % {"op": op}


def _op_execution_context():
    """What a generated `Op` answers to `execution_context()`.

    The target's space and, on a target whose `Op` holds a stream, that stream:
    the context `Function` and the solvers order their own work on, so they
    issue it on the stream the `Op`'s kernels run on.
    """
    stream = current_target().op_stream_arguments()
    if not stream:
        return current_target().execution_space()
    return "ExecutionContext(%s, %s)" % (current_target().execution_space(), ", ".join(stream))


def _op_class_name(material):
    """The class the generated wrapper declares.

    `GPULaplacian`, `GPULinearElasticity`: SFEM names
    its device Ops for the device and registers them under a `gpu:` key, so a
    host and a device Op for one material are two classes and two factory
    entries rather than one of each fighting over a name.
    """
    return "%s%s" % (current_target().op_class_prefix(), material.op_name)


def _op_registered_name(material):
    """The key the factory answers to."""
    return "%s%s" % (current_target().op_registration_prefix(), material.op_name)


def _op_directory():
    """Where the wrapper's translation units go.

    `op/` beside the kernels on the host, `op/cuda/` under a device target --
    the same local folder the rest of the repository puts device sources in.
    The wrapper is the one part of the tree whose file names already carry the
    target (`_cuda`), so the folder is not what keeps the two apart; it is what
    makes the generated tree look like the hand-written one.
    """
    subdirectory = current_target().source_subdirectory()
    return "op/%s" % subdirectory if subdirectory else "op"


def _op_path(name):
    return "%s/%s" % (_op_directory(), name)


def _op_shared_header_include(stem):
    """One of the target's shared primitive headers, as the wrapper sees it.

    The name and the folder are both the target's: `kernel_diagnostics.hpp` at
    the tree root on the host, `cuda/kernel_diagnostics.cuh` on a device.
    """
    # Bare, like every include between generated files
    # (`plans/conventions.py generated_include`): the folder is not spelled.
    return current_target().header_name(stem)


def _op_file_stem(material):
    """What the wrapper's translation units are called.

    Distinct from the class, because a device wrapper is a second class in a
    second pair of files beside the host's.
    """
    return "%s%s" % (material.op_name, current_target().op_file_suffix())


def _logical_entry_point_name(name):
    """A generated symbol with the target's prefix taken off."""
    prefix = current_target().entry_point_name("")
    if prefix and name and name.startswith(prefix):
        return name[len(prefix):]
    return name


def _with_stream(arguments):
    """A dispatch call's argument list, plus whatever the target appends.

    The suffix goes last, after the outputs, because that is where every `cu_`
    entry point in SFEM takes its stream.
    """
    suffix = _entry_point_suffix_arguments()
    if not suffix:
        return arguments
    return "%s, %s" % (arguments, ", ".join(suffix))


def _entry_point_name(public_name):
    """What the bound target calls this dispatcher.

    The per-element kernels below it are named by the same accessor, through
    `runtime_typed_abi`; this is the element-type dispatcher above them, which
    this module spells itself.
    """
    return current_target().entry_point_name(public_name)


def _entry_point_suffix_parameters():
    return current_target().entry_point_suffix_parameters()


def _entry_point_suffix_arguments():
    """What the dispatcher forwards after the kernel's own arguments."""
    return tuple(
        _c_parameter_name(parameter) for parameter in _entry_point_suffix_parameters()
    )


def _geometry_memory_space_expression():
    """Where the bound target wants its cached geometry left."""
    return current_target().geometry_memory_space()


def _points_accessor_expression():
    return current_target().points_accessor()


def _graph_host_view():
    return "\n".join(current_target().graph_host_view())


def _element_connectivity_expression():
    """The bound target's connectivity buffer, as a C++ expression."""
    return current_target().element_connectivity_accessor()


def _coupled_block_size_lines(systems_by_dim):
    lines = []
    for dim in sorted(systems_by_dim):
        fields = systems_by_dim[dim].fields
        block_size = sum(int(field.components) for field in fields)
        lines.append("        case %d: return %d;" % (dim, block_size))
    return "\n".join(lines)


def _field_offsets(fields):
    offsets = {}
    offset = 0
    for field in fields:
        offsets[field.name] = offset
        offset += int(field.components)
    return offsets


def _component_offsets(base, offset, components):
    return ", ".join("%s + %d" % (base, offset + component) for component in components)


def _geometry_variant_expression(kernel_sources, stem, operation, flag, affine_expr, iso_expr):
    """The call for one form, over whichever geometry variants it publishes.

    The coupled wrapper used to emit `flag ? affine : isoparametric`
    unconditionally, and gate the whole case on *both* variants existing.  An
    element that publishes only one -- a constant-P1 simplex, whose affine
    kernel computes what its isoparametric one would, or a 2D element carrying
    only the isoparametric standard layout -- lost the case entirely, taking
    the surviving variant's only caller with it.  The ternary is now emitted
    only when there really are two things to choose between.
    """
    has_affine = _c_abi_function_defined(
        kernel_sources, "%s_%s_a_msoa" % (stem, operation)
    )
    has_isoparametric = _c_abi_function_defined(
        kernel_sources, "%s_%s_i_msoa" % (stem, operation)
    )
    if has_affine and has_isoparametric:
        return "%s ? %s : %s" % (flag, affine_expr, iso_expr)
    return affine_expr if has_affine else iso_expr


def _coupled_dispatch_call(stem, operation, dim, geometry, arguments):
    """One coupled dispatch call, spelled the way the bound target spells it.

    Two target facts apply to every such call and both were missing here: the
    name carries the target's prefix, and the argument list carries whatever
    the target appends after the outputs.  Written out as
    `"%s_gradient_%dd_a_msoa(%s)"`, a call named nothing at all under a device
    target -- and once the case around it stopped being dropped, it was also
    one argument short of the stream.  Fourteen sites in this builder needed
    the same two calls, which is thirteen chances to apply one and forget the
    other.
    """
    name = "%s_%s_%dd_%s_msoa" % (stem, operation, dim, geometry)
    return "%s(%s)" % (_entry_point_name(name), _with_stream(arguments))


def _publishes_either_geometry(kernel_sources, stem, operation):
    """Whether a form publishes at least one geometry variant."""
    return _c_abi_function_defined(
        kernel_sources, "%s_%s_a_msoa" % (stem, operation)
    ) or _c_abi_function_defined(
        kernel_sources, "%s_%s_i_msoa" % (stem, operation)
    )


def _coupled_energy_field_args(dependencies, block_size, current=None, direction=None):
    args = []
    if current is not None and getattr(dependencies, "current", False):
        args.extend((str(block_size), current))
    if direction is not None and getattr(dependencies, "direction", False):
        args.extend((str(block_size), direction))
    return tuple(args)


def _metadata_parameter_args(parameters, parameter_index):
    parameters = _dependency_parameters(parameters)
    names = set()
    for parameter in parameters or ():
        name = str(parameter)
        if name in parameter_index:
            names.add(name)
    return "".join(
        ", storage[%d]" % parameter_index[name]
        for name in sorted(names, key=lambda value: parameter_index[value])
    )


def _dependency_parameter_args(parameters, parameter_index):
    parameters = _dependency_parameters(parameters)
    names = []
    for parameter in parameters or ():
        name = str(parameter)
        if name in parameter_index and name not in names:
            names.append(name)
    return "".join(", storage[%d]" % parameter_index[name] for name in names)


def _dependency_storage_args(parameters, parameter_index):
    parameters = _dependency_parameters(parameters)
    names = []
    for parameter in parameters or ():
        name = str(parameter)
        if name in parameter_index and name not in names:
            names.append(name)
    return tuple("storage[%d]" % parameter_index[name] for name in names)


def _dependency_parameters(dependencies):
    return tuple(getattr(dependencies, "parameters", dependencies or ()))


def _relaxation_declarations_by_dim(material, elements):
    """{dim: (RelaxationDeclaration, ...)} for the dimensions that relax."""
    ret = {}
    for dim, system in _systems_by_dim(material, elements).items():
        declarations = tuple(
            declaration
            for equation in system.equations
            if equation.is_energy
            for declaration in equation.relaxations
        )
        if declarations:
            ret[dim] = declarations
    return ret


def _relaxation_outputs_by_dim(material, elements):
    """{dim: ((name, components), ...)}, the energy's integration-point outputs."""
    return {
        dim: tuple(
            output
            for equation in system.equations
            if equation.is_energy
            for output in equation.quadrature_outputs
        )
        for dim, system in _systems_by_dim(material, elements).items()
    }


def _relaxation_fragments(
    material, elements, relaxation, quadrature_points, kernel_sources, form_collections,
    n_field_components_by_dim,
):
    """The C++ a relaxing material's operator adds, keyed by template slot.

    Empty strings for a material that does not relax, so the template is one
    text for both and nothing in it asks which it is.
    """
    slots = (
        "relaxation_include",
        "relaxation_helpers",
        "relaxation_field",
        "relaxation_setup",
        "relaxation_methods",
        "relaxation_yaml_top",
        "relaxation_yaml_block",
    )
    if not relaxation:
        return {slot: "" for slot in slots}

    op = _op_class_name(material)
    declaration_cases = "".join(
        "        case %d:\n          return {%s};\n"
        % (
            dim,
            ", ".join(
                '{"%s", "%s", "%s", %d}'
                % (declaration.group, declaration.history, declaration.stress, declaration.n_components)
                for declaration in declarations
            ),
        )
        for dim, declarations in sorted(relaxation.items())
    )
    point_cases = "".join(
        "        case smesh::%s:\n          return %d;\n" % (element, n_qp)
        for element, n_qp in _relaxation_point_counts(elements, quadrature_points)
    )
    helpers = """
    //! The relaxation groups the material declares, per spatial dimension.
    std::vector<RelaxationGroupDeclaration> relaxation_declarations(const int dim) {
      switch (dim) {
%(declaration_cases)s        default:
          break;
      }
      SFEM_ERROR("%(op)s declares no relaxation groups in dimension %%d\\n", dim);
      return {};
    }

    //! The points of the rule an element's kernels integrate with, which is
    //! where its history lives.  Every kernel of an element reads one rule, so
    //! the history the energy kernels read is the one the output kernel wrote.
    int quadrature_points(const smesh::ElemType element_type) {
      switch (element_type) {
%(point_cases)s        default:
          break;
      }
      SFEM_ERROR("%(op)s has no integration-point history for this element type\\n");
      return 0;
    }
""" % {"declaration_cases": declaration_cases, "point_cases": point_cases, "op": op}
    setup = """    impl_->relaxation = std::make_shared<RelaxationGroups>(
        relaxation_declarations(impl_->space->mesh()->spatial_dimension()),
        impl_->space->n_dofs(),
        %(execution_space)s);
    for (auto &entry : impl_->domains->domains()) {
      const int n_micro = impl_->domains->n_micro_elements(entry.second);
      impl_->relaxation->add_block(entry.second.block->name(),
                                   entry.second.block->n_elements(),
                                   quadrature_points(n_micro > 1 ? smesh::HEX8 : entry.second.element_type),
                                   n_micro);
    }
    impl_->relaxation->set_stress_evaluation(
        [this](const real_t *const state, const int slot) { return quadrature_output(state, slot); });
"""
    methods = """
  // Null until `initialize`, which every factory route calls; an operator
  // driven without it gets a message instead of a crash.
  RelaxationGroups &%(op)s::relaxation_groups() {
    if (!impl_->relaxation) {
      SFEM_ERROR("%(op)s: call initialize() before using the relaxation\\n");
    }
%(stream_binding)s    return *impl_->relaxation;
  }

  // The relaxed stresses are evaluated by the relaxation, from the displacements
  // the caller holds, through `quadrature_output` (set at `initialize`): with no
  // spectrum anywhere not at all.
  void %(op)s::begin_step(const real_t t, const real_t dt, const real_t *const x_n) {
    SFEM_TRACE_SCOPE("%(op)s::begin_step");
    relaxation_groups().begin_step(t, dt, x_n);
  }

  void %(op)s::advance(const real_t *const x_n, const real_t *const x) {
    SFEM_TRACE_SCOPE("%(op)s::advance");
    relaxation_groups().advance(x_n, x);
  }

  void %(op)s::reset_history(const real_t *const x) {
    SFEM_TRACE_SCOPE("%(op)s::reset_history");
    relaxation_groups().reset(x);
  }

  int %(op)s::quadrature_output(const real_t *const x, const int slot) {
    SFEM_TRACE_SCOPE("%(op)s::quadrature_output");
    auto mesh = impl_->space->mesh();
    auto points = element_points(mesh);
    return impl_->domains->iterate([&](const OpDomain &domain) {
      const geom_t *const *adjugate = nullptr;
      const geom_t *determinant = nullptr;
      if (%(affine_condition)s) {
        auto cache = std::static_pointer_cast<AffineGeometryCache>(domain.user_data);
        if (!cache || !cache->jacobian_soa) {
          SFEM_ERROR("%(op)s affine quadrature output requires cached geometry\\n");
          return SFEM_FAILURE;
        }
        adjugate = reinterpret_cast<const geom_t *const *>(
            cache->jacobian_soa->adjugate_components());
        determinant = reinterpret_cast<const geom_t *>(
            cache->jacobian_soa->jacobian_determinant()->data());
      }
%(dispatch_body)s
    });
  }
""" % {
        "op": op,
        # The device loops of the relaxation run on the operator's stream, where
        # the stresses they read are written; re-read on every use, because the
        # caller may set the stream at any time.
        "stream_binding": "".join(
            "    impl_->relaxation->set_stream(%s);\n" % argument
            for argument in current_target().op_stream_arguments()
        ),
        # The output and the gradient read the same rule, so they take the same
        # geometry route.
        "affine_condition": _affine_preamble_condition(
            kernel_sources, material.name, ("gradient",), "gradient_uses_affine"
        ),
        "dispatch_body": _hyperelastic_quadrature_output_dispatch_body(
            material,
            elements,
            kernel_sources,
            form_collections,
            n_field_components_by_dim,
            indent="      ",
        ),
    }
    return {
        "relaxation_include": '#include "sfem_RelaxationGroups.hpp"\n',
        "relaxation_helpers": helpers,
        "relaxation_field": "    std::shared_ptr<RelaxationGroups> relaxation;\n",
        "relaxation_setup": setup % {"execution_space": current_target().execution_space()},
        "relaxation_methods": methods,
        "relaxation_yaml_top": '    ret->impl_->relaxation->configure_from_yaml("", node);\n',
        "relaxation_yaml_block": '        ret->impl_->relaxation->configure_from_yaml(yaml_read_string(block["name"]), block);\n',
    }


def _point_fields_by_dim(form_collections, relaxation):
    """{dim: ((name, n_components), ...)}: the integration-point fields the caller sets.

    Every field an energy's forms read that is not a relaxation group's history.
    A field spelled like a history that no group declares is refused: the
    wrapper would route it to a relaxation that does not hold it.
    """
    histories = {
        declaration.history
        for declarations in relaxation.values()
        for declaration in declarations
    }
    ret = {}
    for dim, collection in sorted(form_collections.items()):
        extents = {}
        for order in (_form_order_zero(), _form_order_one(), _form_order_two()):
            dependencies = collection.form_metadata(order).dependencies
            for stream in quadrature_read_streams(dependencies):
                extents[stream.name] = max(extents.get(stream.name, 0), stream.n_components)
        fields = []
        for name in sorted(extents):
            if is_relaxation_history(name):
                if name not in histories:
                    raise ValueError(
                        "integration-point field '%s' is spelled like a relaxation "
                        "history but no relaxation group declares it; rename it" % name
                    )
                continue
            fields.append((name, extents[name]))
        if fields:
            ret[dim] = tuple(fields)
    return ret


def _merge_fragments(first, second):
    """Two sets of template fragments, slot by slot, the first's text first."""
    return {slot: first.get(slot, "") + second.get(slot, "") for slot in sorted(set(first) | set(second))}


def _point_field_fragments(material, elements, point_fields, quadrature_points):
    """The C++ an operator with caller-set integration-point fields adds.

    Keyed by the relaxation's template slots, so the template is unchanged:
    the storage beside the relaxation's, allocated where the relaxation's is,
    and the `PointFields` accessor beside its methods.
    """
    if not point_fields:
        return {}
    op = _op_class_name(material)
    declaration_cases = "".join(
        "        case %d:\n          return {%s};\n"
        % (dim, ", ".join('{"%s", %d}' % (name, n_components) for name, n_components in fields))
        for dim, fields in sorted(point_fields.items())
    )
    point_cases = "".join(
        "        case smesh::%s:\n          return %d;\n" % (element, n_qp)
        for element, n_qp in _relaxation_point_counts(elements, quadrature_points)
    )
    helpers = """
    //! The integration-point fields the caller sets, per spatial dimension:
    //! (name, components).
    std::vector<std::pair<std::string, int>> point_field_declarations(const int dim) {
      switch (dim) {
%(declaration_cases)s        default:
          break;
      }
      return {};
    }

    //! The points of the rule an element's kernels integrate with, where the
    //! caller-set fields live.
    int point_field_points(const smesh::ElemType element_type) {
      switch (element_type) {
%(point_cases)s        default:
          break;
      }
      SFEM_ERROR("%(op)s has no integration-point fields for this element type\\n");
      return 0;
    }
""" % {"declaration_cases": declaration_cases, "point_cases": point_cases, "op": op}
    field = """    struct PointField {
      SharedBuffer<real_t> data;
      int n_components{0};
      int n_qp{0};
      ptrdiff_t n_elements{0};
      int n_micro{1};  //!< The micro elements the block is walked as, the values of one after those of the other
    };
    //! The caller-set integration-point fields, by block and then by name.
    std::map<std::string, std::map<std::string, PointField>> point_fields;
    const real_t *point_field_data(const OpDomain &domain, const std::string &name) const {
      const PointField &f = point_fields.at(domain.block->name()).at(name);
      const ptrdiff_t micro = domain.micro_element > 0 ? domain.micro_element : 0;
      return f.data->data() + micro * f.n_components * f.n_qp * f.n_elements;
    }
"""
    setup = """    impl_->point_fields.clear();
    for (auto &entry : impl_->domains->domains()) {
      const int n_micro = impl_->domains->n_micro_elements(entry.second);
      const int n_qp = point_field_points(n_micro > 1 ? smesh::HEX8 : entry.second.element_type);
      const ptrdiff_t n_elements = entry.second.block->n_elements();
      auto &fields = impl_->point_fields[entry.second.block->name()];
      for (const auto &declaration : point_field_declarations(impl_->space->mesh()->spatial_dimension())) {
        auto &f = fields[declaration.first];
        f.n_components = declaration.second;
        f.n_qp = n_qp;
        f.n_elements = n_elements;
        f.n_micro = n_micro;
        f.data = create_buffer<real_t>(static_cast<ptrdiff_t>(n_micro) * declaration.second * n_qp * n_elements,
                                       %(execution_space)s);
      }
    }
""" % {"execution_space": current_target().execution_space()}
    methods = """
  int %(op)s::point_field(const std::string &name, const std::string &block, PointFields::View &out) {
    auto it = impl_->point_fields.end();
    if (block.empty()) {
      if (impl_->point_fields.size() != 1) {
        SFEM_ERROR("%(op)s::point_field: name the block, the operator has %%d\\n",
                   (int)impl_->point_fields.size());
        return SFEM_FAILURE;
      }
      it = impl_->point_fields.begin();
    } else {
      it = impl_->point_fields.find(block);
    }
    if (it == impl_->point_fields.end()) return SFEM_FAILURE;
    auto field = it->second.find(name);
    if (field == it->second.end()) return SFEM_FAILURE;
    out.data = field->second.data->data();
    out.n_components = field->second.n_components;
    out.n_qp = field->second.n_qp;
    out.n_elements = field->second.n_elements;
    out.n_micro_elements = field->second.n_micro;
    return SFEM_SUCCESS;
  }
""" % {"op": op}
    return {
        "relaxation_include": "#include <map>\n",
        "relaxation_helpers": helpers,
        "relaxation_field": field,
        "relaxation_setup": setup,
        "relaxation_methods": methods,
    }


def _relaxation_point_counts(elements, quadrature_points):
    """(element, points) for every element whose kernels read history.

    The history is stored at one rule's points, so an element whose affine and
    isoparametric kernels integrate with different rules cannot carry it: the
    two would read different points.  That is refused here, at generation,
    rather than discovered as a wrong answer.
    """
    if not quadrature_points:
        raise ValueError("a relaxing material's operator needs the integration-point count per element")
    counts = []
    for element in elements:
        name = _element_name(element)
        rules = tuple(sorted(set(quadrature_points.get(name, ()))))
        if len(rules) != 1:
            raise ValueError(
                "element %s integrates with %s points depending on the geometry route; "
                "integration-point history needs one rule -- pin it with a quadrature setting"
                % (name, " and ".join(str(n) for n in rules) or "an unknown number of")
            )
        counts.append((name, rules[0]))
    return tuple(counts)


def _hyperelastic_quadrature_output_dispatch_body(
    material, elements, kernel_sources, form_collections, n_field_components_by_dim, indent
):
    """The call that writes a relaxing material's outputs into the scratch."""
    outputs_by_dim = _relaxation_outputs_by_dim(material, elements)
    lines = ["%sconst int dim = mesh->spatial_dimension();" % indent]
    for dim in sorted(outputs_by_dim):
        outputs = outputs_by_dim[dim]
        dependencies = quadrature_output_dependencies(outputs, form_collections[dim].variables)
        components = _components((n_field_components_by_dim or {}).get(dim, dim))
        current_args = [str(arg) for arg in _energy_field_args(dependencies, components, current="x")]
        write_args = [
            'impl_->relaxation->stress_scratch(domain.block->name(), "%s", slot, domain.micro_element)' % name
            for name, _ in outputs
        ]
        affine = "%s_quadrature_output_%dd_a_msoa" % (material.name, dim)
        isop = "%s_quadrature_output_%dd_i_msoa" % (material.name, dim)
        lines.append("%sif (dim == %d) {" % (indent, dim))
        if _c_abi_function_exists(kernel_sources, affine, public_only=True):
            lines.append("%s  if (adjugate) {" % indent)
            lines.append(
                "%s    return %s(%s);"
                % (
                    indent,
                    _entry_point_name(affine),
                    _with_stream(
                        ", ".join(
                            [
                                "domain.element_type",
                                "real_type",
                                "domain.block->n_elements()",
                                "mesh->n_nodes()",
                                "element_connectivity(domain)",
                                *_affine_geometry_call_args(kernel_sources, affine, dim),
                                *_c_abi_ordered_domain_parameter_args(kernel_sources, affine, dependencies),
                                *write_args,
                                *current_args,
                            ]
                        )
                    ),
                )
            )
            lines.append("%s  }" % indent)
        lines.append(
            "%s  return %s(%s);"
            % (
                indent,
                _entry_point_name(isop),
                _with_stream(
                    ", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "domain.block->n_elements()",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            "points",
                            *_c_abi_ordered_domain_parameter_args(kernel_sources, isop, dependencies),
                            *write_args,
                            *current_args,
                        ]
                    )
                ),
            )
        )
        lines.append("%s}" % indent)
    lines.extend(
        [
            '%sSFEM_ERROR("%s quadrature output does not support spatial dimension %%d\\n", dim);'
            % (indent, material.name),
            "%sreturn SFEM_FAILURE;" % indent,
        ]
    )
    return "\n".join(lines)


def _domain_parameter_value(parameter):
    """Where a kernel's scalar argument comes from, per domain.

    A material constant from the block's parameters, except a relaxation
    group's step weight, which belongs to the step and is the relaxation
    object's -- the same arrangement as a rate's shift and its `TimeScheme`.
    """
    parameter = str(parameter)
    if is_relaxation_gamma(parameter):
        return 'impl_->relaxation->gamma(domain.block->name(), "%s")' % relaxation_group_of_gamma(parameter)
    return 'domain.parameters->require_real_value("%s")' % parameter


def _quadrature_stream_source(name):
    """Where the operator finds the integration-point field `name` for a domain.

    A relaxation group's frozen history is the relaxation's; any other field is
    one the caller sets (`PointFields`), held by the operator per block.
    """
    if is_relaxation_history(name):
        return 'impl_->relaxation->history(domain.block->name(), "%s", domain.micro_element)' % name
    return 'impl_->point_field_data(domain, "%s")' % name


def _domain_quadrature_stream_args(dependencies):
    """The integration-point fields a kernel reads, after its parameters.

    In the order the kernels declare them (`plans.quadrature_fields`).
    """
    return tuple(
        _quadrature_stream_source(stream.name)
        for stream in quadrature_read_streams(dependencies)
    )


def _dependency_domain_parameter_args(dependencies):
    return tuple(
        _domain_parameter_value(parameter)
        for parameter in _dependency_parameters(getattr(dependencies, "parameters", ()))
    ) + _domain_quadrature_stream_args(dependencies)


def _compatible_element_for_field(element, field):
    if hasattr(element, "element_for_field"):
        return element.element_for_field(
            getattr(field, "family", "") or getattr(field, "name", "")
        )
    return _element_name(element)


def _nonempty(*values):
    return tuple(str(value) for value in values if str(value))


def _boundary_residual_parameter_names(collection, available_parameters):
    dependencies = collection.form_metadata(_form_order_one()).dependencies
    used = {
        str(symbol)
        for symbol in dependencies.parameters
        if str(symbol) in available_parameters
    }
    return tuple(
        str(symbol)
        for symbol in collection.parameters
        if str(symbol) in used
    )


def _form_order_zero():
    from codegen.framework.forms.forms import FormOrder

    return FormOrder.ZERO


def _form_order_one():
    from codegen.framework.forms.forms import FormOrder

    return FormOrder.ONE


def _form_order_two():
    from codegen.framework.forms.forms import FormOrder

    return FormOrder.TWO


#: Where one parameter's value comes from, keyed on whether it is a rate's
#: shift.  The indexed twin of `_COUPLED_PARAMETER_SOURCE`.
_RESIDUAL_PARAMETER_SOURCE = {
    False: lambda name: (
        '          values[index++] = parameters.require_real_value("%s");' % name
    ),
    True: lambda name: (
        "          values[index++] = time_scheme ? time_scheme->shift()\n"
        '                                        : parameters.require_real_value("%s");'
        % name
    ),
}


def _residual_parameter_array_lines(parameter_names_by_dim):
    lines = ["      switch (dim) {"]
    for dim in sorted(parameter_names_by_dim):
        lines.append("        case %d:" % dim)
        for name in parameter_names_by_dim[dim]:
            # A rate's shift comes from the scheme when one is attached, and
            # from the parameters otherwise, so a material carrying a rate
            # stays usable without a scheme.  Same rule as the coupled path's
            # `_COUPLED_PARAMETER_SOURCE`, spelled for the indexed form this
            # switch uses.
            lines.append(
                _RESIDUAL_PARAMETER_SOURCE[is_time_rate_shift(name)](name)
            )
        lines.append("          break;")
    lines.extend(
        [
            "        default:",
            '          SFEM_ERROR("unsupported spatial dimension %d for generated residual parameters\\n", dim);',
            "          break;",
            "      }",
        ]
    )
    return "\n".join(lines)


def _residual_block_size_lines(block_size_by_dim):
    lines = ["      switch (dim) {"]
    for dim in sorted(block_size_by_dim):
        lines.append("        case %d: return %d;" % (dim, block_size_by_dim[dim]))
    lines.extend(
        [
            "        default:",
            '          SFEM_ERROR("unsupported spatial dimension %d for generated block size\\n", dim);',
            "          return 0;",
            "      }",
        ]
    )
    return "\n".join(lines)


def _residual_soa_view_declarations(fields, base, suffix, scalar_type):
    lines = []
    offset = 0
    for field in fields:
        components = int(field.components)
        name = _safe_identifier("%s_%s" % (field.name, suffix))
        if components == 1:
            lines.append(
                kernel_local(
                    name,
                    "%s + %d" % (base, offset),
                    "%s *const RSTR" % scalar_type,
                    indent="          ",
                )
            )
        else:
            entries = ", ".join("%s + %d" % (base, offset + component) for component in range(components))
            lines.append(
                kernel_local(
                    name,
                    "{%s}" % entries,
                    "%s *const RSTR" % scalar_type,
                    indent="          ",
                    declarator="%s[%d]" % (name, components),
                )
            )
        offset += components
    return lines


def _uses_mixed_field_arrays(elements):
    """Whether this operator's mesh kernels group a vector field into one array.

    A mixed-order (Taylor-Hood) element context selects the mixed emitter, and
    that emitter keeps a vector field whole: its components live on one space,
    ``MixedFieldLayout`` groups them, and the kernel declares a single
    array-of-pointer parameter, ``const real_t *const u_data[3]``.  Every other
    context goes through the single-space model, where
    ``plans.residual_model._component_field_names`` splits the same field into
    ``u0, u1, u2`` and the kernel takes one pointer each.

    So the convention follows the element, not the field and not the material,
    and ``pipeline.driver._integration_case_for_material_element`` says so
    outright: ``is_mixed_order`` on the element is what returns
    ``"isoparametric_mixed"``.  Asking the element is therefore reading the
    decision rather than reconstructing it -- the wrapper used to answer this
    by scanning the emitted C++ for an array extent, which worked but left L7
    parsing L6's output to learn something L2 had already settled.

    Non-mixed generations pass plain element-name strings, which carry no such
    attribute and are correctly reported as not mixed.
    """
    return any(getattr(element, "is_mixed_order", False) for element in elements)


def _residual_soa_field_argument_names(fields, suffix, mixed_order=False):
    """The field arguments a residual-path mesh kernel is called with.

    One argument per field when the mixed emitter produced the kernel, because
    it declares the field as one array; one per component otherwise, because
    the single-space model split the field before the kernel ever saw it.  The
    setup lines build the array either way, so only the spelling differs.
    """
    names = []
    for field in fields:
        components = int(field.components)
        name = _safe_identifier("%s_%s" % (field.name, suffix))
        if components == 1 or mixed_order:
            if mixed_order and components > 1:
                # The kernel takes `const void *const u_data[3]` now, and the
                # local built above is `const real_t *const u_data[3]`.  A
                # pointer converts to `void *` on its own; an array of them
                # does not, so the element type has to be said explicitly.
                names.append(
                    "(%svoid *const *)%s"
                    % ("" if suffix == "out" else "const ", name)
                )
            else:
                names.append(name)
        else:
            names.extend("%s[%d]" % (name, component) for component in range(components))
    return tuple(names)


def _boundary_soa_component_argument_names(fields, suffix):
    names = []
    for field in fields:
        components = int(field.components)
        name = _safe_identifier("%s_%s" % (field.name, suffix))
        if components == 1:
            names.append(name)
        else:
            names.extend("%s[%d]" % (name, component) for component in range(components))
    return tuple(names)


def _residual_soa_case(element, function, arguments, field_stride, setup_lines):
    return """                case smesh::%(element)s: {
          static constexpr ptrdiff_t FIELD_STRIDE = %(field_stride)d;
%(setup)s
          return %(function)s(%(arguments)s);
        }""" % {
        "element": _mesh_element_name(element),
        "function": function,
        "arguments": arguments,
        "field_stride": field_stride,
        "setup": "\n".join(setup_lines),
    }


def _boundary_residual_soa_case(element, function, arguments, field_stride, setup_lines):
    return """                    case smesh::%(element)s: {
            static constexpr ptrdiff_t FIELD_STRIDE = %(field_stride)d;
%(setup)s
            status |= %(function)s(%(arguments)s);
            break;
          }""" % {
        "element": _mesh_element_name(element),
        "function": _entry_point_name(function),
        "arguments": _with_stream(arguments),
        "field_stride": field_stride,
        "setup": "\n".join(setup_lines),
    }


def _residual_dual_soa_case(
        element,
        flag,
        affine_function,
        affine_arguments,
        isoparametric_function,
        isoparametric_arguments,
        field_stride,
        setup_lines,
        affine_unit_function=None,
        affine_unit_arguments=None,
        affine_unit_condition=None):
    if affine_unit_function:
        body = """                    if (impl_->%(flag)s) {
            if (%(affine_unit_condition)s) {
              return %(affine_unit_function)s(%(affine_unit_arguments)s);
            }
            return %(affine_function)s(%(affine_arguments)s);
          }
          return %(isoparametric_function)s(%(isoparametric_arguments)s);""" % {
            "flag": flag,
            "affine_unit_condition": affine_unit_condition,
            "affine_unit_function": affine_unit_function,
            "affine_unit_arguments": affine_unit_arguments,
            "affine_function": affine_function,
            "affine_arguments": affine_arguments,
            "isoparametric_function": isoparametric_function,
            "isoparametric_arguments": isoparametric_arguments,
        }
    else:
        body = """          return impl_->%(flag)s ? %(affine_function)s(%(affine_arguments)s) : %(isoparametric_function)s(%(isoparametric_arguments)s);""" % {
            "flag": flag,
            "affine_function": affine_function,
            "affine_arguments": affine_arguments,
            "isoparametric_function": isoparametric_function,
            "isoparametric_arguments": isoparametric_arguments,
        }
    return """                case smesh::%(element)s: {
          static constexpr ptrdiff_t FIELD_STRIDE = %(field_stride)d;
%(setup)s
%(body)s
        }""" % {
        "element": _mesh_element_name(element),
        "field_stride": field_stride,
        "setup": "\n".join(setup_lines),
        "body": body,
    }


def _safe_identifier(name):
    return re.sub(r"[^0-9A-Za-z_]", "_", str(name))


def _element_api_sources(material, elements, kernel_sources):
    element_headers = _element_api_headers(material, elements, kernel_sources)
    if not element_headers:
        return {}
    header_path = _op_path("sfem_%s_element_api.hpp" % _op_file_stem(material))
    return {header_path: _element_api_dispatch_header(material, element_headers)}


def _element_api_headers(material, elements, kernel_sources):
    entries = []
    for element in elements:
        dim = _element_dim(element)
        label = _element_name(element).lower()
        suffix = "/%s" % current_target().header_name(
            "%s_%s_element" % (material.name, label)
        )
        for path in sorted(kernel_sources):
            if path.endswith(suffix):
                entries.append(
                    {
                        "element": element,
                        "dim": dim,
                        "label": label,
                        "header": path,
                        "source": kernel_sources[path],
                    }
                )
                break
    return tuple(entries)


def _element_api_dispatch_header(material, entries):
    lines = [
        "#pragma once",
        "",
        "#include <cstddef>",
        "",
    ]
    for header in sorted({entry["header"] for entry in entries}):
        lines.append('#include "%s"' % generated_include(header))
    lines.extend(["", "namespace sfem {", "namespace codegen {", ""])

    for operation in ("energy", "gradient", "hessian"):
        for suffix in ("", "coords", "geometry"):
            for dim in sorted({entry["dim"] for entry in entries}):
                group = tuple(
                    entry for entry in entries
                    if entry["dim"] == dim
                    and _element_api_function_params(
                        entry["source"],
                        _element_api_function_name(material.name, entry["label"], operation, suffix),
                    )
                )
                if not group:
                    continue
                function_name = "%s_%s_%dd_%s" % (
                    material.name,
                    operation,
                    dim,
                    abi_local_level("%s_" % suffix if suffix else ""),
                )
                first_element_function = _element_api_function_name(
                    material.name,
                    group[0]["label"],
                    operation,
                    suffix,
                )
                params = _element_api_function_params(group[0]["source"], first_element_function)
                lines.extend(_element_api_dispatch_function_lines(function_name, operation, suffix, group, params, material.name))
                lines.append("")

    lines.extend(["} // namespace codegen", "} // namespace sfem", ""])
    return "\n".join(lines)


def _element_api_function_name(material_name, label, operation, suffix):
    suffix_part = "_%s" % suffix if suffix else ""
    return "%s_%s_%s_%s" % (
        material_name,
        label,
        operation,
        abi_local_level("%s_" % suffix_part.lstrip("_") if suffix_part else ""),
    )


def _element_api_function_params(source, function_name):
    marker = "static SFEM_INLINE int %s(" % function_name
    start = source.find(marker)
    if start < 0:
        return ()
    start = source.find("\n", start)
    end = source.find("\n) {", start)
    if start < 0 or end < 0:
        return ()
    params = []
    for line in source[start:end].splitlines():
        param = line.strip()
        if not param:
            continue
        if param.endswith(","):
            param = param[:-1].rstrip()
        params.append(param)
    return tuple(params)


def _element_api_dispatch_function_lines(function_name, operation, suffix, entries, params, material_name):
    lines = [
        # No default: the vector width is the caller's choice.
        "template <typename s_t, int VS, typename elem_type_t>",
        "static SFEM_INLINE int %s(" % function_name,
        "    const elem_type_t element_type%s" % ("," if params else ""),
    ]
    lines.extend(parameter_list_lines(params))
    arg_names = ", ".join(_element_api_param_name(param) for param in params)
    lines.extend(
        [
            ") {",
            "  switch ((int)element_type) {",
        ]
    )
    for entry in entries:
        element_function = _element_api_function_name(
            material_name,
            entry["label"],
            operation,
            suffix,
        )
        if not _element_api_function_params(entry["source"], element_function):
            continue
        lines.extend(
            [
                "    case %d:" % _smesh_elem_type_value(_mesh_element_name(entry["element"])),
                "      return %s<s_t, VS>(%s);" % (element_function, arg_names),
            ]
        )
    lines.extend(
        [
            "    default:",
            "      return SFEM_FAILURE;",
            "  }",
            "}",
        ]
    )
    return lines


def _element_api_param_name(param):
    return param.replace(",", "").split()[-1]


def _smesh_elem_type_value(name):
    values = {
        "NODE1": 1,
        "EDGE2": 2,
        "EDGE3": 11,
        "TRI3": 3,
        "TRI6": 6,
        "TRI10": 1010,
        "QUAD4": 40,
        "QUAD9": 9,
        "TET4": 4,
        "TET10": 10,
        "TET15": 15,
        "TET20": 20,
        "HEX8": 8,
        "HEX27": 27,
        "WEDGE6": 1006,
        "MACRO": 200,
        "MACRO_TRI3": 203,
        "MACRO_TET4": 204,
        "PROTEUS_HEX8": 100008,
        "PROTEUS_HEX27": 270000,
        "PROTEUS_HEX64": 640000,
        "PROTEUS_HEX125": 1250000,
        "PROTEUS_HEX216": 2160000,
        "PROTEUS_HEX343": 3430000,
        "PROTEUS_HEX512": 5120000,
        "PROTEUS_HEX729": 7290000,
        "PROTEUS_HEX4913": 49130000,
        "PROTEUS_QUAD4": 400000,
        "PROTEUS_QUAD9": 900000,
        "PROTEUS_QUAD16": 1600000,
        "PROTEUS_QUAD25": 2500000,
        "PROTEUS_QUAD36": 3600000,
        "PROTEUS_QUAD49": 4900000,
        "PROTEUS_QUAD64": 6400000,
        "PROTEUS_QUAD81": 8100000,
        "PROTEUS_QUAD289": 28900000,
    }
    try:
        return values[name]
    except KeyError as exc:
        raise ValueError("unsupported generated element API dispatch element %s" % name) from exc


def _declared_dispatch_signatures(groups):
    """The signatures the dispatch sources are about to be written with.

    These entry points are authored here, in L7, by ``_dispatch_function_lines``
    from ``group["params"]`` -- and they are also the entry points the generated
    wrapper calls.  Recovering their shape by parsing the C++ that this same
    function is about to print is a round trip through text for something
    already held as data, and it is where the round trip lost the array extent
    that made Stokes and poro-hyperelasticity uncallable.

    So the declaration is recorded as it is written.  Parsing remains the
    fallback for the kernels the emitters author, which L7 genuinely does not
    see except as text.
    """
    declared = {}
    for group in groups:
        params = ("const smesh::ElemType element_type",) + tuple(group["params"])
        parsed = [_parse_c_parameter(param) for param in params]
        declared[group["name"]] = CSignature(
            name=group["name"],
            parameters=tuple(parameter for parameter in parsed if parameter),
            declaration=None,
        )
    return declared


def _dispatch_sources(material, elements, c_abi_header, kernel_sources):
    declarations = _extract_c_abi_declarations(kernel_sources, public_only=False)
    groups = _dispatch_groups(material, elements, declarations)
    diagnostic_groups = _diagnostic_dispatch_groups(material, elements, declarations)
    if not groups and not diagnostic_groups:
        return {}, {}

    sources = {}
    for kind, grouped in _dispatch_groups_by_source_kind(groups):
        sources[
            _op_path("sfem_%s_%s_dispatch.cpp" % (_op_file_stem(material), kind))
        ] = _dispatch_source(c_abi_header, grouped)
    if diagnostic_groups:
        sources[
            _op_path("sfem_%s_diagnostics_dispatch.cpp" % _op_file_stem(material))
        ] = _diagnostic_dispatch_source(c_abi_header, diagnostic_groups)
    return sources, _declared_dispatch_signatures(groups)


def _dispatch_source(c_abi_header, groups):
    lines = [
        '#include "%s"' % c_abi_header,
        "",
        "#ifndef SFEM_CODEGEN_PUBLIC_C_ABI",
        "#define SFEM_CODEGEN_PUBLIC_C_ABI",
        "#endif",
        "",
        *runtime_type_correspondence_lines(),
    ]
    private_declarations = []
    for group in groups:
        for variant in group["variants"]:
            if "declarations" in variant:
                private_declarations.extend(variant["declarations"])
            else:
                private_declarations.append(variant["declaration"])
    lines.extend(_unique(private_declarations))
    if private_declarations:
        lines.append("")

    for group in groups:
        lines.extend(_dispatch_function_lines(group))

    return "\n".join(lines) + "\n"


def _dispatch_groups_by_source_kind(groups):
    grouped = {kind: [] for kind in _DISPATCH_SOURCE_KIND_ORDER}
    for group in groups:
        kind = _dispatch_source_kind(group["name"])
        if kind not in grouped:
            grouped[kind] = []
        grouped[kind].append(group)

    ordered = []
    for kind in _DISPATCH_SOURCE_KIND_ORDER:
        if grouped[kind]:
            ordered.append((kind, tuple(grouped[kind])))
    for kind in sorted(kind for kind in grouped if kind not in _DISPATCH_SOURCE_KIND_ORDER):
        ordered.append((kind, tuple(grouped[kind])))
    return tuple(ordered)


_DISPATCH_SOURCE_KIND_ORDER = (
    "isoparametric",
    "affine",
    "packed_isoparametric",
    "packed_affine",
)


def _dispatch_source_kind(function_name):
    """Which dispatch translation unit `function_name` belongs in.

    Both halves come from `plans/conventions.py`, and both raise rather than
    guess.  This used to sniff the name for `_packed_` and for a geometry word,
    falling through to `"other"` when it recognised neither -- and a sniff cannot
    tell "this kernel is not packed" from "the token for packed moved and I no
    longer see it".  The second reads as the first, the packed dispatch entry
    points join the plain ones, and two translation units silently become one.
    Every occupant of that slot is now in a table, so an unrecognised one is an
    error at generation time.
    """
    qualifier = abi_qualifier(function_name)
    geometry = abi_geometry(function_name)
    unit = ABI_TRAVERSAL_UNIT.get(qualifier)
    if unit is None:
        # No traversal: a plain kernel.
        return geometry
    return "%s_%s" % (unit, geometry)


def _dispatch_groups(material, elements, declarations):
    element_names = _dispatch_element_names(elements)
    groups = {}
    undispatched = []
    off_mesh = []
    for declaration in declarations:
        name = _c_abi_function_name(declaration)
        if not name or not declaration.startswith('extern "C" int '):
            continue
        mapped = _dispatch_mapping(material.name, name, element_names)
        if not isinstance(mapped, tuple):
            # Declining a name has to be a decision, not an accident.  A local
            # kernel, a diagnostics accessor or a scalar query genuinely has no
            # dimension-generic entry point; a mesh kernel always does, and one
            # that reaches here is a name this layer no longer recognises --
            # which is what a half-finished rename looks like from the inside.
            kind = classify_abi_name(name)
            if kind is None or kind[0] == "mesh":
                if mapped is _DISPATCH_NO_ELEMENT:
                    off_mesh.append(name)
                else:
                    undispatched.append(name)
            continue
        dispatch_name, mesh_element, dim = mapped
        params = _c_abi_parameters(declaration)
        if not params:
            continue
        # A kernel that takes the scalar's width is already runtime typed:
        # there is no `_float` twin to merge with, and the dispatch publishes
        # the enum in that slot rather than the width.
        runtime_typed = params[0] == _KERNEL_WIDTH_PARAMETER
        if runtime_typed:
            params = [_RUNTIME_TYPE_PARAMETER] + list(params[1:])
            # An assembled matrix's values take a width of their own, next.
            if len(params) > 1 and params[1] == _KERNEL_VALUES_WIDTH_PARAMETER:
                params[1] = _VALUES_TYPE_PARAMETER
        key = (dispatch_name, tuple(params))
        groups.setdefault(
            key,
            {
                "name": dispatch_name,
                "params": tuple(params),
                "dim": dim,
                "variants": [],
                "runtime_typed": runtime_typed,
            },
        )["variants"].append(
            {
                "mesh_element": mesh_element,
                "function": _entry_point_name(name),
                "declaration": declaration,
            }
        )

    if undispatched:
        raise ValueError(
            "%s publishes %d mesh kernel(s) whose name this layer no longer "
            "parses: %s"
            % (material.name, len(undispatched), ", ".join(sorted(undispatched)[:8]))
        )
    if off_mesh and not groups:
        # Every mesh kernel was declined for want of a matching element.  One
        # sub-block naming a sub-space element is a known limit; all of them
        # means the element table itself has gone stale, which is the same
        # silent degradation wearing the other reason as a disguise.
        raise ValueError(
            "%s publishes %d mesh kernel(s) and none names an element this op "
            "meshes: %s"
            % (material.name, len(off_mesh), ", ".join(sorted(off_mesh)[:8]))
        )

    ordered = []
    signatures_by_name = {}
    for key in groups:
        signatures_by_name.setdefault(key[0], []).append(key)
    for _, group in sorted(groups.items(), key=lambda item: item[0][0]):
        if len(signatures_by_name[group["name"]]) > 1:
            # Elements of one dimension can want different geometry -- an
            # affine simplex contracts through the symmetric metric where a
            # hexahedron needs the full adjugate -- and that is two ABIs, not
            # one.  They used to collide here and the second was dropped
            # silently, which left the metric elements with no affine entry
            # point at all and a runtime `default:` failure as the only sign.
            # Naming the geometry keeps both.
            group["name"] = _geometry_qualified_dispatch_name(
                group["name"], group["params"]
            )
        group["variants"] = tuple(
            sorted(group["variants"], key=lambda item: item["mesh_element"])
        )
        ordered.append(group)
    return _merge_precision_groups(tuple(ordered))


def _geometry_qualified_dispatch_name(name, params):
    """`name` with the geometry it takes spelled in it.

    Only the metric is qualified; the adjugate keeps the plain name because it
    is the shape every element can be handed.
    """
    if not any("g_met0" in parameter for parameter in params):
        return name
    return abi_with_geometry_qualifier(name)


def _dispatch_mapping(material_name, function_name, element_names):
    prefix = "%s_" % material_name
    if not function_name.startswith(prefix):
        return None
    suffix = function_name[len(prefix) :]
    for element_name, (mesh_element, dim) in sorted(
        element_names.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        element_prefix = "%s_" % element_name
        dispatch_prefix = ""
        if suffix.startswith(element_prefix):
            op_suffix = suffix[len(element_prefix) :]
        else:
            element_marker = "_%s_" % element_name
            marker_index = suffix.find(element_marker)
            if marker_index < 0:
                continue
            dispatch_prefix = suffix[:marker_index]
            op_suffix = suffix[marker_index + len(element_marker) :]
        repeated_prefix = "%s_" % element_name
        if op_suffix.startswith(repeated_prefix):
            op_suffix = op_suffix[len(repeated_prefix) :]
        dispatch_suffix = _insert_dispatch_dimension(op_suffix, dim)
        if dispatch_suffix is None:
            return _DISPATCH_NO_MARKER
        if dispatch_prefix:
            dispatch_suffix = "%s_%s" % (dispatch_prefix, dispatch_suffix)
        return "%s_%s" % (material_name, dispatch_suffix), mesh_element, dim
    return _DISPATCH_NO_ELEMENT


#: Why `_dispatch_mapping` declined, because the two reasons are not the same
#: kind of thing.
#:
#: `_DISPATCH_NO_ELEMENT` -- none of the op's mesh elements appears in the name.
#: A mixed-order material names its sub-block kernels after the *sub-space*
#: element (Taylor-Hood publishes a pressure-pressure block on `tet4` while the
#: op meshes `tet10_tet4`), and a kernel named after a space the op does not mesh
#: cannot be keyed by `smesh::ElemType` at all.  That is a structural limit of
#: dispatching on element type, not a parse that has gone wrong.
#:
#: `_DISPATCH_NO_MARKER` -- the element was found, so the name parsed, but it
#: carries no geometry token to splice a dimension in front of.  Every mesh
#: kernel has one by construction, so this is the grammar having moved
#: underneath this layer, and it is never survivable.
_DISPATCH_NO_ELEMENT = "no-element"
_DISPATCH_NO_MARKER = "no-marker"


def _insert_dispatch_dimension(op_suffix, dim):
    """`op_suffix` with `_<dim>d` spliced in front of its geometry token.

    The markers come from `plans/conventions.py` rather than being spelled here.
    They used to be three literals, and they were the half of the name grammar
    that did not move during a rename -- after which this returned `None` for
    every kernel, `_dispatch_groups` skipped them all, and the wrapper published
    its fallback paths without a word.
    """
    found = None
    for marker in dimension_markers():
        index = op_suffix.find(marker)
        if index < 0:
            continue
        if found is None or index < found[0]:
            found = (index, marker)
    if found is None:
        return None
    return "%s_%dd%s" % (op_suffix[: found[0]], dim, op_suffix[found[0] :])


def _c_abi_parameters(declaration):
    begin = declaration.find("(")
    end = declaration.rfind(")")
    if begin < 0 or end < begin:
        return ()
    body = declaration[begin + 1 : end].strip()
    if not body or body == "void":
        return ()
    return tuple(_split_c_parameters(body))


def _split_c_parameters(body):
    params = []
    current = []
    depth = 0
    for char in body:
        if char == "," and depth == 0:
            params.append("".join(current).strip())
            current = []
            continue
        current.append(char)
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
    if current:
        params.append("".join(current).strip())
    return params


#: Spelled once, next to the code that emits it.
_RUNTIME_TYPE_PARAMETER = "const enum smesh::PrimitiveType real_type"
_RUNTIME_TYPE_ARGUMENT = "real_type"

#: The parameter a generated kernel takes to name its scalar.  A width
#: rather than the enum, because the operator sources include no smesh
#: header and should not start to; `emitters/runtime_typed_abi.py` says
#: why.  `smesh::PrimitiveType` numbers its scalars by width, so the
#: dispatch publishes the enum in this slot and forwards it unchanged.
_KERNEL_WIDTH_PARAMETER = "const int scalar_bytes"
_RESOLVED_RUNTIME_TYPE = "resolved_real_type"

#: The same for an assembled matrix's values, which may be stored narrower
#: than the scalar (`emitters/runtime_typed_abi.py`, VALUES_TYPE_PARAMETER).
#: `SMESH_DEFAULT` stores them as the scalar.
_VALUES_TYPE_PARAMETER = "const enum smesh::PrimitiveType values_type"
_VALUES_TYPE_ARGUMENT = "values_type"
_KERNEL_VALUES_WIDTH_PARAMETER = "const int values_bytes"
_RESOLVED_VALUES_TYPE = "resolved_values_type"


def _runtime_typed_parameter(param):
    """One parameter, as the merged entry point declares it.

    A pointer whose element type is the scalar being dispatched crosses as
    ``void *``; a plain scalar crosses as ``real_t``.  Both are SFEM's own
    choices -- ``cu_tet4_laplacian_apply`` takes ``const void *const x``, and
    ``cu_linear_elasticity_apply`` takes ``const real_t mu`` rather than
    putting the material parameter on the runtime axis.
    """
    if "*" in param:
        return re.sub(r"\b(double|float)\b", "void", param, count=1)
    return re.sub(r"\b(double|float)\b", "real_t", param, count=1)


def _runtime_typed_argument(param, scalar_type):
    """The same parameter, cast back to a concrete type at the call.

    Two shapes reach here.  A plain buffer is one pointer and casts to one.  A
    mixed-order field is an array of pointers -- ``const real_t *const
    u_data[3]``, because its components live on different spaces -- and decays
    to a pointer-to-pointer, so it casts to ``const float *const *`` rather
    than to ``const float *``.
    """
    name = _c_parameter_name(param)
    if "*" not in param:
        return name
    const = "const " if param.lstrip().startswith("const ") else ""
    if re.search(r"\[\s*\d+\s*\]\s*$", param):
        return "(%s%s *const *)%s" % (const, scalar_type, name)
    return "(%s%s *)%s" % (const, scalar_type, name)


def _merged_pair_dispatch_function_lines(group):
    """One entry point where there were two, taking the scalar type as a value.

    This is the shape ``operators/tet4/cuda/tet4_laplacian_cuda.cu`` uses: the
    buffers cross as ``void *`` and a ``smesh::PrimitiveType`` says what they
    hold, the body switches, casts, and calls the concrete implementation.
    SFEM splits the two switches across two functions -- element type in
    ``cu_laplacian_apply``, scalar type in the leaf -- and they are nested here
    only because this layer emits a single dispatcher.

    ``SMESH_DEFAULT`` is resolved through ``smesh::TypeToEnum<real_t>``, so it
    means what it means in ``GPULaplacian``: the build's own ``real_t``, not a
    fixed width.  It is a caller's default rather than a fallback, so it is
    resolved once, up front, rather than repeated in every element case.
    """
    runtime = set(group["runtime_typed"])
    params = ("const smesh::ElemType element_type",) + tuple(group["params"])
    lines = [
        'SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int %s(' % _entry_point_name(group["name"])
    ]
    lines.extend(parameter_list_lines(params))
    lines.extend(
        [
            ") {",
            "  const enum smesh::PrimitiveType %s =" % _RESOLVED_RUNTIME_TYPE,
            "      (%s == smesh::SMESH_DEFAULT)" % _RUNTIME_TYPE_ARGUMENT,
            "          ? smesh::TypeToEnum<real_t>::value()",
            "          : %s;" % _RUNTIME_TYPE_ARGUMENT,
            "  switch (element_type) {",
        ]
    )
    cases = (("smesh::SMESH_FLOAT64", "double"), ("smesh::SMESH_FLOAT32", "float"))
    for variant in group["variants"]:
        lines.extend(
            [
                "    case smesh::%s: {" % variant["mesh_element"],
                "      switch (%s) {" % _RESOLVED_RUNTIME_TYPE,
            ]
        )
        for enum_value, scalar_type in cases:
            args = [
                _runtime_typed_argument(param, scalar_type)
                if _c_parameter_name(param) in runtime
                else _c_parameter_name(param)
                for param in group["params"]
                if param != _RUNTIME_TYPE_PARAMETER
            ]
            lines.extend(
                [
                    "        case %s:" % enum_value,
                    "          return %s(%s);"
                    % (variant["by_scalar_type"][scalar_type], ", ".join(args)),
                ]
            )
        lines.extend(
            [
                "        default:",
                "          break;",
                "      }",
                "      break;",
                "    }",
            ]
        )
    lines.extend(
        [
            "    default:",
            "      break;",
            "  }",
            '  std::fprintf(stderr,',
            '      "%s does not support element type %%d with real type %%d\\n",'
            % group["name"],
            "      (int)element_type,",
            "      (int)%s);" % _RUNTIME_TYPE_ARGUMENT,
            "  return SFEM_FAILURE;",
            "}",
            "",
        ]
    )
    return lines


def _runtime_typed_dispatch_function_lines(group):
    """One entry point per operation, forwarding the scalar type to the kernel.

    This used to be two nested switches -- element type, then scalar type --
    with a leaf per combination naming one of a `(name, name_float)` pair.  The
    generated kernels now take the scalar's width and select the instantiation
    themselves, so the inner switch and the second symbol are both gone and
    what is left is a switch over the element alone.  Across the shipped tree
    that inner switch appeared 598 times, with 1196 leaves.

    `SMESH_DEFAULT` is still resolved here, through `smesh::TypeToEnum<real_t>`
    -- it is a caller's default rather than a fallback, so it is resolved once,
    up front, and the resolved value is what the kernels are handed.
    """
    if any("by_scalar_type" in variant for variant in group["variants"]):
        # A group merged from a `(name, name_float)` pair -- only the boundary
        # emitter still produces those -- keeps the two-level switch, because
        # its kernels have no way to be told which scalar they were handed.
        return _merged_pair_dispatch_function_lines(group)
    params = ("const smesh::ElemType element_type",) + tuple(group["params"])
    # The kernels take the scalar's width where this signature takes the enum.
    # `smesh::PrimitiveType` numbers its scalars by width, so the resolved
    # value crosses unchanged; `_dispatch_source_prelude` asserts that, in this
    # source, which is the only one that sees both spellings.
    values = _VALUES_TYPE_PARAMETER in group["params"]
    arguments = ["(int)%s" % _RESOLVED_RUNTIME_TYPE] + [
        "(int)%s" % _RESOLVED_VALUES_TYPE
        if param == _VALUES_TYPE_PARAMETER
        else _c_parameter_name(param)
        for param in group["params"][1:]
    ]
    lines = [
        'SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int %s(' % _entry_point_name(group["name"])
    ]
    lines.extend(parameter_list_lines(params))
    lines.extend(
        [
            ") {",
            "  const enum smesh::PrimitiveType %s =" % _RESOLVED_RUNTIME_TYPE,
            "      (%s == smesh::SMESH_DEFAULT)" % _RUNTIME_TYPE_ARGUMENT,
            "          ? smesh::TypeToEnum<real_t>::value()",
            "          : %s;" % _RUNTIME_TYPE_ARGUMENT,
            *(
                [
                    "  const enum smesh::PrimitiveType %s =" % _RESOLVED_VALUES_TYPE,
                    "      (%s == smesh::SMESH_DEFAULT)" % _VALUES_TYPE_ARGUMENT,
                    "          ? %s" % _RESOLVED_RUNTIME_TYPE,
                    "          : %s;" % _VALUES_TYPE_ARGUMENT,
                ]
                if values
                else []
            ),
            "  switch (element_type) {",
        ]
    )
    for variant in group["variants"]:
        lines.extend(
            [
                "    case smesh::%s:" % variant["mesh_element"],
                "      return %s(%s);"
                % (variant["function"], ", ".join(arguments)),
            ]
        )
    lines.extend(
        [
            "    default:",
            "      break;",
            "  }",
            "  return sfem::codegen::unsupported_dispatch(",
            '      "%s", (int)element_type, (int)%s);'
            % (group["name"], _RUNTIME_TYPE_ARGUMENT),
            "}",
            "",
        ]
    )
    return lines

#: The generated kernels take the scalar's width and select their own
#: instantiation, so nothing below publishes a `(name, name_float)` pair any
#: more -- except `emitters/boundary_codegen.py`, which spells its entry points
#: from whole-function templates and has not been converted.  The two functions
#: below merge such a pair into one runtime-typed group, and are reached only by
#: that emitter's output; a group whose kernels are already runtime typed has no
#: twin to find and passes through untouched.
def _merge_precision_pair(base, twin):
    """One runtime-typed group from a ``(double, float)`` pair of groups.

    The two declarations differ in exactly the parameters that carry the scalar
    being dispatched, so diffing them identifies those parameters rather than
    requiring a rule about which ones they ought to be.  Everything that agrees
    -- the geometry, the strides, the connectivity -- is left alone, which is
    what makes this safe: geometry is not on this axis in SFEM either, where
    ``fff`` is cast to a fixed ``cu_jacobian_t``.

    ``real_type`` is inserted immediately before the first pointer it governs,
    the position ``cu_laplacian_apply`` puts ``real_type_xy`` in.

    What the pair differs in may be scalars alone.  The inexact tangent of a
    linear material takes no state -- it is a function of the geometry -- so the
    only parameters that carry the dispatched scalar are the material constants.
    That is still the scalar axis, and requiring a differing *pointer* here left
    such a pair unmerged and its entry point without a ``real_type``, which took
    the choice of arithmetic precision away from the caller.
    """
    base_params, twin_params = list(base["params"]), list(twin["params"])
    if len(base_params) != len(twin_params):
        return None
    typed = [i for i, (a, b) in enumerate(zip(base_params, twin_params)) if a != b]
    if not typed:
        return None
    params = [_runtime_typed_parameter(p) if i in set(typed) else p
              for i, p in enumerate(base_params)]
    # Immediately after ``element_type``, which the emitter prepends.
    #
    # SFEM places this parameter next to the buffers it governs, and its
    # position varies by operator -- mid-list in ``cu_laplacian_apply``, after
    # the material scalars in ``cu_linear_elasticity_apply``.  Generated code
    # cannot afford that latitude: every call site would have to work out where
    # the field-stream group begins, in a signature whose shape depends on the
    # form.  One fixed slot, next to the other "what kind of thing is this"
    # parameter, is emittable identically from both sides.
    params.insert(0, _RUNTIME_TYPE_PARAMETER)

    by_element = {v["mesh_element"]: v for v in twin["variants"]}
    variants = []
    for variant in base["variants"]:
        other = by_element.get(variant["mesh_element"])
        if other is None:
            return None
        variants.append(
            {
                "mesh_element": variant["mesh_element"],
                "by_scalar_type": {
                    "double": variant["function"],
                    "float": other["function"],
                },
                # Both leaves still need forward-declaring in the dispatch
                # source; merging the public symbol does not merge them.
                "declarations": (variant["declaration"], other["declaration"]),
            }
        )
    return {
        "name": base["name"],
        "params": tuple(params),
        "dim": base["dim"],
        "variants": tuple(variants),
        # By name.  The emitter sees the transformed parameters -- `void *`
        # where these were `double *` -- so matching on the original text
        # would never fire, which is exactly the bug the compile gate caught.
        #
        # Every parameter on the scalar axis, pointer or not: this flag is what
        # routes the group to the merged emitter at all, so a pair that differs
        # only in its material constants must set it too or the merge produces a
        # group the plain emitter cannot print.
        "runtime_typed": tuple(
            _c_parameter_name(base_params[i]) for i in typed
        ),
    }


def _merge_precision_groups(groups):
    """Collapse every ``(name, name_float)`` pair into one runtime-typed group.

    Pairs that cannot be merged -- a missing twin, a mismatched parameter list,
    nothing actually differing -- are left exactly as they were rather than
    forced, so an unexpected shape degrades to the old two-symbol form instead
    of producing something that will not compile.
    """
    by_name = {group["name"]: group for group in groups}
    merged, consumed = [], set()
    for group in groups:
        name = group["name"]
        if name in consumed or name.endswith("_float"):
            continue
        twin = by_name.get("%s_float" % name)
        if twin is None:
            merged.append(group)
            continue
        pair = _merge_precision_pair(group, twin)
        if pair is None:
            merged.append(group)
            continue
        consumed.add(twin["name"])
        merged.append(pair)
    return tuple(
        group for group in merged if group["name"] not in consumed
    ) + tuple(
        group for group in groups
        if group["name"].endswith("_float") and group["name"] not in consumed
        and "%s" % group["name"][:-6] not in by_name
    )


def _dispatch_function_lines(group):
    if group.get("runtime_typed"):
        return _runtime_typed_dispatch_function_lines(group)
    params = ("const smesh::ElemType element_type",) + tuple(group["params"])
    arg_names = tuple(_c_parameter_name(param) for param in group["params"])
    lines = [
        'SFEM_CODEGEN_PUBLIC_C_ABI extern "C" int %s(' % _entry_point_name(group["name"]),
    ]
    lines.extend(parameter_list_lines(params))
    lines.extend(
        [
            ") {",
            "  switch (element_type) {",
        ]
    )
    for variant in group["variants"]:
        lines.extend(
            [
                "    case smesh::%s:" % variant["mesh_element"],
                "      return %s(%s);" % (variant["function"], ", ".join(arg_names)),
            ]
        )
    lines.extend(
        [
            "    default:",
            "      return sfem::codegen::unsupported_dispatch(",
            '          "%s", (int)element_type, -1);' % group["name"],
            "  }",
            "}",
            "",
        ]
    )
    return lines


def _c_parameter_name(param):
    cleaned = param.strip()
    cleaned = cleaned.replace(" RSTR", "")
    cleaned = cleaned.replace("RSTR ", "")
    cleaned = cleaned.rstrip()
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?$", cleaned)
    if not match:
        raise ValueError("could not extract C parameter name from '%s'" % param)
    return match.group(1)


def _diagnostic_dispatch_groups(material, elements, declarations):
    element_names = _dispatch_element_names(elements)
    groups = {}
    unmapped = []
    off_mesh = []
    for declaration in declarations:
        name = _c_abi_function_name(declaration)
        if (
            not name
            or diagnostics_tail(name) is None
            or "KernelDiagnostics *" not in declaration
        ):
            continue
        mapped = _diagnostic_dispatch_mapping(material.name, name, element_names)
        if not isinstance(mapped, tuple):
            # Everything past the guard above is a per-element diagnostics
            # accessor, so it either belongs to an element this op does not mesh
            # -- a mixed-order sub-block, the same structural limit the kernel
            # dispatch has -- or it is a parse that has fallen behind the
            # grammar, which is never survivable.
            (off_mesh if mapped is _DISPATCH_NO_ELEMENT else unmapped).append(name)
            continue
        dispatch_name, mesh_element, dim = mapped
        groups.setdefault(
            dispatch_name,
            {
                "name": dispatch_name,
                "dim": dim,
                "variants": [],
            },
        )["variants"].append(
            {
                "mesh_element": mesh_element,
                "function": _entry_point_name(name),
                "declaration": declaration,
            }
        )

    if unmapped:
        raise ValueError(
            "%s publishes %d diagnostics accessor(s) whose name this layer no "
            "longer parses: %s"
            % (material.name, len(unmapped), ", ".join(sorted(unmapped)[:8]))
        )
    if off_mesh and not groups:
        raise ValueError(
            "%s publishes %d diagnostics accessor(s) and none names an element "
            "this op meshes: %s"
            % (material.name, len(off_mesh), ", ".join(sorted(off_mesh)[:8]))
        )

    ordered = []
    for _, group in sorted(groups.items(), key=lambda item: item[0]):
        group["variants"] = tuple(
            sorted(group["variants"], key=lambda item: item["mesh_element"])
        )
        ordered.append(group)
    return tuple(ordered)


def _diagnostic_dispatch_mapping(material_name, function_name, element_names):
    prefix = "%s_" % material_name
    tail = diagnostics_tail(function_name)
    if not function_name.startswith(prefix) or tail is None:
        return None
    suffix = function_name[len(prefix) :]
    for element_name, (mesh_element, dim) in sorted(
        element_names.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        element_prefix = "%s_" % element_name
        dispatch_prefix = ""
        if suffix.startswith(element_prefix):
            op_suffix = suffix[len(element_prefix) :]
        else:
            element_marker = "_%s_" % element_name
            marker_index = suffix.find(element_marker)
            if marker_index < 0:
                continue
            dispatch_prefix = suffix[:marker_index]
            op_suffix = suffix[marker_index + len(element_marker) :]
        repeated_prefix = "%s_" % element_name
        if op_suffix.startswith(repeated_prefix):
            op_suffix = op_suffix[len(repeated_prefix) :]
        marker = tail
        if marker not in op_suffix:
            return _DISPATCH_NO_MARKER
        dispatch_suffix = op_suffix.replace(marker, "_%dd%s" % (dim, marker), 1)
        if dispatch_prefix:
            dispatch_suffix = "%s_%s" % (dispatch_prefix, dispatch_suffix)
        return "%s_%s" % (material_name, dispatch_suffix), mesh_element, dim
    return _DISPATCH_NO_ELEMENT


def _diagnostic_dispatch_source(c_abi_header, groups):
    lines = [
        '#include "%s"' % c_abi_header,
        "#include <cstdio>",
        "",
        "#ifndef SFEM_CODEGEN_PUBLIC_C_ABI",
        "#define SFEM_CODEGEN_PUBLIC_C_ABI",
        "#endif",
        "",
    ]
    private_declarations = []
    for group in groups:
        for variant in group["variants"]:
            if "declarations" in variant:
                private_declarations.extend(variant["declarations"])
            else:
                private_declarations.append(variant["declaration"])
    lines.extend(_unique(private_declarations))
    if private_declarations:
        lines.append("")

    for group in groups:
        lines.extend(_diagnostic_dispatch_function_lines(group))
    return "\n".join(lines) + "\n"


def _diagnostic_dispatch_function_lines(group):
    lines = [
        "SFEM_CODEGEN_PUBLIC_C_ABI extern \"C\" const sfem::codegen::KernelDiagnostics *%s("
        % _entry_point_name(group["name"]),
        "    const smesh::ElemType element_type) {",
        "  switch (element_type) {",
    ]
    for variant in group["variants"]:
        lines.extend(
            [
                "    case smesh::%s:" % variant["mesh_element"],
                "      return %s();" % variant["function"],
            ]
        )
    lines.extend(
        [
            "    default:",
            '      std::fprintf(stderr, "%s does not support element type %%d\\n", (int)element_type);'
            % group["name"],
            "      return nullptr;",
            "  }",
            "}",
            "",
        ]
    )
    return lines


def _unique(values):
    seen = set()
    ret = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ret.append(value)
    return ret


def _c_abi_header(material, kernel_sources):
    declarations = _extract_c_abi_declarations(kernel_sources, public_only=True)
    body = "\n\n".join(declarations)
    if body:
        body += "\n"
    matrix_formats_include = (
        #: Target-independent, so it keeps the host name and the host place.
        '#include "matrix_formats.hpp"\n'
        if "sfem_MatrixAssemblyDiagnostics" in body
        else ""
    )
    return """#pragma once

#include <cstddef>
#include <cstdint>

%(scalar_type_prelude)s

%(scalar_type_fallback)s

%(restrict_prelude)s

#include "%(kernel_diagnostics_include)s"
%(matrix_formats_include)s
%(smesh_include)s

#ifndef SFEM_CODEGEN_PUBLIC_C_ABI
#define SFEM_CODEGEN_PUBLIC_C_ABI
#endif

%(body)s""" % {
        "body": body,
        "restrict_prelude": "\n".join(restrict_prelude()),
        "scalar_type_prelude": "\n".join(sfem_scalar_type_prelude()),
        "scalar_type_fallback": "\n".join(sfem_scalar_type_fallback()),
        "kernel_diagnostics_include": _op_shared_header_include("kernel_diagnostics"),
        "matrix_formats_include": matrix_formats_include,
        "smesh_include": '#include "smesh_mesh.hpp"' if "smesh::ElemType" in body else "",
    }


def _registration_source(material, wrapper_header):
    function = _registration_function(material)
    return """#include "%(header)s"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void %(function)s() {
    OpFactory::register_op("%(registered)s", %(op)s::create);
    OpFactory::register_op("%(registered_ss)s", %(op)s::create);
  }
}  // namespace sfem
""" % {
        "header": os.path.basename(wrapper_header),
        "function": function,
        "op": _op_class_name(material),
        "header_stem": _op_file_stem(material),
        "stream_member": _op_stream_member(),
        "registered": _op_registered_name(material),
        #: `gpu:` first, the way SFEM spells `gpu:em:Laplacian`.
        "registered_ss": "%sss:%s" % (
            current_target().op_registration_prefix(),
            material.op_name,
        ),
    }


def _registration_function(material):
    return "register_%s_generated_op" % _safe_identifier(_op_file_stem(material))


def _op_manifest(
    material,
    kernel_sources,
    wrapper_header,
    wrapper_source,
    registration_source,
    c_abi_header,
    element_api_sources=None,
):
    declarations = _extract_c_abi_declarations(kernel_sources, public_only=True)
    c_abi = [
        {
            "name": _c_abi_function_name(declaration),
            "declaration": declaration,
        }
        for declaration in declarations
    ]
    manifest = {
        "schema": "sfem.generated_op_manifest.v1",
        # Which target wrote this.  The `c_abi` entries pair a *logical* name
        # with the *emitted* declaration -- `plans/conventions` parses material,
        # element and operation out of a name and `cu_` is none of those -- so
        # reading the pair back needs the same target bound that wrote it.
        # Without this a manifest was only self-consistent by luck: read under
        # the ambient default, `cu_laplace_apply_2d_a_msoa` stripped to itself
        # and no longer matched the `laplace_apply_2d_a_msoa` beside it.
        "target": current_target().name,
        "material": material.name,
        "op_name": _op_registered_name(material),
        "wrapper": {
            "header": wrapper_header,
            "source": wrapper_source,
            "c_abi_header": c_abi_header,
        },
        "registration": {
            "source": registration_source,
            "function": "sfem::%s" % _registration_function(material),
            "operator_name": _op_registered_name(material),
        },
        "factory": {
            "class": "sfem::%s" % _op_class_name(material),
            "create": "sfem::%s::create" % _op_class_name(material),
            "create_from_yaml": "sfem::%s::create_from_yaml" % _op_class_name(material),
        },
        "generated_include_paths": _generated_include_paths(kernel_sources),
        "header_api": _header_api_sources(kernel_sources, element_api_sources or {}),
        "matrix_formats": _matrix_format_sources(kernel_sources),
        "runtime_operations": _runtime_operations(c_abi),
        "c_abi": c_abi,
    }
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def _header_api_sources(kernel_sources, element_api_sources):
    headers = []
    for path in sorted(kernel_sources):
        if path.endswith(("_element.hpp", "_element.cuh")):
            headers.append(
                {
                    "kind": "dense_element",
                    "header": path,
                    "layout": "soa_streams",
                    "scope": "element_local",
                    "gather_scatter": "external",
                }
            )
    for path in sorted(element_api_sources):
        if path.endswith("_element_api.hpp"):
            headers.append(
                {
                    "kind": "dense_element_dispatch",
                    "header": path,
                    "layout": "soa_streams",
                    "scope": "element_local",
                    "gather_scatter": "external",
                }
            )
    return tuple(headers)


def _generated_include_paths(kernel_sources):
    paths = set([".", _op_directory()])
    for path in kernel_sources:
        if path.startswith("op/"):
            continue
        if not path.endswith((".hpp", ".cuh", ".cpp", ".cu")):
            continue
        dirname = os.path.dirname(path)
        paths.add(dirname if dirname else ".")
    return tuple(sorted(paths))


def _matrix_format_sources(kernel_sources):
    entries = []
    for path in sorted(kernel_sources):
        if path.endswith("_matrix_format_operator.cpp"):
            entries.append(
                {
                    "source": path,
                    "header": "matrix_formats.hpp",
                }
            )
    return tuple(entries)


#: One parameter of a generated kernel's C entry point.
#:
#: ``extent`` is the array bound for a parameter declared as
#: ``const real_t *const SFEM_RESTRICT u_data[3]`` and ``None`` for a plain
#: pointer or scalar.  It is the fact that decides whether a caller passes the
#: array or its elements, and it used to be discarded: parameter names were
#: recovered as "the last identifier in the declaration", which reads `u_data`
#: out of both forms and cannot tell them apart.  Stokes and
#: poro-hyperelasticity were miscalled for exactly that reason.
CParameter = collections.namedtuple("CParameter", "name extent text")

#: One generated entry point: its name, its parameters in ABI order, and the
#: declaration it was recovered from.
CSignature = collections.namedtuple("CSignature", "name parameters declaration")


def _split_c_parameters(text):
    """Split a parameter list on top-level commas.

    ``(void)`` is C for an empty parameter list, so it splits to nothing.  The
    declaration parser and the call scanner both go through here, which is what
    keeps them agreeing: counting ``void`` as a parameter on one side and not
    the other made every diagnostics accessor look like a call with the wrong
    arity.
    """
    if text.strip() == "void":
        return []
    # Only brackets nest.  Angle brackets must not be counted: a C linkage
    # signature cannot carry a template argument, while the calls scanned
    # through here are full of `packed->n_packs(...)`, whose `>` would open a
    # depth that never closes and make the argument count meaningless.
    parameters, depth, current = [], 0, []
    for char in text:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            parameters.append("".join(current))
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parameters.append(tail)
    return [parameter.strip() for parameter in parameters if parameter.strip()]


def _parse_c_parameter(text):
    """One parameter declaration, as a name and an optional array extent."""
    extent = None
    match = re.search(r"\[\s*(\d+)\s*\]\s*$", text)
    if match:
        extent = int(match.group(1))
        text_without_extent = text[: match.start()]
    else:
        text_without_extent = text
    identifiers = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", text_without_extent)
    if not identifiers:
        return None
    return CParameter(name=identifiers[-1], extent=extent, text=text.strip())


def _parse_c_declaration(declaration):
    """A recovered ``extern "C"`` declaration, as a structured signature.

    The parse is required to be total.  It used to drop any parameter it could
    not read a name out of, which is the shape of failure that has to be
    excluded here rather than merely made unlikely: a signature short one
    parameter is not obviously wrong, it is a signature, and the consumer
    checking arity against it would then be checking against a number the
    parse invented.  The whole reason this layer parses at all is that the ABI
    reaches it as text (ARCHITECTURE.html OP 16); while that is true, the parse
    has to fail loudly rather than quietly return something plausible.
    """
    name = _c_abi_function_name(declaration)
    if not name:
        return None
    # `name` is logical and the text is not: a device target spells it `cu_`,
    # and `\b` finds no boundary inside `cu_laplace` because `_` is a word
    # character, so matching the logical name here found nothing and the
    # signature came back with no parameters at all.
    match = re.search(
        r"\b%s\s*\((.*)\)\s*;" % re.escape(_entry_point_name(name)),
        declaration,
        re.S,
    )
    if not match:
        return CSignature(name=name, parameters=(), declaration=declaration)
    texts = _split_c_parameters(match.group(1))
    parsed = [_parse_c_parameter(parameter) for parameter in texts]
    unreadable = [
        text for text, parameter in zip(texts, parsed) if parameter is None
    ]
    if unreadable:
        raise ValueError(
            "cannot read the parameters of generated entry point '%s': %s"
            % (name, "; ".join(unreadable))
        )
    return CSignature(
        name=name,
        parameters=tuple(parsed),
        declaration=declaration,
    )


_SIGNATURE_CACHE = {}


def _c_abi_signatures(kernel_sources, public_only=False):
    """Every generated entry point this material publishes, by name.

    This is the one place the emitted C++ is read.  It used to be eight
    functions and twenty scattered regexes, each recovering the part of a
    declaration it happened to need and each free to disagree with the others
    about what a declaration says -- which is how a parameter's array extent
    came to be visible to the header writer and invisible to the call writer.

    Parsing the printed text at all is the layering defect described in
    ARCHITECTURE.html OP 16; emission holds this in ``mesh_kernel_stream_plans``
    and ``MixedFieldLayout`` and should publish it rather than have L7 recover
    it.  Confining the recovery to one function is what makes that swap a
    change of producer instead of a rewrite of every consumer.
    """
    if not kernel_sources:
        return {}
    key = (id(kernel_sources), bool(public_only), current_target().name)
    cached = _SIGNATURE_CACHE.get(key)
    if cached is None:
        cached = {}
        for declaration in _extract_c_abi_declarations(
            kernel_sources, public_only=public_only
        ):
            signature = _parse_c_declaration(declaration)
            if signature:
                # Keyed by the *logical* name, which is the only name a caller
                # here can spell.  Every lookup in this module builds its key
                # from a stem and an operation -- `"%s_hessian_bsr_i_msoa" %
                # stem` -- while the text being searched spells what the target
                # emitted, and on CUDA that carries a `cu_` prefix.  Keying by
                # the emitted name therefore made every one of the forty-eight
                # `_c_abi_function_exists` calls answer False under a device
                # target, and because those calls exist to *omit* an optional
                # path, the result was a device `Op` whose every element switch
                # was empty: it compiled, linked, registered, initialised, and
                # then failed at `default:` for every element type there is.
                # `_c_abi_function_exists`'s own docstring predicted it -- "it
                # compiles, it links, it runs, and it has quietly lost the path
                # the name selected".
                cached[_logical_entry_point_name(signature.name)] = signature
        _SIGNATURE_CACHE[key] = cached
    return cached


#: Where a generated `extern "C"` declaration can be found, whichever target
#: emitted it.
_C_ABI_SOURCE_EXTENSIONS = (".cpp", ".hpp", ".cu", ".cuh", ".hip")


def _extract_c_abi_declarations(kernel_sources, public_only=False):
    declarations = {}
    for path, source in sorted(kernel_sources.items()):
        if not path.endswith(_C_ABI_SOURCE_EXTENSIONS) or path.startswith("op/"):
            if not (public_only and path.endswith("_dispatch.cpp")):
                continue
        offset = 0
        while True:
            start = source.find('extern "C"', offset)
            if start < 0:
                break
            brace = source.find("{", start)
            semicolon = source.find(";", start)
            if semicolon >= 0 and (brace < 0 or semicolon < brace):
                declaration = source[start:semicolon + 1]
                offset = semicolon + 1
            elif brace >= 0:
                declaration = source[start:brace].rstrip() + ";"
                offset = brace + 1
            else:
                break
            name = _c_abi_function_name(declaration)
            declaration_prefix = source[max(0, start - 32) : start]
            if public_only and "SFEM_CODEGEN_PUBLIC_C_ABI" not in declaration_prefix:
                is_int_kernel = declaration.startswith('extern "C" int ')
                is_metadata = name and "_matrix_assembly_" in name
                if not is_metadata:
                    continue
            if name and name not in declarations:
                declarations[name] = declaration
    return tuple(declarations[name] for name in sorted(declarations))


def _c_abi_function_name(declaration):
    """The kernel this declaration names, as this layer reasons about it.

    Logical, with the target's prefix taken off: `plans/conventions` parses a
    material, an element, an operation and a qualifier out of the name and
    raises rather than guess, and `cu_` is none of those.  It goes back on at
    every emission site through `_entry_point_name`.
    """
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", declaration)
    return _logical_entry_point_name(match.group(1)) if match else None


def _c_abi_function_exists(kernel_sources, function_name, public_only=False):
    """Whether the generator emitted this entry point.

    Callers use this to choose between code paths that are genuinely optional --
    a material that did not ask for BSR assembly has no BSR entry point, and the
    wrapper must simply not offer the method.  For a name that is *not* optional,
    use `_c_abi_function_required` instead: absence there is a generator bug, and
    answering False sends the wrapper quietly down a different path.
    """
    return function_name in _c_abi_signatures(kernel_sources, public_only=public_only)


def _c_abi_function_required(kernel_sources, function_name, public_only=False):
    """The same lookup, for a name whose absence is a defect rather than a choice.

    The wrapper reconstructs entry-point names by format string while the
    emitters build them from the kernel plan, so the two agree by convention and
    not by construction.  When they stop agreeing, `_c_abi_function_exists`
    reports False and the wrapper emits a *different* operator -- it compiles, it
    links, it runs, and it has quietly lost the path the name selected.  This
    raises instead, so a naming change that reaches only one side fails at
    generation with the name that went missing.
    """
    if not _c_abi_function_exists(
        kernel_sources, function_name, public_only=public_only
    ):
        raise ValueError(
            "the generated C ABI has no entry point named %r; the wrapper and the "
            "kernel plan disagree about how it is spelled" % function_name
        )
    return True


def _c_abi_public_dispatch_case_elements(kernel_sources, function_name):
    if not kernel_sources:
        return ()
    for source in kernel_sources.values():
        marker = "%s(" % function_name
        start = source.find(marker)
        while start >= 0:
            declaration_prefix = source[max(0, start - 64) : start]
            if "SFEM_CODEGEN_PUBLIC_C_ABI" not in declaration_prefix:
                start = source.find(marker, start + len(marker))
                continue
            body_start = source.find("{", start)
            if body_start < 0:
                return ()
            depth = 0
            for idx in range(body_start, len(source)):
                char = source[idx]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        body = source[body_start : idx + 1]
                        # A dispatch switches on the element type and then
                        # on the real type, and both are `case smesh::`.  Only
                        # the element types answer the question asked here;
                        # the `SMESH_`-prefixed names are precisions, and
                        # comparing an element type against one is nonsense.
                        return tuple(
                            sorted(
                                name
                                for name in set(
                                    re.findall(
                                        r"\bcase\s+smesh::([A-Z0-9_]+)\s*:", body
                                    )
                                )
                                if not name.startswith("SMESH_")
                            )
                        )
            break
    return ()


def _c_abi_function_declaration(kernel_sources, function_name, public_only=False):
    signature = _c_abi_signatures(kernel_sources, public_only=public_only).get(
        function_name
    )
    return signature.declaration if signature else None


def _node_to_element_args(kernel_sources, function_name):
    """The node-to-element map an owner-computes BSR entry point takes after its values (the host's,
    `owner_computes.hpp`), from the op's per-domain cache; nothing for an entry point without it."""
    if "n2e_ptr" not in _c_abi_parameter_names(kernel_sources, function_name, public_only=True):
        return []
    lookup = "impl_->node_to_element.of(domain, element_connectivity(domain), mesh->n_nodes())"
    return ["%s.ptr" % lookup, "%s.idx" % lookup]


def _c_abi_parameter_names(kernel_sources, function_name, public_only=False):
    signature = _c_abi_signatures(kernel_sources, public_only=public_only).get(
        function_name
    )
    if not signature:
        return ()
    return tuple(parameter.name for parameter in signature.parameters)


def _c_abi_ordered_domain_parameter_args(kernel_sources, function_name, dependencies):
    parameters = tuple(str(parameter) for parameter in _dependency_parameters(dependencies))
    if not parameters:
        return _domain_quadrature_stream_args(dependencies)
    remaining = list(parameters)
    ordered = []
    for name in _c_abi_parameter_names(kernel_sources, function_name, public_only=True):
        if name in remaining:
            ordered.append(name)
            remaining.remove(name)
    ordered.extend(remaining)
    return tuple(_domain_parameter_value(parameter) for parameter in ordered) + _domain_quadrature_stream_args(
        dependencies
    )


#: What `TargetPlatform.execution_space` answers on a host target.  Compared
#: against rather than duplicated as a second boolean fact, so there is one
#: place that decides where a generated `Op`'s memory lives.
_HOST_EXECUTION_SPACE = "EXECUTION_SPACE_HOST"


def _runs_on_device():
    return current_target().execution_space() != _HOST_EXECUTION_SPACE


def _steps_pointer():
    """How a dispatch call names the step-length array.

    The caller's own array on the host.  On a device target it has to be a
    device copy: `Op::value_steps` takes `const real_t *const steps` and every
    caller passes host memory -- `value()` passes `&objective_step`, a local --
    so the kernel was handed a host stack address and dereferenced it.
    `compute-sanitizer`: "Invalid __global__ read of size 8 bytes ... Address
    0xfffff1c7cca0 is out of bounds".  On a Grace Hopper node that read
    sometimes succeeds, which is why the merit was exact at one mesh size and
    nonsense at the next.
    """
    if not _runs_on_device():
        return "steps"
    return "impl_->step_values->data()"


def _steps_staging(indent):
    """Copy the caller's step lengths to where the kernels can read them."""
    if not _runs_on_device():
        return ""
    space = current_target().execution_space()
    return "\n".join(
        (
            "%sif (nsteps > impl_->step_capacity) {" % indent,
            "%s  impl_->step_values = create_buffer<real_t>(nsteps, %s);" % (indent, space),
            "%s  impl_->step_capacity = nsteps;" % indent,
            "%s}" % indent,
            "%scopy_host_to_device(nsteps * sizeof(real_t), steps, impl_->step_values->data());"
            % indent,
        )
    )


def _element_scratch_include():
    """The headers the target's scratch needs: `blas` (`sfem_blas_factory.hpp`)
    and the device copies (`sfem_BLAS_cuda.hpp`).

    Only a device target does: its per-element scratch is a `SharedBuffer` and
    its reduction is the library's own, so the header comes in with them rather
    than unconditionally.
    """
    if not _runs_on_device():
        return ""
    return '#include "sfem_blas_factory.hpp"\n#include "sfem_BLAS_cuda.hpp"\n'


def _element_scratch_fields():
    """The `Impl` fields holding the merit's per-element scratch.

    On the host this is an owning array and the reduction is a loop over it.
    On a device it has to be device memory, because the objective kernels write
    it from the device -- and the reduction then has to be a device reduction,
    which SFEM spells `BLAS::dot`.  There is no device sum in
    `algebra/sfem_tpl_blas.hpp`, so the ones vector is what turns the dot into
    one; it is allocated once beside the values it reduces.
    """
    if not _runs_on_device():
        return (
            "    std::unique_ptr<real_t[]> element_values;",
            "    ptrdiff_t element_capacity{0};",
        )
    return (
        "    SharedBuffer<real_t> element_values;",
        "    SharedBuffer<real_t> element_ones;",
        "    ptrdiff_t element_capacity{0};",
        "    SharedBuffer<real_t> step_values;",
        "    int step_capacity{0};",
    )


def _element_values_pointer():
    """How a dispatch call names the per-element scratch."""
    if not _runs_on_device():
        return "impl_->element_values.get()"
    return "impl_->element_values->data()"


def _element_scratch_allocation(indent, count):
    if not _runs_on_device():
        return "%simpl_->element_values.reset(new real_t[%s]);" % (indent, count)
    space = current_target().execution_space()
    return "\n".join(
        (
            "%simpl_->element_values = create_buffer<real_t>(%s, %s);" % (indent, count, space),
            "%simpl_->element_ones = create_buffer<real_t>(%s, %s);" % (indent, count, space),
            "%ssfem::blas<real_t>(%s)->values(%s, real_t(1), impl_->element_ones->data());"
            % (indent, space, count),
        )
    )


def _element_scratch_zeroing(indent, count):
    if not _runs_on_device():
        return "\n".join(
            (
                "%sstd::fill(impl_->element_values.get()," % indent,
                "%s                impl_->element_values.get() + %s," % (indent, count),
                "%s                real_t(0));" % indent,
            )
        )
    return "%ssfem::blas<real_t>(%s)->zeros(%s, impl_->element_values->data());" % (
        indent,
        current_target().execution_space(),
        count,
    )


def _element_scalar_reduction(indent):
    """Sum the per-element values of each step into `out[step]`.

    Two spellings for one operation, and this is the case the rule allows: the
    numbers live in different memories, so there is no single loop that reads
    both.  The host keeps its vectorised loop unchanged -- it is a measured
    quantity -- and the device reduces where the numbers already are rather
    than copying `nelements` doubles back to sum them.
    """
    if not _runs_on_device():
        return "\n".join(
            (
                "%sfor (int step = 0; step < nsteps; ++step) {" % indent,
                "%s  real_t sum = 0;" % indent,
                "#pragma omp simd reduction(+ : sum)",
                "%s  for (ptrdiff_t element = 0; element < nelements; ++element) {" % indent,
                "%s    sum += impl_->element_values[(ptrdiff_t)step * nelements + element];" % indent,
                "%s  }" % indent,
                "%s  out[step] += sum;" % indent,
                "%s}" % indent,
            )
        )
    space = current_target().execution_space()
    return "\n".join(
        (
            # The kernels above were launched on this `Op`'s stream and the
            # reduction below is the library's, and the two are not ordered
            # against each other.  Without this the reduction reads the
            # per-element values while the objective kernel is still writing
            # them: the buffer is valid and initialised, so neither `memcheck`
            # nor `initcheck` reports anything, and the merit comes back as a
            # different wrong number every call -- 1e265, then `nan`, then
            # 1e264 -- while the values themselves are exact once the kernel
            # has finished.  It is a full device synchronisation because that
            # is what SFEM exposes; the cost is once per merit evaluation
            # against a kernel that takes a millisecond.
            "%ssfem::device_synchronize();" % indent,
            "%sauto element_blas = sfem::blas<real_t>(%s);" % (indent, space),
            "%sfor (int step = 0; step < nsteps; ++step) {" % indent,
            "%s  out[step] += element_blas->dot(nelements," % indent,
            "%s      impl_->element_values->data() + (ptrdiff_t)step * nelements," % indent,
            "%s      impl_->element_ones->data());" % indent,
            "%s}" % indent,
        )
    )


def _c_abi_function_defined(kernel_sources, function_name):
    """Whether a generated source *defines* this entry point.

    The caller spells the logical name -- `"%s_residual_i_msoa" % stem` -- and
    the text being searched spells what the target emitted, so the name is
    translated here rather than at each of the call sites, none of which can
    know the target.

    Searching for the logical name directly does not merely miss; it misses
    silently and in a way `\b` makes look correct.  `cu_mooney_rivlin_..._residual_i_msoa`
    contains the logical name, but there is no word boundary before the `m` of
    `mooney` inside `cu_mooney`, so the pattern finds nothing.  Every caller
    here reads the answer as "the material did not ask for this variant" and
    omits the case, which is how the device coupled `Op` came to emit an
    element switch with no cases at all: it compiled, linked, registered and
    initialised, and then every element type fell through to `default:`.  The
    same `\b` cost `_parse_c_declaration` once already.
    """
    if not kernel_sources:
        return False
    pattern = re.compile(
        r'extern\s+"C"\s+[A-Za-z_][A-Za-z0-9_:<>\s\*&]*\b'
        + re.escape(_entry_point_name(function_name))
        + r"\s*\([^;{}]*\)\s*\{",
        re.S,
    )
    for path, source in kernel_sources.items():
        normalized = str(path).replace("\\", "/")
        basename = os.path.basename(normalized)
        if basename.startswith("sfem_Generated") and basename.endswith(".cpp"):
            continue
        if _is_replaced_tensor_product_source(normalized, kernel_sources):
            continue
        if pattern.search(source):
            return True
    return False


#: An operator translation unit, whatever the target calls it.  Spelled as a
#: pattern rather than a list of extensions because the question here is which
#: *kind* of file this is, not which target wrote it -- and the literal
#: `.cpp` that stood here matched no device source, so the replacement this
#: predicate reports was invisible on CUDA.
_OPERATOR_SOURCE = re.compile(r"_(?:boundary_)?operator\.[A-Za-z]+$")


def _is_replaced_tensor_product_source(path, kernel_sources):
    if not _OPERATOR_SOURCE.search(path):
        return False
    keys = {str(key).replace("\\", "/") for key in kernel_sources}
    aliases = (
        ("d2/quad4/", "d2/proteus_quad4/", "_quad4_", "_proteus_quad4_"),
        ("d3/hex8/", "d3/proteus_hex8/", "_hex8_", "_proteus_hex8_"),
        ("d3/hex27/", "d3/proteus_hex27/", "_hex27_", "_proteus_hex27_"),
    )
    for source_prefix, target_prefix, source_suffix, target_suffix in aliases:
        prefix_index = path.find(source_prefix)
        if prefix_index < 0:
            continue
        relative = path[prefix_index:]
        proteus_relative = relative.replace(source_prefix, target_prefix, 1)
        proteus_relative = proteus_relative.replace(source_suffix, target_suffix, 1)
        proteus_path = path[:prefix_index] + proteus_relative
        if proteus_path in keys or proteus_relative in keys:
            return True
        if any(key.endswith("/%s" % proteus_relative) for key in keys):
            return True
    return False


_RUNTIME_OPERATION_MARKERS = (
    ("jacobian_action", "_jacobian_action_"),
    ("hessian_block_diag_sym_psd", "_hessian_block_diag_sym_psd_"),
    ("hessian_block_diag_sym", "_hessian_block_diag_sym_"),
    ("hessian_bsr_psd", "_hessian_bsr_psd_"),
    ("hessian_bsr", "_hessian_bsr_"),
    ("hessian_crs", "_hessian_crs_"),
    ("bsr_apply", "_bsr_apply_"),
    ("boundary_residual", "_boundary_residual_"),
    ("objective_steps", "_objective_steps_"),
    ("objective", "_objective_"),
    ("gradient", "_gradient_"),
    ("apply", "_apply_"),
    ("residual", "_residual_"),
)

_RUNTIME_VARIANT_SUFFIXES = (
    ("affine", "_a_msoa"),
    ("isoparametric", "_i_msoa"),
    ("sideset", "_ss_soa"),
)

_AFFINE_OPTION_ALIASES = {
    "objective_uses_affine": (
        "ASSUME_AFFINE_OBJECTIVE",
        "objective_assume_affine",
    ),
    "gradient_uses_affine": (
        "ASSUME_AFFINE_GRADIENT",
        "gradient_assume_affine",
    ),
    "apply_uses_affine": (
        "ASSUME_AFFINE_HESSIAN_ACTION",
        "hessian_action_assume_affine",
        "ASSUME_AFFINE_APPLY",
        "apply_assume_affine",
    ),
    "residual_uses_affine": (
        "ASSUME_AFFINE_RESIDUAL",
        "residual_assume_affine",
        "ASSUME_AFFINE_GRADIENT",
        "gradient_assume_affine",
    ),
    "jacobian_action_uses_affine": (
        "ASSUME_AFFINE_JACOBIAN_ACTION",
        "jacobian_action_assume_affine",
        "ASSUME_AFFINE_APPLY",
        "apply_assume_affine",
    ),
}


def _runtime_operations(c_abi):
    variants_by_operation = {}
    seen = set()
    for entry in c_abi:
        name = entry["name"]
        operation, target = _runtime_operation_and_target(name)
        variant, scalar_type = _runtime_variant_and_scalar_type(name)
        if operation is None or variant is None:
            continue
        key = (operation, variant, scalar_type, name)
        if key in seen:
            continue
        seen.add(key)
        variants_by_operation.setdefault(operation, []).append(
            {
                "variant": variant,
                "scalar_type": scalar_type,
                "target": target,
                "function": _entry_point_name(name),
            }
        )
    return tuple(
        {
            "name": operation,
            "variants": tuple(
                sorted(
                    variants,
                    key=lambda item: (
                        item["variant"],
                        item["scalar_type"],
                        item["target"],
                        item["function"],
                    ),
                )
            ),
        }
        for operation, variants in sorted(variants_by_operation.items())
    )


def _runtime_operation_and_target(name):
    for operation, marker in _RUNTIME_OPERATION_MARKERS:
        marker_index = name.find(marker)
        if marker_index >= 0:
            return operation, name[:marker_index]
    return None, None


def _runtime_variant_and_scalar_type(name):
    for variant, suffix in _RUNTIME_VARIANT_SUFFIXES:
        if name.endswith(suffix):
            return variant, "real_t"
        if name.endswith("%s_float" % suffix):
            return variant, "float"
    return None, None


def _performance_case(
    element,
    diagnostics,
    count_expression="domain.block->n_elements()",
    affine_flags=None,
):
    diagnostics = tuple(diagnostics)
    if affine_flags is None:
        affine_flags = (None,) * len(diagnostics)
    else:
        affine_flags = tuple(affine_flags)
    if len(affine_flags) != len(diagnostics):
        raise ValueError("performance diagnostics and affine flags length mismatch")
    diagnostic_entries = tuple(
        {"name": diagnostic, "affine_flag": affine_flag}
        for diagnostic, affine_flag in dict.fromkeys(zip(diagnostics, affine_flags))
    )
    return {
        "element": element,
        "diagnostics": diagnostic_entries,
        "count": count_expression,
    }


def _performance_methods(op_name, material_name, elements, cases_by_method):
    methods = []
    element_names = _dispatch_element_names(elements)
    for method in ("value", "gradient", "apply"):
        cases = tuple(cases_by_method.get(method, ()))
        cases = _performance_dispatch_cases(material_name, element_names, cases)
        methods.append(_performance_flops_method(op_name, method, cases))
        methods.append(_performance_bytes_method(op_name, method, cases))
    return "\n\n".join(methods)


def _dispatch_element_names(elements):
    names = {}
    for element in elements:
        element_name = _element_name(element)
        mesh_element = _mesh_element_name(element)
        dim = _element_dim(element)
        names[element_name.lower()] = (mesh_element, dim)
        primary = _primary_element_alias(element_name)
        if primary:
            names.setdefault(primary.lower(), (mesh_element, dim))
    return names


def _primary_element_alias(element_name):
    name = str(element_name).upper()
    prefixes = (
        "PROTEUS_QUAD4",
        "PROTEUS_HEX729",
        "PROTEUS_HEX512",
        "PROTEUS_HEX343",
        "PROTEUS_HEX216",
        "PROTEUS_HEX125",
        "PROTEUS_HEX64",
        "PROTEUS_HEX27",
        "PROTEUS_HEX8",
        "HEX27",
        "TET10",
        "QUAD4",
        "TRI6",
        "HEX8",
        "TET4",
        "TRI3",
    )
    for prefix in prefixes:
        if name.startswith("%s_" % prefix):
            return prefix
    return None


def _performance_dispatch_cases(material_name, element_names, cases):
    mapped = []
    for case in cases:
        entries = []
        for diagnostic in case["diagnostics"]:
            name = diagnostic["name"]
            dispatch_name = _diagnostic_dispatch_mapping(material_name, name, element_names)
            if not isinstance(dispatch_name, tuple):
                entries.append(diagnostic)
            else:
                entries.append(
                    {
                        "name": dispatch_name[0],
                        "affine_flag": diagnostic["affine_flag"],
                    }
                )
        mapped.append(
            {
                "element": case["element"],
                "diagnostics": tuple(dict.fromkeys((entry["name"], entry["affine_flag"]) for entry in entries)),
                "count": case["count"],
            }
        )

    by_dim = {}
    for case in mapped:
        dim = _element_dim(case["element"])
        diagnostics = by_dim.setdefault(dim, [])
        for name, affine_flag in case["diagnostics"]:
            item = {"name": name, "affine_flag": affine_flag}
            if item not in diagnostics:
                diagnostics.append(item)
    return tuple(
        {
            "dim": dim,
            "diagnostics": tuple(by_dim[dim]),
        }
        for dim in sorted(by_dim)
    )


def _performance_flops_method(op_name, method, cases):
    if not cases:
        return _performance_empty_method("double", "flops", op_name, method)
    return """    double %(op)s::flops_%(method)s() const {
    double total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
%(cases)s
      return SFEM_SUCCESS;
    });

    return total;
  }""" % {
        "op": op_name,
        "method": method,
        "cases": _performance_flops_cases(cases),
    }


def _performance_bytes_method(op_name, method, cases):
    if not cases:
        return _performance_empty_method("size_t", "memory_traffic_bytes", op_name, method)
    return """    size_t %(op)s::memory_traffic_bytes_%(method)s() const {
    size_t total = 0;
    if (!impl_->domains) {
      return total;
    }

    const int dim = impl_->space->mesh()->spatial_dimension();
    impl_->domains->iterate([&](const OpDomain &domain) {
      const ptrdiff_t nelements = domain.block->n_elements();
%(cases)s
      return SFEM_SUCCESS;
    });

    return total;
  }""" % {
        "op": op_name,
        "method": method,
        "cases": _performance_bytes_cases(cases),
    }


def _performance_empty_method(result_type, measure, op_name, method):
    """A method with no kernel to ask: nothing is counted, so it counts nothing."""
    return """    %(type)s %(op)s::%(measure)s_%(method)s() const {
    return 0;
  }""" % {
        "type": result_type,
        "op": op_name,
        "measure": measure,
        "method": method,
    }


def _performance_flops_cases(cases):
    lines = []
    for case in cases:
        lines.append("      if (dim == %d) {" % case["dim"])
        for diagnostic in case["diagnostics"]:
            name = diagnostic["name"]
            affine_flag = diagnostic["affine_flag"]
            lines.append("        {")
            lines.append(
                "          const sfem::codegen::KernelDiagnostics *const diagnostics = %s(domain.element_type);"
                % _entry_point_name(name)
            )
            lines.append("          if (diagnostics) {")
            if affine_flag is None:
                lines.append(
                    "            total += sfem::codegen::KernelDiagnostics_total_flops(diagnostics, nelements);"
                )
            else:
                lines.append(
                    "            total += impl_->%s ? sfem::codegen::KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements) : sfem::codegen::KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements);"
                    % affine_flag
                )
            lines.append("          }")
            lines.append("        }")
        lines.append("      }")
    return "\n".join(lines)


def _performance_bytes_cases(cases):
    lines = []
    for case in cases:
        lines.append("      if (dim == %d) {" % case["dim"])
        for diagnostic in case["diagnostics"]:
            name = diagnostic["name"]
            affine_flag = diagnostic["affine_flag"]
            lines.append("        {")
            lines.append(
                "          const sfem::codegen::KernelDiagnostics *const diagnostics = %s(domain.element_type);"
                % _entry_point_name(name)
            )
            lines.append("          if (diagnostics) {")
            if affine_flag is None:
                lines.append(
                    "            total += sfem::codegen::KernelDiagnostics_total_bytes(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));"
                )
            else:
                lines.append(
                    "            total += impl_->%s ? sfem::codegen::KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t)) : sfem::codegen::KernelDiagnostics_total_bytes_isoparametric_mesh(diagnostics, nelements, sizeof(geom_t), sizeof(real_t), sizeof(real_t));"
                    % affine_flag
                )
            lines.append("          }")
            lines.append("        }")
        lines.append("      }")
    return "\n".join(lines)


def _affine_option_entries(*flags, owner="impl_"):
    lines = []
    for flag in flags:
        for alias in _AFFINE_OPTION_ALIASES[flag]:
            lines.append('      {"%s", &%s->%s},' % (alias, owner, flag))
    return "\n".join(lines)


def _energy_field_args(dependencies, components, current=None, direction=None):
    args = []
    if current is not None and (
        getattr(dependencies, "current", False) if dependencies is not None else True
    ):
        args.extend((len(components), _offsets(current, components)))
    if direction is not None and (
        getattr(dependencies, "direction", False) if dependencies is not None else True
    ):
        args.extend((len(components), _offsets(direction, components)))
    return tuple(args)


def _energy_output_args(components):
    return (len(components), _offsets("out", components))


def _energy_declaration_field_args(dependencies, dim, components, current=False, direction=False):
    args = []
    vectors = "".join(", const real_t *" for _ in components)
    if current and (
        getattr(dependencies, "current", False) if dependencies is not None else True
    ):
        args.append("ptrdiff_t%s" % vectors)
    if direction and (
        getattr(dependencies, "direction", False) if dependencies is not None else True
    ):
        args.append("ptrdiff_t%s" % vectors)
    return "".join(", %s" % arg for arg in args)


def _hyperelastic_declarations(stem, dim, parameters, dependencies=None, n_field_components_by_dim=None):
    components = _components((n_field_components_by_dim or {}).get(dim, dim))
    if dependencies is None:
        dependencies = (None, None, None)
    objective_dependencies, gradient_dependencies, apply_dependencies = dependencies
    parameter_decl = "".join(", const real_t %s" % name for name in parameters)
    vectors = "".join(", const real_t *" for _ in components)
    outputs = "".join(", real_t *" for _ in components)
    isoparametric_common = (
        "ptrdiff_t, ptrdiff_t, idx_t **, const geom_t *const *"
        + parameter_decl
    )
    affine_common = (
        "ptrdiff_t, ptrdiff_t, idx_t **"
        + "".join(", const geom_t *" for _ in range(dim * dim))
        + ", const geom_t *"
        + parameter_decl
    )
    affine_aos_unit_common = (
        "ptrdiff_t, ptrdiff_t, idx_t **, const geom_t *, const geom_t *"
        + parameter_decl
    )
    objective_steps_field_decl = (
        _energy_declaration_field_args(
            objective_dependencies,
            dim,
            components,
            current=True,
        )
        + _energy_declaration_field_args(
            apply_dependencies,
            dim,
            components,
            direction=True,
        )
    )
    return (
        "int %s_objective_i_msoa(%s%s, real_t *);"
        % (
            stem,
            isoparametric_common,
            _energy_declaration_field_args(
                objective_dependencies,
                dim,
                components,
                current=True,
            ),
        ),
        "int %s_gradient_i_msoa(%s%s, ptrdiff_t%s);"
        % (
            stem,
            isoparametric_common,
            _energy_declaration_field_args(
                gradient_dependencies,
                dim,
                components,
                current=True,
            ),
            outputs,
        ),
        "int %s_apply_i_msoa(%s%s, ptrdiff_t%s);"
        % (
            stem,
            isoparametric_common,
            _energy_declaration_field_args(
                apply_dependencies,
                dim,
                components,
                current=True,
                direction=True,
            ),
            outputs,
        ),
        "int %s_objective_steps_i_msoa(%s%s, ptrdiff_t, const real_t *, real_t *);"
        % (
            stem,
            isoparametric_common,
            objective_steps_field_decl,
        ),
        "int %s_objective_a_msoa(%s%s, real_t *);"
        % (
            stem,
            affine_common,
            _energy_declaration_field_args(
                objective_dependencies,
                dim,
                components,
                current=True,
            ),
        ),
        "int %s_gradient_a_msoa(%s%s, ptrdiff_t%s);"
        % (
            stem,
            affine_common,
            _energy_declaration_field_args(
                gradient_dependencies,
                dim,
                components,
                current=True,
            ),
            outputs,
        ),
        "int %s_gradient_a_msoa_aos_unit(%s%s, ptrdiff_t%s);"
        % (
            stem,
            affine_aos_unit_common,
            _energy_declaration_field_args(
                gradient_dependencies,
                dim,
                components,
                current=True,
            ),
            outputs,
        ),
        "int %s_apply_a_msoa(%s%s, ptrdiff_t%s);"
        % (
            stem,
            affine_common,
            _energy_declaration_field_args(
                apply_dependencies,
                dim,
                components,
                current=True,
                direction=True,
            ),
            outputs,
        ),
        "int %s_apply_a_msoa_aos_unit(%s%s, ptrdiff_t%s);"
        % (
            stem,
            affine_aos_unit_common,
            _energy_declaration_field_args(
                apply_dependencies,
                dim,
                components,
                current=True,
                direction=True,
            ),
            outputs,
        ),
        "int %s_objective_steps_a_msoa(%s%s, ptrdiff_t, const real_t *, real_t *);"
        % (
            stem,
            affine_common,
            objective_steps_field_decl,
        ),
    )


def _case(element, function, arguments):
    return """%(cases)s
          return %(function)s(%(arguments)s);""" % {
        "cases": _mesh_case_labels(element, "        "),
        "function": function,
        "arguments": arguments,
    }


#: Which per-element hessian entry point an element publishes, isoparametric
#: first.  An element with no isoparametric kernel -- every lowest-order simplex,
#: which reads a cached adjugate instead of the coordinates -- still assembles,
#: through the affine one.
_RESIDUAL_HESSIAN_GEOMETRIES = ("i_msoa", "a_msoa")


def _residual_hessian_entry_point(kernel_sources, stem, operation):
    for geometry in _RESIDUAL_HESSIAN_GEOMETRIES:
        name = "%s_%s_%s" % (stem, operation, geometry)
        if _c_abi_function_exists(kernel_sources, name):
            return name
    return None


def _runtime_type_arguments(operation):
    """The runtime types an operation's dispatcher takes: the scalar, and for a
    BSR assembly also its values (`_VALUES_TYPE_PARAMETER`), which the op's
    `hessian_bsr_typed` is handed."""
    return ("real_type", "values_type") if operation in ("hessian_bsr", "hessian_bsr_psd") else ("real_type",)


def _residual_hessian_dispatch_body(
    material_name,
    operation,
    kernel_sources,
    action_dependencies_by_dim,
    parameter_names_by_dim,
    fields_by_dim,
    block_size_by_dim,
    tail_args,
    indent,
    mixed_order=False,
):
    lines = []
    # Assembly takes the element's own geometry, like every other kernel it
    # publishes.  An element with no isoparametric kernel assembles through its
    # affine one, reading the adjugate the operator has already cached rather
    # than rebuilding it from the coordinates.
    affine_by_dim = {
        dim: _c_abi_public_dispatch_case_elements(
            kernel_sources, "%s_%s_%dd_a_msoa" % (material_name, operation, dim)
        )
        if _c_abi_function_exists(
            kernel_sources,
            "%s_%s_%dd_a_msoa" % (material_name, operation, dim),
            public_only=True,
        )
        else ()
        for dim in (2, 3)
    }
    affine_elements = tuple(
        element for dim in (2, 3) for element in affine_by_dim[dim]
    )
    # The adjugate only where an affine assembly declares it: a mass reads the
    # determinant alone, and binding the adjugate anyway is a variable set and
    # never read.  The kernel's signature says which, as it does for the apply.
    reads_adjugate = any(
        argument.startswith("adjugate[")
        for dim in (2, 3)
        if affine_by_dim[dim]
        for argument in _affine_geometry_call_args(
            kernel_sources, "%s_%s_%dd_a_msoa" % (material_name, operation, dim), dim
        )
    )
    declare_adjugate = (
        ["%sconst geom_t *const *adjugate = nullptr;" % indent]
        if reads_adjugate
        else []
    )
    bind_adjugate = (
        [
            "%s  adjugate = reinterpret_cast<const geom_t *const *>(" % indent,
            "%s      cache->jacobian->adjugate_components());" % indent,
        ]
        if reads_adjugate
        else []
    )
    if affine_elements:
        lines.extend(
            [
                *declare_adjugate,
                "%sconst geom_t *determinant = nullptr;" % indent,
                "%sif (%s) {"
                % (indent, _element_condition("domain.element_type", affine_elements)),
                "%s  auto cache = std::static_pointer_cast<AffineGeometryCache>(" % indent,
                "%s      domain.user_data);" % indent,
                "%s  if (!cache || !cache->jacobian) {" % indent,
                '%s    SFEM_ERROR("%s affine %s requires cached geometry\\n");'
                % (indent, material_name, operation),
                "%s    return SFEM_FAILURE;" % indent,
                "%s  }" % indent,
                *bind_adjugate,
                "%s  determinant = reinterpret_cast<const geom_t *>(" % indent,
                "%s      cache->jacobian->jacobian_determinant()->data());" % indent,
                "%s}" % indent,
            ]
        )
    lines.append("%sconst int dim = mesh->spatial_dimension();" % indent)
    for dim in (2, 3):
        dependencies = action_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        function = "%s_%s_%dd_i_msoa" % (
            material_name,
            operation,
            dim,
        )
        affine_function = "%s_%s_%dd_a_msoa" % (material_name, operation, dim)
        prefix = "if" if not any(line.endswith("(dim == 2) {") or line.endswith("(dim == 3) {") for line in lines) else "else if"
        lines.append("%s%s (dim == %d) {" % (indent, prefix, dim))
        # Only where a field is passed: a constant tangent (a linear material) reads none.
        if dependencies.current or dependencies.previous:
            lines.append(
                "%s  static constexpr ptrdiff_t FIELD_STRIDE = %d;"
                % (indent, block_size_by_dim[dim])
            )
        setup = []
        common = [
            "domain.element_type",
            *_runtime_type_arguments(operation),
            "domain.block->n_elements()",
            "mesh->n_nodes()",
            "element_connectivity(domain)",
        ]
        args = [*common, "points"]
        affine_args = [
            *common,
            *_affine_geometry_call_args(kernel_sources, affine_function, dim),
        ]
        parameter_index = {
            name: index for index, name in enumerate(parameter_names_by_dim[dim])
        }
        trailing_start = len(args)
        args.extend(_dependency_storage_args(dependencies.parameters, parameter_index))
        fields = fields_by_dim[dim]
        if dependencies.current:
            setup.extend(
                _residual_soa_view_declarations(
                    fields,
                    "current",
                    "data",
                    "const real_t",
                )
            )
            args.append("FIELD_STRIDE")
            args.extend(_residual_soa_field_argument_names(fields, "data", mixed_order))
        if dependencies.previous:
            setup.extend(
                _residual_soa_view_declarations(
                    fields,
                    "previous",
                    "old_data",
                    "const real_t",
                )
            )
            args.append("FIELD_STRIDE")
            args.extend(_residual_soa_field_argument_names(fields, "old_data", mixed_order))
        args.extend(tail_args)
        affine_args.extend(args[trailing_start:])
        for line in setup:
            lines.append(line)
        if affine_by_dim[dim]:
            lines.append(
                "%s  if (%s) {"
                % (
                    indent,
                    _element_condition("domain.element_type", affine_by_dim[dim]),
                )
            )
            lines.append(
                "%s    return %s(%s);"
                % (
                    indent,
                    _entry_point_name(affine_function),
                    _with_stream(", ".join(affine_args)),
                )
            )
            lines.append("%s  }" % indent)
        if _c_abi_function_exists(kernel_sources, function, public_only=True):
            lines.append("%s  return %s(%s);" % (indent, _entry_point_name(function), _with_stream(", ".join(args))))
        elif not affine_by_dim[dim]:
            lines.append(
                '%s  SFEM_ERROR("%s %s %dd dispatch was not generated\\n");'
                % (indent, material_name, operation, dim)
            )
            lines.append("%s  return SFEM_FAILURE;" % indent)
        else:
            lines.append(
                '%s  SFEM_ERROR("%s %s does not support element type %%d\\n", domain.element_type);'
                % (indent, material_name, operation)
            )
            lines.append("%s  return SFEM_FAILURE;" % indent)
        lines.append("%s}" % indent)
    lines.extend(
        [
            '%sSFEM_ERROR("%s %s does not support spatial dimension %%d\\n", dim);'
            % (indent, material_name, operation),
            "%sreturn SFEM_FAILURE;" % indent,
        ]
    )
    return "\n".join(lines)


def _affine_dispatch_elements(kernel_sources, affine_names):
    """Every element the affine route can serve, over all its entry points.

    More than one, because the geometry an affine kernel takes depends on what
    it contracts: a linear simplex Laplacian asks for the symmetric metric and
    gets a dispatch of its own beside the adjugate one, and both stand inside
    the same branch.
    """
    elements = []
    for name in affine_names:
        if not name or not _c_abi_function_exists(
            kernel_sources, name, public_only=True
        ):
            continue
        for element in _c_abi_public_dispatch_case_elements(kernel_sources, name):
            if element not in elements:
                elements.append(element)
    return tuple(elements)


def forced_affine_elements(kernel_sources, affine_names, isoparametric_name):
    """The elements the affine route is the only route for.

    A constant-P1 simplex publishes no isoparametric kernel, because its affine
    kernel already computes the same numbers on a constant Jacobian.  The
    operator therefore has to take the affine route for it whatever the caller
    asked, and -- since that route reads a cached adjugate -- has to have
    cached the geometry for it whether or not anybody asked for that either.
    """
    affine_elements = _affine_dispatch_elements(kernel_sources, affine_names)
    isoparametric_elements = (
        _c_abi_public_dispatch_case_elements(kernel_sources, isoparametric_name)
        if isoparametric_name
        and _c_abi_function_exists(kernel_sources, isoparametric_name, public_only=True)
        else ()
    )
    return tuple(
        element for element in affine_elements if element not in isoparametric_elements
    )


def operation_forced_affine_elements(kernel_sources, material_name, operations):
    """`forced_affine_elements` over every dimension and every operation named.

    The geometry preamble sits outside the dimension switch and above every
    dispatch body it feeds, so it has to hold for all of them: it binds the
    cached adjugate that those bodies then pass, and a body reaching an affine
    entry point with the preamble skipped passes a null pointer.
    """
    forced = []
    for operation in operations:
        for dim in (2, 3):
            affine = "%s_%s_%dd_a_msoa" % (material_name, operation, dim)
            names = (
                affine,
                _metric_dispatch_name(affine),
                "%s_a_msoa_aos_unit" % affine[: -len("_a_msoa")],
            )
            isoparametric = "%s_%s_%dd_i_msoa" % (material_name, operation, dim)
            for element in forced_affine_elements(kernel_sources, names, isoparametric):
                if element not in forced:
                    forced.append(element)
    return tuple(forced)


def _residual_cached_geometry_elements(kernel_sources, dispatch_stem):
    """The elements a residual operator reads cached geometry for whatever it was asked.

    The residual and the action take the affine route for an element with no
    isoparametric kernel, and assembly takes it for every element that has an
    affine assembly kernel (`_residual_hessian_dispatch_body`), so all of them
    need the adjugate in the cache before the first call.
    """
    elements = list(
        operation_forced_affine_elements(
            kernel_sources, dispatch_stem, ("residual", "jacobian_action")
        )
    )
    for operation in ("hessian_crs", "hessian_bsr"):
        for dim in (2, 3):
            name = "%s_%s_%dd_a_msoa" % (dispatch_stem, operation, dim)
            if not _c_abi_function_exists(kernel_sources, name, public_only=True):
                continue
            for element in _c_abi_public_dispatch_case_elements(kernel_sources, name):
                if element not in elements:
                    elements.append(element)
    return tuple(elements)


def _forced_affine_element_cases(forced_elements):
    """The switch arms of `geometry_is_forced_affine`, one per element."""
    return "".join(
        "        case smesh::%s:\n          return true;\n" % element
        for element in sorted(set(forced_elements))
    )


def _affine_preamble_condition(kernel_sources, material_name, operations, affine_flag):
    """The preamble's guard: the flag, widened by the elements that force it."""
    forced = operation_forced_affine_elements(kernel_sources, material_name, operations)
    condition = "impl_->%s" % affine_flag
    if forced:
        condition = "%s || %s" % (
            condition,
            _element_condition("domain.element_type", forced),
        )
    return condition


def _affine_branch_condition(kernel_sources, affine_flag, affine_names, isoparametric_name):
    """When this dimension takes the affine route.

    The flag is the caller's preference, and a preference is all it can be.
    Which elements each mode serves is settled when the kernels are generated,
    and the two modes do not serve the same ones: a constant-P1 simplex has no
    isoparametric kernel, because its affine kernel already computes the same
    numbers, and a quadrilateral has no affine kernel in 2D.  Reading the flag
    alone therefore sent TET4 and TRI3 to a dispatch with no case for them
    whenever it was off, and QUAD4 to one with no case for it whenever it was
    on -- `unsupported_dispatch` at runtime either way, on an element the
    operator meshes.

    So the preference is widened by the elements the affine route is the only
    one for, and narrowed to the ones it can serve at all.  Both clauses are
    omitted when they would be vacuous, which is why a material whose modes
    cover the same elements is spelled exactly as before.
    """
    affine_elements = _affine_dispatch_elements(kernel_sources, affine_names)
    isoparametric_elements = (
        _c_abi_public_dispatch_case_elements(kernel_sources, isoparametric_name)
        if isoparametric_name
        and _c_abi_function_exists(kernel_sources, isoparametric_name, public_only=True)
        else ()
    )
    condition = "impl_->%s" % affine_flag
    forced = forced_affine_elements(kernel_sources, affine_names, isoparametric_name)
    if forced:
        condition = "%s || %s" % (
            condition,
            _element_condition("domain.element_type", forced),
        )
    unserved = tuple(
        element for element in isoparametric_elements if element not in affine_elements
    )
    if unserved and affine_elements:
        condition = "(%s) && (%s)" % (
            condition,
            _element_condition("domain.element_type", affine_elements),
        )
    return condition


def _element_condition(variable_name, mesh_elements):
    names = tuple(sorted(set(mesh_elements)))
    if not names:
        return "false"
    return " || ".join("%s == smesh::%s" % (variable_name, name) for name in names)


def _residual_apply_dispatch_body(
    material_name,
    operation,
    affine_flag,
    current_base,
    kernel_sources,
    dependencies_by_dim,
    parameter_names_by_dim,
    fields_by_dim,
    block_size_by_dim,
    affine_aos_elements_by_dim,
    affine_aos_unit_elements_by_dim,
    indent,
    mixed_order=False,
    tail="",
):
    # `tail` names the kernels' `_team` twins (ABI_TEAM_TAIL): the same dispatch for the
    # threads of a caller's region, the domain's elements in its scope after their count and
    # the packed traversals, which walk packs, for the whole mesh only (`_team_product`).
    team = tail == ABI_TEAM_TAIL
    packed_guard = _TEAM_PACKED_GUARD if team else ""
    lines = ["%sconst int dim = mesh->spatial_dimension();" % indent]
    for dim in (2, 3):
        dependencies = dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        prefix = "if" if not any(line.endswith("{") for line in lines) else "else if"
        lines.append("%s%s (dim == %d) {" % (indent, prefix, dim))
        lines.append(
            kernel_local(
                "FIELD_STRIDE",
                block_size_by_dim[dim],
                "static constexpr ptrdiff_t",
                indent="%s  " % indent,
            )
        )
        setup = []
        parameter_index = {
            name: index for index, name in enumerate(parameter_names_by_dim[dim])
        }
        common_args = [
            "domain.element_type",
            "real_type",
            "domain.block->n_elements()",
            *(_TEAM_RANGE_ARGUMENTS if team else ()),
            "mesh->n_nodes()",
            "element_connectivity(domain)",
        ]
        field_args = []
        unit_field_args = []
        if dependencies.current:
            setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    current_base,
                    "data",
                    "const real_t",
                )
            )
            field_args.append("FIELD_STRIDE")
            field_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "data", mixed_order))
            unit_field_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "data", mixed_order))
        if dependencies.previous:
            setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "previous",
                    "old_data",
                    "const real_t",
                )
            )
            field_args.append("FIELD_STRIDE")
            field_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "old_data", mixed_order))
        if dependencies.direction:
            setup.extend(
                _residual_soa_view_declarations(
                    fields_by_dim[dim],
                    "direction",
                    "direction_data",
                    "const real_t",
                )
            )
            field_args.append("FIELD_STRIDE")
            field_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "direction_data", mixed_order)
            )
            unit_field_args.extend(
                _residual_soa_field_argument_names(fields_by_dim[dim], "direction_data", mixed_order)
            )
        setup.extend(
            _residual_soa_view_declarations(
                fields_by_dim[dim],
                "out",
                "out",
                "real_t",
            )
        )
        field_args.append("FIELD_STRIDE")
        field_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "out", mixed_order))
        unit_field_args.extend(_residual_soa_field_argument_names(fields_by_dim[dim], "out", mixed_order))
        for line in setup:
            lines.append(line)

        storage_args = list(
            _dependency_storage_args(dependencies.parameters, parameter_index)
        )
        affine_soa = "%s_%s_%dd_a_msoa%s" % (material_name, operation, dim, tail)
        affine_aos = "%s_%s_%dd_a_msoa_aos%s" % (material_name, operation, dim, tail)
        affine_aos_unit = "%s_%s_%dd_a_msoa_aos_unit%s" % (
            material_name,
            operation,
            dim,
            tail,
        )
        isop = "%s_%s_%dd_i_msoa%s" % (material_name, operation, dim, tail)
        packed_affine = "%s_%s_packed_%dd_a_msoa%s" % (
            material_name,
            operation,
            dim,
            tail,
        )
        packed = "%s_%s_packed_%dd_i_msoa%s" % (
            material_name,
            operation,
            dim,
            tail,
        )
        aos_condition = _element_condition(
            "domain.element_type", affine_aos_elements_by_dim.get(dim, ())
        )
        unit_condition = _element_condition(
            "domain.element_type", affine_aos_unit_elements_by_dim.get(dim, ())
        )

        lines.append(
            "%s  if (%s) {"
            % (
                indent,
                _affine_branch_condition(
                    kernel_sources,
                    affine_flag,
                    (affine_soa, _metric_dispatch_name(affine_soa)),
                    isop,
                ),
            )
        )
        if operation == "jacobian_action" and _c_abi_function_exists(
            kernel_sources, packed_affine, public_only=True
        ):
            packed_affine_geometry_args = (
                _affine_metric_offsets(dim).split(", ")
                if _c_abi_function_uses_cached_metric(kernel_sources, packed_affine)
                else [*_affine_geometry_offsets(dim).split(", "), "determinant"]
            )
            lines.extend(
                [
                    "%s    if (%simpl_->space->has_packed_mesh()) {" % (indent, packed_guard),
                    "%s      auto packed = impl_->space->packed_mesh();" % indent,
                    "%s      const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
                    "%s      if (packed_block >= 0) {" % indent,
                    "%s        auto packed_elements = packed->elements(packed_block);" % indent,
                    "%s        auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
                    "%s        auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
                    "%s        auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
                    "%s        auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
                    *(
                        [
                            "%s        if (domain.element_type == smesh::TET4) {" % indent,
                            "%s          return laplace_tet4_jacobian_action_packed_a_msoa(%s);"
                            % (
                                indent,
                                ", ".join(
                                    [
                                        "packed->n_packs(packed_block)",
                                        "packed->n_elements_per_pack(packed_block)",
                                        "domain.block->n_elements()",
                                        "mesh->n_nodes()",
                                        "packed->max_nodes_per_pack()",
                                        "packed_elements->data()",
                                        "owned_nodes_ptr->data()",
                                        "n_shared_nodes->data()",
                                        "ghost_ptr->data()",
                                        "ghost_idx->data()",
                                        "geom_metric[0]",
                                        "geom_metric[1]",
                                        "geom_metric[2]",
                                        "geom_metric[3]",
                                        "geom_metric[4]",
                                        "geom_metric[5]",
                                        *storage_args,
                                        *field_args,
                                    ]
                                ),
                            ),
                            "%s        }" % indent,
                        ]
                        if not team
                        and material_name == "laplace"
                        and operation == "jacobian_action"
                        and dim == 3
                        and _c_abi_function_exists(
                            kernel_sources,
                            "laplace_tet4_jacobian_action_packed_a_msoa",
                        )
                        else []
                    ),
                    *(
                        [
                            "%s        if (domain.element_type == smesh::HEX8) {" % indent,
                            "%s          uint16_t *proteus_elements[8] = {packed_elements->data()[0], packed_elements->data()[1], packed_elements->data()[3], packed_elements->data()[2], packed_elements->data()[4], packed_elements->data()[5], packed_elements->data()[7], packed_elements->data()[6]};" % indent,
                            "%s          return laplace_proteus_hex8_private_metric_jacobian_action_packed_mesh_soa(%s);"
                            % (
                                indent,
                                ", ".join(
                                    [
                                        "packed->n_packs(packed_block)",
                                        "packed->n_elements_per_pack(packed_block)",
                                        "domain.block->n_elements()",
                                        "mesh->n_nodes()",
                                        "packed->max_nodes_per_pack()",
                                        "proteus_elements",
                                        "owned_nodes_ptr->data()",
                                        "n_shared_nodes->data()",
                                        "ghost_ptr->data()",
                                        "ghost_idx->data()",
                                        "geom_metric_aos",
                                        *storage_args,
                                        *field_args,
                                    ]
                                ),
                            ),
                            "%s        }" % indent,
                            "%s        if (domain.element_type == smesh::PROTEUS_HEX8) {" % indent,
                            "%s          return laplace_proteus_hex8_private_metric_jacobian_action_packed_mesh_soa(%s);"
                            % (
                                indent,
                                ", ".join(
                                    [
                                        "packed->n_packs(packed_block)",
                                        "packed->n_elements_per_pack(packed_block)",
                                        "domain.block->n_elements()",
                                        "mesh->n_nodes()",
                                        "packed->max_nodes_per_pack()",
                                        "packed_elements->data()",
                                        "owned_nodes_ptr->data()",
                                        "n_shared_nodes->data()",
                                        "ghost_ptr->data()",
                                        "ghost_idx->data()",
                                        "geom_metric_aos",
                                        *storage_args,
                                        *field_args,
                                    ]
                                ),
                            ),
                            "%s        }" % indent,
                        ]
                        if not team
                        and material_name == "laplace"
                        and operation == "jacobian_action"
                        and dim == 3
                        and _c_abi_function_exists(
                            kernel_sources,
                            "laplace_proteus_hex8_private_metric_jacobian_action_packed_mesh_soa",
                        )
                        else []
                    ),
                    *(
                        [
                            "%s        if (domain.element_type == smesh::TET10) {" % indent,
                            "%s          return laplace_tet10_private_metric_jacobian_action_packed_mesh_soa(%s);"
                            % (
                                indent,
                                ", ".join(
                                    [
                                        "packed->n_packs(packed_block)",
                                        "packed->n_elements_per_pack(packed_block)",
                                        "domain.block->n_elements()",
                                        "mesh->n_nodes()",
                                        "packed->max_nodes_per_pack()",
                                        "packed_elements->data()",
                                        "owned_nodes_ptr->data()",
                                        "n_shared_nodes->data()",
                                        "ghost_ptr->data()",
                                        "ghost_idx->data()",
                                        "geom_metric_aos",
                                        *storage_args,
                                        *field_args,
                                    ]
                                ),
                            ),
                            "%s        }" % indent,
                        ]
                        if not team
                        and material_name == "laplace"
                        and operation == "jacobian_action"
                        and dim == 3
                        and _c_abi_function_exists(
                            kernel_sources,
                            "laplace_tet10_private_metric_jacobian_action_packed_mesh_soa",
                        )
                        else []
                    ),
                    "%s        return %s(%s);"
                    % (
                        indent, _entry_point_name(packed_affine), _with_stream(", ".join(
                            [
                                "domain.element_type",
                                "real_type",
                                "packed->n_packs(packed_block)",
                                "packed->n_elements_per_pack(packed_block)",
                                "domain.block->n_elements()",
                                "mesh->n_nodes()",
                                "packed->max_nodes_per_pack()",
                                "packed_elements->data()",
                                "owned_nodes_ptr->data()",
                                "n_shared_nodes->data()",
                                "ghost_ptr->data()",
                                "ghost_idx->data()",
                                *packed_affine_geometry_args,
                                *storage_args,
                                *field_args,
                            ]
                        )),
                    ),
                    "%s      }" % indent,
                    "%s    }" % indent,
                ]
            )
        if _c_abi_function_exists(kernel_sources, affine_aos_unit, public_only=True):
            lines.append(
                "%s    if ((%s) && storage[0] == real_t(1)) {"
                % (indent, unit_condition)
            )
            lines.append(
                "%s      return %s(%s);"
                % (
                    indent, _entry_point_name(affine_aos_unit), _with_stream(", ".join(
                        [
                            *common_args,
                            "geom_metric_aos",
                            *unit_field_args,
                        ]
                    )),
                )
            )
            lines.append("%s    }" % indent)
        if _c_abi_function_exists(kernel_sources, affine_aos, public_only=True):
            lines.append("%s    if (%s) {" % (indent, aos_condition))
            lines.append(
                "%s      return %s(%s);"
                % (
                    indent, _entry_point_name(affine_aos), _with_stream(", ".join(
                        [
                            *common_args,
                            "geom_metric_aos",
                            *storage_args,
                            *field_args,
                        ]
                    )),
                )
            )
            lines.append("%s    }" % indent)
        if _c_abi_function_exists(kernel_sources, affine_soa, public_only=True):
            lines.append(
                "%s    return %s(%s);"
                % (
                    indent, _entry_point_name(affine_soa), _with_stream(", ".join(
                        [
                            *common_args,
                            # The geometry this entry point takes, not the one
                            # its neighbours take.  A linear simplex Laplacian
                            # contracts two reference gradients, so its kernel
                            # asks for the symmetric gradient metric rather
                            # than the adjugate and determinant -- exactly as
                            # the packed branch above already works out for
                            # itself.  This branch did not, and passed five
                            # geometry arguments to a kernel taking three.
                            #
                            # It only shows when the metric form is the only
                            # form: generate laplace for TRI3 or TET4 alone and
                            # the wrapper does not compile.  Add any
                            # tensor-product element and the shared entry point
                            # becomes the adjugate form, so the unconditional
                            # spelling is right again and the defect hides.
                            *_affine_dispatch_geometry_args(
                                kernel_sources, affine_soa, dim
                            ),
                            *storage_args,
                            *field_args,
                        ]
                    )),
                )
            )
        else:
            lines.append(
                '%s    SFEM_ERROR("%s %s affine %dd dispatch was not generated\\n");'
                % (indent, material_name, operation, dim)
            )
            lines.append("%s    return SFEM_FAILURE;" % indent)
        lines.append("%s  }" % indent)
        if operation == "jacobian_action" and _c_abi_function_exists(
            kernel_sources, packed, public_only=True
        ):
            lines.extend(
                [
                    "%s  if (%simpl_->space->has_packed_mesh()) {" % (indent, packed_guard),
                    "%s    auto packed = impl_->space->packed_mesh();" % indent,
                    "%s    const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
                    "%s    if (packed_block >= 0) {" % indent,
                    "%s      auto packed_elements = packed->elements(packed_block);" % indent,
                    "%s      auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
                    "%s      auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
                    "%s      auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
                    "%s      auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
                    "%s      return %s(%s);"
                    % (
                        indent, _entry_point_name(packed), _with_stream(", ".join(
                            [
                                "domain.element_type",
                                "real_type",
                                "packed->n_packs(packed_block)",
                                "packed->n_elements_per_pack(packed_block)",
                                "domain.block->n_elements()",
                                "mesh->n_nodes()",
                                "packed->max_nodes_per_pack()",
                                "packed_elements->data()",
                                "owned_nodes_ptr->data()",
                                "n_shared_nodes->data()",
                                "ghost_ptr->data()",
                                "ghost_idx->data()",
                                "points",
                                *storage_args,
                                *field_args,
                            ]
                        )),
                    ),
                    "%s    }" % indent,
                    "%s  }" % indent,
                ]
            )
        if _c_abi_function_exists(kernel_sources, isop, public_only=True):
            lines.append(
                "%s  return %s(%s);"
                % (
                    indent, _entry_point_name(isop), _with_stream(", ".join(
                        [
                            *common_args,
                            "points",
                            *storage_args,
                            *field_args,
                        ]
                    )),
                )
            )
        else:
            lines.append(
                '%s  SFEM_ERROR("%s %s isoparametric %dd dispatch was not generated\\n");'
                % (indent, material_name, operation, dim)
            )
            lines.append("%s  return SFEM_FAILURE;" % indent)
        lines.append("%s}" % indent)
    lines.extend(
        [
            '%sSFEM_ERROR("%s %s does not support spatial dimension %%d\\n", dim);'
            % (indent, material_name, operation),
            "%sreturn SFEM_FAILURE;" % indent,
        ]
    )
    return "\n".join(resolve_kernel_constants(lines))


def _packed_two_pass_function(function):
    if "_packed_two_pass_" in function:
        return function
    return function.replace("_packed_", "_packed_two_pass_", 1)


def _packed_call_args_common():
    return [
        "packed->n_packs(packed_block)",
        "packed->n_elements_per_pack(packed_block)",
        "domain.block->n_elements()",
        "mesh->n_nodes()",
        "packed->max_nodes_per_pack()",
        "packed_elements->data()",
        "owned_nodes_ptr->data()",
        "n_shared_nodes->data()",
        "ghost_ptr->data()",
        "ghost_idx->data()",
    ]


def _packed_two_pass_extra_args():
    return [
        "packed->n_ghost_entries(packed_block)",
        "packed->n_ghost_reduce_rows(packed_block)",
        "ghost_reduce_ptr->data()",
        "ghost_reduce_idx->data()",
        "ghost_reduce_dest->data()",
        "impl_->packed_ghost_buf[packed_block]->data()",
    ]


def _with_runtime_type_argument(leading_args):
    """``leading_args`` with the runtime scalar type after the element type.

    The merged entry point takes it second, so every caller has to supply it
    there.  Doing it here rather than at each packed call site keeps the one
    rule in one place.
    """
    args = list(leading_args)
    if _RUNTIME_TYPE_ARGUMENT in args:
        return tuple(args)
    for index, arg in enumerate(args):
        if arg == "domain.element_type":
            args.insert(index + 1, _RUNTIME_TYPE_ARGUMENT)
            return tuple(args)
    return tuple(args)


def _hyperelastic_packed_return(indent, function, leading_args, trailing_args, kernel_sources):
    """leading_args usually ['domain.element_type']; trailing follows ghost_idx.

    `trailing_args` may be a callable taking the callee's name, for the same
    reason `_affine_dispatch_call_lines` takes one: a metric-geometry sibling
    takes different geometry from the plain dispatch, and each is asked what it
    takes.  A plain sequence is accepted unchanged, for the callers whose
    arguments do not depend on the callee.
    """
    metric = _metric_dispatch_name(function)
    elements = ()
    if _c_abi_function_exists(kernel_sources, metric, public_only=True):
        elements = _metric_dispatch_elements(kernel_sources, metric)
    lines = []
    if elements:
        lines.extend(
            [
                "%sif (%s) {"
                % (
                    indent,
                    " || ".join(
                        "domain.element_type == smesh::%s" % element
                        for element in elements
                    ),
                ),
                *_packed_return_lines(
                    indent + "  ", metric, leading_args, trailing_args, kernel_sources
                ),
                "%s}" % indent,
            ]
        )
    lines.extend(
        _packed_return_lines(indent, function, leading_args, trailing_args, kernel_sources)
    )
    return lines


def _packed_return_lines(indent, function, leading_args, trailing_args, kernel_sources):
    """One packed dispatch call, one-pass or two-pass as the operator asks."""
    trailing = (
        list(trailing_args(function)) if callable(trailing_args) else list(trailing_args)
    )
    two_pass = _packed_two_pass_function(function)
    leading_args = _with_runtime_type_argument(leading_args)
    base = list(leading_args) + _packed_call_args_common()
    one_call = ", ".join(base + trailing)
    if not _c_abi_function_exists(kernel_sources, two_pass, public_only=True):
        return ["%sreturn %s(%s);" % (indent, _entry_point_name(function), _with_stream(one_call))]
    two_trailing = (
        list(trailing_args(two_pass)) if callable(trailing_args) else trailing
    )
    two_call = ", ".join(
        list(leading_args)
        + _packed_call_args_common()
        + _packed_two_pass_extra_args()
        + two_trailing
    )
    return [
        "%sif (impl_->use_packed_two_pass) {" % indent,
        "%s  return %s(%s);" % (indent, _entry_point_name(two_pass), _with_stream(two_call)),
        "%s}" % indent,
        "%sreturn %s(%s);" % (indent, _entry_point_name(function), _with_stream(one_call)),
    ]


def _hyperelastic_gradient_dispatch_body(material_name, kernel_sources, gradient_dependencies_by_dim, indent, n_field_components_by_dim=None):
    lines = ["%sconst int dim = mesh->spatial_dimension();" % indent]
    emitted = False
    for dim in (2, 3):
        dependencies = gradient_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        prefix = "if" if not emitted else "else if"
        emitted = True
        components = _components((n_field_components_by_dim or {}).get(dim, dim))
        current_args = [str(arg) for arg in _energy_field_args(dependencies, components, current="x")]
        output_args = [str(arg) for arg in _energy_output_args(components)]
        affine = "%s_gradient_%dd_a_msoa" % (material_name, dim)
        affine_aos_unit = "%s_gradient_%dd_a_msoa_aos_unit" % (material_name, dim)
        isop = "%s_gradient_%dd_i_msoa" % (material_name, dim)
        lines.append("%s%s (dim == %d) {" % (indent, prefix, dim))
        lines.append(
            "%s  if (%s) {"
            % (
                indent,
                _affine_branch_condition(
                    kernel_sources,
                    "gradient_uses_affine",
                    (affine, _metric_dispatch_name(affine), affine_aos_unit),
                    isop,
                ),
            )
        )
        affine_aos_unit_elements = _c_abi_public_dispatch_case_elements(
            kernel_sources,
            affine_aos_unit,
        )
        if affine_aos_unit_elements:
            lines.append(
                "%s    if (adjugate_aos && (%s)) {"
                % (
                    indent,
                    _element_condition("domain.element_type", affine_aos_unit_elements),
                )
            )
            lines.append(
                "%s      return %s(%s);"
                % (
                    indent, _entry_point_name(affine_aos_unit), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "domain.block->n_elements()",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            "adjugate_aos",
                            "determinant",
                            *_c_abi_ordered_domain_parameter_args(
                                kernel_sources,
                                affine_aos_unit,
                                dependencies,
                            ),
                            *current_args,
                            *output_args,
                        ]
                    )),
                )
            )
            lines.append("%s    }" % indent)
        if _c_abi_function_exists(kernel_sources, affine, public_only=True):
            lines.extend(
                _affine_dispatch_call_lines(
                    kernel_sources,
                    affine,
                    indent + "    ",
                    lambda callee: ", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "domain.block->n_elements()",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            *_affine_geometry_call_args(kernel_sources, callee, dim),
                            *_c_abi_ordered_domain_parameter_args(
                                kernel_sources,
                                callee,
                                dependencies,
                            ),
                            *current_args,
                            *output_args,
                        ]
                    ),
                )
            )
        else:
            lines.append('%s    SFEM_ERROR("%s affine gradient %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s    return SFEM_FAILURE;" % indent)
        lines.append("%s  }" % indent)
        if _c_abi_function_exists(kernel_sources, isop, public_only=True):
            lines.append(
                "%s  return %s(%s);"
                % (
                    indent, _entry_point_name(isop), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "domain.block->n_elements()",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            "points",
                            *_c_abi_ordered_domain_parameter_args(
                                kernel_sources,
                                isop,
                                dependencies,
                            ),
                            *current_args,
                            *output_args,
                        ]
                    )),
                )
            )
        else:
            lines.append('%s  SFEM_ERROR("%s isoparametric gradient %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s  return SFEM_FAILURE;" % indent)
        lines.append("%s}" % indent)
    lines.extend(
        [
            '%sSFEM_ERROR("%s gradient does not support spatial dimension %%d\\n", dim);' % (indent, material_name),
            "%sreturn SFEM_FAILURE;" % indent,
        ]
    )
    return "\n".join(lines)


def _hyperelastic_objective_dispatch_body(material_name, kernel_sources, objective_dependencies_by_dim, indent, n_field_components_by_dim=None):
    lines = ["%sconst int dim = mesh->spatial_dimension();" % indent]
    emitted = False
    emitted_dims = []
    for dim in (2, 3):
        dependencies = objective_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        prefix = "if" if not emitted else "else if"
        emitted = True
        emitted_dims.append(dim)
        components = _components((n_field_components_by_dim or {}).get(dim, dim))
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        current_args = [str(arg) for arg in _energy_field_args(dependencies, components, current="x")]
        affine = "%s_objective_%dd_a_msoa" % (material_name, dim)
        isop = "%s_objective_%dd_i_msoa" % (material_name, dim)
        lines.append("%s%s (dim == %d) {" % (indent, prefix, dim))
        lines.append(
            "%s  if (%s) {"
            % (
                indent,
                _affine_branch_condition(
                    kernel_sources,
                    "objective_uses_affine",
                    (affine, _metric_dispatch_name(affine)),
                    isop,
                ),
            )
        )
        if _c_abi_function_exists(kernel_sources, affine, public_only=True):
            lines.append(
                "%s    status = %s(%s);"
                % (
                    indent, _entry_point_name(affine), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "nelements",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            *_affine_geometry_call_args(kernel_sources, affine, dim),
                            *parameter_args,
                            *current_args,
                            _element_values_pointer(),
                        ]
                    )),
                )
            )
        else:
            lines.append('%s    SFEM_ERROR("%s affine objective %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s    return SFEM_FAILURE;" % indent)
        lines.append("%s  } else {" % indent)
        if _c_abi_function_exists(kernel_sources, isop, public_only=True):
            lines.append(
                "%s    status = %s(%s);"
                % (
                    indent, _entry_point_name(isop), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "nelements",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            "points",
                            *parameter_args,
                            *current_args,
                            _element_values_pointer(),
                        ]
                    )),
                )
            )
        else:
            lines.append('%s    SFEM_ERROR("%s isoparametric objective %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s    return SFEM_FAILURE;" % indent)
        lines.append("%s  }" % indent)
        lines.append("%s}" % indent)
    unsupported_condition = " && ".join("dim != %d" % dim for dim in emitted_dims) or "true"
    lines.extend(
        [
            '%sif (%s) {' % (indent, unsupported_condition),
            '%s  SFEM_ERROR("%s objective does not support spatial dimension %%d\\n", dim);' % (indent, material_name),
            "%s  return SFEM_FAILURE;" % indent,
            "%s}" % indent,
        ]
    )
    return "\n".join(lines)


def _hyperelastic_objective_steps_dispatch_body(material_name, kernel_sources, objective_dependencies_by_dim, indent, n_field_components_by_dim=None):
    lines = ["%sconst int dim = mesh->spatial_dimension();" % indent]
    emitted = False
    emitted_dims = []
    for dim in (2, 3):
        dependencies = objective_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        prefix = "if" if not emitted else "else if"
        emitted = True
        emitted_dims.append(dim)
        components = _components((n_field_components_by_dim or {}).get(dim, dim))
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        current_args = [str(arg) for arg in _energy_field_args(dependencies, components, current="x")]
        direction_args = [str(len(components)), _offsets("h", components)]
        affine = "%s_objective_steps_%dd_a_msoa" % (material_name, dim)
        isop = "%s_objective_steps_%dd_i_msoa" % (material_name, dim)
        lines.append("%s%s (dim == %d) {" % (indent, prefix, dim))
        lines.append(
            "%s  if (%s) {"
            % (
                indent,
                _affine_branch_condition(
                    kernel_sources,
                    "objective_uses_affine",
                    (affine, _metric_dispatch_name(affine)),
                    isop,
                ),
            )
        )
        if _c_abi_function_exists(kernel_sources, affine, public_only=True):
            lines.extend(
                _affine_dispatch_status_lines(
                    kernel_sources,
                    affine,
                    indent + "    ",
                    lambda callee: ", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "nelements",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            *_affine_geometry_call_args(kernel_sources, callee, dim),
                            *parameter_args,
                            *current_args,
                            *direction_args,
                            "nsteps",
                            _steps_pointer(),
                            _element_values_pointer(),
                        ]
                    ),
                )
            )
        else:
            lines.append('%s    SFEM_ERROR("%s affine objective_steps %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s    return SFEM_FAILURE;" % indent)
        lines.append("%s  } else {" % indent)
        if _c_abi_function_exists(kernel_sources, isop, public_only=True):
            lines.append(
                "%s    status = %s(%s);"
                % (
                    indent, _entry_point_name(isop), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "nelements",
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            "points",
                            *parameter_args,
                            *current_args,
                            *direction_args,
                            "nsteps",
                            _steps_pointer(),
                            _element_values_pointer(),
                        ]
                    )),
                )
            )
        else:
            lines.append('%s    SFEM_ERROR("%s isoparametric objective_steps %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s    return SFEM_FAILURE;" % indent)
        lines.append("%s  }" % indent)
        lines.append("%s}" % indent)
    unsupported_condition = " && ".join("dim != %d" % dim for dim in emitted_dims) or "true"
    lines.extend(
        [
            '%sif (%s) {' % (indent, unsupported_condition),
            '%s  SFEM_ERROR("%s objective_steps does not support spatial dimension %%d\\n", dim);' % (indent, material_name),
            "%s  return SFEM_FAILURE;" % indent,
            "%s}" % indent,
        ]
    )
    return "\n".join(lines)


def _hyperelastic_apply_dispatch_body(material_name, kernel_sources, apply_dependencies_by_dim, indent, n_field_components_by_dim=None, tail=""):
    lines = [
        "%sconst int dim = mesh->spatial_dimension();" % indent,
    ]
    for dim in (2, 3):
        prefix = "if" if dim == 2 else "else if"
        dependencies = apply_dependencies_by_dim.get(dim)
        uses_current = getattr(dependencies, "current", True)
        uses_direction = getattr(dependencies, "direction", True)
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        # The stride and the offsets are the field's component count, not the
        # spatial dimension: one array per component of the field being applied.
        n_components = (n_field_components_by_dim or {}).get(dim, dim)
        current_args = ([str(n_components)] + ["x + %d" % d for d in range(n_components)]) if uses_current else []
        direction_args = ([str(n_components)] + ["h + %d" % d for d in range(n_components)]) if uses_direction else []
        output_args = [str(n_components)] + ["out + %d" % d for d in range(n_components)]
        team = tail == ABI_TEAM_TAIL
        element_range_args = list(_TEAM_RANGE_ARGUMENTS) if team else []
        packed_guard = _TEAM_PACKED_GUARD if team else ""
        affine = "%s_apply_%dd_a_msoa%s" % (material_name, dim, tail)
        isop = "%s_apply_%dd_i_msoa%s" % (material_name, dim, tail)
        packed = "%s_apply_packed_%dd_i_msoa%s" % (material_name, dim, tail)
        packed_affine = "%s_apply_packed_%dd_a_msoa%s" % (material_name, dim, tail)
        lines.append("%s%s (dim == %d) {" % (indent, prefix, dim))
        lines.append(
            "%s  if (%s) {"
            % (
                indent,
                _affine_branch_condition(
                    kernel_sources,
                    "apply_uses_affine",
                    (affine, _metric_dispatch_name(affine)),
                    isop,
                ),
            )
        )
        if _c_abi_function_exists(kernel_sources, affine, public_only=True):
            if _c_abi_function_exists(kernel_sources, packed_affine, public_only=True):
                lines.extend(
                    [
                        "%s    if (%simpl_->space->has_packed_mesh()) {" % (indent, packed_guard),
                        "%s      auto packed = impl_->space->packed_mesh();" % indent,
                        "%s      const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
                        "%s      if (packed_block >= 0) {" % indent,
                        "%s        auto packed_elements = packed->elements(packed_block);" % indent,
                        "%s        auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
                        "%s        auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
                        "%s        auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
                        "%s        auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
                        "%s        auto ghost_reduce_ptr = packed->ghost_reduce_ptr(packed_block);" % indent,
                        "%s        auto ghost_reduce_idx = packed->ghost_reduce_idx(packed_block);" % indent,
                        "%s        auto ghost_reduce_dest = packed->ghost_reduce_dest(packed_block);" % indent,
                    ]
                )
                lines.extend(
                    _hyperelastic_packed_return(
                        indent + "        ",
                        packed_affine,
                        ["domain.element_type"],
                        lambda callee: [
                            *_affine_geometry_call_args(kernel_sources, callee, dim),
                            *parameter_args,
                            *current_args,
                            *direction_args,
                            *output_args,
                        ],
                        kernel_sources,
                    )
                )
                lines.extend(
                    [
                        "%s      }" % indent,
                        "%s    }" % indent,
                    ]
                )
            lines.extend(
                _affine_dispatch_call_lines(
                    kernel_sources,
                    affine,
                    indent + "    ",
                    lambda callee: ", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "domain.block->n_elements()",
                            *element_range_args,
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            *_affine_geometry_call_args(kernel_sources, callee, dim),
                            *parameter_args,
                            *current_args,
                            *direction_args,
                            *output_args,
                        ]
                    ),
                )
            )
        else:
            lines.append('%s    SFEM_ERROR("%s affine apply %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s    return SFEM_FAILURE;" % indent)
        lines.append("%s  }" % indent)
        if _c_abi_function_exists(kernel_sources, packed, public_only=True):
            lines.extend(
                [
                    "%s  if (%simpl_->space->has_packed_mesh()) {" % (indent, packed_guard),
                    "%s    auto packed = impl_->space->packed_mesh();" % indent,
                    "%s    const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
                    "%s    if (packed_block >= 0) {" % indent,
                    "%s      auto packed_elements = packed->elements(packed_block);" % indent,
                    "%s      auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
                    "%s      auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
                    "%s      auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
                    "%s      auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
                    "%s      auto ghost_reduce_ptr = packed->ghost_reduce_ptr(packed_block);" % indent,
                    "%s      auto ghost_reduce_idx = packed->ghost_reduce_idx(packed_block);" % indent,
                    "%s      auto ghost_reduce_dest = packed->ghost_reduce_dest(packed_block);" % indent,
                ]
            )
            lines.extend(
                _hyperelastic_packed_return(
                    indent + "      ",
                    packed,
                    ["domain.element_type"],
                    [
                        "points",
                        *parameter_args,
                        *current_args,
                        *direction_args,
                        *output_args,
                    ],
                    kernel_sources,
                )
            )
            lines.extend(
                [
                    "%s    }" % indent,
                    "%s  }" % indent,
                ]
            )
        if _c_abi_function_exists(kernel_sources, isop, public_only=True):
            lines.append(
                "%s  return %s(%s);"
                % (
                    indent, _entry_point_name(isop), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "domain.block->n_elements()",
                            *element_range_args,
                            "mesh->n_nodes()",
                            "element_connectivity(domain)",
                            "points",
                            *parameter_args,
                            *current_args,
                            *direction_args,
                            *output_args,
                        ]
                    )),
                )
            )
        else:
            lines.append('%s  SFEM_ERROR("%s isoparametric apply %dd dispatch was not generated\\n");' % (indent, material_name, dim))
            lines.append("%s  return SFEM_FAILURE;" % indent)
        lines.append("%s}" % indent)
    lines.extend(
        [
            '%sSFEM_ERROR("%s apply does not support spatial dimension %%d\\n", dim);' % (indent, material_name),
            "%sreturn SFEM_FAILURE;" % indent,
        ]
    )
    return "\n".join(lines)


def _hyperelastic_gradient_packed_dispatch_body(material_name, kernel_sources, gradient_dependencies_by_dim, indent, n_field_components_by_dim=None):
    # The packed route takes the element's mode as the preamble does: the flag, widened by the
    # elements with only an affine kernel (TET4 and TRI3, whose geometry the preamble caches).
    affine = _affine_preamble_condition(kernel_sources, material_name, ("gradient",), "gradient_uses_affine")
    affine_lines = [
        "%sif ((%s) && impl_->space->has_packed_mesh()) {" % (indent, affine),
        "%s  auto packed = impl_->space->packed_mesh();" % indent,
        "%s  const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
        "%s  if (packed_block >= 0) {" % indent,
        "%s    auto packed_elements = packed->elements(packed_block);" % indent,
        "%s    auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
        "%s    auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
        "%s    auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
        "%s    auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
        "%s    auto ghost_reduce_ptr = packed->ghost_reduce_ptr(packed_block);" % indent,
        "%s    auto ghost_reduce_idx = packed->ghost_reduce_idx(packed_block);" % indent,
        "%s    auto ghost_reduce_dest = packed->ghost_reduce_dest(packed_block);" % indent,
        "%s    const int dim = mesh->spatial_dimension();" % indent,
    ]
    emitted_affine = False
    for dim in (2, 3):
        dependencies = gradient_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        function = "%s_gradient_packed_%dd_a_msoa" % (material_name, dim)
        if not _c_abi_function_exists(kernel_sources, function, public_only=True):
            continue
        prefix = "if" if not emitted_affine else "else if"
        emitted_affine = True
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        current_args = (
            [str(_packed_n_components(n_field_components_by_dim, dim))] + ["x + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
            if getattr(dependencies, "current", True)
            else []
        )
        output_args = [str(_packed_n_components(n_field_components_by_dim, dim))] + ["out + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
        affine_lines.append("%s    %s (dim == %d) {" % (indent, prefix, dim))
        affine_lines.extend(
            _hyperelastic_packed_return(
                indent + "      ",
                function,
                ["domain.element_type"],
                lambda callee: [
                    *_affine_geometry_call_args(kernel_sources, callee, dim),
                    *parameter_args,
                    *current_args,
                    *output_args,
                ],
                kernel_sources,
            )
        )
        affine_lines.append("%s    }" % indent)
    affine_lines.extend(
        [
            "%s  }" % indent,
            "%s}" % indent,
        ]
    )
    lines = [
        "%sif (!(%s) && impl_->space->has_packed_mesh()) {" % (indent, affine),
        "%s  auto packed = impl_->space->packed_mesh();" % indent,
        "%s  const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
        "%s  if (packed_block >= 0) {" % indent,
        "%s    auto packed_elements = packed->elements(packed_block);" % indent,
        "%s    auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
        "%s    auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
        "%s    auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
        "%s    auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
        "%s    auto ghost_reduce_ptr = packed->ghost_reduce_ptr(packed_block);" % indent,
        "%s    auto ghost_reduce_idx = packed->ghost_reduce_idx(packed_block);" % indent,
        "%s    auto ghost_reduce_dest = packed->ghost_reduce_dest(packed_block);" % indent,
        "%s    const int dim = mesh->spatial_dimension();" % indent,
    ]
    emitted = False
    for dim in (2, 3):
        dependencies = gradient_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        function = "%s_gradient_packed_%dd_i_msoa" % (material_name, dim)
        if not _c_abi_function_exists(kernel_sources, function, public_only=True):
            continue
        emitted = True
        prefix = "if" if emitted and not any("if (dim ==" in line for line in lines) else "else if"
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        current_args = (
            [str(_packed_n_components(n_field_components_by_dim, dim))] + ["x + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
            if getattr(dependencies, "current", True)
            else []
        )
        output_args = [str(_packed_n_components(n_field_components_by_dim, dim))] + ["out + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
        lines.append("%s    %s (dim == %d) {" % (indent, prefix, dim))
        lines.extend(
            _hyperelastic_packed_return(
                indent + "      ",
                function,
                ["domain.element_type"],
                [
                    "points",
                    *parameter_args,
                    *current_args,
                    *output_args,
                ],
                kernel_sources,
            )
        )
        lines.append("%s    }" % indent)
    lines.extend(
        [
            "%s  }" % indent,
            "%s}" % indent,
        ]
    )
    packed_blocks = []
    if emitted_affine:
        packed_blocks.append("\n".join(affine_lines))
    if emitted:
        packed_blocks.append("\n".join(lines))
    return "\n".join(packed_blocks)


def _hyperelastic_objective_steps_packed_dispatch_body(material_name, kernel_sources, apply_dependencies_by_dim, indent, n_field_components_by_dim=None):
    # As the gradient's: the preamble's mode, the flag widened by the affine-only elements.
    affine = _affine_preamble_condition(
        kernel_sources, material_name, ("objective", "objective_steps"), "objective_uses_affine"
    )
    affine_lines = [
        "%sif ((%s) && impl_->space->has_packed_mesh()) {" % (indent, affine),
        "%s  auto packed = impl_->space->packed_mesh();" % indent,
        "%s  const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
        "%s  if (packed_block >= 0) {" % indent,
        "%s    auto packed_elements = packed->elements(packed_block);" % indent,
        "%s    auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
        "%s    auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
        "%s    auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
        "%s    auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
        "%s    const int dim = mesh->spatial_dimension();" % indent,
    ]
    emitted_affine = False
    for dim in (2, 3):
        dependencies = apply_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        function = "%s_objective_steps_packed_%dd_a_msoa" % (material_name, dim)
        if not _c_abi_function_exists(kernel_sources, function, public_only=True):
            continue
        prefix = "if" if not emitted_affine else "else if"
        emitted_affine = True
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        current_args = (
            [str(_packed_n_components(n_field_components_by_dim, dim))] + ["x + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
            if getattr(dependencies, "current", True)
            else []
        )
        direction_args = [str(_packed_n_components(n_field_components_by_dim, dim))] + ["h + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
        affine_lines.extend(
            [
                "%s    %s (dim == %d) {" % (indent, prefix, dim),
                "%s      status = %s(%s);" % (
                    indent, _entry_point_name(function), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "packed->n_packs(packed_block)",
                            "packed->n_elements_per_pack(packed_block)",
                            "domain.block->n_elements()",
                            "mesh->n_nodes()",
                            "packed->max_nodes_per_pack()",
                            "packed_elements->data()",
                            "owned_nodes_ptr->data()",
                            "n_shared_nodes->data()",
                            "ghost_ptr->data()",
                            "ghost_idx->data()",
                            *_affine_geometry_call_args(kernel_sources, function, dim),
                            *parameter_args,
                            *current_args,
                            *direction_args,
                            "nsteps",
                            _steps_pointer(),
                            _element_values_pointer(),
                        ]
                    )),
                ),
                "%s    }" % indent,
            ]
        )
    affine_lines.extend(
        [
            "%s  }" % indent,
            "%s}" % indent,
        ]
    )
    lines = [
        "%sif (!(%s) && impl_->space->has_packed_mesh()) {" % (indent, affine),
        "%s  auto packed = impl_->space->packed_mesh();" % indent,
        "%s  const int packed_block = packed_block_id_for_domain(*packed, domain);" % indent,
        "%s  if (packed_block >= 0) {" % indent,
        "%s    auto packed_elements = packed->elements(packed_block);" % indent,
        "%s    auto owned_nodes_ptr = packed->owned_nodes_ptr(packed_block);" % indent,
        "%s    auto n_shared_nodes = packed->n_shared(packed_block);" % indent,
        "%s    auto ghost_ptr = packed->ghost_ptr(packed_block);" % indent,
        "%s    auto ghost_idx = packed->ghost_idx(packed_block);" % indent,
        "%s    const int dim = mesh->spatial_dimension();" % indent,
    ]
    emitted = False
    for dim in (2, 3):
        dependencies = apply_dependencies_by_dim.get(dim)
        if dependencies is None:
            continue
        function = "%s_objective_steps_packed_%dd_i_msoa" % (material_name, dim)
        if not _c_abi_function_exists(kernel_sources, function, public_only=True):
            continue
        emitted = True
        prefix = "if" if emitted and not any("if (dim ==" in line for line in lines) else "else if"
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        current_args = (
            [str(_packed_n_components(n_field_components_by_dim, dim))] + ["x + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
            if getattr(dependencies, "current", True)
            else []
        )
        direction_args = (
            [str(_packed_n_components(n_field_components_by_dim, dim))] + ["h + %d" % d for d in range(_packed_n_components(n_field_components_by_dim, dim))]
        )
        lines.extend(
            [
                "%s    %s (dim == %d) {" % (indent, prefix, dim),
                "%s      status = %s(%s);" % (
                    indent, _entry_point_name(function), _with_stream(", ".join(
                        [
                            "domain.element_type",
                            "real_type",
                            "packed->n_packs(packed_block)",
                            "packed->n_elements_per_pack(packed_block)",
                            "domain.block->n_elements()",
                            "mesh->n_nodes()",
                            "packed->max_nodes_per_pack()",
                            "packed_elements->data()",
                            "owned_nodes_ptr->data()",
                            "n_shared_nodes->data()",
                            "ghost_ptr->data()",
                            "ghost_idx->data()",
                            "points",
                            *parameter_args,
                            *current_args,
                            *direction_args,
                            "nsteps",
                            _steps_pointer(),
                            _element_values_pointer(),
                        ]
                    )),
                ),
                "%s    }" % indent,
            ]
        )
    lines.extend(
        [
            "%s  }" % indent,
            "%s}" % indent,
        ]
    )
    packed_blocks = []
    if emitted_affine:
        packed_blocks.append("\n".join(affine_lines))
    if emitted:
        packed_blocks.append("\n".join(lines))
    return "\n".join(packed_blocks)


def _hyperelastic_hessian_dispatch_body(material_name, operation, kernel_sources, apply_dependencies_by_dim, tail_args, indent, n_field_components_by_dim=None, projected=False):
    # `projected`: the BSR assembly goes to its `hessian_bsr_psd` twin where the
    # operator's projection is on (`_projected_tangent_elements`).
    lines = []
    # Assembly takes the element's own geometry, like every other kernel.  An
    # element with no isoparametric kernel assembles through its affine one,
    # which reads the adjugate the operator has already cached rather than
    # rebuilding it from the coordinates -- the second spelling of the same
    # Jacobian that ISSUES.md item 1 objects to.
    affine_by_dim = {
        dim: _c_abi_public_dispatch_case_elements(
            kernel_sources, "%s_%s_%dd_a_msoa" % (material_name, operation, dim)
        )
        if _c_abi_function_exists(
            kernel_sources,
            "%s_%s_%dd_a_msoa" % (material_name, operation, dim),
            public_only=True,
        )
        else ()
        for dim in (2, 3)
    }
    affine_elements = tuple(
        element for dim in (2, 3) for element in affine_by_dim[dim]
    )
    if affine_elements:
        lines.extend(
            [
                "%sconst geom_t *const *adjugate = nullptr;" % indent,
                "%sconst geom_t *determinant = nullptr;" % indent,
                "%sif (%s) {"
                % (indent, _element_condition("domain.element_type", affine_elements)),
                "%s  auto cache = std::static_pointer_cast<AffineGeometryCache>(" % indent,
                "%s      domain.user_data);" % indent,
                "%s  if (!cache || !cache->jacobian_soa) {" % indent,
                '%s    SFEM_ERROR("%s affine %s requires cached geometry\\n");'
                % (indent, material_name, operation),
                "%s    return SFEM_FAILURE;" % indent,
                "%s  }" % indent,
                "%s  adjugate = reinterpret_cast<const geom_t *const *>(" % indent,
                "%s      cache->jacobian_soa->adjugate_components());" % indent,
                "%s  determinant = reinterpret_cast<const geom_t *>(" % indent,
                "%s      cache->jacobian_soa->jacobian_determinant()->data());" % indent,
                "%s}" % indent,
            ]
        )
    lines.append("%sconst int dim = mesh->spatial_dimension();" % indent)
    for dim in (2, 3):
        prefix = "if" if dim == 2 else "else if"
        function = "%s_%s_%dd_i_msoa" % (
            material_name,
            operation,
            dim,
        )
        affine_function = "%s_%s_%dd_a_msoa" % (material_name, operation, dim)
        dependencies = apply_dependencies_by_dim.get(dim)
        parameter_args = list(_dependency_domain_parameter_args(dependencies))
        # The stride and the offsets are the field's component count, not the
        # spatial dimension.  They coincide for a displacement, which is every
        # energy this dispatch had until a scalar field reached it and read
        # two streams past the end of its own.
        n_components = _packed_n_components(n_field_components_by_dim, dim)
        current_args = (
            [str(n_components)] + ["current + %d" % d for d in range(n_components)]
            if getattr(dependencies, "current", True)
            else []
        )
        lines.append("%s%s (dim == %d) {" % (indent, prefix, dim))
        if affine_by_dim[dim]:
            lines.append(
                "%s  if (%s) {"
                % (
                    indent,
                    _element_condition("domain.element_type", affine_by_dim[dim]),
                )
            )
            affine_arguments = _with_stream(", ".join(
                [
                    "domain.element_type",
                    *_runtime_type_arguments(operation),
                    "domain.block->n_elements()",
                    "mesh->n_nodes()",
                    "element_connectivity(domain)",
                    *_affine_geometry_call_args(
                        kernel_sources, affine_function, dim
                    ),
                    *parameter_args,
                    *current_args,
                    *tail_args,
                    *_node_to_element_args(kernel_sources, affine_function),
                ]
            ))
            projected_affine = "%s_%s_psd_%dd_a_msoa" % (material_name, operation, dim)
            if projected and _c_abi_function_exists(kernel_sources, projected_affine, public_only=True):
                lines.extend(
                    [
                        "%s    if (impl_->project_tangent) {" % indent,
                        "%s      return %s(%s);" % (indent, _entry_point_name(projected_affine), affine_arguments),
                        "%s    }" % indent,
                    ]
                )
            lines.append("%s    return %s(%s);" % (indent, _entry_point_name(affine_function), affine_arguments))
            lines.append("%s  }" % indent)
        if _c_abi_function_exists(kernel_sources, function, public_only=True):
            arguments = _with_stream(", ".join(
                [
                    "domain.element_type",
                    *_runtime_type_arguments(operation),
                    "domain.block->n_elements()",
                    "mesh->n_nodes()",
                    "element_connectivity(domain)",
                    "points",
                    *parameter_args,
                    *current_args,
                    *tail_args,
                    *_node_to_element_args(kernel_sources, function),
                ]
            ))
            projected_function = "%s_%s_psd_%dd_i_msoa" % (material_name, operation, dim)
            if projected and _c_abi_function_exists(kernel_sources, projected_function, public_only=True):
                lines.extend(
                    [
                        "%s  if (impl_->project_tangent) {" % indent,
                        "%s    return %s(%s);" % (indent, _entry_point_name(projected_function), arguments),
                        "%s  }" % indent,
                    ]
                )
            lines.append("%s  return %s(%s);" % (indent, _entry_point_name(function), arguments))
        elif not affine_by_dim[dim]:
            lines.append('%s  SFEM_ERROR("%s %s %dd dispatch was not generated\\n");' % (indent, material_name, operation, dim))
            lines.append("%s  return SFEM_FAILURE;" % indent)
        else:
            lines.append('%s  SFEM_ERROR("%s %s does not support element type %%d\\n", domain.element_type);' % (indent, material_name, operation))
            lines.append("%s  return SFEM_FAILURE;" % indent)
        lines.append("%s}" % indent)
    lines.extend(
        [
            '%sSFEM_ERROR("%s %s does not support spatial dimension %%d\\n", dim);' % (indent, material_name, operation),
            "%sreturn SFEM_FAILURE;" % indent,
        ]
    )
    return "\n".join(lines)


def _hyperelastic_hessian_current_parameter(apply_dependencies_by_dim):
    """Name the state parameter only where the body goes on to read it.

    A hessian that ignores the state still has to accept it -- the signature is
    fixed by the virtual it overrides -- but naming what nothing reads is what
    `-Wextra -Werror` rejects, and the discard that used to silence it said the
    same thing twice.
    """
    # Every hessian in this wrapper forwards the state to the time scheme's
    # term before assembling its own, so the parameter is always read and
    # always named.  It used to be left anonymous where the material's own body
    # ignored it, which `-Wextra -Werror` required.
    del apply_dependencies_by_dim
    return "const real_t *const x"


def _hyperelastic_hessian_current_prologue(op_name, operation, apply_dependencies_by_dim):
    uses_current = any(
        bool(getattr(dependencies, "current", False))
        for dependencies in apply_dependencies_by_dim.values()
    )
    if not uses_current:
        return ""
    return "\n".join(
        (
            "    const real_t *const current = x;",
            "    if (!current) {",
            '      SFEM_ERROR("%s::%s requires a current state\\n");'
            % (op_name, operation),
            "      return SFEM_FAILURE;",
            "    }",
        )
    )


def _dual_case(element, flag, affine_function, affine_arguments, isoparametric_function, isoparametric_arguments):
    return """%(cases)s
          return impl_->%(flag)s ? %(affine_function)s(%(affine_arguments)s) : %(isoparametric_function)s(%(isoparametric_arguments)s);""" % {
        "cases": _mesh_case_labels(element, "        "),
        "flag": flag,
        "affine_function": affine_function,
        "affine_arguments": affine_arguments,
        "isoparametric_function": isoparametric_function,
        "isoparametric_arguments": isoparametric_arguments,
    }


def _dual_aos_unit_case(
    element,
    flag,
    affine_aos_function,
    affine_aos_arguments,
    affine_function,
    affine_arguments,
    isoparametric_function,
    isoparametric_arguments,
):
    return """%(cases)s
          if (impl_->%(flag)s) {
            return adjugate_aos ? %(affine_aos_function)s(%(affine_aos_arguments)s) : %(affine_function)s(%(affine_arguments)s);
          }
          return %(isoparametric_function)s(%(isoparametric_arguments)s);""" % {
        "cases": _mesh_case_labels(element, "        "),
        "flag": flag,
        "affine_aos_function": affine_aos_function,
        "affine_aos_arguments": affine_aos_arguments,
        "affine_function": affine_function,
        "affine_arguments": affine_arguments,
        "isoparametric_function": isoparametric_function,
        "isoparametric_arguments": isoparametric_arguments,
    }


def _dual_status_case(element, affine_function, affine_arguments, isoparametric_function, isoparametric_arguments):
    return """%(cases)s
          status = impl_->objective_uses_affine ? %(affine_function)s(%(affine_arguments)s) : %(isoparametric_function)s(%(isoparametric_arguments)s);
          break;""" % {
        "cases": _mesh_case_labels(element, "        "),
        "affine_function": affine_function,
        "affine_arguments": affine_arguments,
        "isoparametric_function": isoparametric_function,
        "isoparametric_arguments": isoparametric_arguments,
    }


def _seed_lines(defaults):
    return "\n".join(
        '      parameters.set_value("%s", %.17g);' % (name, value)
        for name, value in defaults
    )


def _yaml_helpers(material):
    defaults = material.parameter_defaults
    nparameters = len(defaults)
    storage_size = max(1, nparameters)
    names = ", ".join('"%s"' % name for name, _ in defaults) or "nullptr"
    default_lines = []
    for i, (_, value) in enumerate(defaults):
        default_lines.append("      values[%d] = %.17g;" % (i, value))
    if not default_lines:
        default_lines.append("      values[0] = 0;")
    return """        struct AffineOption {
      const char *name;
      bool       *flag;
    };

    inline bool set_affine_option(const std::string &name,
                                      const bool val,
                                      const AffineOption *const options,
                                      const int n_options) {
      if (name == "ASSUME_AFFINE" || name == "assume_affine") {
        for (int i = 0; i < n_options; ++i) {
          *options[i].flag = val;
        }
        return true;
      }
      bool matched = false;
      for (int i = 0; i < n_options; ++i) {
        if (name == options[i].name) {
          *options[i].flag = val;
          matched = true;
        }
      }
      return matched;
    }

    [[maybe_unused]] void material_defaults(real_t *const values) {
%(default_lines)s
    }

    // derefine copies the parameters by name, with or without YAML.
    [[maybe_unused]] constexpr int N_DEFINED_MATERIAL_PARAMETERS = %(nparameters)d;
    [[maybe_unused]] constexpr int N_MATERIAL_PARAMETERS = %(storage_size)d;
    [[maybe_unused]] static const char *const MATERIAL_PARAMETER_NAMES[N_MATERIAL_PARAMETERS] = {%(names)s};

#ifdef SFEM_ENABLE_RYAML

    bool yaml_read_real(const ryml::ConstNodeRef &node,
              const char *const key,
              real_t &value) {
      if (!node.has_child(key)) {
        return false;
      }
      node[key].load(&value);
      return true;
    }

    bool yaml_read_parameter(const ryml::ConstNodeRef &node,
                                 const char *const key,
                                 real_t &value) {
      if (yaml_read_real(node, key, value)) {
        return true;
      }
      if (node.has_child("parameters") &&
        yaml_read_real(node["parameters"], key, value)) {
        return true;
      }
      if (node.has_child("material") &&
        yaml_read_real(node["material"], key, value)) {
        return true;
      }
      return false;
    }

    std::string yaml_read_string(const ryml::ConstNodeRef &node) {
      const auto value = node.val();
      return std::string(value.str, value.len);
    }

    void copy_material_parameters(const real_t *const src,
                                      real_t *const dst) {
      for (int i = 0; i < N_MATERIAL_PARAMETERS; ++i) {
        dst[i] = src[i];
      }
    }

    bool material_from_yaml(const ryml::ConstNodeRef &node,
                const real_t *const base,
                real_t *const values) {
      copy_material_parameters(base, values);
      bool changed = false;
      bool read[N_MATERIAL_PARAMETERS] = {false};
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        read[i] = yaml_read_parameter(node,
                                               MATERIAL_PARAMETER_NAMES[i],
                                               values[i]);
        changed |= read[i];
      }
%(lame_from_engineering)s      return changed;
    }

    void set_material(MultiDomainOp &domains,
                          const real_t *const values) {
      for (auto &entry : domains.domains()) {
        for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
          entry.second.parameters->set_value(MATERIAL_PARAMETER_NAMES[i],
                                                       values[i]);
        }
      }
    }

    void set_material_in_block(MultiDomainOp &domains,
                                   const std::string &block_name,
                                   const real_t *const values) {
      for (int i = 0; i < N_DEFINED_MATERIAL_PARAMETERS; ++i) {
        domains.set_value_in_block(block_name,
                                           MATERIAL_PARAMETER_NAMES[i],
                                           values[i]);
      }
    }

    bool yaml_read_bool(const ryml::ConstNodeRef &node,
              const char *const key,
              bool &value) {
      if (!node.has_child(key)) {
        return false;
      }
      int raw = value ? 1 : 0;
      node[key].load(&raw);
      value = raw != 0;
      return true;
    }

    inline void read_affine_options(const ryml::ConstNodeRef &node,
                    const AffineOption *const options,
                    const int n_options) {
      bool all = true;
      for (int i = 0; i < n_options; ++i) {
        all = all && *options[i].flag;
      }
      if (yaml_read_bool(node, "ASSUME_AFFINE", all) ||
        yaml_read_bool(node, "assume_affine", all)) {
        for (int i = 0; i < n_options; ++i) {
          *options[i].flag = all;
        }
      }
      for (int i = 0; i < n_options; ++i) {
        yaml_read_bool(node, options[i].name, *options[i].flag);
      }
    }
#endif  // SFEM_ENABLE_RYAML""" % {
        "nparameters": nparameters,
        "storage_size": storage_size,
        "names": names,
        "default_lines": "\n".join(default_lines),
        "lame_from_engineering": _lame_from_engineering_lines(
            [name for name, _ in defaults], material.small_strain_lame
        ),
    }


def _lame_combination(coefficients):
    """The C++ sum of (of mu, of lambda), each the expression of a standard Lame parameter."""
    lame = (
        "young_modulus / (2 * (1 + poisson_ratio))",
        "young_modulus * poisson_ratio / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio))",
    )
    return " + ".join(
        text if factor == 1 else "real_t(%.17g) * %s" % (factor, text)
        for factor, text in zip(coefficients, lame)
        if factor != 0
    )


def _lame_from_engineering_lines(names, small_strain_lame):
    """`material_from_yaml`'s reading of Young's modulus and Poisson's ratio, for a material whose
    parameters include the Lame pair (mu, lmbda): engineering data comes as E and nu. Nothing for
    the others."""
    if "mu" not in names or "lmbda" not in names:
        return "      (void)read;\n"
    if small_strain_lame is None:
        return """      (void)read;
      if (node.has_child("young_modulus") || node.has_child("poisson_ratio")) {
        SFEM_ERROR("material: give mu and lmbda, this material has no Young's modulus at rest\\n");
      }
"""
    of_mu, of_lmbda = small_strain_lame
    return """      // Young's modulus and Poisson's ratio in place of the Lame parameters.
      real_t young_modulus = 0;
      real_t poisson_ratio = 0;
      const bool has_young = yaml_read_parameter(node, "young_modulus", young_modulus);
      const bool has_poisson = yaml_read_parameter(node, "poisson_ratio", poisson_ratio);
      if (has_young || has_poisson) {
        if (!has_young || !has_poisson) {
          SFEM_ERROR("material: young_modulus and poisson_ratio are given together\\n");
        }
        if (read[%(mu)d] || read[%(lmbda)d]) {
          SFEM_ERROR("material: give young_modulus and poisson_ratio or mu and lmbda, not both\\n");
        }
        if (!(young_modulus > 0) || !(poisson_ratio >= 0 && poisson_ratio < real_t(0.5))) {
          SFEM_ERROR("material: young_modulus > 0 and 0 <= poisson_ratio < 0.5 (got %%g, %%g)\\n",
                     (double)young_modulus, (double)poisson_ratio);
        }
        values[%(mu)d] = %(mu_value)s;
        values[%(lmbda)d] = %(lmbda_value)s;
        changed = true;
      }
""" % {
        "mu": names.index("mu"),
        "lmbda": names.index("lmbda"),
        "mu_value": _lame_combination(of_mu),
        "lmbda_value": _lame_combination(of_lmbda),
    }


def _parameter_args(parameters):
    return "".join(
        ', domain.parameters->require_real_value("%s")' % name
        for name in parameters
    )


def _energy_field_component_count(collection, dim):
    """How many components the energy's field has, in this dimension.

    The wrapper spelled this `dim`, naming one array per spatial direction.
    That is right for a displacement -- which is every energy material the
    framework had -- and wrong for a scalar field, whose gradient has `dim`
    directions but whose value has one component.  It has to be asked per
    dimension rather than once: a displacement really does have two components
    in 2D and three in 3D.
    """
    fields = tuple(getattr(collection, "fields", ()) or ())
    if not fields:
        return dim
    return max(1, int(getattr(fields[0], "components", dim)))

def _packed_n_components(n_field_components_by_dim, dim):
    """The field's component count for this dimension, defaulting to `dim`."""
    return (n_field_components_by_dim or {}).get(dim, dim)

def _components(dim):
    return ("x", "y", "z")[:dim]


def _offsets(name, components):
    return ", ".join("%s + %d" % (name, i) for i, _ in enumerate(components))




def _metric_dispatch_name(name):
    """The metric-geometry sibling of an affine dispatch name.

    The same splice as `_geometry_qualified_dispatch_name`, and it used to be
    the same six lines written out a second time.  One copy was updated and the
    other was not, so this composed a name no symbol had; the probe that guards
    the call site returns False for a missing name and emits a different path,
    and 23 lines of the laplace wrapper -- the whole two-pass packed branch and
    its TET4 case -- vanished without a diagnostic.
    """
    return abi_with_geometry_qualifier(name)


def _metric_dispatch_elements(kernel_sources, name):
    """The element types a metric dispatch covers, from its own switch."""
    return _c_abi_public_dispatch_case_elements(kernel_sources, name)


def _affine_dispatch_call_lines(kernel_sources, name, indent, arguments):
    """A call to an affine dispatch, routing metric elements to their own.

    Elements of one dimension can want different geometry, so `name` may have
    a metric-geometry sibling covering the elements whose flux factors through
    it.  Those elements are named here rather than discovered at run time: the
    plain dispatch has no case for them and would answer SFEM_FAILURE.

    `arguments` is called with the callee, because the two take different
    geometry and each is asked what it takes.
    """
    lines = []
    metric = _metric_dispatch_name(name)
    elements = ()
    if _c_abi_function_exists(kernel_sources, metric, public_only=True):
        elements = _metric_dispatch_elements(kernel_sources, metric)
    if elements:
        lines.extend(
            [
                "%sif (%s) {"
                % (
                    indent,
                    " || ".join(
                        "domain.element_type == smesh::%s" % element
                        for element in elements
                    ),
                ),
                "%s  return %s(%s);" % (indent, _entry_point_name(metric), _with_stream(arguments(metric))),
                "%s}" % indent,
            ]
        )
    lines.append("%sreturn %s(%s);" % (indent, _entry_point_name(name), _with_stream(arguments(name))))
    return lines



def _affine_dispatch_status_lines(kernel_sources, name, indent, arguments):
    """`status = name(args);`, routing metric elements to their own dispatch.

    The assignment form of `_affine_dispatch_call_lines`, for the 0-form: it
    folds a status across domains rather than returning one, so it cannot use
    the returning shape and would otherwise be the one member of the
    matrix-free triple left unrouted.
    """
    lines = []
    metric = _metric_dispatch_name(name)
    elements = ()
    if _c_abi_function_exists(kernel_sources, metric, public_only=True):
        elements = _metric_dispatch_elements(kernel_sources, metric)
    if elements:
        lines.extend(
            [
                "%sif (%s) {"
                % (
                    indent,
                    " || ".join(
                        "domain.element_type == smesh::%s" % element
                        for element in elements
                    ),
                ),
                "%s  status = %s(%s);" % (indent, _entry_point_name(metric), _with_stream(arguments(metric))),
                "%s} else {" % indent,
                "%s  status = %s(%s);" % (indent, _entry_point_name(name), _with_stream(arguments(name))),
                "%s}" % indent,
            ]
        )
        return lines
    lines.append("%sstatus = %s(%s);" % (indent, _entry_point_name(name), _with_stream(arguments(name))))
    return lines


def _metric_cache_field(uses_metric):
    """The cache slot for the gradient metric, where anything reads it.

    An operator whose flux does not factor through the metric never asks for
    one, so it gets no slot, no allocation and no dead branch guarding a
    pointer nothing uses.
    """
    if not uses_metric:
        return ""
    field = "      std::shared_ptr<smesh::FFF> metric_soa;\n"
    if current_target().geometry_tables_on_device():
        field += (
            "      //! metric_soa's components in an array the host reads: the buffer's own is on the device.\n"
            "      std::vector<smesh::jacobian_t *> metric_components;\n"
        )
    return field


def _metric_include(uses_metric):
    """The header of the copy in `_metric_cache_setup`, on the device."""
    if not (uses_metric and current_target().geometry_tables_on_device()):
        return ""
    return '#include "smesh_device_arrays.hpp"\n'


def _metric_cache_bytes(uses_metric):
    """The metric's share of the cache's bytes (`AffineGeometryCache::bytes`)."""
    if not uses_metric:
        return ""
    return "        if (metric_soa) total += metric_soa->fff_SoA()->nbytes();\n"


def _metric_cache_setup(uses_metric):
    """Building that metric once per domain, alongside the Jacobian."""
    if not uses_metric:
        return ""
    # Spliced into the template after it is formatted, so this one substitutes
    # here rather than carrying a placeholder onward.
    return (
        "        cache->metric_soa = smesh::FFF::create_SoA(\n"
        "            mesh, %s, block_id);\n"
        "        if (!cache->metric_soa) {\n"
        "          return SFEM_FAILURE;\n"
        "        }\n"
    ) % _geometry_memory_space_expression() + (
        "        cache->metric_components.resize(cache->metric_soa->fff_SoA()->extent(0));\n"
        "        smesh::device::device_to_host(cache->metric_components.size(),\n"
        "                                      cache->metric_soa->fff_SoA()->data(),\n"
        "                                      cache->metric_components.data());\n"
        if current_target().geometry_tables_on_device()
        else ""
    )


def _metric_declaration(uses_metric):
    """The metric pointer an operation body passes to its affine kernels."""
    if not uses_metric:
        return ""
    return "      const geom_t *const *geom_metric = nullptr;\n"


def _metric_binding(uses_metric, op_name, label):
    """Reading that pointer out of the cache, under the affine guard.

    Emitted text rather than a template hole, so the operator name is spelled
    here: this string is a substitution value and is not itself substituted.
    """
    if not uses_metric:
        return ""
    return (
        "        if (!cache->metric_soa) {\n"
        '          SFEM_ERROR("%s affine %s requires cached metric geometry\\n");\n'
        "          return SFEM_FAILURE;\n"
        "        }\n"
        "        geom_metric = reinterpret_cast<const geom_t *const *>(\n"
        "            %s);\n"
    ) % (
        op_name,
        label,
        "cache->metric_components.data()"
        if current_target().geometry_tables_on_device()
        else "cache->metric_soa->fff_SoA()->data()",
    )


def _cpp_bool(value):
    return "true" if value else "false"


def _affine_geometry_offsets(dim):
    return ", ".join("adjugate[%d]" % i for i in range(dim * dim))


def _affine_dispatch_parameters(kernel_sources, name):
    """The parameter list of a declared entry point, or None if undeclared.

    Matched on the declaration rather than on the name appearing anywhere in a
    source, because a source that merely calls the function would otherwise
    answer for it.
    """
    # Matched on `int <name>(`, which every declaration and definition of an
    # entry point spells and no call site does, so an element-level kernel --
    # declared in its own header without `extern "C"` -- answers here too.
    # The emitted spelling, not the logical one: a device tree writes
    # `int cu_laplace_..._a_met_msoa(` and `\b` finds no boundary inside
    # `cu_laplace`, so matching the logical name here found nothing, the
    # parameter list came back empty, and the caller concluded this dispatch
    # does not take the metric -- and passed it an adjugate.
    pattern = re.compile(
        r"\bint\s+" + re.escape(_entry_point_name(name)) + r"\s*\(([^;{}]*)\)",
        re.S,
    )
    for source in (kernel_sources or {}).values():
        found = pattern.search(source)
        if found:
            return found.group(1)
    return None


def _affine_dispatch_uses_metric(kernel_sources, name):
    """Whether a declared affine entry point takes the gradient metric.

    The wrapper does not re-derive whether this operator's contraction factors
    through the metric.  The kernel already says so -- it declares
    `g_met0` or it declares `g_adj0` -- and reading that
    is what keeps the two sides from agreeing only by coincidence.  See
    ARCHITECTURE.html OP 16 for what the wrapper deriving geometry
    independently cost the last time.
    """
    parameters = _affine_dispatch_parameters(kernel_sources, name)
    return bool(parameters) and "g_met0" in parameters


def _affine_geometry_call_args(kernel_sources, name, dim):
    """The geometry arguments an affine entry point takes, in ABI order.

    The *kind* comes from the kernel and the *count* from the dimension.  Which
    geometry a form wants is decided in `plans.form_transformations` and is
    visible in the signature, so it is read there; how many components that
    geometry has is the dimension's answer, and `_affine_metric_offsets` records
    why it is not recovered from the text a second time.

    Three kinds, not two.  A form that contracts through the symmetric gradient
    metric declares `g_met*` and no determinant, because the metric carries it.
    One that reads a gradient declares the adjugate and the determinant.  One
    that reads neither -- a body force `-rho * g . v` wants the volume measure
    and nothing else -- declares `g_det0` alone, and handing it the adjugate is
    nine arguments it does not take.
    """
    if _affine_dispatch_uses_metric(kernel_sources, name):
        # The metric carries the determinant, so there is none to pass.
        return tuple(
            "geom_metric[%d]" % index
            for index in range(symmetric_metric_component_count(dim))
        )
    declaration = _affine_dispatch_parameters(kernel_sources, name)
    if declaration is not None and "g_adj" not in declaration and "g_det" in declaration:
        return ("determinant",)
    return tuple(
        ["adjugate[%d]" % index for index in range(dim * dim)] + ["determinant"]
    )


def _affine_geometry_offsets_for(kernel_sources, name, dim):
    """Those same arguments, spelled as one comma-separated list."""
    return ", ".join(_affine_geometry_call_args(kernel_sources, name, dim))

def _affine_metric_offsets(dim):
    # The count is the plan's, not a second copy of the arithmetic.  Both sides
    # of this boundary have to agree on how many components a symmetric metric
    # has, and they used to agree only by both spelling dim * (dim + 1) // 2 --
    # which is the shape of agreement that stops holding the moment one side
    # changes.  See ARCHITECTURE.html OP 16 for what the wrapper deriving
    # geometry independently already cost once.
    return ", ".join(
        "geom_metric[%d]" % i
        for i in range(symmetric_metric_component_count(dim))
    )


def _affine_dispatch_geometry_args(kernel_sources, function_name, dim):
    """The geometry arguments one affine entry point takes, as a list.

    The same question `_affine_geometry_call_args` answers, so the same answer:
    two functions deciding independently how much geometry a kernel wants is how
    the caller above this one came to hand ten arguments to a kernel taking
    three.
    """
    return list(_affine_geometry_call_args(kernel_sources, function_name, dim))


def _c_abi_function_uses_cached_metric(kernel_sources, function_name):
    """Whether this kernel takes a cached gradient metric, not the adjugate.

    A linear simplex Laplacian contracts two reference gradients, so the
    geometry it needs is the symmetric metric -- three components in 2D, six in
    3D -- rather than the adjugate and determinant.  The wrapper builds one
    through ``smesh::FFF`` and caches it, and has to know which of the two the
    kernel is asking for.

    Both views, because they cover different files.  This used to read the
    private view alone, which skips everything under `op/`, and the affine mesh
    entry points are defined in the generated `_dispatch.cpp` sources, which
    live there.  So it answered "no metric" for any build where the metric form
    is the only form -- laplace generated for TRI3 or TET4 without a
    tensor-product element alongside it -- and the wrapper passed the adjugate
    and determinant to a kernel taking three metric components.  That wrapper
    could not compile, and generating laplace for a single simplex element is
    an ordinary thing to do.  With a tensor-product element also present the
    shared entry point does take the adjugate, so the wrong answer was the
    right one and the defect stayed hidden.
    """
    signatures = dict(_c_abi_signatures(kernel_sources))
    signatures.update(_c_abi_signatures(kernel_sources, public_only=True))
    signature = signatures.get(function_name)
    if not signature:
        return False
    return any(
        parameter.name == "g_met0" for parameter in signature.parameters
    )


def _boundary_surface_name(element):
    name = _element_name(element)
    surface_by_cell = {
        "TRI3": "edgeshell2",
        "QUAD4": "edgeshell2",
        "PROTEUS_QUAD4": "edgeshell2",
        "TET4": "trishell3",
        "TET10": "trishell6",
        "HEX8": "quadshell4",
        "HEX27": "quadshell9",
        "PROTEUS_HEX8": "proteus_quadshell4",
        "PROTEUS_HEX27": "proteus_quadshell9",
        "PROTEUS_HEX64": "proteus_quadshell16",
        "PROTEUS_HEX125": "proteus_quadshell25",
        "PROTEUS_HEX216": "proteus_quadshell36",
        "PROTEUS_HEX343": "proteus_quadshell49",
        "PROTEUS_HEX512": "proteus_quadshell64",
        "PROTEUS_HEX729": "proteus_quadshell81",
    }
    try:
        return surface_by_cell[name]
    except KeyError as exc:
        raise ValueError("unsupported generated boundary Op element %s" % element) from exc


def _element_dim(element):
    name = _element_name(element)
    if name in ("TRI3", "TRI6", "QUAD4", "PROTEUS_QUAD4") or name.startswith(("TRI6_", "QUAD4_", "PROTEUS_QUAD4_")):
        return 2
    if (
        name in ("TET4", "TET10", "HEX8", "HEX27")
        or name.startswith(("TET10_", "HEX27_", "PROTEUS_HEX"))
    ):
        return 3
    raise ValueError("unsupported generated Op element %s" % element)


def _mesh_element_name(element):
    return getattr(element, "cell_element_type", _element_name(element))


def _mesh_case_elements(element):
    name = _mesh_element_name(element)
    aliases = {
        "PROTEUS_QUAD4": ("QUAD4", "PROTEUS_QUAD4"),
        "PROTEUS_HEX8": ("HEX8", "PROTEUS_HEX8"),
        "PROTEUS_HEX27": ("HEX27", "PROTEUS_HEX27"),
    }
    return aliases.get(name, (name,))


def _mesh_case_labels(element, indent):
    return "\n".join("%scase smesh::%s:" % (indent, name) for name in _mesh_case_elements(element))


def _element_name(element):
    return getattr(element, "name", str(element).upper())
