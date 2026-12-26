import ctypes
import os
import re
import shutil
import subprocess
import tempfile
import unittest

import sympy as sp

from sfem import gen

from codegen.framework.forms.residual import CoupledResidualSystem
from codegen.framework.emitters.residual_codegen import (
    generate_coupled_residual_sfem_files,
)
from codegen.framework.forms.residual import (
    coupled_residual_weak_coefficients,
    weak_residual_coefficients,
)
from codegen.framework.forms.forms import FormOrder
from codegen.framework.plans.diagnostics import KernelDiagnosticsEntryPlan, KernelDiagnosticsPlan
from codegen.framework.plans.emission import emission_plan_for_element
from codegen.framework.symbolic import ExpressionRole
from codegen.framework.fem.reference import sfem_element_quadrature_rule
from codegen.framework.plans.scheduling import (
    build_jacobian_action_graph,
    build_residual_graph,
)
from codegen.framework.plans.residual_model import residual_emission_model_from_system
from codegen.framework.plans.residual_structure import jacobian_block_plan

from codegen.framework.fem.tensor_product import tensor_product_cartesian_shape_order
from codegen.framework.pipeline.driver import generated_include_dirs
from codegen.framework.tests.configured_headers import require_configured_headers

def _ensure_parent(path):
    """A generated path may carry a directory -- `reference/<key>.hpp` does."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)




def _element_emission_plan(element, vector_size=16, quadrature_order=None):
    return emission_plan_for_element(element, vector_size, quadrature_order)


def _diagnostics_plan(prefix, system):
    """The records a material's plan asks for: the residual, the blocks and the action."""
    names = [("residual_esoa", FormOrder.ONE)]
    names += [(jacobian_block_plan(block).name, FormOrder.TWO) for block in system.jacobian_blocks()]
    names += [("jacobian_action_esoa", FormOrder.TWO)]
    return KernelDiagnosticsPlan(
        prefix,
        "residual_soa",
        tuple(
            KernelDiagnosticsEntryPlan("%s_%s" % (prefix, name), name, order, None)
            for name, order in names
        ),
    )


def _include_flags(tmpdir, generated_files):
    paths = (os.path.join(tmpdir, generated.path) for generated in generated_files)
    return ["-I%s" % include_dir for include_dir in generated_include_dirs(paths)]


def two_field_diffusion_system(dim=2):
    system = CoupledResidualSystem(dim=dim)
    u = system.add_field("u")
    v = system.add_field("v")
    dt, k_u, k_v, coupling = sp.symbols("dt k_u k_v coupling")
    system.add_parameters(dt, k_u, k_v, coupling)
    system.add_residual(
        u,
        (u.value - u.previous_value) * u.test_value / dt
        + k_u * sum(u.gradient[d] * u.test_gradient[d] for d in range(dim))
        + coupling * (u.value - v.value) * u.test_value,
    )
    system.add_residual(
        v,
        (v.value - v.previous_value) * v.test_value / dt
        + k_v * sum(v.gradient[d] * v.test_gradient[d] for d in range(dim))
        + coupling * (v.value - u.value) * v.test_value,
    )
    return system, u, v


def _reference_coordinates(element):
    if element == "TRI3":
        return ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    if element == "TET4":
        return (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    if element in ("QUAD4", "PROTEUS_QUAD4"):
        # The unit square. `QUAD4` numbers its corners counter-clockwise;
        # `PROTEUS_QUAD4` numbers them lexicographically, and the caller
        # reorders these into that numbering when it needs to.
        return ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    if element in ("HEX27", "PROTEUS_HEX27"):
        # The unit cube's 27 nodes. Build them lexicographically and place each
        # at the index this element's mesh numbering gives it, so the two
        # elements describe the same cube.
        lexicographic = tuple(
            ((n % 3) / 2.0, ((n // 3) % 3) / 2.0, (n // 9) / 2.0) for n in range(27)
        )
        placed = [None] * 27
        for position, node in enumerate(tensor_product_cartesian_shape_order(3, 27)):
            placed[node] = lexicographic[position]
        return tuple(placed)
    if element == "HEX8":
        return (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        )
    raise ValueError(element)


def _deform_coordinates(coords):
    if len(coords[0]) == 2:
        return tuple((1.2 * x + 0.1 * y, -0.05 * x + 0.9 * y) for x, y in coords)
    return tuple(
        (
            1.1 * x + 0.08 * y,
            -0.04 * x + 0.95 * y + 0.05 * z,
            0.03 * x + 1.15 * z,
        )
        for x, y, z in coords
    )


def _shape_values(rule, q):
    if rule.element_type == "TRI3":
        return (1.0 / 3.0,) * 3
    if rule.element_type == "TET4":
        return (0.25,) * 4
    q1 = rule.tensor_product_n_qp_1d
    s1 = rule.tensor_product_n_shape_1d
    qx = q % q1
    qy = (q // q1) % q1
    qz = q // (q1 * q1)
    values = rule.tensor_product_shape_values_1d
    if rule.dim == 2:
        shape_indices = ((0, 0), (1, 0), (1, 1), (0, 1))
        return tuple(
            values[qx * s1 + sx] * values[qy * s1 + sy]
            for sx, sy in shape_indices
        )
    shape_indices = (
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    return tuple(
        values[qx * s1 + sx]
        * values[qy * s1 + sy]
        * values[qz * s1 + sz]
        for sx, sy, sz in shape_indices
    )


def _adjugate_and_determinant(matrix):
    if len(matrix) == 2:
        a, b = matrix[0]
        c, d = matrix[1]
        return ((d, -b), (-c, a)), a * d - b * c
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    adj = (
        (e * i - f * h, c * h - b * i, b * f - c * e),
        (f * g - d * i, a * i - c * g, c * d - a * f),
        (d * h - e * g, b * g - a * h, a * e - b * d),
    )
    det = a * adj[0][0] + b * adj[1][0] + c * adj[2][0]
    return adj, det


def _diffusion_reference(rule, coords, current, previous, direction=None):
    dim = rule.dim
    n_shape = rule.n_shape
    dt, k_u, k_v, coupling = (0.7, 1.3, 0.8, 0.25)
    output = [[0.0] * n_shape for _ in range(2)]
    accumulation_integral = [0.0, 0.0]
    for q, weight in enumerate(rule.weights):
        shape = _shape_values(rule, q)
        grad_ref = [
            rule.reference_gradients[(q * n_shape + s) * dim:
                                     (q * n_shape + s + 1) * dim]
            for s in range(n_shape)
        ]
        jacobian = [
            [
                sum(coords[s][i] * grad_ref[s][j] for s in range(n_shape))
                for j in range(dim)
            ]
            for i in range(dim)
        ]
        adjugate, determinant = _adjugate_and_determinant(jacobian)
        grad = [
            [
                sum(grad_ref[s][k] * adjugate[k][d] for k in range(dim))
                / determinant
                for d in range(dim)
            ]
            for s in range(n_shape)
        ]
        source = direction if direction is not None else current
        values = [
            sum(source[f][s] * shape[s] for s in range(n_shape))
            for f in range(2)
        ]
        gradients = [
            [
                sum(source[f][s] * grad[s][d] for s in range(n_shape))
                for d in range(dim)
            ]
            for f in range(2)
        ]
        if direction is None:
            old_values = [
                sum(previous[f][s] * shape[s] for s in range(n_shape))
                for f in range(2)
            ]
            value_coeff = (
                (values[0] - old_values[0]) / dt
                + coupling * (values[0] - values[1]),
                (values[1] - old_values[1]) / dt
                + coupling * (values[1] - values[0]),
            )
        else:
            value_coeff = (
                values[0] / dt + coupling * (values[0] - values[1]),
                values[1] / dt + coupling * (values[1] - values[0]),
            )
        grad_coeff = (
            tuple(k_u * value for value in gradients[0]),
            tuple(k_v * value for value in gradients[1]),
        )
        measure = weight * determinant
        for field in range(2):
            accumulation_integral[field] += measure * value_coeff[field]
            for test in range(n_shape):
                output[field][test] += measure * (
                    value_coeff[field] * shape[test]
                    + sum(
                        grad_coeff[field][d] * grad[test][d]
                        for d in range(dim)
                    )
                )
    return output, accumulation_integral


class CoupledResidualSystemTest(unittest.TestCase):
    def test_decomposes_residual_and_action_into_test_coefficients(self):
        system, u, v = two_field_diffusion_system()
        dt, k_u, _, coupling = system.parameters

        residual = coupled_residual_weak_coefficients(system)
        action = coupled_residual_weak_coefficients(system, jacobian_action=True)

        self.assertEqual(
            sp.simplify(
                residual[0].value
                - ((u.value - u.previous_value) / dt
                   + coupling * (u.value - v.value))
            ),
            0,
        )
        self.assertEqual(
            tuple(sp.simplify(value) for value in residual[0].gradient),
            tuple(k_u * value for value in u.gradient),
        )
        self.assertEqual(
            sp.simplify(
                action[0].value
                - ((u.direction_value / dt)
                   + coupling * (u.direction_value - v.direction_value))
            ),
            0,
        )
        self.assertEqual(
            tuple(sp.simplify(value) for value in action[0].gradient),
            tuple(k_u * value for value in u.direction_gradient),
        )
        unused = sp.Symbol("unused")
        system.add_parameters(unused)
        residual_dependencies = system.residual_dependencies()
        action_dependencies = system.jacobian_action_dependencies()
        self.assertTrue(residual_dependencies.current)
        self.assertTrue(residual_dependencies.previous)
        self.assertFalse(residual_dependencies.direction)
        self.assertFalse(action_dependencies.current)
        self.assertFalse(action_dependencies.previous)
        self.assertTrue(action_dependencies.direction)
        self.assertNotIn(unused, residual_dependencies.parameters)
        self.assertNotIn(unused, action_dependencies.parameters)
        self.assertNotIn(u.previous_value, system.jacobian_action_data_symbols())

        with self.assertRaisesRegex(ValueError, "linear"):
            weak_residual_coefficients(
                system,
                u.value * u.test_value**2,
                u.name,
            )

    def test_registers_complete_field_semantics(self):
        system = CoupledResidualSystem(3)
        field = system.add_field("pressure")

        self.assertEqual(field.dim, 3)
        self.assertEqual(len(field.gradient), 3)
        self.assertEqual(len(field.previous_gradient), 3)
        self.assertEqual(len(field.test_gradient), 3)
        self.assertEqual(len(field.direction_gradient), 3)
        self.assertEqual(field.variables, (field.value,) + field.gradient)
        self.assertEqual(field.directions, (field.direction_value,) + field.direction_gradient)

    def test_add_residual_accumulates_multiple_contributions(self):
        system = CoupledResidualSystem(2)
        u = system.add_field("u")
        k = sp.Symbol("k")
        system.add_parameters(k)

        system.add_residual(u, u.value * u.test_value)
        system.add_residual(
            u,
            k * sum(u.gradient[d] * u.test_gradient[d] for d in range(system.dim)),
        )

        residual = coupled_residual_weak_coefficients(system)
        action = coupled_residual_weak_coefficients(system, jacobian_action=True)

        self.assertEqual(sp.simplify(residual[0].value - u.value), 0)
        self.assertEqual(
            tuple(sp.simplify(value) for value in residual[0].gradient),
            tuple(k * value for value in u.gradient),
        )
        self.assertEqual(sp.simplify(action[0].value - u.direction_value), 0)
        self.assertEqual(
            tuple(sp.simplify(value) for value in action[0].gradient),
            tuple(k * value for value in u.direction_gradient),
        )

    def test_prunes_unused_value_only_residual_dependencies(self):
        system = CoupledResidualSystem(2)
        u = system.add_field("u")
        unused = sp.Symbol("unused")
        system.add_parameters(unused)
        system.add_residual(u, u.value * u.test_value)

        for element, family in (("TRI3", "simplex"), ("QUAD4", "tensor_product")):
            files = generate_coupled_residual_sfem_files(
                residual_emission_model_from_system(system),
                prefix="value_only",
                emission_plan=_element_emission_plan(element),
            )
            local = next(source.source for source in files if source.path.endswith("_local.hpp"))
            operator = next(source.source for source in files if source.path.endswith("_operator.cpp"))
            local_name = "value_only_d2_%s_residual_block" % family
            action_name = "value_only_d2_%s_jacobian_action_block" % family
            residual_body = local.split(local_name, 1)[1].split(action_name, 1)[0]
            residual_signature = residual_body.split(") {", 1)[0]

            self.assertNotIn("adjugate", residual_signature)
            self.assertNotIn("grad_ref", residual_signature)
            self.assertNotIn("unused", residual_signature)
            self.assertNotIn("previous", residual_signature)
            self.assertNotIn("direction", residual_signature)
            self.assertNotIn("grad_coeff_ref", residual_body)
            self.assertNotIn("test_grad", residual_body)

            function = "value_only_%s_residual_esoa" % element.lower()
            element_signature = operator.split('extern "C" int %s(' % function, 1)[1].split(") {", 1)[0]
            self.assertNotIn("adjugate", element_signature)
            self.assertNotIn("unused", element_signature)
            self.assertNotIn("previous", element_signature)
            self.assertNotIn("direction", element_signature)

            if family == "tensor_product":
                self.assertNotIn("if (gradient)", local)
                self.assertIn("tensor_evaluate_value", residual_body)
                self.assertIn("tensor_integrate_value", residual_body)
                self.assertNotIn("grad_1d", residual_signature)

    def test_preserves_residual_and_block_identity(self):
        system, _, _ = two_field_diffusion_system()
        residual_graph = build_residual_graph(system)
        action_graph = build_jacobian_action_graph(system, include_blocks=True)

        self.assertEqual(
            tuple(output.name for output in residual_graph.outputs),
            ("residual_u", "residual_v"),
        )
        self.assertEqual(
            tuple(output.role for output in residual_graph.outputs),
            (ExpressionRole.RESIDUAL, ExpressionRole.RESIDUAL),
        )
        self.assertEqual(
            tuple(output.name for output in action_graph.outputs),
            (
                "jacobian_u_u",
                "jacobian_u_v",
                "jacobian_v_u",
                "jacobian_v_v",
                "jacobian_action_u",
                "jacobian_action_v",
            ),
        )
        self.assertEqual(
            tuple(
                (block.row_field, block.column_field)
                for block in system.jacobian_blocks()
            ),
            (("u", "u"), ("u", "v"), ("v", "u"), ("v", "v")),
        )

    def test_generates_material_agnostic_kernels_through_unified_backend(self):
        require_configured_headers(self)
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        builder = gen.EquationSystemBuilder(2)
        u = builder.scalar_field("u")
        v = builder.scalar_field("v")
        u_test = gen.test_function(u)
        v_test = gen.test_function(v)
        dt, k_u, k_v, coupling = sp.symbols("dt k_u k_v coupling")
        form = (
            (u - gen.old(u)) * u_test / dt
            + k_u * gen.inner(gen.grad(u), gen.grad(u_test))
            + coupling * (u - v) * u_test
            + (v - gen.old(v)) * v_test / dt
            + k_v * gen.inner(gen.grad(v), gen.grad(v_test))
            + coupling * (v - u) * v_test
        )
        builder.add_residual("coupled_diffusion", form, fields=(u, v))
        material = gen.CodeGenerator(
            "coupled_diffusion",
            gen.EquationSystems(builder.build()),
            elements=("TRI3",),
            parameter_defaults=(
                ("dt", 1.0),
                ("k_u", 1.0),
                ("k_v", 1.0),
                ("coupling", 0.0),
            ),
        )

        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            result = gen.generate(material, tmpdir, elements=("TRI3",), compile=True)
            sources = {}
            for path in result.sources:
                if not path.endswith(".cpp"):
                    continue
                with open(path, encoding="utf-8") as source_file:
                    sources[os.path.relpath(path, tmpdir)] = source_file.read()
            combined = "\n".join(sources.values())
            self.assertIn("coupled_diffusion_tri3", combined)
            self.assertIn("jacobian_action_esoa", combined)
            self.assertIn("jacobian_action_a_msoa", combined)
            self.assertNotIn("two_phase", combined)
            self.assertGreater(len(result.objects), 0)

    def test_generates_vectorized_element_local_residual_kernels(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            generated_sources = []
            for element, dim in (
                ("TRI3", 2),
                ("TET4", 3),
                ("QUAD4", 2),
                ("HEX8", 3),
            ):
                system, _, _ = two_field_diffusion_system(dim)
                diagnostics_plan = _diagnostics_plan(
                    "coupled_diffusion_%s" % element.lower(), system
                )
                files = generate_coupled_residual_sfem_files(
                    residual_emission_model_from_system(system),
                    prefix="coupled_diffusion",
                    emission_plan=_element_emission_plan(element),
                    diagnostics_plan=diagnostics_plan,
                )
                for generated in files:
                    path = os.path.join(tmpdir, generated.path)
                    _ensure_parent(path)
                    with open(path, "w", encoding="utf-8") as stream:
                        stream.write(generated.source)
                family = (
                    "tensor_product"
                    if element in ("QUAD4", "HEX8")
                    else "simplex"
                )
                local_path = "coupled_diffusion_d%d_%s_local.hpp" % (dim, family)
                operator_path = "coupled_diffusion_%s_operator.cpp" % element.lower()
                source_by_path = {generated.path: generated.source for generated in files}
                diagnostics_source = source_by_path["kernel_diagnostics.hpp"]
                local_source = source_by_path[local_path]
                operator_source = source_by_path[operator_path]
                self.assertIn(
                    '#include "coupled_diffusion_d%d_%s_local.hpp"'
                    % (dim, family),
                    operator_source,
                )
                self.assertIn(
                    '#include "kernel_diagnostics.hpp"',
                    operator_source,
                )
                self.assertIn(
                    "struct KernelDiagnostics",
                    diagnostics_source,
                )
                self.assertIn("for (int q = 0; q < NQ; ++q)", local_source)
                self.assertIn("#pragma omp simd", local_source)
                self.assertNotIn("two_phase", local_source)
                self.assertIn(
                    'extern "C" int coupled_diffusion_%s_residual_esoa('
                    % element.lower(),
                    operator_source,
                )
                self.assertIn(
                    "coupled_diffusion_%s_jacobian_action_esoa"
                    % element.lower(),
                    operator_source,
                )
                self.assertIn(
                    "coupled_diffusion_%s_residual_a_msoa"
                    % element.lower(),
                    operator_source,
                )
                self.assertIn(
                    "coupled_diffusion_%s_jacobian_action_a_msoa"
                    % element.lower(),
                    operator_source,
                )
                # The affine map of a P1 simplex is exact: no isoparametric kernel.
                assert_isoparametric = (
                    self.assertIn if family == "tensor_product" else self.assertNotIn
                )
                for text in (
                    "coupled_diffusion_%s_residual_i_msoa" % element.lower(),
                    "coupled_diffusion_%s_jacobian_action_i_msoa" % element.lower(),
                    "badjugate_data[%d][NQ * VS]" % (dim * dim),
                ):
                    assert_isoparametric(text, operator_source)
                self.assertIn(
                    "idx_t **const RSTR elements",
                    operator_source,
                )
                self.assertIn(
                    "bcurrent[NC * NS][VS]",
                    operator_source,
                )
                action_local = local_source.split(
                    "static SFEM_INLINE void "
                    "coupled_diffusion_d%d_%s_jacobian_action_block"
                    % (dim, family),
                    1,
                )[1]
                action_signature = action_local.split(") {", 1)[0]
                self.assertNotIn(" current[", action_signature)
                self.assertNotIn(" previous[", action_signature)
                self.assertIn(" direction[", action_signature)
                self.assertIn("#pragma omp atomic update", operator_source)
                self.assertIn(
                    "coupled_diffusion_%s_residual_esoa_diagnostics"
                    % element.lower(),
                    operator_source,
                )
                self.assertIn(
                    "coupled_diffusion_%s_jacobian_u_v_diagnostics"
                    % element.lower(),
                    operator_source,
                )
                # The rates come from the shared helpers and those records, with no wrapper
                # per kernel.
                self.assertIn(
                    "KernelDiagnostics_print_rate",
                    diagnostics_source,
                )
                self.assertIn(
                    "KernelDiagnostics_arithmetic_intensity",
                    diagnostics_source,
                )
                self.assertNotRegex(operator_source, r"_arithmetic_intensity|_print_rate")
                regenerated = generate_coupled_residual_sfem_files(
                    residual_emission_model_from_system(system),
                    prefix="coupled_diffusion",
                    emission_plan=_element_emission_plan(element),
                    diagnostics_plan=diagnostics_plan,
                )
                self.assertEqual(
                    tuple(file.source for file in files),
                    tuple(file.source for file in regenerated),
                )
                residual_cost = build_residual_graph(system).cost
                diagnostic_match = re.search(
                    r"coupled_diffusion_%s_residual_esoa_diagnostics_data = \{"
                    r".*?\"%s\",\s*%d,\s*\d+,\s*\d+,\s*16,\s*\d+,"
                    r"\s*(\d+),\s*(\d+),\s*(\d+),"
                    % (element.lower(), element, dim),
                    operator_source,
                    re.DOTALL,
                )
                self.assertIsNotNone(diagnostic_match)
                self.assertEqual(
                    tuple(map(int, diagnostic_match.groups())),
                    (
                        residual_cost.adds,
                        residual_cost.muls,
                        residual_cost.divs,
                    ),
                )
                if element in ("QUAD4", "HEX8"):
                    self.assertIn("tensor_evaluate", local_source)
                    self.assertIn("tensor_integrate", local_source)
                    for form in ("residual", "jacobian_action"):
                        marker = (
                            "static SFEM_INLINE int "
                            "coupled_diffusion_%s_%s_i_msoa_impl"
                            % (element.lower(), form)
                        )
                        section = operator_source.split(marker, 1)[1].split(
                            'extern "C" int coupled_diffusion_%s_%s_i_msoa'
                            % (element.lower(), form),
                            1,
                        )[0]
                        self.assertIn(
                            "coordinate_grad_ref[ND * NQ * ND * VS]",
                            section,
                        )
                        # One sum-factorised gradient per coordinate.
                        self.assertEqual(
                            section.count(
                                "tensor_gradient_contiguous<s_t, NQ, NS, VS, %d>(" % dim
                            ),
                            dim,
                        )
                        self.assertNotIn("geometry_grad_ref", section)
                        self.assertNotIn(
                            "bcoordinates[0][lane] *",
                            section,
                        )
                else:
                    self.assertNotIn("tensor_evaluate", local_source)
                generated_sources.append(
                    os.path.join(tmpdir, operator_path)
                )

            for index, source in enumerate(generated_sources):
                subprocess.run(
                    [
                        compiler,
                        "-std=c++17",
                        "-O3",
                        "-fopenmp-simd",
                        "-Werror",
                        "-c",
                        source,
                        *_include_flags(tmpdir, files),
                        "-o",
                        os.path.join(tmpdir, "element_%d.o" % index),
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )

            version = subprocess.run(
                [compiler, "--version"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ).stdout.lower()
            if "clang" in version:
                report = subprocess.run(
                    [
                        compiler,
                        "-std=c++17",
                        "-O3",
                        "-fopenmp-simd",
                        "-Rpass=loop-vectorize",
                        "-c",
                        generated_sources[-1],
                        *_include_flags(tmpdir, files),
                        "-o",
                        os.path.join(tmpdir, "vectorized.o"),
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ).stderr
                self.assertIn("vectorized loop", report)

    def test_hex27_isoparametric_geometry_uses_sum_factorization(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        system, _, _ = two_field_diffusion_system(3)
        files = generate_coupled_residual_sfem_files(
            residual_emission_model_from_system(system),
            prefix="coupled_diffusion_hex27",
            emission_plan=_element_emission_plan("HEX27"),
        )
        source_by_path = {generated.path: generated.source for generated in files}
        local_source = source_by_path["coupled_diffusion_hex27_d3_tensor_product_local.hpp"]
        operator_source = source_by_path["coupled_diffusion_hex27_operator.cpp"]
        tensor_source = source_by_path["tensor_product_kernels.hpp"]
        marker = (
            "static SFEM_INLINE int "
            "coupled_diffusion_hex27_residual_i_msoa_impl"
        )
        section = operator_source.split(marker, 1)[1].split(
            'extern "C" int '
            "coupled_diffusion_hex27_residual_i_msoa",
            1,
        )[0]
        # One sum-factorised gradient per coordinate.
        self.assertEqual(section.count("tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>("), 3)
        self.assertIn("static constexpr int NS = 27;", section)
        self.assertNotIn("geometry_grad_ref", section)
        self.assertNotIn("tensor_index", local_source)
        self.assertIn(
            "const int shape = sx + NS1 * (sy + NS1 * sz);",
            tensor_source,
        )
        # The coordinates are gathered in the lexicographic order the kernels contract in.
        self.assertRegex(
            section,
            r"coordinate_elements\[(?:27|NS)\] = \{elements\[0\], elements\[8\], elements\[1\], ",
        )
        self.assertIn("element_shape = coordinate_elements[shape];", section)

        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            for generated in files:
                _ensure_parent(os.path.join(tmpdir, generated.path))
                with open(
                    os.path.join(tmpdir, generated.path),
                    "w",
                    encoding="utf-8",
                ) as stream:
                    stream.write(generated.source)
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp-simd",
                    "-Werror",
                    "-c",
                    os.path.join(tmpdir, "coupled_diffusion_hex27_operator.cpp"),
                    *_include_flags(tmpdir, files),
                    "-o",
                    os.path.join(tmpdir, "hex27.o"),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

    def test_proteus_quad4_keeps_cartesian_field_order(self):
        system, _, _ = two_field_diffusion_system(2)
        # QUAD4 numbers its corners counter-clockwise and reorders them; the twin does not.
        for element, assert_reorders in (
            ("QUAD4", self.assertIn),
            ("PROTEUS_QUAD4", self.assertNotIn),
        ):
            prefix = "coupled_diffusion_%s" % element.lower()
            files = generate_coupled_residual_sfem_files(
                residual_emission_model_from_system(system),
                prefix=prefix,
                emission_plan=_element_emission_plan(element),
            )
            source_by_path = {generated.path: generated.source for generated in files}
            assert_reorders("field_elements", source_by_path["%s_operator.cpp" % prefix])

    def test_isoparametric_mesh_residual_and_action_match_python_reference(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        # HEX8 only.  TRI3 and TET4 are constant-P1 simplices and publish no
        # isoparametric kernel any more -- their affine one computes the same
        # numbers from a Jacobian that does not vary over the cell -- so there
        # is nothing here for them to match.  The simplex isoparametric path
        # would need TET10, which this module's `_element_emission_plan` helper
        # does not build.
        for element in ("HEX8",):
            rule = sfem_element_quadrature_rule(element)
            system, _, _ = two_field_diffusion_system(rule.dim)
            files = generate_coupled_residual_sfem_files(
                residual_emission_model_from_system(system),
                prefix="coupled_diffusion",
                emission_plan=_element_emission_plan(element),
            )
            with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
                for generated in files:
                    _ensure_parent(os.path.join(tmpdir, generated.path))
                    with open(
                        os.path.join(tmpdir, generated.path),
                        "w",
                        encoding="utf-8",
                    ) as stream:
                        stream.write(generated.source)
                library_path = os.path.join(
                    tmpdir,
                    "libresidual.%s"
                    % ("dylib" if os.uname().sysname == "Darwin" else "so"),
                )
                command = [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    os.path.join(
                        tmpdir,
                        "coupled_diffusion_%s_operator.cpp" % element.lower(),
                    ),
                    *(
                        "-I%s" % include_dir
                        for include_dir in gen.generated_include_dirs(
                            os.path.join(tmpdir, generated.path) for generated in files
                        )
                    ),
                    "-o",
                    library_path,
                ]
                command.insert(
                    -2,
                    "-dynamiclib"
                    if os.uname().sysname == "Darwin"
                    else "-shared",
                )
                subprocess.run(
                    command,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                library = ctypes.CDLL(library_path)
                n_shape = rule.n_shape
                current = (
                    tuple(1.0 + 0.12 * s for s in range(n_shape)),
                    tuple(0.7 - 0.05 * s for s in range(n_shape)),
                )
                previous = (
                    tuple(value - 0.03 for value in current[0]),
                    tuple(value + 0.02 for value in current[1]),
                )
                direction = (
                    tuple(0.04 * (s + 1) for s in range(n_shape)),
                    tuple(-0.025 * (s + 1) for s in range(n_shape)),
                )
                for coords in (
                    _reference_coordinates(element),
                    _deform_coordinates(_reference_coordinates(element)),
                ):
                    for form, trial in (
                        ("residual", None),
                        ("jacobian_action", direction),
                    ):
                        expected, accumulation = _diffusion_reference(
                            rule,
                            coords,
                            current,
                            previous,
                            trial,
                        )
                        actual = self._call_isoparametric_mesh_kernel(
                            library,
                            element,
                            form,
                            coords,
                            current,
                            previous,
                            trial,
                        )
                        actual_affine = self._call_affine_mesh_kernel(
                            library,
                            element,
                            form,
                            coords,
                            current,
                            previous,
                            trial,
                        )
                        for field in range(2):
                            for value, reference in zip(actual[field], expected[field]):
                                self.assertAlmostEqual(value, reference, places=11)
                            for value, reference in zip(
                                actual_affine[field],
                                expected[field],
                            ):
                                self.assertAlmostEqual(value, reference, places=11)
                            self.assertAlmostEqual(
                                sum(actual[field]),
                                accumulation[field],
                                places=11,
                            )

    def test_a_mesh_ordered_element_agrees_with_its_cartesian_twin(self):
        """The same cell, numbered two ways, must give the same answer.

        `QUAD4`, `HEX8` and `HEX27` carry the SFEM/VTK numbering and their
        `PROTEUS_*` twins the lexicographic one.  The kernels are written
        against the lexicographic basis, so the mesh-order element permutes its
        connectivity at the entry point and the Cartesian one must not permute
        at all.

        Nothing checked that, and both halves were wrong.  Five sites in
        `emitters/residual_codegen.py` asked only whether the element was a
        Cartesian *hex*, so a `PROTEUS_QUAD4` kernel permuted its fields by
        (0, 1, 3, 2) anyway while gathering its coordinates unpermuted.  And no
        `PROTEUS_HEX27` was generated at all, so `d3/hex27*` carried real
        kernels that permuted their own connectivity instead of forwarding.

        This compares the two elements directly rather than against a reference
        basis, because the reference data is the same object for both and so
        cannot say anything about ordering.
        """
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        for mesh_order, cartesian, dim in (
            ("QUAD4", "PROTEUS_QUAD4", 2),
            ("HEX27", "PROTEUS_HEX27", 3),
        ):
            with self.subTest(element=mesh_order):
                self._assert_numbering_does_not_change_the_answer(
                    compiler, mesh_order, cartesian, dim
                )

    def _assert_numbering_does_not_change_the_answer(
        self, compiler, mesh_order, cartesian, dim
    ):
        coords = _reference_coordinates(mesh_order)
        n_shape = len(coords)
        # Cartesian position i holds the node this element numbers order[i],
        # so `renumber` reads a mesh-ordered list in Cartesian order and
        # `restore` puts a Cartesian-ordered result back under mesh numbering.
        # These are inverses, not the same map: for QUAD4 the permutation is its
        # own inverse and using either would pass, which is exactly why HEX27
        # has to be in this test as well.
        order = tensor_product_cartesian_shape_order(dim, n_shape)

        def renumber(values):
            return tuple(values[i] for i in order)

        def restore(values):
            placed = [None] * n_shape
            for position, node in enumerate(order):
                placed[node] = values[position]
            return tuple(placed)

        current = (
            tuple(1.0 + 0.12 * s for s in range(n_shape)),
            tuple(0.7 - 0.05 * s for s in range(n_shape)),
        )
        previous = tuple(tuple(v - 0.03 for v in field) for field in current)
        direction = (
            tuple(0.04 * (s + 1) for s in range(n_shape)),
            tuple(-0.025 * (s + 1) for s in range(n_shape)),
        )

        answers = {}
        for element in (mesh_order, cartesian):
            cartesian_twin = element == cartesian
            with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
                library = self._build_residual_library(compiler, tmpdir, element, dim)
                for form, trial in (("residual", None), ("jacobian_action", direction)):
                    result = self._call_isoparametric_mesh_kernel(
                        library,
                        element,
                        form,
                        renumber(coords) if cartesian_twin else coords,
                        tuple(renumber(f) for f in current) if cartesian_twin else current,
                        tuple(renumber(f) for f in previous) if cartesian_twin else previous,
                        (tuple(renumber(f) for f in trial) if cartesian_twin else trial)
                        if trial is not None
                        else None,
                    )
                    # Undo the renumbering so both are indexed by the same node.
                    answers[element, form] = (
                        tuple(restore(field) for field in result)
                        if cartesian_twin
                        else result
                    )

        for form in ("residual", "jacobian_action"):
            for field in range(2):
                for a, b in zip(answers[mesh_order, form][field], answers[cartesian, form][field]):
                    self.assertAlmostEqual(a, b, places=11)
                self.assertNotAlmostEqual(answers[mesh_order, form][field][0], 0.0, places=6)

    def _build_residual_library(self, compiler, tmpdir, element, dim=2):
        files = generate_coupled_residual_sfem_files(
            residual_emission_model_from_system(two_field_diffusion_system(dim)[0]),
            prefix="coupled_diffusion",
            emission_plan=_element_emission_plan(element),
        )
        for generated in files:
            _ensure_parent(os.path.join(tmpdir, generated.path))
            with open(os.path.join(tmpdir, generated.path), "w", encoding="utf-8") as stream:
                stream.write(generated.source)
        library_path = os.path.join(
            tmpdir,
            "libresidual.%s" % ("dylib" if os.uname().sysname == "Darwin" else "so"),
        )
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-dynamiclib" if os.uname().sysname == "Darwin" else "-shared",
                os.path.join(tmpdir, "coupled_diffusion_%s_operator.cpp" % element.lower()),
                *(
                    "-I%s" % include_dir
                    for include_dir in gen.generated_include_dirs(
                        os.path.join(tmpdir, generated.path) for generated in files
                    )
                ),
                "-o",
                library_path,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return ctypes.CDLL(library_path)

    def _call_isoparametric_mesh_kernel(
        self,
        library,
        element,
        form,
        coords,
        current,
        previous,
        direction,
    ):
        scalar = ctypes.c_double
        index = ctypes.c_long
        n_shape = len(coords)
        dim = len(coords[0])
        element_storage = [(index * 1)(shape) for shape in range(n_shape)]
        elements = (ctypes.POINTER(index) * n_shape)(
            *(ctypes.cast(values, ctypes.POINTER(index)) for values in element_storage)
        )
        point_storage = [
            (scalar * n_shape)(*(coords[s][d] for s in range(n_shape)))
            for d in range(dim)
        ]
        points = (ctypes.POINTER(scalar) * dim)(
            *(ctypes.cast(values, ctypes.POINTER(scalar)) for values in point_storage)
        )
        current_storage = [(scalar * n_shape)(*values) for values in current]
        previous_storage = [(scalar * n_shape)(*values) for values in previous]
        output_storage = [(scalar * n_shape)(*([0.0] * n_shape)) for _ in range(2)]
        function = getattr(
            library,
            "coupled_diffusion_%s_%s_i_msoa"
            % (element.lower(), form),
        )
        # A generated entry point takes the width of the scalar its
        # buffers hold and instantiates itself for it; passing the wrong
        # width is refused rather than miscomputed, which is what the
        # `SFEM_FAILURE` from an omitted one means.
        args = [
            ctypes.c_int(ctypes.sizeof(scalar)),
            ctypes.c_long(1),
            ctypes.c_long(n_shape),
            elements,
            points,
            scalar(0.7),
            scalar(1.3),
            scalar(0.8),
            scalar(0.25),
        ]
        if form == "residual":
            args.extend(
                (
                    ctypes.c_long(1),
                    current_storage[0],
                    current_storage[1],
                    ctypes.c_long(1),
                    previous_storage[0],
                    previous_storage[1],
                )
            )
        if direction is not None:
            direction_storage = [
                (scalar * n_shape)(*values) for values in direction
            ]
            args.extend(
                (
                    ctypes.c_long(1),
                    direction_storage[0],
                    direction_storage[1],
                )
            )
        args.extend(
            (
                ctypes.c_long(1),
                output_storage[0],
                output_storage[1],
            )
        )
        self.assertEqual(function(*args), 0)
        return tuple(
            tuple(values[shape] for shape in range(n_shape))
            for values in output_storage
        )

    def _call_affine_mesh_kernel(
        self,
        library,
        element,
        form,
        coords,
        current,
        previous,
        direction,
    ):
        scalar = ctypes.c_double
        index = ctypes.c_long
        rule = sfem_element_quadrature_rule(element)
        n_shape = rule.n_shape
        dim = rule.dim
        grad_ref = [
            rule.reference_gradients[s * dim:(s + 1) * dim]
            for s in range(n_shape)
        ]
        jacobian = [
            [
                sum(coords[s][i] * grad_ref[s][j] for s in range(n_shape))
                for j in range(dim)
            ]
            for i in range(dim)
        ]
        adjugate, determinant = _adjugate_and_determinant(jacobian)
        geometry_storage = [
            (scalar * 1)(adjugate[i][j])
            for i in range(dim)
            for j in range(dim)
        ]
        determinant_storage = (scalar * 1)(determinant)
        element_storage = [(index * 1)(shape) for shape in range(n_shape)]
        elements = (ctypes.POINTER(index) * n_shape)(
            *(ctypes.cast(values, ctypes.POINTER(index)) for values in element_storage)
        )
        current_storage = [(scalar * n_shape)(*values) for values in current]
        previous_storage = [(scalar * n_shape)(*values) for values in previous]
        output_storage = [(scalar * n_shape)(*([0.0] * n_shape)) for _ in range(2)]
        function = getattr(
            library,
            "coupled_diffusion_%s_%s_a_msoa"
            % (element.lower(), form),
        )
        # A generated entry point takes the width of the scalar its
        # buffers hold and instantiates itself for it; passing the wrong
        # width is refused rather than miscomputed, which is what the
        # `SFEM_FAILURE` from an omitted one means.
        args = [
            ctypes.c_int(ctypes.sizeof(scalar)),
            ctypes.c_long(1),
            ctypes.c_long(n_shape),
            elements,
        ]
        args.extend(geometry_storage)
        args.extend(
            (
                determinant_storage,
                scalar(0.7),
                scalar(1.3),
                scalar(0.8),
                scalar(0.25),
            )
        )
        if form == "residual":
            args.extend(
                (
                    ctypes.c_long(1),
                    current_storage[0],
                    current_storage[1],
                    ctypes.c_long(1),
                    previous_storage[0],
                    previous_storage[1],
                )
            )
        if direction is not None:
            direction_storage = [
                (scalar * n_shape)(*values) for values in direction
            ]
            args.extend(
                (
                    ctypes.c_long(1),
                    direction_storage[0],
                    direction_storage[1],
                )
            )
        args.extend(
            (
                ctypes.c_long(1),
                output_storage[0],
                output_storage[1],
            )
        )
        self.assertEqual(function(*args), 0)
        return tuple(
            tuple(values[shape] for shape in range(n_shape))
            for values in output_storage
        )

    def test_reports_invalid_fields_dimensions_and_symbols(self):
        with self.assertRaisesRegex(ValueError, "dimension"):
            CoupledResidualSystem(4)

        system = CoupledResidualSystem(2)
        u = system.add_field("u")
        with self.assertRaisesRegex(ValueError, "already registered"):
            system.add_field("u")
        with self.assertRaisesRegex(ValueError, "unknown residual field"):
            system.field("v")
        with self.assertRaisesRegex(ValueError, "must be scalar"):
            system.add_residual(u, sp.Matrix([u.value, u.value]))
        unknown = sp.Symbol("unknown")
        with self.assertRaisesRegex(ValueError, "unregistered symbols"):
            system.add_residual(u, u.value + unknown)
        with self.assertRaisesRegex(ValueError, "missing residual equations"):
            build_residual_graph(system)


if __name__ == "__main__":
    unittest.main()
