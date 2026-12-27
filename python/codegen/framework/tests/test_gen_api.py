import json
import io
import os
import re
import shutil
import subprocess
import tempfile
import dataclasses
import unittest
from contextlib import redirect_stdout
from dataclasses import replace

import sympy as sp

import codegen.framework as framework
from sfem import gen
from sfem._gen_op import _dispatch_sources
from codegen.framework.backends.cuda import CUDASoABackend
from codegen.framework.plans.diagnostics import KernelDiagnosticsEntryPlan, KernelDiagnosticsPlan
from codegen.framework.plans.conventions import abi_local_level
from codegen.framework.plans.emission import ElementEmissionPlan
from codegen.framework.plans.generation import GenerationPlan, mesh_kernel_plan_from_context
from codegen.framework.plans.kernel_signature import (
    LocalKernelSignature,
    MeshKernelSignature,
    local_kernel_suffix_from_plan,
)
from codegen.framework.emitters.energy import OpenMPEnergySoASourceBuilder
from codegen.framework.ir.kernel_ast import (
    AssignmentNode,
    BufferDeclNode,
    GatherNode,
    GeometryNode,
    GeometryNodeKind,
    KernelAST,
    KernelASTPass,
    KernelASTPassPipeline,
    LoopHeaderNode,
    LoopKind,
    LoopNode,
    PartialAssemblyStrategy,
    ScatterNode,
    add_assign_increment,
    buffer_access,
    expr_ref,
    iteration_range,
    iterator,
    pre_increment,
    symbol_ref,
)
from codegen.framework.emitters.ast_printer import CLikeKernelASTPrinter
from codegen.framework.emitters.cprinter import _sfem_math_function_lines
from codegen.framework.ir.pystencils_adapter import PystencilsKernelASTAdapter
from codegen.framework.backends.openmp import OpenMPSoABackend
from codegen.framework.plans.reference_data import ReferenceDataPlan, ReferenceDataSetPlan

from .configured_headers import (
    GCC_VECTOR_MATH_FLAGS,
    configured_include_dirs,
    require_configured_headers,
)
from ..materials.modified_mooney_rivlin import material as modified_mooney_rivlin
from ..materials.neohookean_ogden import material as neohookean_ogden
from ..materials.linear_elasticity import material as linear_elasticity
from ..materials.laplace import material as laplace
from .residual_reference_material import material as laplace_residual_reference
from ..materials.neumann import material as neumann
from ..materials.poro_hyperelasticity import material as poro_hyperelasticity
from ..materials.stokes import material as stokes
from ..materials.two_phase_flow import material as two_phase_flow
from ..materials.navier_stokes import material as navier_stokes
from ..generators.stokes import validate_m6_4 as validate_stokes_m6_4
from ..emitters.tensor_product_geometry import (
    tensor_product_evaluated_isoparametric_geometry_lines,
    tensor_product_gradient_isoparametric_geometry_lines,
    tensor_product_ordered_coordinate_streams,
)


def _relative_sources(result, out_dir):
    return {os.path.relpath(path, out_dir) for path in result.sources}


def _source_between(source, begin, end=None):
    begin_index = source.index(begin)
    if end is None:
        return source[begin_index:]
    return source[begin_index : source.index(end, begin_index + len(begin))]


def _manifest_runtime_variants(metadata, operation):
    for runtime_operation in metadata["runtime_operations"]:
        if runtime_operation["name"] == operation:
            return {
                variant["variant"]
                for variant in runtime_operation["variants"]
                if variant["scalar_type"] == "real_t"
            }
    return set()


def _generated_function_signature(source, function_name):
    match = re.search(
        r"static SFEM_INLINE int %s\(\n(?P<params>.*?)\n\) \{"
        % re.escape(function_name),
        source,
        flags=re.S,
    )
    if match is None:
        raise AssertionError("missing generated function %s" % function_name)
    return match.group("params")


def _compile_include_only(test_case, compiler, result, out_dir, source, object_name):
    source_path = os.path.join(out_dir, "%s.cpp" % object_name)
    object_path = os.path.join(out_dir, "%s.o" % object_name)
    with open(source_path, "w", encoding="utf-8") as output_file:
        output_file.write(source)
    include_dirs = [out_dir, *result.include_dirs, *configured_include_dirs(test_case)]
    include_flags = []
    for include_dir in include_dirs:
        include_flags.extend(("-I", include_dir))
    completed = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fopenmp-simd",
            *include_flags,
            "-c",
            source_path,
            "-o",
            object_path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        test_case.fail(
            "include-only generated element API did not compile:\n%s"
            % (completed.stdout + completed.stderr)
        )


def _compiler_vectorization_flags(compiler):
    version = subprocess.run(
        [compiler, "--version"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout.lower()
    if "clang" in version:
        return ["-O3", "-fopenmp-simd", "-Rpass=loop-vectorize", "-Werror=pass-failed"], "clang"
    if "gcc" in version or "g++" in version:
        return ["-O3", "-fopenmp-simd", "-fopt-info-vec-optimized", *GCC_VECTOR_MATH_FLAGS], "gcc"
    return None, "unknown"


def _assert_source_reports_vectorized_loops(
    test_case,
    compiler,
    source_path,
    object_path,
    include_dirs,
    expected_report_source,
    minimum_matches=1,
):
    flags, compiler_kind = _compiler_vectorization_flags(compiler)
    if flags is None:
        test_case.skipTest("compiler does not expose a supported vectorization report")

    completed = subprocess.run(
        [
            compiler,
            "-std=c++17",
            *flags,
            "-c",
            source_path,
            *("-I%s" % include_dir for include_dir in include_dirs),
            "-o",
            object_path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    report = completed.stdout + completed.stderr
    if completed.returncode != 0:
        test_case.fail("generated source did not compile:\n%s" % report)

    if compiler_kind == "clang":
        pattern = r"%s:(\d+):\d+: remark: vectorized loop" % re.escape(expected_report_source)
    else:
        pattern = r"%s:(\d+):.*loop vectorized" % re.escape(expected_report_source)
    # Lines, not reports: an inlined loop is reported once per copy.
    matches = set(re.findall(pattern, report))
    test_case.assertGreaterEqual(
        len(matches),
        minimum_matches,
        "expected %s to report vectorized loops; compiler report was:\n%s"
        % (expected_report_source, report),
    )


def _assert_lane_loops_request_simd(test_case, path):
    with open(path, encoding="utf-8") as input_file:
        lines = input_file.read().splitlines()
    # Two families vectorise a lane loop that is not innermost, and both do so
    # deliberately.  The sum-factorised micro-kernels wrap a small contraction.
    # The node-centric patch merit kernel vectorises its first loop over the
    # elements incident on one node, and what sits inside it are gathers and a
    # Jacobian over `NS` and `ND` -- three and two on a TRI3 -- whose bounds are
    # compile-time constants and which unroll.  The element axis has to be the
    # outer one there: each lane reads its own element through its own
    # orientation permutation.
    #
    # Measured rather than assumed: on 72 Grace cores the patch kernel is 1.63x
    # the per-step path at twelve trial steps, at 768,000 elements.  Whether
    # lane-innermost would be faster still is an open question and a benchmark,
    # not a rule -- what this exemption must not do is spread to the kernels the
    # rule was written for, which is why it names the two families.
    basename = os.path.basename(path)
    allow_nested_lane_loops = basename in (
        "tensor_product_kernels.hpp",
        "tensor_product_kernels.cuh",
    ) or re.search(r"_total_\w+_operator\.(cpp|cu)$", basename) is not None
    lane_loop_count = 0
    for index, line in enumerate(lines):
        if "for (int lane = 0; lane < ne; ++lane) {" not in line:
            continue
        lane_loop_count += 1
        previous = index - 1
        while previous >= 0 and lines[previous].strip() == "":
            previous -= 1
        test_case.assertGreaterEqual(previous, 0)

        # Two kinds of loop wear this head, and they want opposite things.  A
        # lane loop is normally vector work and must be guarded.  A *scatter*
        # walks the lanes to accumulate into nodes, and two lanes of one block
        # can land on the same node -- so it must NOT be guarded, and its
        # atomic, where it has one, is what makes it correct.  Which it is, is
        # read off the body: a write through an index read by lane is indirect,
        # and that is precisely what cannot be vectorised.
        depth = line.count("{") - line.count("}")
        body, extent = index + 1, []
        while body < len(lines) and depth > 0:
            extent.append(lines[body])
            depth += lines[body].count("{") - lines[body].count("}")
            body += 1
        is_scatter = any(
            re.search(r"\w\[[^\];]*\w\[[^\];]*\blane\][^;]*\]\s*\+=", text)
            for text in extent
        )
        if is_scatter:
            test_case.assertNotEqual(
                lines[previous].strip(),
                "#pragma omp simd",
                "%s:%d scatter over lanes is guarded by a SIMD pragma; two lanes "
                "can share a node" % (path, index + 1),
            )
            continue

        test_case.assertEqual(
            lines[previous].strip(),
            "#pragma omp simd",
            "%s:%d lane loop is not guarded by target SIMD pragma" % (path, index + 1),
        )
        depth = line.count("{") - line.count("}")
        body = index + 1
        while body < len(lines) and depth > 0:
            stripped = lines[body].strip()
            if stripped.startswith("#pragma omp atomic"):
                test_case.fail(
                    "%s:%d lane loop body contains an atomic pragma at line %d"
                    % (path, index + 1, body + 1)
                )
            if not allow_nested_lane_loops and re.search(r"\bfor\s*\(", stripped):
                test_case.fail(
                    "%s:%d lane loop body contains nested loop at line %d"
                    % (path, index + 1, body + 1)
                )
            depth += lines[body].count("{") - lines[body].count("}")
            body += 1
    return lane_loop_count


def _assert_generated_lane_loops_request_simd(test_case, result):
    lane_loop_count = 0
    for path in result.sources:
        if not path.endswith((".cpp", ".hpp")):
            continue
        lane_loop_count += _assert_lane_loops_request_simd(test_case, path)
    test_case.assertGreater(lane_loop_count, 0)


class GenApiTest(unittest.TestCase):
    def test_kernel_ast_prints_current_openmp_loop_and_scatter_shapes(self):
        ast = KernelAST(
            "parity_smoke",
            nodes=(
                # The tile loop is a header: the mesh loop's body is emitted
                # separately and closes the brace itself, which
                # ``LoopHeaderNode`` now states instead of leaving it implied
                # by an empty body.  This mirrors OpenMPEnergySoASourceBuilder.
                LoopHeaderNode(
                    LoopNode(
                        LoopKind.TILE,
                        iterator("evb", "ptrdiff_t"),
                        iteration_range(0, expr_ref("nelements", "element_count")),
                        add_assign_increment(
                            iterator("evb", "ptrdiff_t"),
                            expr_ref("VS", "vector_width"),
                        ),
                    )
                ),
                BufferDeclNode(
                    "const int",
                    "ne",
                    (),
                    "(int)MIN((ptrdiff_t)VS, nelements - evb)",
                ),
                LoopNode(
                    LoopKind.SIMD,
                    iterator("lane", "int"),
                    iteration_range(0, expr_ref("ne", "tile_extent")),
                    pre_increment(iterator("lane", "int")),
                    (
                        AssignmentNode(
                            buffer_access("bvalue", expr_ref("lane", "lane_index")),
                            expr_ref("s_t(0)", "zero_value"),
                        ),
                    ),
                    vectorized=True,
                ),
                ScatterNode(
                    buffer_access("out", expr_ref("node * out_stride", "global_output_index")),
                    buffer_access("bout", expr_ref("lane", "lane_index")),
                    "+=",
                    atomic=True,
                ),
            ),
        )
        printer = CLikeKernelASTPrinter(
            vectorize_pragma="#pragma omp simd",
            atomic_update_pragma="#pragma omp atomic update",
        )

        self.assertEqual(
            printer.print_ast(ast),
            (
                "for (ptrdiff_t evb = 0; evb < nelements; evb += VS) {",
                "const int ne = (int)MIN((ptrdiff_t)VS, nelements - evb);",
                "#pragma omp simd",
                "for (int lane = 0; lane < ne; ++lane) {",
                "  bvalue[lane] = s_t(0);",
                "}",
                "#pragma omp atomic update",
                "out[node * out_stride] += bout[lane];",
            ),
        )
        dump = ast.to_dict()
        self.assertEqual(dump["nodes"][0]["kind"], "loop_header")
        header = dump["nodes"][0]["loop"]
        self.assertEqual(header["kind"], "loop")
        self.assertEqual(header["loop_kind"], "tile")
        self.assertEqual(header["iterator"]["kind"], "iterator")
        self.assertEqual(header["range"]["kind"], "range")
        self.assertEqual(header["increment"]["kind"], "add_assign")
        self.assertTrue(dump["nodes"][2]["vectorized"])
        self.assertNotIn("pragma", dump["nodes"][2])
        self.assertTrue(dump["nodes"][3]["atomic"])

    def test_kernel_ast_models_geometry_and_pa_strategy_without_printing_policy(self):
        ast = KernelAST(
            "geometry_pa",
            partial_assembly_strategy=PartialAssemblyStrategy.ISOPARAMETRIC_GEOMETRY_PA,
            nodes=(
                BufferDeclNode("s_t", "badjugate", ("NQ", "ND * ND", "VS")),
                GeometryNode(
                    GeometryNodeKind.TRANSIENT_JACOBIAN,
                    inputs=("bcoordinate_data", "grad_ref"),
                    outputs=("J",),
                    scope="quadrature_lane",
                    persist=False,
                ),
                GeometryNode(
                    GeometryNodeKind.ADJUGATE,
                    inputs=("J",),
                    outputs=("badjugate",),
                    scope="quadrature_lane",
                    persist=True,
                ),
                GeometryNode(
                    GeometryNodeKind.DETERMINANT,
                    inputs=("J",),
                    outputs=("bdeterminant",),
                    scope="quadrature_lane",
                    persist=True,
                ),
                GeometryNode(
                    GeometryNodeKind.MEASURE,
                    inputs=("bdeterminant", "q_weight"),
                    outputs=("bmeasure",),
                    scope="quadrature_lane",
                    persist=True,
                ),
            ),
        )

        dump = ast.to_dict()
        self.assertEqual(dump["partial_assembly_strategy"], "isoparametric_geometry_pa")
        geometry = [node for node in dump["nodes"] if node["kind"] == "geometry"]
        self.assertFalse(geometry[0]["persist"])
        self.assertEqual(geometry[0]["geometry_kind"], "transient_jacobian")
        self.assertEqual(
            [node["geometry_kind"] for node in geometry[1:]],
            ["adjugate", "determinant", "measure"],
        )
        self.assertTrue(all(node["persist"] for node in geometry[1:]))

    def test_kernel_ast_pass_metadata_distinguishes_parity_and_performance(self):
        parity_pass = KernelASTPass(
            "quadrature_loop_preservation",
            preconditions=("quadrature_loop_exists",),
            expected_impact={"flops": 0, "bytes": 0},
            parity_preserving=True,
            performance_changing=False,
        )
        ast = KernelAST("empty")
        after, results = KernelASTPassPipeline((parity_pass,)).apply(ast)
        self.assertIs(after, ast)
        self.assertFalse(results[0].changed)
        self.assertTrue(results[0].ast_pass.parity_preserving)

        with self.assertRaises(ValueError):
            KernelASTPass(
                "illegal_pass_metadata",
                parity_preserving=True,
                performance_changing=True,
            )

    def test_pystencils_adapter_is_optional_and_separate_from_model(self):
        ast = KernelAST(
            "assignment_only",
            nodes=(AssignmentNode(symbol_ref("a"), expr_ref("b + 1", "test_expression")),),
        )
        result = PystencilsKernelASTAdapter().lower(ast)
        self.assertEqual(result.ast_name, "assignment_only")
        if result.available.available:
            self.assertTrue(result.success)
            self.assertEqual(len(result.lowered.args), 1)
            self.assertIn("lowered 1 SFEM node", result.diagnostics[0])
        else:
            self.assertFalse(result.success)
            self.assertIn("not installed", result.available.reason)

    def test_pystencils_adapter_lowers_semantic_loop_and_generates_c(self):
        tile = iterator("evb", "ptrdiff_t")
        lane = iterator("lane", "int")
        ast = KernelAST(
            "pystencils_loop",
            nodes=(
                LoopNode(
                    LoopKind.TILE,
                    tile,
                    iteration_range(0, expr_ref("nelements", "element_count")),
                    add_assign_increment(tile, expr_ref("VS", "vector_width")),
                    (
                        LoopNode(
                            LoopKind.SIMD,
                            lane,
                            iteration_range(0, expr_ref("ne", "tile_extent")),
                            pre_increment(lane),
                            (
                                AssignmentNode(
                                    symbol_ref("acc"),
                                    expr_ref("acc + value", "accumulation"),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

        result = PystencilsKernelASTAdapter().generate_c(ast)
        if result.available.available:
            self.assertTrue(result.success)
            self.assertIn("generated C with pystencils", result.diagnostics[-1])
            self.assertIn(
                "for (ptrdiff_t evb = 0; evb < nelements; evb += VS)",
                result.lowered,
            )
            self.assertIn("for (int lane = 0; lane < ne; lane += 1)", result.lowered)
            self.assertIn("const double acc = acc + value;", result.lowered)
        else:
            self.assertFalse(result.success)
            self.assertIn("not installed", result.available.reason)

    def test_pystencils_adapter_lowers_scalar_decl_gather_and_direct_scatter(self):
        ast = KernelAST(
            "pystencils_memory_ops",
            nodes=(
                BufferDeclNode("const int", "ne", (), 1),
                GatherNode(symbol_ref("value"), symbol_ref("input"), symbol_ref("node")),
                ScatterNode(
                    buffer_access("out", symbol_ref("node")),
                    symbol_ref("value"),
                    "=",
                    atomic=False,
                ),
            ),
        )

        result = PystencilsKernelASTAdapter().generate_c(ast)
        if result.available.available:
            self.assertTrue(result.success)
            self.assertIn("const int ne = 1;", result.lowered)
            self.assertIn("const double value = input[node];", result.lowered)
            self.assertIn("out[node] = value;", result.lowered)
        else:
            self.assertFalse(result.success)
            self.assertIn("not installed", result.available.reason)

    def test_pystencils_adapter_reports_unparseable_current_c_expression(self):
        ast = KernelAST(
            "pystencils_unparseable_c_expr",
            nodes=(
                BufferDeclNode(
                    "const int",
                    "ne",
                    (),
                    "(int)MIN((ptrdiff_t)VS, nelements - evb)",
                ),
            ),
        )

        result = PystencilsKernelASTAdapter().lower(ast)
        if result.available.available:
            self.assertFalse(result.success)
            self.assertIn("BufferDeclNode", result.diagnostics[0])
            self.assertIn("SympifyError", result.diagnostics[0])
        else:
            self.assertFalse(result.success)
            self.assertIn("not installed", result.available.reason)

    def test_pystencils_adapter_rejects_unmapped_scatter_semantics(self):
        ast = KernelAST(
            "scatter_requires_sfem_printer",
            nodes=(
                ScatterNode(
                    buffer_access("out", expr_ref("node", "global_index")),
                    symbol_ref("value"),
                    "+=",
                    atomic=True,
                ),
            ),
        )

        result = PystencilsKernelASTAdapter().lower(ast)
        if result.available.available:
            self.assertFalse(result.success)
            self.assertIn("ScatterNode", result.diagnostics[0])
        else:
            self.assertFalse(result.success)
            self.assertIn("not installed", result.available.reason)

    def test_energy_source_builder_mesh_loop_is_ast_printed_with_parity(self):
        self.assertEqual(
            OpenMPEnergySoASourceBuilder().mesh_loop_lines(),
            (
                "  for (ptrdiff_t evb = 0; evb < nelements; evb += VS) {",
                "    const int ne = (int)MIN((ptrdiff_t)VS, nelements - evb);",
            ),
        )

    def test_public_api_hides_low_level_generator_internals(self):
        self.assertIn("generate", gen.__all__)
        self.assertIn("run", gen.__all__)
        self.assertIn("CodeGenerator", gen.__all__)

        low_level_names = {
            "CUDAEnergySoAEmitter",
            "CUDASoABackend",
            "CUDASoAEmission",
            "CodeGenerationStage",
            "CUDA_SOA_BACKEND",
            "CoupledResidualKernels",
            "CoupledResidualSystem",
            "EnergySoAKernelEmissionPlan",
            "ElementEmissionPlan",
            "GenerationPlan",
            "OpenMPEnergySoAEmitter",
            "OpenMPSoABackend",
            "OpenMPSoAEmission",
            "OPENMP_SOA_BACKEND",
            "ResidualField",
            "ResidualJacobianBlock",
            "TwoPhaseFlowImplicitEulerModel",
            "TwoPhaseFlowImplicitEulerState",
            "TwoPhaseFlowJacobianAction",
            "UserInputStage",
            "WeakResidualCoefficients",
            "coupled_residual_system",
            "coupled_residual_weak_coefficients",
            "generate_cpp_kernel",
            "generate_cuda_kernel",
            "generate_openmp_cpp_kernel",
            "weak_residual_coefficients",
        }
        self.assertFalse(low_level_names.intersection(gen.__all__))
        self.assertFalse(low_level_names.intersection(framework.__all__))
        removed_package_root_names = low_level_names.difference(
            {
                "CodeGenerationStage",
                "CUDA_SOA_BACKEND",
                "OPENMP_SOA_BACKEND",
                "UserInputStage",
            }
        )
        self.assertFalse(
            {
                name
                for name in removed_package_root_names
                if hasattr(framework, name) or hasattr(gen, name)
            }
        )

    def test_symbolic_scalar_field_is_sympy_compatible(self):
        p = gen.scalar_field("p", family="pressure")
        expression = p * p + 2 * p + 1

        self.assertIsInstance(p, gen.ScalarField)
        self.assertEqual(p.value, sp.Symbol("p"))
        self.assertEqual(sp.sympify(p), sp.Symbol("p"))
        self.assertEqual(sp.diff(expression, p.symbol), 2 * p.symbol + 2)
        self.assertEqual(p.family, "pressure")

    def test_symbolic_vector_and_tensor_fields_expose_sympy_values(self):
        u = gen.vector_field("u", 3, family="displacement")
        F = gen.tensor_field("F", (3, 3), metadata={"qualifier": "deformation"})

        self.assertIsInstance(u, gen.VectorField)
        self.assertEqual(u.shape, (3,))
        self.assertEqual(tuple(u), tuple(sp.Symbol("u[%d]" % i) for i in range(3)))
        self.assertEqual(u.as_matrix().shape, (3, 1))
        self.assertEqual(u[2], sp.Symbol("u[2]"))

        self.assertIsInstance(F, gen.TensorField)
        self.assertEqual(F.shape, (3, 3))
        self.assertEqual(F.as_matrix().shape, (3, 3))
        self.assertEqual(F[1, 2], sp.Symbol("F[5]"))
        self.assertEqual(F.metadata["qualifier"], "deformation")

    def test_symbolic_field_validation(self):
        with self.assertRaisesRegex(ValueError, "valid identifier"):
            gen.scalar_field("not valid")
        with self.assertRaisesRegex(ValueError, "positive"):
            gen.vector_field("u", 0)
        with self.assertRaisesRegex(ValueError, "rank at least 2"):
            gen.tensor_field("T", (3,))

    def test_symbolic_test_and_trial_functions_follow_field_shape(self):
        p = gen.scalar_field("p", family="pressure")
        q = gen.test_function(p)
        dp = gen.trial_function(p)
        expression = q * (p + dp)

        self.assertIsInstance(q, gen.TestFunction)
        self.assertIsInstance(dp, gen.TrialFunction)
        self.assertEqual(q.field, p)
        self.assertEqual(dp.field, p)
        self.assertEqual(q.role, gen.TEST_ARGUMENT)
        self.assertEqual(dp.role, gen.TRIAL_ARGUMENT)
        self.assertEqual(q.value, sp.Symbol("p_test"))
        self.assertEqual(dp.value, sp.Symbol("p_trial"))
        self.assertEqual(
            sp.diff(expression, dp.value),
            sp.Symbol("p_test"),
        )

    def test_symbolic_vector_test_function_exposes_matrix(self):
        u = gen.vector_field("u", 2, family="displacement")
        v = gen.test_function(u, name="v")
        du = gen.trial_function(u, name="du")

        self.assertEqual(v.shape, (2,))
        self.assertEqual(v.family, "displacement")
        self.assertEqual(tuple(v), (sp.Symbol("v[0]"), sp.Symbol("v[1]")))
        self.assertEqual(v.as_matrix().shape, (2, 1))
        self.assertEqual(du.as_matrix()[1, 0], sp.Symbol("du[1]"))

    def test_ufl_style_function_spaces_and_arguments(self):
        V = gen.FunctionSpace(
            gen.VectorElement("Lagrange", degree=2),
            dim=3,
        )
        Q = gen.FunctionSpace(
            gen.FiniteElement("Lagrange", degree=1),
            dim=3,
        )
        W = gen.MixedFunctionSpace(V, Q)

        u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)
        p = gen.Function(Q, "p", qualifier=gen.PRESSURE)
        v = gen.TestFunction(V, name="v")
        du = gen.TrialFunction(V, name="du")

        self.assertEqual(len(W), 2)
        self.assertEqual(u.shape, (3,))
        self.assertEqual(u.family, "displacement")
        self.assertEqual(p.shape, ())
        self.assertEqual(p.family, "pressure")
        self.assertEqual(v.shape, (3,))
        self.assertEqual(tuple(v), tuple(sp.Symbol("v[%d]" % i) for i in range(3)))
        self.assertEqual(du[2], sp.Symbol("du[2]"))

    def test_geometric_vector_space_uses_generation_dimension_context(self):
        V = gen.FunctionSpace(
            gen.VectorElement("Lagrange", degree=2)
        )

        with gen.geometric_dimension_context(2):
            u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)
            v = gen.TestFunction(V, name="v")
            du = gen.TrialFunction(V, name="du")

        self.assertEqual(u.shape, (2,))
        self.assertEqual(u.metadata["dim"], 2)
        self.assertEqual(v.shape, (2,))
        self.assertEqual(du.shape, (2,))
        self.assertEqual(tuple(v), (sp.Symbol("v[0]"), sp.Symbol("v[1]")))

    def test_ufl_style_operators_return_sympy_expressions(self):
        p = gen.scalar_field("p")
        u = gen.vector_field("u", 2)
        F = gen.tensor_field("F", (2, 2))

        grad_p = gen.grad(p, dim=2)
        grad_u = gen.grad(u)
        deformation = gen.deformation_gradient(u)

        self.assertEqual(gen.value(p), sp.Symbol("p"))
        self.assertEqual(grad_p, sp.Matrix([sp.Symbol("p_grad[0]"), sp.Symbol("p_grad[1]")]))
        self.assertEqual(grad_u.shape, (2, 2))
        self.assertEqual(gen.div(u), sp.Symbol("u_grad[0]") + sp.Symbol("u_grad[3]"))
        self.assertEqual(deformation, sp.eye(2) + grad_u)
        self.assertEqual(gen.inner(u.value, u.value), sp.Symbol("u[0]")**2 + sp.Symbol("u[1]")**2)
        self.assertEqual(gen.det(F), F.as_matrix().det())
        self.assertEqual(gen.inv(F), F.as_matrix().inv())
        self.assertEqual(gen.adjugate(F), F.as_matrix().adjugate())

    def test_spatial_coordinate_is_ufl_style_vector_expression(self):
        with gen.geometric_dimension_context(3):
            x = gen.SpatialCoordinate()

        self.assertEqual(tuple(x), (sp.Symbol("x0"), sp.Symbol("x1"), sp.Symbol("x2")))
        self.assertEqual(gen.value(x), sp.Matrix([sp.Symbol("x0"), sp.Symbol("x1"), sp.Symbol("x2")]))
        self.assertEqual(x[1], sp.Symbol("x1"))

    def test_codegen_qualifiers_and_material_parameters(self):
        mu = gen.material_parameter("mu", default=2.0)
        p = gen.scalar_field("p")
        u = gen.vector_field("u", 2)

        expression = mu * p * p
        F = gen.qualify(
            gen.deformation_gradient(u),
            gen.DEFORMATION_GRADIENT,
        )

        self.assertIsInstance(mu, gen.MaterialParameter)
        self.assertEqual(mu.value, sp.Symbol("mu"))
        self.assertEqual(mu.default, 2.0)
        self.assertIn(gen.MATERIAL_PARAMETER, mu.qualifiers)
        self.assertEqual(sp.diff(expression, mu.symbol), p.value**2)

        self.assertIsInstance(F, gen.QualifiedExpression)
        self.assertEqual(F.value, gen.deformation_gradient(u))
        self.assertEqual(gen.qualifiers(F), (gen.DEFORMATION_GRADIENT,))

    def test_equation_system_accepts_vector_scalar_energy_and_residual_equations(self):
        system = gen.EquationSystem(3)
        displacement = system.vector_field("u", family="displacement")
        pressure = system.scalar_field("p", family="pressure")
        variables = sp.symbols("F[0:9]")

        energy = system.add_energy(
            "solid",
            variables[0],
            fields=(displacement,),
            variables=(variables,),
        )
        residual = system.add_residual(
            "flow",
            lambda residual_system: None,
            fields=(displacement, pressure),
        )

        self.assertTrue(displacement.is_vector)
        self.assertTrue(pressure.is_scalar)
        self.assertEqual(energy.form, gen.EquationForm.ENERGY)
        self.assertEqual(residual.form, gen.EquationForm.RESIDUAL)
        self.assertEqual(system.equations, (energy, residual))

    def test_equation_system_builder_maps_symbolic_fields_to_equations(self):
        builder = gen.EquationSystemBuilder(3)
        displacement = builder.vector_field("u", family="displacement")
        pressure = builder.scalar_field("p", family="pressure")
        F = gen.variable(
            gen.Identity(3) + gen.grad(displacement),
            name="F",
            qualifier=gen.DEFORMATION_GRADIENT,
        )

        builder.add_energy("solid", F.value[0, 0], fields=(displacement,), variables=(F,))
        builder.add_residual("flow", lambda residual_system: None, fields=(displacement, pressure))

        system = builder.build()
        self.assertIsInstance(displacement, gen.VectorField)
        self.assertIsInstance(pressure, gen.ScalarField)
        self.assertEqual(tuple(field.name for field in system.fields), ("u", "p"))
        self.assertEqual(tuple(field.components for field in system.fields), (3, 1))
        self.assertEqual(
            tuple(field.family for field in system.equations[1].fields),
            ("displacement", "pressure"),
        )

    def test_equation_system_builder_derives_energy_and_merit_forms(self):
        builder = gen.EquationSystemBuilder(1)
        p = builder.scalar_field("p")

        energy = builder.derive_energy_forms(p * p, variables=p)
        merit = builder.derive_merit_forms(p * p + p, variables=p)

        self.assertEqual(tuple(energy.standard_forms()), ("form_0", "form_1", "form_2"))
        self.assertIs(energy.standard_form(gen.StandardFormName.TWO), energy.forms[2])
        self.assertEqual(energy.forms[0].expression, p.value**2)
        self.assertEqual(energy.forms[1].expression, sp.Matrix([2 * p.value]))
        self.assertEqual(
            energy.forms[2].expression,
            sp.Matrix([2 * sp.Symbol("p_trial")]),
        )
        self.assertEqual(merit.forms[1].expression, sp.Matrix([2 * p.value + 1]))

    def test_energy_equation_uses_explicit_differentiation_variables(self):
        builder = gen.EquationSystemBuilder(1)
        p = builder.scalar_field("p")

        equation = builder.add_energy("stored", p * p, fields=(p,), variables=(p,))
        system = builder.build()
        forms = system.form_collection(equation)
        evaluated = gen._evaluate_equation(1, equation, forms)

        self.assertEqual(equation.variables, (p.value,))
        self.assertEqual(
            evaluated.form_evaluation.form(gen.FormOrder.ONE).expression,
            sp.Matrix([2 * p.value]),
        )
        self.assertEqual(
            evaluated.form_evaluation.form(gen.FormOrder.TWO).expression,
            sp.Matrix([2 * sp.Symbol("p_trial")]),
        )

    def test_equation_system_owns_standard_form_collections(self):
        builder = gen.EquationSystemBuilder(1)
        p = builder.scalar_field("p", family="pressure")
        q = gen.test_function(p)

        energy = builder.add_energy("stored", p * p, fields=(p,), variables=(p,))
        residual = builder.add_residual("flow", p * q, fields=(p,))
        system = builder.build()

        energy_forms = system.form_collection(energy)
        residual_forms = system.form_collection("flow")

        self.assertIsInstance(energy_forms, gen.FormCollection)
        self.assertIsInstance(residual_forms, gen.FormCollection)
        self.assertEqual(energy_forms.equation_name, "stored")
        self.assertEqual(residual_forms.equation_name, "flow")
        self.assertEqual(tuple(energy_forms.standard_forms()), ("form_0", "form_1", "form_2"))
        self.assertEqual(tuple(residual_forms.standard_forms()), ("form_0", "form_1", "form_2"))
        self.assertEqual(energy_forms.form(gen.FormOrder.ONE).expression, sp.Matrix([2 * p.value]))
        self.assertEqual(
            residual_forms.form(gen.FormOrder.ONE).expression,
            sp.Matrix([p.value * q.value]),
        )
        self.assertEqual(
            residual_forms.residual_expressions[0],
            p.value * q.value,
        )
        residual_metadata = residual_forms.form_metadata(gen.FormOrder.ONE)
        action_metadata = residual_forms.form_metadata(gen.FormOrder.TWO)
        self.assertIsInstance(residual_metadata, gen.FormMetadata)
        self.assertEqual(residual_metadata.coefficients[0].row_field, "p")
        self.assertEqual(residual_metadata.coefficients[0].value, p.value)
        self.assertTrue(residual_metadata.dependencies.current)
        self.assertFalse(residual_metadata.dependencies.direction)
        self.assertIn(gen.FormQualifier("p", "field_family", "pressure"), energy_forms.qualifiers)
        self.assertIn(gen.FormQualifier("p", "field_family", "pressure"), residual_forms.qualifiers)
        energy_dependencies = energy_forms.form_metadata(gen.FormOrder.ONE).dependencies
        self.assertIsInstance(energy_dependencies, gen.FormDependencies)
        self.assertEqual(energy_dependencies.symbols, (p.value,))
        self.assertEqual(energy_dependencies.current_symbols, (p.value,))
        self.assertEqual(action_metadata.coefficients[0].value, sp.Symbol("p_direction"))
        self.assertTrue(action_metadata.dependencies.direction)
        self.assertFalse(action_metadata.dependencies.previous)
        self.assertTrue(residual_metadata.blocks)
        self.assertTrue(action_metadata.blocks)
        residual_block = residual_forms.block(gen.FormOrder.ONE, "p")
        action_block = residual_forms.block(gen.FormOrder.TWO, "p", "p")
        self.assertIsInstance(residual_block, gen.FormBlock)
        self.assertIsInstance(action_block, gen.FormBlock)
        self.assertEqual(residual_block.expression, p.value * q.value)
        self.assertEqual(action_block.expression, sp.Symbol("p_direction") * q.value)
        self.assertEqual(action_metadata.blocks, residual_forms.blocks_for(gen.FormOrder.TWO))
        self.assertEqual(residual_forms.block_matrix(gen.FormOrder.TWO), ((action_block,),))
        residual_unit = gen._residual_codegen_unit(
            "material",
            1,
            gen._evaluate_equation(1, residual, residual_forms),
        )
        self.assertIs(residual_unit.form_collection, residual_forms)
        # The unit carries the lowered forms; beside them only a flag, never the system.
        self.assertEqual(residual_unit.payload, {"diagnostics": True})
        self.assertIs(system.form_collection(energy), energy_forms)
        self.assertEqual(system.form_collections(), (energy_forms, residual_forms))

    def test_generation_evaluation_requires_lowered_form_collection(self):
        builder = gen.EquationSystemBuilder(1)
        p = builder.scalar_field("p")
        q = gen.test_function(p)

        energy = builder.add_energy("stored", p * p, fields=(p,), variables=(p,))
        residual = builder.add_residual("flow", p * q, fields=(p,))

        with self.assertRaises(TypeError):
            gen._evaluate_equation(1, energy, None)
        with self.assertRaises(TypeError):
            gen._evaluate_equation(1, residual, None)

    def test_hyperelastic_energy_records_deformation_gradient_explicitly(self):
        builder = gen.EquationSystemBuilder(2)
        u = builder.vector_field("u", family="displacement")
        F = gen.variable(
            gen.Identity(2) + gen.grad(u),
            name="F",
            qualifier=gen.DEFORMATION_GRADIENT,
        )

        equation = builder.add_energy("solid", gen.inner(F, F), fields=(u,), variables=(F,))

        self.assertEqual(equation.variables, tuple(F.value))

    def test_code_generator_requires_explicit_equation_systems(self):
        builder = gen.EquationSystemBuilder(2)
        p = builder.scalar_field("p")
        builder.add_energy("", p * p, fields=(p,), variables=(p,))
        systems = gen.EquationSystems(builder.build())

        material = gen.CodeGenerator("explicit_system", systems, elements=("TRI3",))

        self.assertEqual(material.systems.dims, (2,))
        with self.assertRaisesRegex(TypeError, "not a callback"):
            gen.CodeGenerator("callback_system", lambda system: None, elements=("TRI3",))

    def test_equation_system_builder_derives_residual_and_jacobian_action_forms(self):
        builder = gen.EquationSystemBuilder(2)
        u = builder.vector_field("u", 2)
        residual = sp.Matrix([u[0] + u[1], u[0] - u[1]])

        forms = builder.derive_residual_forms(residual, fields=(u,))

        self.assertEqual(tuple(forms.standard_forms()), ("form_0", "form_1", "form_2"))
        self.assertIs(forms.standard_form("form_1"), forms.forms[1])
        # The Jacobian is symmetric, so the 0-form is the potential of the residual.
        potential = forms.forms[0].expression
        self.assertEqual(potential, u[0] ** 2 / 2 + u[0] * u[1] - u[1] ** 2 / 2)
        self.assertEqual(
            sp.Matrix([sp.diff(potential, component) for component in (u[0], u[1])]), residual
        )
        self.assertEqual(forms.forms[1].expression, residual)
        self.assertEqual(
            forms.forms[2].expression,
            sp.Matrix([
                sp.Symbol("u_trial[0]") + sp.Symbol("u_trial[1]"),
                sp.Symbol("u_trial[0]") - sp.Symbol("u_trial[1]"),
            ]),
        )

    def test_equation_system_builder_handles_mixed_scalar_vector_forms(self):
        builder = gen.EquationSystemBuilder(2)
        u = builder.vector_field("u", family="displacement")
        p = builder.scalar_field("p", family="pressure")
        residual = sp.Matrix([u[0] + p.value, u[1] - p.value, p.value + u[0] - u[1]])

        forms = builder.derive_residual_forms(residual, fields=(u, p))

        self.assertEqual(forms.forms[1].expression, residual)
        self.assertEqual(
            forms.forms[2].expression,
            sp.Matrix([
                sp.Symbol("u_trial[0]") + sp.Symbol("p_trial"),
                sp.Symbol("u_trial[1]") - sp.Symbol("p_trial"),
                sp.Symbol("p_trial") + sp.Symbol("u_trial[0]") - sp.Symbol("u_trial[1]"),
            ]),
        )
        self.assertEqual(
            tuple(field.family for field in builder.build().fields),
            ("displacement", "pressure"),
        )

    def test_residual_form_collection_exposes_coupled_block_matrix(self):
        builder = gen.EquationSystemBuilder(2)
        u = builder.scalar_field("u")
        v = builder.scalar_field("v")
        q_u = gen.test_function(u)
        q_v = gen.test_function(v)
        builder.add_residual(
            "coupled",
            (u.value + 2 * v.value) * q_u + (3 * u.value - v.value) * q_v,
            fields=(u, v),
        )
        forms = builder.build().form_collection("coupled")

        residual_blocks = forms.blocks_for(gen.FormOrder.ONE)
        action_blocks = forms.blocks_for(gen.FormOrder.TWO)
        self.assertEqual(tuple(block.row_field for block in residual_blocks), ("u", "v"))
        self.assertEqual(len(action_blocks), 4)

        matrix = forms.block_matrix(gen.FormOrder.TWO)
        self.assertEqual(
            tuple(tuple(block.name for block in row) for row in matrix),
            (
                ("form_2_u_u", "form_2_u_v"),
                ("form_2_v_u", "form_2_v_v"),
            ),
        )
        self.assertEqual(matrix[0][1].expression, 2 * sp.Symbol("v_direction") * q_u.value)
        self.assertEqual(matrix[1][0].expression, 3 * sp.Symbol("u_direction") * q_v.value)
        self.assertTrue(matrix[0][1].is_coupling)
        self.assertTrue(matrix[1][1].is_diagonal)
        self.assertEqual(matrix[0][1].coefficients[0].row_field, "u")
        self.assertTrue(matrix[0][1].dependencies.direction)
        self.assertEqual(matrix[0][1].dependencies.direction_symbols, (sp.Symbol("v_direction"),))
        self.assertNotIn(sp.Symbol("u_direction"), matrix[0][1].dependencies.symbols)

    def test_backend_rejects_coefficients_not_declared_by_form_metadata(self):
        from ..backends.soa import _validate_coefficient_dependencies
        from ..forms.residual import WeakResidualCoefficients

        coeffs = (WeakResidualCoefficients("u", sp.Symbol("mu"), (sp.S.Zero, sp.S.Zero)),)
        with self.assertRaisesRegex(ValueError, "undeclared FormMetadata inputs: mu"):
            _validate_coefficient_dependencies(
                "broken",
                gen.FormDependencies(),
                coeffs,
            )

    def test_generates_hyperelastic_material(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                neohookean_ogden,
                out_dir,
                # TRI3 publishes the affine kernels alone, QUAD4 the isoparametric
                # ones (`plans/geometry_variants`): together the 2D wrapper has both.
                elements=("TRI3", "QUAD4"),
            )
            names = _relative_sources(result, out_dir)
            self.assertIn(
                "d2/tri3/neohookean_ogden_tri3_operator.cpp",
                names,
            )
            self.assertIn("d2/neohookean_ogden_d2_simplex_local.hpp", names)
            self.assertIn("kernel_diagnostics.hpp", names)
            self.assertIn("op/sfem_GeneratedNeoHookeanOgden.cpp", names)
            self.assertIn("op/sfem_GeneratedNeoHookeanOgden_c_abi.hpp", names)
            self.assertIn("op/sfem_GeneratedNeoHookeanOgden_affine_dispatch.cpp", names)
            self.assertIn("op/sfem_GeneratedNeoHookeanOgden_isoparametric_dispatch.cpp", names)
            self.assertIn("op/sfem_GeneratedNeoHookeanOgden_diagnostics_dispatch.cpp", names)
            self.assertNotIn("op/sfem_GeneratedNeoHookeanOgden_dispatch.cpp", names)
            self.assertIn("op/sfem_GeneratedNeoHookeanOgden_manifest.json", names)
            self.assertIn("op/sfem_GeneratedNeoHookeanOgden_registration.cpp", names)
            wrapper = os.path.join(
                out_dir,
                "op",
                "sfem_GeneratedNeoHookeanOgden.cpp",
            )
            with open(wrapper, encoding="utf-8") as stream:
                source = stream.read()
            operator = os.path.join(
                out_dir,
                "d2",
                "tri3",
                "neohookean_ogden_tri3_operator.cpp",
            )
            with open(operator, encoding="utf-8") as stream:
                operator_source = stream.read()
            header = os.path.join(
                out_dir,
                "op",
                "sfem_GeneratedNeoHookeanOgden.hpp",
            )
            with open(header, encoding="utf-8") as stream:
                header_source = stream.read()
            self.assertIn("public Op", header_source)
            self.assertIn("double flops_gradient() const override;", header_source)
            self.assertIn("size_t memory_traffic_bytes_apply() const override;", header_source)
            self.assertIn(
                "neohookean_ogden_gradient_2d_i_msoa",
                source,
            )
            self.assertIn(
                "neohookean_ogden_objective_steps_2d_a_msoa",
                source,
            )
            for private_function in (
                "neohookean_ogden_tri3_objective_a_msoa",
                "neohookean_ogden_tri3_objective_i_msoa",
                "neohookean_ogden_tri3_objective_steps_a_msoa",
                "neohookean_ogden_tri3_objective_steps_i_msoa",
                "neohookean_ogden_tri3_gradient_a_msoa",
                "neohookean_ogden_tri3_gradient_i_msoa",
            ):
                self.assertNotIn(private_function, source)
            for form in ("objective_steps", "gradient", "apply"):
                self.assertIn("neohookean_ogden_tri3_%s_a_msoa(" % form, operator_source)
            self.assertNotIn("_i_msoa", operator_source)
            self.assertIn("double GeneratedNeoHookeanOgden::flops_gradient() const", source)
            self.assertIn(
                "neohookean_ogden_gradient_2d_soa_diagnostics(domain.element_type)",
                source,
            )
            self.assertIn(
                "KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements)",
                source,
            )
            self.assertIn(
                "KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements)",
                source,
            )
            self.assertIn(
                "KernelDiagnostics_total_bytes_affine_mesh(diagnostics, nelements",
                source,
            )
            self.assertNotIn("neohookean_ogden_tri3_gradient_soa_diagnostics()", source)
            self.assertNotIn("neohookean_ogden_tri3_apply_soa_diagnostics()", source)
            self.assertIn(
                "const geom_t *const *adjugate = nullptr;",
                source,
            )
            self.assertIn("int cache_affine_geometry(", source)
            self.assertIn("const bool matched = set_affine_option", source)
            self.assertIn(
                "cache_affine_geometry(impl_->space, *impl_->domains, needs_affine_geometry)",
                source,
            )
            self.assertIn("&ret->impl_->gradient_uses_affine", source)
            self.assertLess(
                source.index("read_affine_options(node"),
                source.index("if (ret->initialize(block_names)"),
            )
            self.assertIn(
                "template <typename s_t, typename g_t, int VS>",
                operator_source,
            )
            self.assertIn(
                "ageom_stream<s_t, g_t, VS>",
                operator_source,
            )
            self.assertNotIn("generated_neohookean_ogden", source)
            c_abi = os.path.join(
                out_dir,
                "op",
                "sfem_GeneratedNeoHookeanOgden_c_abi.hpp",
            )
            with open(c_abi, encoding="utf-8") as stream:
                declarations = stream.read()
            self.assertIn(
                "extern \"C\" int neohookean_ogden_gradient_2d_i_msoa",
                declarations,
            )
            self.assertIn(
                "extern \"C\" const sfem::codegen::KernelDiagnostics *neohookean_ogden_gradient_2d_soa_diagnostics",
                declarations,
            )
            self.assertNotIn(
                "extern \"C\" const sfem::codegen::KernelDiagnostics *neohookean_ogden_tri3_gradient_soa_diagnostics",
                declarations,
            )
            self.assertIn(
                "extern \"C\" int neohookean_ogden_apply_2d_a_msoa",
                declarations,
            )
            self.assertIn("const smesh::ElemType element_type", declarations)
            self.assertNotIn(
                "extern \"C\" int neohookean_ogden_tri3_apply_a_msoa",
                declarations,
            )
            self.assertIn(
                "const geom_t *const RSTR g_det0",
                declarations,
            )
            manifest = os.path.join(
                out_dir,
                "op",
                "sfem_GeneratedNeoHookeanOgden_manifest.json",
            )
            with open(manifest, encoding="utf-8") as stream:
                metadata = json.load(stream)
            self.assertEqual(metadata["schema"], "sfem.generated_op_manifest.v1")
            self.assertEqual(metadata["material"], "neohookean_ogden")
            self.assertEqual(metadata["op_name"], "GeneratedNeoHookeanOgden")
            self.assertEqual(metadata["wrapper"]["header"], "op/sfem_GeneratedNeoHookeanOgden.hpp")
            self.assertEqual(metadata["wrapper"]["source"], "op/sfem_GeneratedNeoHookeanOgden.cpp")
            self.assertEqual(metadata["wrapper"]["c_abi_header"], "op/sfem_GeneratedNeoHookeanOgden_c_abi.hpp")
            self.assertEqual(
                metadata["registration"]["source"],
                "op/sfem_GeneratedNeoHookeanOgden_registration.cpp",
            )
            self.assertEqual(
                metadata["registration"]["function"],
                "sfem::register_GeneratedNeoHookeanOgden_generated_op",
            )
            self.assertEqual(metadata["factory"]["create"], "sfem::GeneratedNeoHookeanOgden::create")
            self.assertIn(".", metadata["generated_include_paths"])
            self.assertIn("d2", metadata["generated_include_paths"])
            self.assertIn("d2/tri3", metadata["generated_include_paths"])
            self.assertIn("op", metadata["generated_include_paths"])
            self.assertIn(
                "neohookean_ogden_gradient_2d_i_msoa",
                {entry["name"] for entry in metadata["c_abi"]},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "objective_steps"),
                {"affine", "isoparametric"},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "gradient"),
                {"affine", "isoparametric"},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "apply"),
                {"affine", "isoparametric"},
            )
            with open(
                os.path.join(out_dir, "op", "sfem_GeneratedNeoHookeanOgden_registration.cpp"),
                encoding="utf-8",
            ) as stream:
                registration = stream.read()
            self.assertIn('OpFactory::register_op("GeneratedNeoHookeanOgden"', registration)

    def test_generated_op_dispatch_sources_split_by_geometry_layout(self):
        class Material:
            name = "demo"
            op_name = "GeneratedDemo"

        kernel_sources = {
            "d2/tri3/demo_tri3_operator.cpp": """
extern "C" int demo_tri3_apply_i_msoa(ptrdiff_t n, idx_t **elements) { return 0; }
extern "C" int demo_tri3_apply_a_msoa(ptrdiff_t n, idx_t **elements) { return 0; }
extern "C" int demo_tri3_apply_packed_i_msoa(ptrdiff_t n, idx_t **elements) { return 0; }
extern "C" int demo_tri3_apply_packed_a_msoa(ptrdiff_t n, idx_t **elements) { return 0; }
""",
        }

        # `_dispatch_sources` returns the sources and the signatures it declared
        # while writing them -- the second half arrived with "the wrapper stops
        # parsing signatures it wrote itself", and this call was not updated, so
        # `set(files)` was hashing two dicts and raising `TypeError` rather than
        # testing anything.
        files, _declared_signatures = _dispatch_sources(
            Material(),
            ("TRI3",),
            "sfem_GeneratedDemo_c_abi.hpp",
            kernel_sources,
        )

        self.assertEqual(
            set(files),
            {
                "op/sfem_GeneratedDemo_isoparametric_dispatch.cpp",
                "op/sfem_GeneratedDemo_affine_dispatch.cpp",
                "op/sfem_GeneratedDemo_packed_isoparametric_dispatch.cpp",
                "op/sfem_GeneratedDemo_packed_affine_dispatch.cpp",
            },
        )
        self.assertIn(
            "demo_apply_2d_i_msoa",
            files["op/sfem_GeneratedDemo_isoparametric_dispatch.cpp"],
        )
        self.assertIn(
            "demo_apply_2d_a_msoa",
            files["op/sfem_GeneratedDemo_affine_dispatch.cpp"],
        )
        self.assertIn(
            "demo_apply_packed_2d_i_msoa",
            files["op/sfem_GeneratedDemo_packed_isoparametric_dispatch.cpp"],
        )
        self.assertIn(
            "demo_apply_packed_2d_a_msoa",
            files["op/sfem_GeneratedDemo_packed_affine_dispatch.cpp"],
        )
        self.assertNotIn(
            "demo_tri3_apply_a_msoa",
            files["op/sfem_GeneratedDemo_isoparametric_dispatch.cpp"],
        )

    def test_energy_kernel_signatures_prune_unused_material_parameters(self):
        mu = gen.material_parameter("mu")
        system = gen.EquationSystemBuilder(2)
        V = gen.FunctionSpace(gen.VectorElement("Lagrange", degree=1))
        with gen.geometric_dimension_context(2):
            u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)
            F = gen.variable(
                gen.Identity(2) + gen.grad(u),
                name="F",
                qualifier=gen.DEFORMATION_GRADIENT,
            )
            system.add_energy("", mu * gen.inner(F, F), fields=(u,), variables=(F,))
        material = gen.CodeGenerator(
            "energy_pruning",
            gen.EquationSystems(system.build()),
            elements=("TRI3",),
            parameter_defaults=(("mu", 1.0), ("unused", 2.0)),
        )

        forms = material.systems.for_dim(2).form_collection("")
        for order in (gen.FormOrder.ZERO, gen.FormOrder.ONE, gen.FormOrder.TWO):
            dependencies = forms.form_metadata(order).dependencies
            self.assertIn(mu.value, dependencies.parameters)
            self.assertNotIn(sp.Symbol("unused"), dependencies.symbols)

        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(material, out_dir, elements=("TRI3",))
            generated_parts = []
            for path in result.sources:
                if path.endswith((".cpp", ".hpp")):
                    with open(path, encoding="utf-8") as input_file:
                        generated_parts.append(input_file.read())
            generated = "\n".join(generated_parts)

        self.assertIn("const s_t mu", generated)
        self.assertNotIn("unused", generated)

    def test_linear_elasticity_hessian_apply_prunes_current_state(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(linear_elasticity, out_dir, elements=("TET4",))

            def read_generated(suffix):
                path = next(path for path in result.sources if path.endswith(suffix))
                with open(path, encoding="utf-8") as input_file:
                    return input_file.read()

            local = read_generated("linear_elasticity_d3_simplex_local.hpp")
            apply_block = local[local.index("linear_elasticity_d3_simplex_apply_block") :]
            self.assertNotIn("gu", apply_block)
            self.assertNotIn("u_streams", apply_block)

            c_abi = read_generated("sfem_GeneratedLinearElasticity_c_abi.hpp")
            apply_declarations = re.findall(
                r'extern "C" int linear_elasticity_apply_[^;]+;',
                c_abi,
                flags=re.S,
            )
            self.assertTrue(apply_declarations)
            for declaration in apply_declarations:
                self.assertNotIn("u_stride", declaration)
                self.assertNotIn("ux", declaration)

            wrapper = read_generated("sfem_GeneratedLinearElasticity.cpp")
            self.assertIn("double GeneratedLinearElasticity::flops_apply() const", wrapper)
            self.assertIn(
                "linear_elasticity_apply_3d_soa_diagnostics(domain.element_type)",
                wrapper,
            )
            self.assertIn(
                "KernelDiagnostics_total_flops_affine_mesh(diagnostics, nelements)",
                wrapper,
            )
            self.assertIn(
                "KernelDiagnostics_total_flops_isoparametric_mesh(diagnostics, nelements)",
                wrapper,
            )
            self.assertIn(
                "linear_elasticity_gradient_3d_soa_diagnostics(domain.element_type)",
                wrapper,
            )
            apply_calls = re.findall(
                r"linear_elasticity_apply_[^(]+\([^;\n]+\)",
                wrapper,
            )
            self.assertTrue(apply_calls)
            for call in apply_calls:
                self.assertNotIn("x +", call)

    def test_generated_dense_element_api_headers_are_local_and_include_only(self):
        compiler = shutil.which("c++")

        def read(path):
            with open(path, encoding="utf-8") as input_file:
                return input_file.read()

        with tempfile.TemporaryDirectory() as out_dir:
            le_dir = os.path.join(out_dir, "linear_elasticity")
            nh_dir = os.path.join(out_dir, "neohookean")
            le_result = gen.generate(linear_elasticity, le_dir, elements=("TET4", "HEX8"))
            nh_result = gen.generate(neohookean_ogden, nh_dir, elements=("TET4", "HEX8"))

            le_names = _relative_sources(le_result, le_dir)
            nh_names = _relative_sources(nh_result, nh_dir)
            self.assertIn(os.path.join("d3", "tet4", "linear_elasticity_tet4_element.hpp"), le_names)
            self.assertIn(os.path.join("d3", "hex8", "linear_elasticity_hex8_element.hpp"), le_names)
            self.assertIn(
                os.path.join("d3", "proteus_hex8", "linear_elasticity_proteus_hex8_element.hpp"),
                le_names,
            )
            self.assertIn(os.path.join("op", "sfem_GeneratedLinearElasticity_element_api.hpp"), le_names)
            self.assertIn(os.path.join("d3", "tet4", "neohookean_ogden_tet4_element.hpp"), nh_names)
            self.assertIn(os.path.join("d3", "hex8", "neohookean_ogden_hex8_element.hpp"), nh_names)
            self.assertIn(
                os.path.join("d3", "proteus_hex8", "neohookean_ogden_proteus_hex8_element.hpp"),
                nh_names,
            )
            self.assertIn(os.path.join("op", "sfem_GeneratedNeoHookeanOgden_element_api.hpp"), nh_names)

            le_header = read(
                os.path.join(le_dir, "d3", "tet4", "linear_elasticity_tet4_element.hpp")
            )
            le_hex8_header = read(
                os.path.join(le_dir, "d3", "hex8", "linear_elasticity_hex8_element.hpp")
            )
            nh_header = read(
                os.path.join(nh_dir, "d3", "tet4", "neohookean_ogden_tet4_element.hpp")
            )
            nh_hex8_header = read(
                os.path.join(nh_dir, "d3", "hex8", "neohookean_ogden_hex8_element.hpp")
            )
            le_dispatch = read(
                os.path.join(le_dir, "op", "sfem_GeneratedLinearElasticity_element_api.hpp")
            )

            for operation in ("energy", "gradient", "hessian"):
                for suffix in ("", "coords_", "geometry_"):
                    self.assertIn(
                        "linear_elasticity_tet4_%s_%s"
                        % (operation, abi_local_level(suffix)),
                        le_header,
                    )
                    self.assertIn(
                        "linear_elasticity_%s_3d_%s"
                        % (operation, abi_local_level(suffix)),
                        le_dispatch,
                    )

            forbidden_signature_inputs = (
                "idx_t **",
                "points",
                "rowptr",
                "colidx",
                "values_to_write",
            )
            le_hessian = _generated_function_signature(
                le_header,
                "linear_elasticity_tet4_hessian_esoa",
            )
            nh_hessian = _generated_function_signature(
                nh_header,
                "neohookean_ogden_tet4_hessian_esoa",
            )
            for token in forbidden_signature_inputs:
                self.assertNotIn(token, le_hessian)
                self.assertNotIn(token, nh_hessian)
            self.assertNotRegex(le_hessian, r"\belements\b")
            self.assertNotRegex(nh_hessian, r"\belements\b")
            self.assertIn("coords", le_hessian)
            self.assertIn("matrix_streams", le_hessian)
            self.assertNotIn("u_streams", le_hessian)
            self.assertIn("u_streams", nh_hessian)
            self.assertIn("linear_elasticity_proteus_hex8_hessian_esoa", le_hex8_header)
            self.assertIn("SHAPE_ORDER[NS] = {0, 1, 3, 2, 4, 5, 7, 6}", le_hex8_header)
            self.assertIn("neohookean_ogden_hex8_hessian_esoa", nh_hex8_header)
            # The block's geometry slice is named once per quadrature point
            # and read by lane, rather than each lane rebuilding the index.
            le_proteus_header = read(
                os.path.join(le_dir, "d3", "proteus_hex8", "linear_elasticity_proteus_hex8_element.hpp")
            )
            self.assertIn("adj[0] + q * nelements + evb", le_proteus_header)
            self.assertIn("badj0_q[lane] = adj0_q[lane];", le_proteus_header)
            # A P1 element has one geometry, so its slice carries no point.
            self.assertIn("adj[0] + evb", le_header)
            self.assertNotIn("q * nelements", le_header)
            self.assertIn("template <typename s_t, int VS, typename elem_type_t>", le_dispatch)
            self.assertNotIn("smesh_mesh.hpp", le_dispatch)
            self.assertNotIn("smesh_elem_type.hpp", le_dispatch)

            with open(
                os.path.join(le_dir, "op", "sfem_GeneratedLinearElasticity_manifest.json"),
                encoding="utf-8",
            ) as input_file:
                le_manifest = json.load(input_file)
            header_api = {entry["header"]: entry for entry in le_manifest["header_api"]}
            self.assertEqual(
                header_api["d3/tet4/linear_elasticity_tet4_element.hpp"]["kind"],
                "dense_element",
            )
            self.assertEqual(
                header_api["op/sfem_GeneratedLinearElasticity_element_api.hpp"]["kind"],
                "dense_element_dispatch",
            )
            self.assertEqual(
                header_api["d3/tet4/linear_elasticity_tet4_element.hpp"]["gather_scatter"],
                "external",
            )

            if compiler is None:
                self.skipTest("c++ compiler is not available")

            le_include_only = r'''
#include "op/sfem_GeneratedLinearElasticity_element_api.hpp"
int main() {
  constexpr int N = 1;
  double data[144][N] = {};
  const double *coords[12];
  const double *u_streams[12];
  double *out_streams[12];
  double *matrix_streams[144];
  double values[N] = {};
  for (int i = 0; i < 12; ++i) {
    coords[i] = data[i];
    u_streams[i] = data[i];
    out_streams[i] = data[i];
  }
  for (int i = 0; i < 144; ++i) {
    matrix_streams[i] = data[i];
  }
  int status = sfem::codegen::linear_elasticity_tet4_energy_esoa<double, 16>(N, coords, 1.0, 1.0, u_streams, values);
  status |= sfem::codegen::linear_elasticity_tet4_gradient_esoa<double, 16>(N, coords, 1.0, 1.0, u_streams, out_streams);
  status |= sfem::codegen::linear_elasticity_tet4_hessian_esoa<double, 16>(N, coords, 1.0, 1.0, matrix_streams);
  status |= sfem::codegen::linear_elasticity_hessian_3d_esoa<double, 16>(4, N, coords, 1.0, 1.0, matrix_streams);
  return status;
}
'''
            nh_include_only = r'''
#include "op/sfem_GeneratedNeoHookeanOgden_element_api.hpp"
int main() {
  constexpr int N = 1;
  double data[144][N] = {};
  const double *coords[12];
  const double *u_streams[12];
  double *matrix_streams[144];
  for (int i = 0; i < 12; ++i) {
    coords[i] = data[i];
    u_streams[i] = data[i];
  }
  for (int i = 0; i < 144; ++i) {
    matrix_streams[i] = data[i];
  }
  int status = sfem::codegen::neohookean_ogden_tet4_hessian_esoa<double, 16>(N, coords, 1.0, 1.0, u_streams, matrix_streams);
  status |= sfem::codegen::neohookean_ogden_hessian_3d_esoa<double, 16>(4, N, coords, 1.0, 1.0, u_streams, matrix_streams);
  return status;
}
'''
            nh_hex8_include_only = r'''
#include "op/sfem_GeneratedNeoHookeanOgden_element_api.hpp"
int main() {
  constexpr int N = 1;
  double data[576][N] = {};
  const double *coords[24];
  const double *u_streams[24];
  double *matrix_streams[576];
  for (int i = 0; i < 24; ++i) {
    coords[i] = data[i];
    u_streams[i] = data[i];
  }
  for (int i = 0; i < 576; ++i) {
    matrix_streams[i] = data[i];
  }
  int status = sfem::codegen::neohookean_ogden_hex8_hessian_esoa<double, 16>(N, coords, 1.0, 1.0, u_streams, matrix_streams);
  status |= sfem::codegen::neohookean_ogden_hessian_3d_esoa<double, 16>(8, N, coords, 1.0, 1.0, u_streams, matrix_streams);
  return status;
}
'''
            le_hex8_include_only = r'''
#include "op/sfem_GeneratedLinearElasticity_element_api.hpp"
int main() {
  constexpr int N = 1;
  double data[576][N] = {};
  const double *coords[24];
  double *matrix_streams[576];
  for (int i = 0; i < 24; ++i) {
    coords[i] = data[i];
  }
  for (int i = 0; i < 576; ++i) {
    matrix_streams[i] = data[i];
  }
  int status = sfem::codegen::linear_elasticity_hex8_hessian_esoa<double, 16>(N, coords, 1.0, 1.0, matrix_streams);
  status |= sfem::codegen::linear_elasticity_hessian_3d_esoa<double, 16>(8, N, coords, 1.0, 1.0, matrix_streams);
  return status;
}
'''
            _compile_include_only(self, compiler, le_result, le_dir, le_include_only, "le_element_api_include_only")
            _compile_include_only(self, compiler, le_result, le_dir, le_hex8_include_only, "le_hex8_element_api_include_only")
            _compile_include_only(self, compiler, nh_result, nh_dir, nh_include_only, "nh_element_api_include_only")
            _compile_include_only(self, compiler, nh_result, nh_dir, nh_hex8_include_only, "nh_hex8_element_api_include_only")

    def test_tet4_linear_elasticity_expands_constant_simplex_gradients(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(linear_elasticity, out_dir, elements=("TET4",))
            local_path = next(
                path
                for path in result.sources
                if path.endswith("linear_elasticity_d3_simplex_local.hpp")
            )
            with open(local_path, encoding="utf-8") as input_file:
                local = input_file.read()
            operator_path = next(
                path
                for path in result.sources
                if path.endswith("linear_elasticity_tet4_operator.cpp")
            )
            with open(operator_path, encoding="utf-8") as input_file:
                operator = input_file.read()

        generic_objective = local[
            local.index("linear_elasticity_d3_simplex_objective_block") :
            local.index("linear_elasticity_d3_simplex_tet4_objective_block")
        ]
        tet4_objective = local[
            local.index("linear_elasticity_d3_simplex_tet4_objective_block") :
            local.index("linear_elasticity_d3_simplex_gradient_block")
        ]
        generic_gradient = local[
            local.index("linear_elasticity_d3_simplex_gradient_block") :
            local.index("linear_elasticity_d3_simplex_tet4_gradient_block")
        ]
        tet4_gradient = local[
            local.index("linear_elasticity_d3_simplex_tet4_gradient_block") :
            local.index("linear_elasticity_d3_simplex_apply_block")
        ]
        generic_apply = local[
            local.index("linear_elasticity_d3_simplex_apply_block") :
            local.index("linear_elasticity_d3_simplex_tet4_apply_block")
        ]
        tet4_apply = local[local.index("linear_elasticity_d3_simplex_tet4_apply_block") :]

        for block in (generic_objective, generic_gradient, generic_apply):
            self.assertIn("const s_t *const RSTR grad_ref_x", block)
            self.assertIn("for (int shape = 0; shape < NS; ++shape)", block)
            self.assertIn("grad_ref_x[q * NS + shape]", block)
            self.assertIn("_ref0_values", block)

        self.assertIn(
            "const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];",
            tet4_objective,
        )
        self.assertIn(
            "const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];",
            tet4_gradient,
        )
        self.assertIn(
            "out_streams[0][lane] += -(loperand0) - loperand1 - loperand2;",
            tet4_gradient,
        )
        self.assertIn(
            "const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[3][lane];",
            tet4_apply,
        )
        for block in (tet4_objective, tet4_gradient, tet4_apply):
            self.assertNotIn("const s_t *const RSTR grad_ref_x", block)
            self.assertNotIn("const s_t *const RSTR grad_ref_y", block)
            self.assertNotIn("const s_t *const RSTR grad_ref_z", block)
            self.assertNotIn("for (int shape = 0; shape < NS; ++shape)", block)
            self.assertNotIn("grad_ref_x[q * NS + shape]", block)
            self.assertNotIn("_ref0_values", block)
            self.assertNotIn("loperand0_values", block)
        self.assertIn("linear_elasticity_d3_simplex_tet4_objective_block<", operator)
        self.assertIn("linear_elasticity_d3_simplex_tet4_gradient_block<", operator)
        self.assertIn("linear_elasticity_d3_simplex_tet4_apply_block<", operator)
        for call in re.findall(
            r"linear_elasticity_d3_simplex_tet4_(?:objective|gradient|apply)_block<[^;]+;",
            operator,
            flags=re.DOTALL,
        ):
            self.assertNotIn("affine_grad_ref", call)
            self.assertNotIn("isoparametric_grad_ref", call)

    def test_linear_elasticity_tet10_preserves_shared_simplex_header(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(linear_elasticity, out_dir, elements=("TET4", "TET10"))

            def read_generated(suffix):
                path = next(path for path in result.sources if path.endswith(suffix))
                with open(path, encoding="utf-8") as input_file:
                    return input_file.read()

            local = read_generated("linear_elasticity_d3_simplex_local.hpp")
            tet10_operator = read_generated("linear_elasticity_tet10_operator.cpp")

        self.assertIn("linear_elasticity_d3_simplex_gradient_block", local)
        self.assertIn("linear_elasticity_d3_simplex_tet4_gradient_block", local)
        self.assertIn("linear_elasticity_d3_simplex_apply_block", tet10_operator)
        self.assertNotIn("linear_elasticity_d3_simplex_tet4_apply_block", tet10_operator)
        # The connectivity slice for this node is named above the lane loop;
        # `ev` is still laid out node-major, which the two checks below pin.
        self.assertIn("idx_t *const RSTR ev_node = &ev[element_node * VS];", tet10_operator)
        self.assertIn("ev_node[lane] = element_shape[lane];", tet10_operator)
        self.assertNotIn("ev[lane * NS", tet10_operator)
        self.assertNotIn("ev[scatter * NS", tet10_operator)

    def test_generates_factory_registration_aggregate_from_op_manifests(self):
        manifests = []
        manifest_paths = []
        with tempfile.TemporaryDirectory() as out_dir:
            for material, element in (
                (linear_elasticity, "TET4"),
                (neohookean_ogden, "TRI3"),
                (two_phase_flow, "TRI3"),
            ):
                result = gen.generate(material, out_dir, elements=(element,), clean=False)
                manifest_path = next(
                    path
                    for path in result.sources
                    if path.endswith("_manifest.json")
                )
                manifest_paths.append(manifest_path)
                with open(manifest_path, encoding="utf-8") as input_file:
                    manifests.append(json.load(input_file))

            files = gen.generate_op_registration_files(manifests)
            self.assertEqual(
                set(files),
                {
                    "sfem_generated_ops_registration.hpp",
                    "sfem_generated_ops_registration.cpp",
                },
            )
            header = files["sfem_generated_ops_registration.hpp"]
            source = files["sfem_generated_ops_registration.cpp"]
            self.assertIn("void register_generated_ops();", header)
            self.assertIn("void register_GeneratedLinearElasticity_generated_op();", source)
            self.assertIn("void register_GeneratedNeoHookeanOgden_generated_op();", source)
            self.assertIn("void register_GeneratedTwoPhaseFlow_generated_op();", source)
            self.assertLess(
                source.index("register_GeneratedLinearElasticity_generated_op();"),
                source.index("register_GeneratedNeoHookeanOgden_generated_op();"),
            )
            self.assertLess(
                source.index("register_GeneratedNeoHookeanOgden_generated_op();"),
                source.index("register_GeneratedTwoPhaseFlow_generated_op();"),
            )

            from ..generators.op_registration import main as generate_registration_main

            registration_dir = os.path.join(out_dir, "registration")
            with redirect_stdout(io.StringIO()):
                generate_registration_main([*manifest_paths, "--out-dir", registration_dir])
            with open(
                os.path.join(registration_dir, "sfem_generated_ops_registration.cpp"),
                encoding="utf-8",
            ) as input_file:
                generated_source = input_file.read()
            self.assertIn("register_GeneratedLinearElasticity_generated_op();", generated_source)
            self.assertIn("register_GeneratedNeoHookeanOgden_generated_op();", generated_source)
            self.assertIn("register_GeneratedTwoPhaseFlow_generated_op();", generated_source)

            broken_registration = dict(manifests[0])
            broken_registration["registration"] = dict(broken_registration["registration"])
            broken_registration["registration"]["operator_name"] = "WrongGeneratedOp"
            with self.assertRaisesRegex(ValueError, "operator_name must match op_name"):
                gen.generate_op_registration_files([broken_registration])

            broken_runtime = json.loads(json.dumps(manifests[0]))
            broken_runtime["runtime_operations"][0]["variants"][0]["function"] = "missing_c_abi_symbol"
            with self.assertRaisesRegex(ValueError, "not declared in c_abi"):
                gen.generate_op_registration_files([broken_runtime])

            with self.assertRaisesRegex(ValueError, "operator 'GeneratedLinearElasticity' is duplicated"):
                gen.generate_op_registration_files([manifests[0], manifests[0]])

    def test_frontend_factory_consumes_generated_op_registration_aggregate(self):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
        factory_path = os.path.join(repo_root, "src", "frontend", "ops", "sfem_OpFactory.cpp")
        with open(factory_path, encoding="utf-8") as input_file:
            factory_source = input_file.read()

        self.assertIn('#include "generated/sfem_generated_ops_registration.hpp"', factory_source)
        self.assertIn("register_generated_ops();", factory_source)
        self.assertNotIn('#include "generated/linear_elasticity/op/sfem_GeneratedLinearElasticity.hpp"', factory_source)
        self.assertNotIn('#include "sfem_GeneratedNeoHookeanOgden.hpp"', factory_source)
        self.assertNotIn('#include "sfem_GeneratedTwoPhaseFlow.hpp"', factory_source)
        self.assertNotIn(
            '#include "generated/poro_hyperelasticity/op/sfem_GeneratedPoroHyperelasticity.hpp"',
            factory_source,
        )
        self.assertNotIn(
            '#include "generated/stokes/op/sfem_GeneratedStokes.hpp"',
            factory_source,
        )
        self.assertNotIn(
            'private_register_op("GeneratedNeoHookeanOgden"',
            factory_source,
        )
        self.assertNotIn(
            'private_register_op("GeneratedLinearElasticity"',
            factory_source,
        )
        self.assertNotIn(
            'private_register_op("GeneratedTwoPhaseFlow"',
            factory_source,
        )
        self.assertNotIn(
            'private_register_op("GeneratedPoroHyperelasticity"',
            factory_source,
        )
        self.assertNotIn('private_register_op("GeneratedStokes"', factory_source)

    def test_material_runner_writes_generation_plan_dump(self):
        with tempfile.TemporaryDirectory() as out_dir:
            plan_path = os.path.join(out_dir, "inspect", "neo_plan.json")
            result = gen.run(
                neohookean_ogden,
                out_dir,
                argv=(
                    "--element",
                    "TRI3",
                    "--plan-out",
                    plan_path,
                ),
            )
            self.assertIsInstance(result.plan, GenerationPlan)
            self.assertEqual(result.plan_dump, plan_path)
            self.assertTrue(os.path.exists(plan_path))
            with open(plan_path, encoding="utf-8") as stream:
                dump = json.load(stream)
            self.assertEqual(dump["stage"], gen.PipelineStage.SPECIALIZED_FORM_MANIPULATION.value)
            # The material's own unit, and the one carrying its whole
            # residual for the merit.  An energy material has no residual unit
            # of its own, so the second is where its residual merit comes from.
            self.assertEqual(dump["n_monolithic_kernels"], 2)
            self.assertEqual(dump["kernels"][0]["name"], "neohookean_ogden")
            self.assertEqual(dump["kernels"][1]["name"], "neohookean_ogden_total")
            self.assertEqual(dump["kernels"][0]["mesh_phases"], ["geometry", "local_call", "scatter"])

    def test_generates_coupled_residual_material(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                two_phase_flow,
                out_dir,
                # As above: TRI3 for the affine kernels, QUAD4 for the isoparametric.
                elements=("TRI3", "QUAD4"),
            )
            names = _relative_sources(result, out_dir)
            self.assertIn(
                "d2/tri3/two_phase_flow_tri3_operator.cpp",
                names,
            )
            self.assertIn(
                "d2/two_phase_flow_d2_simplex_local.hpp",
                names,
            )
            self.assertIn("op/sfem_GeneratedTwoPhaseFlow.cpp", names)
            self.assertIn("op/sfem_GeneratedTwoPhaseFlow_c_abi.hpp", names)
            wrapper = os.path.join(out_dir, "op", "sfem_GeneratedTwoPhaseFlow.cpp")
            with open(wrapper, encoding="utf-8") as stream:
                source = stream.read()
            operator = os.path.join(out_dir, "d2", "tri3", "two_phase_flow_tri3_operator.cpp")
            with open(operator, encoding="utf-8") as stream:
                operator_source = stream.read()
            self.assertLess(
                source.index('parameters.require_real_value("C_ka1")'),
                source.index('parameters.require_real_value("porosity")'),
            )
            self.assertIn("two_phase_flow_residual_2d_a_msoa", source)
            self.assertIn("two_phase_flow_residual_2d_i_msoa", source)
            self.assertIn("two_phase_flow_jacobian_action_2d_i_msoa", source)
            self.assertIn("const geom_t *const *adjugate = nullptr;", source)
            self.assertIn("int cache_affine_geometry(", source)
            self.assertIn("const bool matched = set_affine_option", source)
            self.assertIn("const bool needs_affine_jacobian", source)
            self.assertIn("const bool needs_affine_metric", source)
            self.assertIn(
                "cache_affine_geometry(impl_->space,",
                source,
            )
            self.assertIn("&ret->impl_->residual_uses_affine", source)
            self.assertLess(
                source.index("read_affine_options(node"),
                source.index("if (ret->initialize(block_names)"),
            )
            self.assertIn(
                "ageom_stream<s_t, g_t, VS>",
                operator_source,
            )
            self.assertNotIn("two_phase_flow_tri3_residual_i_maos", source)
            self.assertIn("static constexpr ptrdiff_t FIELD_STRIDE = 2;", source)
            self.assertIn("p_w_data = state + 0", source)
            self.assertNotIn("generated_two_phase_flow", source)
            self.assertNotIn('parameters.require_real_value("K_" + std::to_string(i))', source)
            c_abi = os.path.join(out_dir, "op", "sfem_GeneratedTwoPhaseFlow_c_abi.hpp")
            with open(c_abi, encoding="utf-8") as stream:
                declarations = stream.read()
            self.assertIn(
                "extern \"C\" int two_phase_flow_residual_2d_i_msoa",
                declarations,
            )
            self.assertNotIn(
                "extern \"C\" int two_phase_flow_tri3_residual_i_msoa",
                declarations,
            )
            self.assertIn(
                "const geom_t *const RSTR g_det0",
                declarations,
            )
            self.assertIn(
                "extern \"C\" const sfem::codegen::KernelDiagnostics *"
                "two_phase_flow_form_2_p_w_p_c_jacobian_action_2d_esoa_diagnostics",
                declarations,
            )
            self.assertIn(
                "extern \"C\" int two_phase_flow_jacobian_action_2d_i_maos",
                declarations,
            )
            manifest = os.path.join(out_dir, "op", "sfem_GeneratedTwoPhaseFlow_manifest.json")
            with open(manifest, encoding="utf-8") as stream:
                metadata = json.load(stream)
            self.assertEqual(
                _manifest_runtime_variants(metadata, "residual"),
                {"affine", "isoparametric"},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "jacobian_action"),
                {"affine", "isoparametric"},
            )

    def test_poro_hyperelastic_material_uses_taylor_hood_elements(self):
        names = tuple(element.name for element in poro_hyperelasticity.elements)
        self.assertEqual(names, ("TRI6_TRI3", "TET10_TET4", "HEX27_HEX8"))

    def test_taylor_hood_elements_are_detected_from_mixed_function_spaces(self):
        system = poro_hyperelasticity.systems.for_dim(3)
        names = tuple(
            element.name
            for element in gen.sfem_detect_taylor_hood_element_types(system.fields)
        )
        self.assertEqual(names, ("TET10_TET4", "HEX27_HEX8"))

        material = gen.CodeGenerator("auto_taylor_hood", gen.EquationSystems(system))
        self.assertEqual(
            tuple(element.name for element in material.elements),
            ("TET10_TET4", "HEX27_HEX8"),
        )

    def test_stokes_material_uses_taylor_hood_elements(self):
        names = tuple(element.name for element in stokes.elements)
        self.assertEqual(names, ("TRI6_TRI3", "TET10_TET4", "HEX27_HEX8"))

        system = stokes.systems.for_dim(2)
        self.assertEqual(tuple(field.name for field in system.fields), ("u", "p"))
        self.assertEqual(tuple(field.components for field in system.fields), (2, 1))
        self.assertEqual(tuple(field.family for field in system.fields), ("velocity", "pressure"))
        forms = system.form_collection("")
        self.assertEqual(
            tuple(block.row_field for block in forms.blocks_for(gen.FormOrder.ONE)),
            ("u", "p"),
        )
        self.assertEqual(
            tuple(
                (block.row_field, block.column_field)
                for block in forms.blocks_for(gen.FormOrder.TWO)
            ),
            (("u", "u"), ("u", "p"), ("p", "u")),
        )
        self.assertNotIn(
            ("p", "p"),
            tuple(
                (block.row_field, block.column_field)
                for block in forms.blocks_for(gen.FormOrder.TWO)
            ),
        )

    def test_mixed_isoparametric_taylor_hood_uses_higher_quadrature(self):
        tri = gen.sfem_fem_policy(stokes.elements[0])
        tet = gen.sfem_fem_policy(stokes.elements[1])
        hex27 = gen.sfem_fem_policy(stokes.elements[2])

        self.assertEqual((tri.quadrature_rule.order, tri.quadrature_rule.n_qp), (4, 6))
        self.assertEqual((tet.quadrature_rule.order, tet.quadrature_rule.n_qp), (4, 11))
        self.assertEqual((hex27.quadrature_rule.order, hex27.quadrature_rule.n_qp), (4, 64))

        self.assertEqual(
            gen.sfem_default_quadrature_order("TRI6"),
            2,
        )
        self.assertEqual(
            gen.sfem_default_quadrature_order("TRI6", "isoparametric_mixed"),
            4,
        )
        self.assertEqual(
            gen.sfem_default_quadrature_order("TRI6", "affine_mixed"),
            2,
        )

    def test_current_materials_select_case_specific_quadrature(self):
        def context_orders(material, elements):
            stage = gen.UserInputStage.create(material, elements, 16, None)
            return {
                context.label.upper(): (
                    context.specialization.quadrature_rule.order,
                    context.specialization.quadrature_rule.n_qp,
                )
                for context in stage.element_contexts
            }

        def affine_context_orders(material, elements):
            stage = gen.UserInputStage.create(material, elements, 16, None)
            return {
                context.label.upper(): (
                    context.affine_specialization.quadrature_rule.order,
                    context.affine_specialization.quadrature_rule.n_qp,
                )
                for context in stage.element_contexts
            }

        # The shipped materials generate for a narrow element set; the
        # framework still supports the rest, and the quadrature choice per
        # element is a property of the framework.  Widen the material here so
        # the coverage survives the scope reduction.
        full_element_material = dataclasses.replace(
            neohookean_ogden, elements=gen.sfem_supported_element_types()
        )
        neo = context_orders(
            full_element_material,
            (
                "TRI3",
                "TRI6",
                "TET4",
                "TET10",
                "QUAD4",
                "PROTEUS_QUAD4",
                "HEX8",
                "HEX27",
                "PROTEUS_HEX8",
                "PROTEUS_HEX27",
                "PROTEUS_HEX64",
            ),
        )
        self.assertEqual(neo["TRI3"], (1, 1))
        self.assertEqual(neo["TET4"], (1, 1))
        self.assertEqual(neo["QUAD4"], (2, 4))
        self.assertEqual(neo["PROTEUS_QUAD4"], (2, 4))
        self.assertEqual(neo["HEX8"], (2, 8))
        self.assertEqual(neo["TRI6"], (4, 6))
        self.assertEqual(neo["TET10"], (4, 11))
        self.assertEqual(neo["HEX27"], (4, 64))
        self.assertEqual(neo["PROTEUS_HEX8"], (2, 8))
        self.assertEqual(neo["PROTEUS_HEX27"], (4, 64))
        self.assertEqual(neo["PROTEUS_HEX64"], (5, 125))

        neo_affine = affine_context_orders(
            full_element_material,
            (
                "TRI3",
                "TRI6",
                "TET4",
                "TET10",
                "QUAD4",
                "PROTEUS_QUAD4",
                "HEX8",
                "HEX27",
                "PROTEUS_HEX8",
                "PROTEUS_HEX27",
                "PROTEUS_HEX64",
            ),
        )
        self.assertEqual(neo_affine["TRI3"], (1, 1))
        self.assertEqual(neo_affine["TET4"], (1, 1))
        self.assertEqual(neo_affine["QUAD4"], (2, 4))
        self.assertEqual(neo_affine["PROTEUS_QUAD4"], (2, 4))
        self.assertEqual(neo_affine["HEX8"], (2, 8))
        self.assertEqual(neo_affine["TRI6"], (2, 3))
        self.assertEqual(neo_affine["TET10"], (2, 4))
        self.assertEqual(neo_affine["HEX27"], (3, 27))
        self.assertEqual(neo_affine["PROTEUS_HEX8"], (2, 8))
        self.assertEqual(neo_affine["PROTEUS_HEX27"], (3, 27))
        self.assertEqual(neo_affine["PROTEUS_HEX64"], (4, 64))

        two_phase = context_orders(
            two_phase_flow,
            ("TRI3", "TET4", "QUAD4", "HEX8"),
        )
        self.assertEqual(two_phase["TRI3"], (4, 6))
        self.assertEqual(two_phase["TET4"], (4, 11))
        self.assertEqual(two_phase["QUAD4"], (4, 16))
        self.assertEqual(two_phase["HEX8"], (4, 64))

        two_phase_affine = affine_context_orders(
            two_phase_flow,
            ("TRI3", "TET4", "QUAD4", "HEX8"),
        )
        self.assertEqual(two_phase_affine, two_phase)

        stokes_orders = context_orders(
            stokes,
            stokes.elements,
        )
        self.assertEqual(stokes_orders["TRI6_TRI3"], (4, 6))
        self.assertEqual(stokes_orders["TET10_TET4"], (4, 11))
        self.assertEqual(stokes_orders["HEX27_HEX8"], (4, 64))

        stokes_affine = affine_context_orders(
            stokes,
            stokes.elements,
        )
        self.assertEqual(stokes_affine["TRI6_TRI3"], (2, 3))
        self.assertEqual(stokes_affine["TET10_TET4"], (2, 4))
        self.assertEqual(stokes_affine["HEX27_HEX8"], (3, 27))

        poro_orders = context_orders(
            poro_hyperelasticity,
            poro_hyperelasticity.elements,
        )
        self.assertEqual(poro_orders, stokes_orders)

        poro_affine = affine_context_orders(
            poro_hyperelasticity,
            poro_hyperelasticity.elements,
        )
        self.assertEqual(poro_affine, stokes_affine)

    def test_material_quadrature_settings_override_case_defaults(self):
        material = gen.CodeGenerator(
            "two_phase_custom_quadrature",
            two_phase_flow.systems,
            elements=("TRI3",),
            quadrature_settings=(("TRI3", "value_residual", 2),),
        )
        stage = gen.UserInputStage.create(material, ("TRI3",), 16, None)
        rule = stage.element_contexts[0].specialization.quadrature_rule
        self.assertEqual((rule.order, rule.n_qp), (2, 3))

        stage = gen.UserInputStage.create(material, ("TRI3",), 16, 3)
        rule = stage.element_contexts[0].specialization.quadrature_rule
        self.assertEqual((rule.order, rule.n_qp), (3, 4))

    def test_material_quadrature_settings_can_target_affine_and_isoparametric_cases(self):
        material = gen.CodeGenerator(
            "neo_custom_quadrature",
            neohookean_ogden.systems,
            elements=("TRI6",),
            quadrature_settings=(
                ("TRI6", "isoparametric_energy", 4),
                ("TRI6", "affine_energy", 3),
            ),
        )
        stage = gen.UserInputStage.create(material, ("TRI6",), 16, None)
        context = stage.element_contexts[0]

        isoparametric_rule = context.specialization.quadrature_rule
        affine_rule = context.affine_specialization.quadrature_rule
        self.assertEqual((isoparametric_rule.order, isoparametric_rule.n_qp), (4, 6))
        self.assertEqual((affine_rule.order, affine_rule.n_qp), (3, 4))

    def test_hyperelastic_affine_and_isoparametric_mesh_use_separate_quadrature(self):
        with tempfile.TemporaryDirectory() as out_dir:
            # TRI6 is still supported, just not in the shipped element set.
            gen.generate(
                dataclasses.replace(
                    neohookean_ogden, elements=gen.sfem_supported_element_types()
                ),
                out_dir,
                # TET10 rather than TRI6: the point is that the two geometry
                # modes take different quadrature, which needs an element that
                # publishes both, and 2D now publishes only the isoparametric
                # one.  TET10 is the 3D non-P1 simplex, the closest analogue.
                elements=("TET10",),
            )
            source = os.path.join(
                out_dir,
                "d3",
                "tet10",
                "neohookean_ogden_tet10_operator.cpp",
            )
            with open(source, encoding="utf-8") as stream:
                contents = stream.read()

        affine = contents.index(
            "neohookean_ogden_tet10_gradient_a_msoa_impl"
        )
        isoparametric = contents.index(
            "neohookean_ogden_tet10_gradient_i_msoa_impl"
        )
        # TET10: four points affine, eleven isoparametric.  The numbers are the
        # element's, not the point -- what is pinned is that the two modes do
        # not share a quadrature rule.
        self.assertIn("static constexpr int NQ = 4;", contents[affine:isoparametric])
        self.assertIn("const s_t *const affine_grad_ref_x", contents[affine:isoparametric])
        self.assertIn("const s_t *const affine_q_weight", contents[affine:isoparametric])
        # The struct a mode reads *is* the statement now: a 4-point rule and an
        # 11-point rule are different names, so "the two modes do not share a
        # quadrature rule" no longer needs a separate assertion about NQ.
        self.assertIn(
            "sfem::codegen::ref_tet10_q4<s_t>::grad_ref_x()",
            contents[affine:isoparametric],
        )
        self.assertIn(
            "sfem::codegen::quad_tet_q4<s_t>::q_weight()",
            contents[affine:isoparametric],
        )
        self.assertIn("static constexpr int NQ = 11;", contents[isoparametric:])
        self.assertIn("const s_t *const isoparametric_grad_ref_x", contents[isoparametric:])
        self.assertIn("const s_t *const isoparametric_q_weight", contents[isoparametric:])
        self.assertIn(
            "sfem::codegen::ref_tet10_q11<s_t>::grad_ref_x()",
            contents[isoparametric:],
        )
        self.assertIn(
            "sfem::codegen::quad_tet_q11<s_t>::q_weight()",
            contents[isoparametric:],
        )

    def test_low_level_specialization_accepts_integration_case(self):
        standard = gen.sfem_soa_element_specialization("HEX27").quadrature_rule
        energy = gen.sfem_soa_element_specialization(
            "HEX27",
            integration_case="energy",
        ).quadrature_rule
        explicit = gen.sfem_soa_element_specialization(
            "HEX27",
            quadrature_order=3,
            integration_case="energy",
        ).quadrature_rule

        self.assertEqual((standard.order, standard.n_qp), (3, 27))
        self.assertEqual((energy.order, energy.n_qp), (4, 64))
        self.assertEqual((explicit.order, explicit.n_qp), (3, 27))

    def test_linear_value_residual_does_not_use_nonlinear_quadrature(self):
        builder = gen.EquationSystemBuilder(2)
        p = builder.scalar_field("p", family="pressure")
        q = gen.test_function(p)
        builder.add_residual("mass", p * q, fields=(p,))
        material = gen.CodeGenerator(
            "linear_mass",
            gen.EquationSystems(builder.build()),
            elements=("TRI3", "QUAD4"),
        )
        stage = gen.UserInputStage.create(material, material.elements, 16, None)
        orders = {
            context.label.upper(): (
                context.specialization.quadrature_rule.order,
                context.specialization.quadrature_rule.n_qp,
            )
            for context in stage.element_contexts
        }
        self.assertEqual(orders["TRI3"], (2, 3))
        self.assertEqual(orders["QUAD4"], (2, 4))

    def test_fem_policy_describes_basis_quadrature_and_field_compatibility(self):
        element = poro_hyperelasticity.elements[2]
        policy = gen.sfem_fem_policy(element)

        self.assertIsInstance(policy, gen.SfemFEMPolicy)
        self.assertEqual(policy.label, "hex27_hex8")
        self.assertEqual(policy.cell_element_type, "HEX27")
        self.assertEqual(policy.family, "tensor_product")
        self.assertEqual(policy.basis.cell, "hexahedron")
        self.assertEqual(policy.basis.degree, 2)
        self.assertEqual(policy.quadrature_rule.order, 4)
        self.assertEqual(policy.quadrature_rule.n_qp, 64)
        self.assertEqual(policy.element_for_family("displacement"), "HEX27")
        self.assertEqual(policy.element_for_family("velocity"), "HEX27")
        self.assertEqual(policy.element_for_family("pressure"), "HEX8")
        self.assertTrue(policy.is_mixed_order)

        builder = gen.EquationSystemBuilder(3)
        u = builder.vector_field("u", family="displacement")
        p = builder.scalar_field("p", family="pressure")
        mapping = {
            field.name: element
            for field, element in policy.field_element_types_for(builder.build().fields)
        }
        self.assertEqual(mapping, {"u": "HEX27", "p": "HEX8"})

        reference_data = {item.name: item.values for item in gen.sfem_reference_data(policy.quadrature_rule)}
        self.assertEqual(set(reference_data), {"shape_1d", "grad_1d", "q_weight_1d"})
        self.assertEqual(len(reference_data["shape_1d"]), 12)
        self.assertEqual(len(reference_data["grad_1d"]), 12)
        self.assertEqual(len(reference_data["q_weight_1d"]), 4)

        hex27_data = {
            item.name: item.values
            for item in gen.sfem_tensor_product_field_reference_data(
                "HEX27",
                policy.quadrature_rule,
                "hex27",
            )
        }
        hex8_data = {
            item.name: item.values
            for item in gen.sfem_tensor_product_field_reference_data(
                "HEX8",
                policy.quadrature_rule,
                "hex8",
            )
        }
        self.assertEqual(set(hex27_data), {"hex27_shape_1d", "hex27_grad_1d"})
        self.assertEqual(set(hex8_data), {"hex8_shape_1d", "hex8_grad_1d"})
        self.assertEqual(len(hex27_data["hex27_shape_1d"]), 12)
        self.assertEqual(len(hex8_data["hex8_shape_1d"]), 8)

        context = gen.ElementGenerationContext.create(
            "poro_hyperelasticity",
            element,
            16,
            None,
        )
        self.assertIs(context.fem_policy.compatible_element, element)
        self.assertEqual(context.family, "tensor_product")
        self.assertTrue(context.is_mixed_order)

    def test_geometry_policy_nodes_describe_affine_and_isoparametric_paths(self):
        for element, expected_dim, tensor_product in (
            ("TRI3", 2, False),
            ("TET4", 3, False),
            ("QUAD4", 2, True),
            ("HEX8", 3, True),
        ):
            context = gen.ElementGenerationContext.create(
                "test_material",
                element,
                16,
                None,
            )
            affine = context.geometry_plan(gen.GeometryMode.AFFINE)
            iso = context.geometry_plan(gen.GeometryMode.ISOPARAMETRIC)

            self.assertTrue(affine.is_affine)
            self.assertEqual(affine.element_type, element)
            self.assertEqual(affine.dim, expected_dim)
            self.assertEqual(affine.input_layout, gen.GeometryInputLayout.ADJUGATE_DETERMINANT_SOA)
            self.assertEqual(affine.evaluation, gen.GeometryEvaluation.ROUTE_PRECOMPUTED_AFFINE)
            self.assertEqual(affine.jacobian_scope, "element")
            self.assertEqual(affine.geometry_points_per_element, 1)
            self.assertEqual(affine.geometry_stream_count, expected_dim * expected_dim + 1)
            self.assertTrue(affine.requires_adjugate_determinant_streams)
            self.assertFalse(affine.uses_sum_factorization)

            self.assertTrue(iso.is_isoparametric)
            self.assertEqual(iso.element_type, element)
            self.assertEqual(iso.dim, expected_dim)
            self.assertEqual(iso.input_layout, gen.GeometryInputLayout.COORDINATE_AOS)
            self.assertEqual(iso.jacobian_scope, "quadrature_point")
            self.assertEqual(iso.geometry_points_per_element, context.specialization.n_qp)
            self.assertEqual(iso.geometry_stream_count, expected_dim * expected_dim + 1)
            self.assertTrue(iso.requires_coordinates)
            if tensor_product:
                self.assertEqual(iso.evaluation, gen.GeometryEvaluation.TENSOR_PRODUCT_SUM_FACTOR)
                self.assertTrue(iso.uses_sum_factorization)
                self.assertIsInstance(iso.sum_factorization_plan, gen.TensorProductSumFactorizationPlan)
                self.assertTrue(iso.sum_factorization_plan.evaluates_geometry_jacobian)
                self.assertEqual(
                    iso.sum_factorization_plan.operations,
                    (gen.TensorProductOperation.GEOMETRY_JACOBIAN,),
                )
            else:
                self.assertEqual(iso.evaluation, gen.GeometryEvaluation.SIMPLEX_REFERENCE)
                self.assertFalse(iso.uses_sum_factorization)
                self.assertIsNone(iso.sum_factorization_plan)

        mixed_context = gen.ElementGenerationContext.create(
            "test_material",
            poro_hyperelasticity.elements[2],
            16,
            None,
        )
        mixed_iso = mixed_context.geometry_plan("isoparametric")
        self.assertEqual(mixed_iso.element_type, "HEX27")
        self.assertEqual(mixed_iso.n_shape, 27)
        self.assertTrue(mixed_iso.uses_sum_factorization)

    def test_basis_policy_nodes_describe_simplex_tensor_and_mixed_fields(self):
        tri_context = gen.ElementGenerationContext.create(
            "test_material",
            "TRI3",
            16,
            None,
        )
        tri_basis = tri_context.basis_plan()
        self.assertIsInstance(tri_basis, gen.BasisPlanNode)
        self.assertEqual(tri_basis.family, gen.BasisFamily.SIMPLEX)
        self.assertEqual(tri_basis.evaluation, gen.BasisEvaluation.DIRECT_REFERENCE)
        self.assertEqual(tri_basis.data_layout, gen.BasisDataLayout.QP_SHAPE)
        self.assertEqual(tri_basis.n_shape, 3)
        self.assertEqual(tri_basis.n_qp, 1)
        self.assertEqual(tri_basis.reference_shape_size, 3)
        self.assertEqual(tri_basis.reference_gradient_size, 1 * 3 * 2)
        self.assertEqual(tri_basis.scatter_n_shape, 3)
        self.assertFalse(tri_basis.uses_sum_factorization)

        hex_context = gen.ElementGenerationContext.create(
            "test_material",
            "HEX27",
            16,
            None,
        )
        hex_basis = hex_context.basis_plan("cell")
        self.assertEqual(hex_basis.family, gen.BasisFamily.TENSOR_PRODUCT)
        self.assertEqual(hex_basis.evaluation, gen.BasisEvaluation.TENSOR_PRODUCT_SUM_FACTOR)
        self.assertEqual(hex_basis.data_layout, gen.BasisDataLayout.TENSOR_PRODUCT_1D)
        self.assertEqual(hex_basis.n_shape, 27)
        self.assertEqual(hex_basis.n_qp, 27)
        self.assertEqual(hex_basis.n_shape_1d, 3)
        self.assertEqual(hex_basis.n_qp_1d, 3)
        self.assertEqual(hex_basis.reference_shape_size, 9)
        self.assertEqual(hex_basis.reference_gradient_size, 9)
        self.assertTrue(hex_basis.uses_sum_factorization)
        self.assertEqual(len(hex_basis.sum_factorization_plans), 2)
        self.assertTrue(hex_basis.field_evaluation_sum_factorization.evaluates_values)
        self.assertTrue(hex_basis.field_evaluation_sum_factorization.evaluates_gradients)
        self.assertTrue(hex_basis.test_contraction_sum_factorization.contracts_tests)
        self.assertTrue(hex_basis.test_contraction_sum_factorization.uses_1d_basis)

        mixed_context = gen.ElementGenerationContext.create(
            "test_material",
            poro_hyperelasticity.elements[2],
            16,
            None,
        )
        builder = gen.EquationSystemBuilder(3)
        u = builder.vector_field("u", family="displacement")
        p = builder.scalar_field("p", family="pressure")
        displacement_basis, pressure_basis = mixed_context.field_basis_plans((u, p))
        self.assertEqual(displacement_basis.role, "field:u")
        self.assertEqual(displacement_basis.element_type, "HEX27")
        self.assertEqual(displacement_basis.cell_element_type, "HEX27")
        self.assertEqual(displacement_basis.n_shape, 27)
        self.assertEqual(displacement_basis.n_qp, 64)
        self.assertEqual(displacement_basis.n_qp_1d, 4)
        self.assertTrue(displacement_basis.uses_sum_factorization)
        self.assertEqual(pressure_basis.role, "field:p")
        self.assertEqual(pressure_basis.element_type, "HEX8")
        self.assertEqual(pressure_basis.cell_element_type, "HEX27")
        self.assertEqual(pressure_basis.n_shape, 8)
        self.assertEqual(pressure_basis.n_qp, 64)
        self.assertEqual(pressure_basis.n_shape_1d, 2)
        self.assertEqual(pressure_basis.n_qp_1d, 4)
        self.assertEqual(pressure_basis.scatter_n_shape, 8)
        self.assertTrue(pressure_basis.uses_sum_factorization)
        self.assertEqual(
            pressure_basis.field_evaluation_sum_factorization.operations,
            (
                gen.TensorProductOperation.FIELD_VALUE,
                gen.TensorProductOperation.FIELD_GRADIENT,
            ),
        )
        self.assertEqual(
            pressure_basis.test_contraction_sum_factorization.operations,
            (
                gen.TensorProductOperation.TEST_VALUE_CONTRACTION,
                gen.TensorProductOperation.TEST_GRADIENT_CONTRACTION,
            ),
        )

        simplex_mixed_context = gen.ElementGenerationContext.create(
            "test_material",
            poro_hyperelasticity.elements[0],
            16,
            None,
        )
        pressure_basis = simplex_mixed_context.field_basis_plan(p)
        self.assertEqual(pressure_basis.element_type, "TRI3")
        self.assertEqual(pressure_basis.cell_element_type, "TRI6")
        self.assertEqual(pressure_basis.family, gen.BasisFamily.SIMPLEX)
        self.assertEqual(pressure_basis.n_shape, 3)
        self.assertEqual(pressure_basis.n_qp, 6)
        self.assertEqual(pressure_basis.reference_shape_size, 6 * 3)
        self.assertEqual(pressure_basis.reference_gradient_size, 6 * 3 * 2)

    def test_shared_tensor_product_geometry_emitters_cover_residual_and_hyperelastic_paths(self):
        coordinate_streams = tensor_product_ordered_coordinate_streams(
            3,
            8,
            tuple(range(24)),
            lambda stream: "bcoordinates[%d]" % stream,
        )
        self.assertEqual(coordinate_streams[:6], ("bcoordinates[0]", "bcoordinates[1]", "bcoordinates[2]", "bcoordinates[3]", "bcoordinates[4]", "bcoordinates[5]"))
        self.assertEqual(coordinate_streams[6:12], ("bcoordinates[9]", "bcoordinates[10]", "bcoordinates[11]", "bcoordinates[6]", "bcoordinates[7]", "bcoordinates[8]"))

        residual_lines = "\n".join(
            tensor_product_evaluated_isoparametric_geometry_lines(
                dim=3,
                n_shape=8,
                n_qp=8,
                local_prefix="residual",
                coordinate_streams=coordinate_streams,
                adjugate_target=lambda component, index: "adj%d[%s]" % (component, index),
                determinant_target=lambda index: "det[%s]" % index,
            )
        )
        self.assertIn("tensor_evaluate<s_t, NQ, NS, VS, ND, ND>", residual_lines)
        self.assertIn("s_t coordinate_value[ND * NQ * VS];", residual_lines)
        self.assertIn("adj0[q * VS + lane] = J11 * J22 - J12 * J21;", residual_lines)
        self.assertIn("det[q * VS + lane] = J00 * (J11 * J22 - J12 * J21)", residual_lines)

        hyper_lines = "\n".join(
            tensor_product_gradient_isoparametric_geometry_lines(
                dim=3,
                n_shape=8,
                n_qp=8,
                local_prefix="hyper",
                coordinate_streams=coordinate_streams,
                adjugate_target=lambda component, index: "adj%d[%s]" % (component, index),
                determinant_target=lambda index: "det[%s]" % index,
            )
        )
        self.assertEqual(hyper_lines.count("tensor_gradient<s_t, NQ, NS, VS, 3>("), 3)
        self.assertIn("coordinate_grad_ref + 2 * NQ * ND * VS", hyper_lines)
        self.assertNotIn("coordinate_value", hyper_lines)

    def test_generation_plan_schema_validates_kernel_blocks_and_streams(self):
        context = gen.ElementGenerationContext.create("test_material", "TRI3", 16, None)
        user_input = gen.UserInputStage.create(neohookean_ogden, ("TRI3",), 16, None)
        form_evaluation = gen._evaluate_forms(user_input)
        form_collection = form_evaluation.by_dim[2].units[0].form_evaluation
        stream = gen.DataStreamPlan(
            "u",
            gen.DataStreamRole.FIELD,
            gen.DataStreamLayout.SOA,
            components=2,
            n_items=context.basis_plan().n_shape,
        )
        geometry = gen.GeometryPlan(context.geometry_plan("affine"), (stream,))
        block = gen.BlockPlan(
            "u_u",
            "u",
            "u",
            gen.FormOrder.TWO,
            (
                gen.LocalPhase.EVALUATE_TRIAL,
                gen.LocalPhase.EVALUATE_MATERIAL,
                gen.LocalPhase.CONTRACT_TEST,
            ),
            (stream,),
            (context.basis_plan(),),
        )
        expression_plan = gen.KernelExpressionPlan(
            "apply",
            gen.FormOrder.TWO,
            form_collection.form(gen.FormOrder.TWO).role,
            required_streams=(stream,),
            fields=form_collection.fields,
            blocks=(block,),
        )
        kernel = gen.KernelPlan(
            "test_material_solid",
            "energy",
            form_collection,
            2,
            (
                gen.MeshPhase.GEOMETRY,
                gen.MeshPhase.LOCAL_CALL,
                gen.MeshPhase.SCATTER,
            ),
            geometry,
            (block,),
            (stream,),
            expression_plans=(expression_plan,),
        )
        plan = GenerationPlan((kernel,))

        self.assertEqual(plan.stage, gen.PipelineStage.SPECIALIZED_FORM_MANIPULATION)
        self.assertEqual(plan.units_for_context(context), (kernel,))
        self.assertEqual(plan.monolithic_kernels, (kernel,))
        self.assertEqual(plan.block_kernels, ())
        self.assertTrue(block.is_diagonal)
        self.assertEqual(geometry.mode, gen.GeometryMode.AFFINE)
        self.assertTrue(all(isinstance(phase, gen.MeshPhasePlan) for phase in kernel.mesh_phase_plans))
        self.assertEqual(
            tuple(phase.phase for phase in kernel.mesh_phase_plans),
            (
                gen.MeshPhase.GEOMETRY,
                gen.MeshPhase.LOCAL_CALL,
                gen.MeshPhase.SCATTER,
            ),
        )
        self.assertIs(kernel.mesh_phase_plans[0].geometry, geometry)
        self.assertEqual(kernel.mesh_phase_plans[1].blocks, (block,))
        self.assertEqual(kernel.mesh_phase_plans[2].streams, (stream,))
        self.assertTrue(all(isinstance(phase, gen.LocalPhasePlan) for phase in block.local_phase_plans))
        self.assertEqual(kernel.expression_plans, (expression_plan,))
        self.assertEqual(
            kernel.to_dict()["expression_plans"][0]["form_order"],
            gen.FormOrder.TWO.value,
        )
        self.assertEqual(
            kernel.to_dict()["expression_plans"][0]["required_streams"],
            ["u"],
        )
        self.assertEqual(
            tuple(phase.phase for phase in block.local_phase_plans),
            (
                gen.LocalPhase.EVALUATE_TRIAL,
                gen.LocalPhase.EVALUATE_MATERIAL,
                gen.LocalPhase.CONTRACT_TEST,
            ),
        )
        plan.validate_for_context(context)
        emission = plan.emission_kernels_for_context(context)
        self.assertEqual(tuple(unit.name for unit in emission), (kernel.name,))
        self.assertEqual(
            tuple(geometry.mode for geometry in emission[0].mesh_phase_plans[0].geometries),
            (gen.GeometryMode.AFFINE, gen.GeometryMode.ISOPARAMETRIC),
        )

    def test_codegen_stage_uses_shared_openmp_soa_backend(self):
        self.assertIsInstance(gen.OPENMP_SOA_BACKEND, OpenMPSoABackend)
        self.assertFalse(hasattr(gen.OPENMP_SOA_BACKEND, "emit_energy"))
        self.assertFalse(hasattr(gen.OPENMP_SOA_BACKEND, "emit_residual"))
        self.assertFalse(hasattr(gen.OPENMP_SOA_BACKEND, "emit_mixed_residual"))
        self.assertFalse(hasattr(gen, "generate_sfem_soa_cpp_files"))
        self.assertFalse(hasattr(gen, "generate_sfem_soa_cpp_files_for_element"))
        self.assertFalse(hasattr(gen, "generate_coupled_residual_sfem_files"))
        self.assertFalse(hasattr(gen, "generate_mixed_residual_sfem_files"))
        self.assertFalse(hasattr(gen, "EnergySoAEmissionContext"))
        self.assertNotIn("EnergySoAKernelEmissionPlan", gen.__all__)

    def test_cuda_backend_is_separate_from_openmp_backend(self):
        self.assertIsInstance(gen.CUDA_SOA_BACKEND, CUDASoABackend)
        self.assertNotIn("OpenMPSoABackend", CUDASoABackend.__dict__)
        self.assertFalse(hasattr(gen.CUDA_SOA_BACKEND, "openmp_backend"))
        self.assertIsInstance(gen.AVX512_SOA_BACKEND, OpenMPSoABackend)
        self.assertIsInstance(gen.ARM_SVE_SOA_BACKEND, OpenMPSoABackend)
        self.assertIsInstance(gen.ARM_SME_SOA_BACKEND, OpenMPSoABackend)
        self.assertIsInstance(gen.HIP_SOA_BACKEND, CUDASoABackend)
        self.assertIs(gen._backend_for_target("avx512"), gen.AVX512_SOA_BACKEND)
        self.assertIs(gen._backend_for_target("arm_sve"), gen.ARM_SVE_SOA_BACKEND)
        self.assertIs(gen._backend_for_target("arm_sme"), gen.ARM_SME_SOA_BACKEND)
        self.assertIs(gen._backend_for_target("hip"), gen.HIP_SOA_BACKEND)

    def test_cuda_backend_emits_material_energy_kernels_from_plan(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                neohookean_ogden,
                out_dir,
                elements=("QUAD4",),
                target="cuda",
                dump_plan=True,
            )
            relative = _relative_sources(result, out_dir)
            self.assertIn(
                os.path.join("d2", "quad4", "cuda", "neohookean_ogden_quad4_operator.cu"),
                relative,
            )
            self.assertIn(
                os.path.join("d2", "cuda", "neohookean_ogden_d2_tensor_product_local.cuh"),
                relative,
            )
            # The kernels live with the PROTEUS twin, because a micro-kernel
            # works in Cartesian node order and the mesh-order element
            # delegates to it.  That is how the host has always been arranged;
            # the device only joined once the alias pass was run under the
            # target whose extension it was looking for.
            delegating_path = os.path.join(
                out_dir, "d2", "quad4", "cuda", "neohookean_ogden_quad4_operator.cu"
            )
            with open(delegating_path, encoding="utf-8") as input_file:
                self.assertIn("proteus_elements", input_file.read())
            operator_path = os.path.join(
                out_dir,
                "d2",
                "proteus_quad4",
                "cuda",
                "neohookean_ogden_proteus_quad4_operator.cu",
            )
            with open(operator_path, encoding="utf-8") as input_file:
                operator_source = input_file.read()
            # Isoparametric, not affine, and by rule rather than by accident:
            # there are no affine specializations in 2D.
            # `plans/geometry_variants` says it -- `emits_affine=constant_p1 or
            # dim == 3` -- so a 2D element publishes an affine variant only when
            # it is constant-P1, which QUAD4 is not.  The old `_a_msoa` spelling
            # was pinning a kernel that has never existed on any target, and so
            # said nothing about the CUDA lowering it was written to check.
            # `objective_steps`, not `objective`, and the same kernel the host
            # publishes.  A device target used to emit the unstepped one --
            # `CUDAEnergySoASourceBuilder.emit_objective_steps` was False with
            # no reason given -- while `plans.form_emission
            # .objective_kernel_variants` states that the plain kernel is the
            # stepped one with a single alpha of zero, `x + 0*h` being `x`
            # exactly.  Two spellings of one computation, split by target, and
            # the `Op`'s `value` calls the stepped dispatch on both: on the
            # device it found nothing to call.
            self.assertIn(
                "__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(256) neohookean_ogden_proteus_quad4_objective_steps_i_msoa_impl",
                operator_source,
            )
            self.assertIn("blockIdx.x * blockDim.x + threadIdx.x", operator_source)
            self.assertIn("atomicAdd", operator_source)
            self.assertNotIn("#pragma omp", operator_source)
            self.assertNotIn("lane", operator_source)
            self.assertNotIn("const ptrdiff_t thread = 0", operator_source)
            self.assertNotIn("SFEM_INLINE", operator_source)
            with open(os.path.join(out_dir, "cuda", "tensor_product_kernels.cuh"), encoding="utf-8") as input_file:
                tensor_product_source = input_file.read()
            self.assertIn("__host__ __device__ __forceinline__", tensor_product_source)
            self.assertNotIn("#pragma omp", tensor_product_source)
            self.assertNotIn("lane", tensor_product_source)
            self.assertNotIn("const ptrdiff_t thread = 0", tensor_product_source)
            self.assertNotIn("SFEM_INLINE", tensor_product_source)
            for source_path in result.sources:
                with open(source_path, encoding="utf-8") as input_file:
                    source = input_file.read()
                self.assertNotIn("const ptrdiff_t thread = 0", source)
                self.assertNotIn("SFEM_INLINE", source)

    def test_cuda_backend_assembles_an_energy_hessian_in_bsr(self):
        # An energy material's tangent assembles on the device too: the direct
        # element-matrix kernel under a grid-stride loop, scattered into the BSR
        # blocks with `atomicAdd` -- a plain `+=` there is a race between the
        # threads of elements sharing a node -- and launched on the caller's
        # stream.  The device used to drop the matrix-format plan altogether.
        with tempfile.TemporaryDirectory() as out_dir:
            gen.generate(neohookean_ogden, out_dir, elements=("QUAD4",), target="cuda")
            operator_path = os.path.join(
                out_dir, "d2", "proteus_quad4", "cuda", "neohookean_ogden_proteus_quad4_operator.cu"
            )
            with open(operator_path, encoding="utf-8") as input_file:
                source = input_file.read()
            self.assertIn("__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(256) neohookean_ogden_proteus_quad4_hessian_i_msoa_assemble_impl", source)
            self.assertIn("atomicAdd(&(block[bi * NC + bj])", source)
            self.assertIn('extern "C" int cu_neohookean_ogden_proteus_quad4_hessian_bsr_i_msoa(', source)
            self.assertIn("hessian_i_msoa_assemble_impl<double, double, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>", source)
            # A double state assembled into single-precision values, on the device too.
            self.assertIn("hessian_i_msoa_assemble_impl<double, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>", source)
            self.assertNotIn("#pragma omp", source)
            self.assertNotIn("SFEM_INLINE", source)
            # The scatters that still spell OpenMP pragmas stay off the device.
            self.assertNotIn("hessian_crs", source)

    def test_cuda_backend_assembles_the_symmetric_block_diagonal(self):
        # The block-Jacobi smoothers of SSMGC read the symmetric block diagonal, so a
        # material that plans it assembles it on the device too, on the caller's stream: a
        # hexahedron by the tensor-product kernel of the diagonal blocks alone, a constant-P1
        # tetrahedron by its element-matrix kernel, whose scatter adds with `atomicAdd`.
        with tempfile.TemporaryDirectory() as out_dir:
            gen.generate(linear_elasticity, out_dir, elements=("HEX8", "TET4"), target="cuda")

            def operator_source(element):
                path = os.path.join(
                    out_dir, "d3", element, "cuda", "linear_elasticity_%s_operator.cu" % element
                )
                with open(path, encoding="utf-8") as input_file:
                    return input_file.read()

            hexahedron = operator_source("proteus_hex8")
            self.assertIn("sfem::tensor_product::cuda::block_diag_sym<", hexahedron)
            self.assertIn('extern "C" int cu_linear_elasticity_proteus_hex8_hessian_block_diag_sym_i_msoa(', hexahedron)
            simplex = operator_source("tet4")
            self.assertIn(
                "__host__ __device__ __forceinline__ void linear_elasticity_tet4_hessian_a_msoa_scatter_block_diag_sym(",
                simplex,
            )
            self.assertIn("atomicAdd(&(block[sym++])", simplex)
            self.assertIn('extern "C" int cu_linear_elasticity_tet4_hessian_block_diag_sym_a_msoa(', simplex)
            self.assertIn("hessian_a_msoa_assemble_impl<double, double, geom_t, 6><<<grid_size, block_size, 0, (cudaStream_t)stream>>>", simplex)
            for source in (hexahedron, simplex):
                self.assertNotIn("#pragma omp", source)
                self.assertNotIn("SFEM_INLINE", source)

    def test_hip_backend_emits_material_energy_kernels_from_plan(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                neohookean_ogden,
                out_dir,
                elements=("QUAD4",),
                target="hip",
            )
            relative = _relative_sources(result, out_dir)
            self.assertIn(
                os.path.join("d2", "quad4", "hip", "neohookean_ogden_quad4_operator.hip"),
                relative,
            )
            # The kernels live with the PROTEUS twin, because a micro-kernel
            # works in Cartesian node order and the mesh-order element
            # delegates to it.  That is how the host has always been arranged;
            # the device only joined once the alias pass was run under the
            # target whose extension it was looking for.
            delegating_path = os.path.join(
                out_dir, "d2", "quad4", "hip", "neohookean_ogden_quad4_operator.hip"
            )
            with open(delegating_path, encoding="utf-8") as input_file:
                self.assertIn("proteus_elements", input_file.read())
            operator_path = os.path.join(
                out_dir,
                "d2",
                "proteus_quad4",
                "hip",
                "neohookean_ogden_proteus_quad4_operator.hip",
            )
            with open(operator_path, encoding="utf-8") as input_file:
                operator_source = input_file.read()
            self.assertIn("#include <hip/hip_runtime.h>", operator_source)
            # Isoparametric, not affine, and by rule rather than by accident:
            # there are no affine specializations in 2D.
            # `plans/geometry_variants` says it -- `emits_affine=constant_p1 or
            # dim == 3` -- so a 2D element publishes an affine variant only when
            # it is constant-P1, which QUAD4 is not.  The old `_a_msoa` spelling
            # was pinning a kernel that has never existed on any target, and so
            # said nothing about the CUDA lowering it was written to check.
            # `objective_steps`, not `objective`, and the same kernel the host
            # publishes.  A device target used to emit the unstepped one --
            # `CUDAEnergySoASourceBuilder.emit_objective_steps` was False with
            # no reason given -- while `plans.form_emission
            # .objective_kernel_variants` states that the plain kernel is the
            # stepped one with a single alpha of zero, `x + 0*h` being `x`
            # exactly.  Two spellings of one computation, split by target, and
            # the `Op`'s `value` calls the stepped dispatch on both: on the
            # device it found nothing to call.
            self.assertIn(
                "__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(256) neohookean_ogden_proteus_quad4_objective_steps_i_msoa_impl",
                operator_source,
            )
            self.assertIn("blockIdx.x * blockDim.x + threadIdx.x", operator_source)
            self.assertIn("atomicAdd", operator_source)
            self.assertNotIn("#pragma omp", operator_source)
            self.assertNotIn("lane", operator_source)

    def test_cuda_reaches_every_kernel_family(self):
        """All four families emit CUDA, not just the energy one.

        `CUDASoABackend` accepted `energy_soa` units and raised on everything
        else.  That was never a statement about the residual, mixed-order or
        boundary families -- it was that the traversal which lowers them lived
        behind `OpenMPSoABackend`, and that their emitters wrote the mesh loop,
        the kernel signature, the scatter and the launch by hand in the CPU's
        spelling.

        One material per family, and a `.cu` operator from each is the whole
        assertion: `_validate_cuda_source_contract` checks the rest, and it now
        runs on all four.
        """
        cases = (
            ("energy", laplace, ("TET4",)),
            ("residual", two_phase_flow, ("TRI3",)),
            ("mixed_residual", navier_stokes, ("TRI6_TRI3",)),
            ("boundary_residual", neumann, ("TRI3",)),
        )
        for family, material, elements in cases:
            with self.subTest(family=family):
                with tempfile.TemporaryDirectory() as out_dir:
                    result = gen.generate(
                        material, out_dir, elements=elements, target="cuda"
                    )
                    operators = [path for path in result.sources if path.endswith(".cu")]
                    self.assertTrue(operators, "%s emitted no CUDA operator" % family)

    def test_cuda_operators_open_every_mesh_loop_on_the_device(self):
        """No `__global__` kernel may walk the mesh serially.

        `_validate_cuda_source_contract` cannot see this: a body that keeps the
        host's `for (ptrdiff_t element = 0; element < nelements; ++element)`
        still ends up inside `__global__ void`, still carries no `lane` and no
        `#pragma omp`, and so passes every check the contract makes -- while
        every thread walks every element and `atomicAdd`s, which scales the
        answer by the thread count.  Measured before the source builder owned
        the scalar loop: laplace TRI3 and TET4 each had two such kernels.

        `return SFEM_SUCCESS;` inside a `__global__ void` is the same defect
        seen from the other side, and nvcc does reject that one -- which is the
        only reason it was ever noticed.
        """
        cases = (
            (laplace, ("TRI3", "QUAD4", "TET4", "HEX8")),
            (linear_elasticity, ("TRI3", "QUAD4", "TET4", "HEX8")),
            (neohookean_ogden, ("TRI3", "QUAD4", "TET4", "HEX8")),
        )
        for material, elements in cases:
            with tempfile.TemporaryDirectory() as out_dir:
                result = gen.generate(
                    material, out_dir, elements=elements, target="cuda"
                )
                operators = [
                    path for path in result.sources if path.endswith("_operator.cu")
                ]
                self.assertTrue(operators)
                for path in operators:
                    with self.subTest(source=os.path.basename(path)):
                        with open(path, encoding="utf-8") as input_file:
                            source = input_file.read()
                        # A mesh-order element delegates to the PROTEUS twin
                        # that carries the kernels, so its own source forwards
                        # and holds no `__global__` at all.  It does that on
                        # the device now as it always did on the host; the
                        # contract below is about the sources that have a mesh
                        # loop to get wrong.
                        if "proteus_elements" not in source:
                            self.assertIn("__global__ void", source)
                        self.assertNotIn(
                            "for (ptrdiff_t element = 0; element < nelements;",
                            source,
                        )
                        self.assertNotIn("return SFEM_SUCCESS;\n}", source)
                        self.assertNotIn("#pragma omp", source)

    def test_compiles_generated_cuda_material_energy_kernel_when_nvcc_is_available(self):
        compiler = shutil.which("nvcc")
        if compiler is None:
            self.skipTest("nvcc is not available")

        library_include_dirs = configured_include_dirs(self)
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                neohookean_ogden,
                out_dir,
                elements=("QUAD4",),
                target="cuda",
            )
            # The kernels are in the PROTEUS twin, the QUAD4 file delegates to it.
            for element in ("proteus_quad4", "quad4"):
                name = "neohookean_ogden_%s_operator" % element
                completed = subprocess.run(
                    [
                        compiler,
                        "-std=c++17",
                        # The default architecture has no `atomicAdd` on a double.
                        "-arch=sm_75",
                        "-c",
                        os.path.join(out_dir, "d2", element, "cuda", name + ".cu"),
                        *(
                            "-I%s" % include_dir
                            for include_dir in (*result.include_dirs, *library_include_dirs)
                        ),
                        "-o",
                        os.path.join(out_dir, name + ".o"),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout)

    def test_openmp_hot_loop_families_report_vectorized_local_loops(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        # One loop each of the objective, the gradient and the product, with a logarithm
        # (`sfem_log1p`), with powers in thirds (`sfem_rcbrt`) and without.
        cases = (
            (
                "simplex_energy",
                linear_elasticity,
                ("TRI3",),
                os.path.join("d2", "tri3", "linear_elasticity_tri3_operator.cpp"),
                "linear_elasticity_d2_simplex_local.hpp",
                3,
            ),
            (
                "tensor_product_energy",
                linear_elasticity,
                ("QUAD4",),
                os.path.join("d2", "proteus_quad4", "linear_elasticity_proteus_quad4_operator.cpp"),
                "linear_elasticity_d2_tensor_product_local.hpp",
                3,
            ),
            (
                "simplex_energy_with_log",
                neohookean_ogden,
                ("TRI3",),
                os.path.join("d2", "tri3", "neohookean_ogden_tri3_operator.cpp"),
                "neohookean_ogden_d2_simplex_local.hpp",
                3,
            ),
            (
                "tensor_product_energy_with_log",
                neohookean_ogden,
                ("QUAD4",),
                os.path.join("d2", "proteus_quad4", "neohookean_ogden_proteus_quad4_operator.cpp"),
                "neohookean_ogden_d2_tensor_product_local.hpp",
                3,
            ),
            (
                "simplex_energy_with_thirds",
                modified_mooney_rivlin,
                ("TRI3",),
                os.path.join("d2", "tri3", "modified_mooney_rivlin_tri3_operator.cpp"),
                "modified_mooney_rivlin_d2_simplex_local.hpp",
                3,
            ),
            (
                "tensor_product_energy_with_thirds",
                modified_mooney_rivlin,
                ("QUAD4",),
                os.path.join("d2", "proteus_quad4", "modified_mooney_rivlin_proteus_quad4_operator.cpp"),
                "modified_mooney_rivlin_d2_tensor_product_local.hpp",
                3,
            ),
            (
                "simplex_residual",
                two_phase_flow,
                ("TRI3",),
                os.path.join("d2", "tri3", "two_phase_flow_tri3_operator.cpp"),
                "two_phase_flow_d2_simplex_local.hpp",
                2,
            ),
            (
                "tensor_product_residual",
                two_phase_flow,
                ("QUAD4",),
                os.path.join("d2", "proteus_quad4", "two_phase_flow_proteus_quad4_operator.cpp"),
                "two_phase_flow_d2_tensor_product_local.hpp",
                3,
            ),
            (
                "mixed_taylor_hood",
                stokes,
                ("TRI6_TRI3",),
                os.path.join("d2", "tri6_tri3", "stokes_tri6_tri3_operator.cpp"),
                "stokes_d2_simplex_mixed_local.hpp",
                2,
            ),
        )

        with tempfile.TemporaryDirectory() as root_dir:
            for label, material, elements, source_relpath, report_source, minimum_matches in cases:
                out_dir = os.path.join(root_dir, label)
                result = gen.generate(material, out_dir, elements=elements)
                _assert_generated_lane_loops_request_simd(self, result)
                source_path = os.path.join(out_dir, source_relpath)
                _assert_source_reports_vectorized_loops(
                    self,
                    compiler,
                    source_path,
                    os.path.join(out_dir, "%s.o" % label),
                    result.include_dirs,
                    report_source,
                    minimum_matches=minimum_matches,
                )

    def test_element_matrices_call_the_scalar_logarithm(self):
        """The vectorizable one is for the loops over lanes: a TET4 assembly took 15 % longer with it."""
        with tempfile.TemporaryDirectory() as out_dir:
            gen.generate(neohookean_ogden, out_dir, elements=("TRI3", "QUAD4"))
            for family in ("simplex", "tensor_product"):
                with self.subTest(family=family):
                    header = os.path.join(out_dir, "d2", "neohookean_ogden_d2_%s_%s.hpp")
                    with open(header % (family, "hessian")) as source:
                        matrices = source.read()
                    with open(header % (family, "local")) as source:
                        lanes = source.read()
                    self.assertIn("sfem_log1p_scalar(", matrices)
                    self.assertNotIn("sfem_log1p(", matrices)
                    self.assertIn("sfem_log1p(", lanes)
                    self.assertNotIn("sfem_log1p_scalar(", lanes)

    def test_kernel_math_vectorizes_in_double_and_in_float(self):
        """One loop per function and format.

        A lane loop is one line for both formats: the test above is content with the float one.
        """
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")
        with tempfile.TemporaryDirectory() as out_dir:
            for function in ("sfem_log1p", "sfem_rcbrt"):
                for scalar in ("double", "float"):
                    source = os.path.join(out_dir, "%s_%s.cpp" % (function, scalar))
                    with open(source, "w", encoding="utf-8") as output_file:
                        output_file.write(
                            "\n".join(
                                (
                                    "#include <cmath>",
                                    "#include <cstdint>",
                                    *_sfem_math_function_lines("inline"),
                                    "void lanes(const int n, const %s *x, %s *y) {" % (scalar, scalar),
                                    "#pragma omp simd",
                                    "  for (int i = 0; i < n; ++i) {",
                                    "    y[i] = %s(x[i]);" % function,
                                    "  }",
                                    "}",
                                    "",
                                )
                            )
                        )
                    with self.subTest(function=function, scalar=scalar):
                        _assert_source_reports_vectorized_loops(
                            self,
                            compiler,
                            source,
                            source + ".o",
                            (),
                            os.path.basename(source),
                        )

    def test_openmp_energy_hex8_lane_loops_request_target_simd(self):
        with tempfile.TemporaryDirectory() as out_dir:
            gen.generate(neohookean_ogden, out_dir, elements=("HEX8",))
            source = os.path.join(
                out_dir,
                "d3",
                "proteus_hex8",
                "neohookean_ogden_proteus_hex8_operator.cpp",
            )
            with open(source, encoding="utf-8") as input_file:
                contents = input_file.read()
            self.assertGreater(_assert_lane_loops_request_simd(self, source), 0)
        self.assertIn(
            "#pragma omp simd\n"
            "      for (int lane = 0; lane < ne; ++lane) {\n"
            "        value[(ptrdiff_t)step * nelements + evb + lane] = s_t(0);",
            contents,
        )

    def test_generated_staging_reuses_primitive_headers(self):
        with tempfile.TemporaryDirectory() as root_dir:
            generated_root = os.path.join(root_dir, "generated")
            out_dir = os.path.join(generated_root, "neohookean_ogden")
            result = gen.generate(
                neohookean_ogden,
                out_dir,
                elements=("HEX8",),
                matrix_formats=("crs",),
            )

            source_names = {os.path.relpath(path, out_dir) for path in result.sources}
            for header in (
                "kernel_math.hpp",
                "kernel_diagnostics.hpp",
                "packed_thread_scratch.hpp",
                "tensor_product_kernels.hpp",
                "geometry_kernels.hpp",
                "matrix_formats.hpp",
            ):
                self.assertIn(os.path.join("..", header), source_names)
                self.assertTrue(os.path.exists(os.path.join(generated_root, header)))
                self.assertFalse(os.path.exists(os.path.join(out_dir, header)))

            local_header = os.path.join(
                out_dir,
                "d3",
                "neohookean_ogden_d3_tensor_product_local.hpp",
            )
            with open(local_header, encoding="utf-8") as input_file:
                local_source = input_file.read()
            self.assertIn('#include "kernel_math.hpp"', local_source)
            self.assertIn('#include "tensor_product_kernels.hpp"', local_source)

            operator_source = os.path.join(
                out_dir,
                "d3",
                "hex8",
                "neohookean_ogden_hex8_operator.cpp",
            )
            with open(operator_source, encoding="utf-8") as input_file:
                operator_contents = input_file.read()
            self.assertIn('#include "sfem_GeneratedNeoHookeanOgden_c_abi.hpp"', operator_contents)
            self.assertIn(
                "neohookean_ogden_proteus_hex8_apply_soa_diagnostics",
                operator_contents,
            )
            self.assertIn("idx_t *proteus_elements[8] = {", operator_contents)

            proteus_operator = os.path.join(
                out_dir,
                "d3",
                "proteus_hex8",
                "neohookean_ogden_proteus_hex8_operator.cpp",
            )
            with open(proteus_operator, encoding="utf-8") as input_file:
                proteus_contents = input_file.read()
            self.assertIn('#include "kernel_diagnostics.hpp"', proteus_contents)
            self.assertIn('#include "geometry_kernels.hpp"', proteus_contents)
            self.assertIn('#include "neohookean_ogden_d3_tensor_product_local.hpp"', proteus_contents)

    def test_openmp_backend_plans_common_local_kernel_signatures(self):
        energy_input = gen.UserInputStage.create(neohookean_ogden, ("HEX8",), 16, None)
        energy_plan = gen.SpecializedFormManipulationStage(
            energy_input,
            gen._evaluate_forms(energy_input),
        ).run()
        energy_unit = energy_plan.emission_kernels_for_context(energy_input.element_contexts[0])[0]
        energy_signatures = gen.OPENMP_SOA_BACKEND.local_signatures(
            energy_unit,
            energy_input.element_contexts[0],
        )
        self.assertEqual(len(energy_signatures), 3)
        self.assertTrue(all(isinstance(signature, LocalKernelSignature) for signature in energy_signatures))
        self.assertEqual(
            energy_signatures[0].template_parameters,
            (
                "typename s_t",
                "int NQ",
                "int NS",
                "int VS",
            ),
        )
        self.assertIn("shape_1d", energy_signatures[0].argument_names)
        self.assertIn("grad_1d", energy_signatures[0].argument_names)
        self.assertIn("u_streams", energy_signatures[0].argument_names)
        self.assertIn("h_streams", energy_signatures[2].argument_names)
        self.assertTrue(all(signature.reusable for signature in energy_signatures))
        self.assertEqual(energy_signatures[0].reuse_key[2], "d3")
        self.assertEqual(energy_signatures[0].reuse_key[3], "tensor_product")
        energy_mesh_signature = gen.OPENMP_SOA_BACKEND.mesh_signature(
            energy_unit,
            energy_input.element_contexts[0],
        )
        self.assertIsInstance(energy_mesh_signature, MeshKernelSignature)
        self.assertEqual(energy_mesh_signature.template_parameters, ("typename s_t",))
        self.assertIn("nelements", energy_mesh_signature.argument_names)
        self.assertIn("nnodes", energy_mesh_signature.argument_names)
        self.assertIn("elements", energy_mesh_signature.argument_names)
        self.assertIn("adjugate", energy_mesh_signature.argument_names)
        self.assertIn("determinant", energy_mesh_signature.argument_names)
        self.assertIn("coordinates", energy_mesh_signature.argument_names)
        self.assertIn("current", energy_mesh_signature.argument_names)
        self.assertIn("direction", energy_mesh_signature.argument_names)
        self.assertIn("output", energy_mesh_signature.argument_names)

        residual_input = gen.UserInputStage.create(two_phase_flow, ("TRI3",), 16, None)
        residual_plan = gen.SpecializedFormManipulationStage(
            residual_input,
            gen._evaluate_forms(residual_input),
        ).run()
        residual_unit = residual_plan.emission_kernels_for_context(residual_input.element_contexts[0])[0]
        residual_signatures = gen.OPENMP_SOA_BACKEND.local_signatures(
            residual_unit,
            residual_input.element_contexts[0],
        )
        self.assertEqual(
            tuple(signature.form_order for signature in residual_signatures),
            (gen.FormOrder.ONE, gen.FormOrder.TWO),
        )
        self.assertIn("shape", residual_signatures[0].argument_names)
        self.assertIn("current", residual_signatures[0].argument_names)
        self.assertIn("output", residual_signatures[0].argument_names)
        residual_mesh_signature = gen.OPENMP_SOA_BACKEND.mesh_signature(
            residual_unit,
            residual_input.element_contexts[0],
        )
        self.assertIn("previous", residual_mesh_signature.argument_names)
        self.assertIn("direction", residual_mesh_signature.argument_names)
        self.assertIn("output", residual_mesh_signature.argument_names)

        block_unit = residual_plan.emission_kernels_for_context(residual_input.element_contexts[0])[1]
        block_signatures = gen.OPENMP_SOA_BACKEND.local_signatures(
            block_unit,
            residual_input.element_contexts[0],
        )
        self.assertTrue(all("NS" in signature.arguments[-1].declaration for signature in block_signatures))

        stokes_element = next(element for element in stokes.elements if element.name == "TRI6_TRI3")
        mixed_input = gen.UserInputStage.create(stokes, (stokes_element,), 16, None)
        mixed_plan = gen.SpecializedFormManipulationStage(
            mixed_input,
            gen._evaluate_forms(mixed_input),
        ).run()
        mixed_unit = mixed_plan.emission_kernels_for_context(mixed_input.element_contexts[0])[0]
        mixed_signatures = gen.OPENMP_SOA_BACKEND.local_signatures(
            mixed_unit,
            mixed_input.element_contexts[0],
        )
        self.assertTrue(all(signature.name.startswith("stokes_d2_simplex_mixed") for signature in mixed_signatures))
        self.assertEqual(
            local_kernel_suffix_from_plan(mixed_unit, mixed_input.element_contexts[0], "mixed_residual_soa"),
            "_mixed",
        )
        diagonal_block = next(
            kernel
            for kernel in mixed_plan.emission_kernels_for_context(mixed_input.element_contexts[0])
            if kernel.is_block and kernel.block.name.endswith("_u_u")
        )
        self.assertEqual(
            local_kernel_suffix_from_plan(diagonal_block, mixed_input.element_contexts[0], "mixed_residual_soa"),
            "",
        )

    def test_openmp_backend_plans_reference_data_once_per_stage(self):
        energy_input = gen.UserInputStage.create(neohookean_ogden, ("HEX8",), 16, None)
        energy_plan = gen.SpecializedFormManipulationStage(
            energy_input,
            gen._evaluate_forms(energy_input),
        ).run()
        energy_context = energy_input.element_contexts[0]
        energy_unit = energy_plan.emission_kernels_for_context(energy_context)[0]
        energy_reference = gen.OPENMP_SOA_BACKEND.reference_data_plan(
            energy_unit,
            energy_context,
        )
        self.assertIsInstance(energy_reference, ReferenceDataPlan)
        self.assertEqual(
            tuple(dataset.stage for dataset in energy_reference.datasets),
            ("affine", "isoparametric"),
        )
        self.assertEqual(energy_reference.families, ("tensor_product",))
        for dataset in energy_reference.datasets:
            self.assertIsInstance(dataset, ReferenceDataSetPlan)
            self.assertEqual(dataset.weight_accessor, "q_weight_1d")
            self.assertEqual(dataset.accessors, ("q_weight_1d", "shape_1d", "grad_1d"))
            self.assertEqual(dataset.unique_element_types, ("HEX8",))
            self.assertFalse(dataset.is_mixed_order)
            # The dataset names a rule, and each basis names itself; there is no
            # per-kernel struct for the plan to name any more.
            self.assertEqual(dataset.rule_key, "quad_line_q%d" % dataset.n_qp_1d)
            for basis in dataset.basis_entries:
                self.assertEqual(
                    basis.accessor_call(basis.struct_name, "shape_1d"),
                    "sfem::codegen::%s<s_t>::shape_1d()" % basis.struct_name,
                )

        residual_input = gen.UserInputStage.create(two_phase_flow, ("TRI3",), 16, None)
        residual_plan = gen.SpecializedFormManipulationStage(
            residual_input,
            gen._evaluate_forms(residual_input),
        ).run()
        residual_context = residual_input.element_contexts[0]
        residual_unit = residual_plan.emission_kernels_for_context(residual_context)[0]
        residual_reference = gen.OPENMP_SOA_BACKEND.reference_data_plan(
            residual_unit,
            residual_context,
        )
        simplex_iso = residual_reference.isoparametric
        self.assertEqual(simplex_iso.family, "simplex")
        self.assertEqual(simplex_iso.weight_accessor, "q_weight")
        self.assertIn("shape", simplex_iso.accessors)
        self.assertIn("grad_ref_x", simplex_iso.accessors)
        self.assertIn("grad_ref_y", simplex_iso.accessors)
        self.assertEqual(simplex_iso.unique_element_types, ("TRI3",))

        stokes_element = next(element for element in stokes.elements if element.name == "TRI6_TRI3")
        mixed_input = gen.UserInputStage.create(stokes, (stokes_element,), 16, None)
        mixed_plan = gen.SpecializedFormManipulationStage(
            mixed_input,
            gen._evaluate_forms(mixed_input),
        ).run()
        mixed_context = mixed_input.element_contexts[0]
        mixed_unit = mixed_plan.emission_kernels_for_context(mixed_context)[0]
        mixed_reference = gen.OPENMP_SOA_BACKEND.reference_data_plan(
            mixed_unit,
            mixed_context,
        )
        mixed_iso = mixed_reference.isoparametric
        self.assertTrue(mixed_reference.is_mixed_order)
        self.assertEqual(mixed_iso.unique_element_types, ("TRI6", "TRI3"))
        self.assertEqual(mixed_iso.field_element_types, (("u", "TRI6"), ("p", "TRI3")))
        self.assertIn("tri6_shape", mixed_iso.accessors)
        self.assertIn("tri6_grad_ref_x", mixed_iso.accessors)
        self.assertIn("tri3_shape", mixed_iso.accessors)
        self.assertIn("tri3_grad_ref_y", mixed_iso.accessors)

    def test_openmp_backend_plans_diagnostics_from_kernel_plan(self):
        energy_input = gen.UserInputStage.create(neohookean_ogden, ("HEX8",), 16, None)
        energy_plan = gen.SpecializedFormManipulationStage(
            energy_input,
            gen._evaluate_forms(energy_input),
        ).run()
        energy_context = energy_input.element_contexts[0]
        energy_unit = energy_plan.emission_kernels_for_context(energy_context)[0]
        energy_diagnostics = gen.OPENMP_SOA_BACKEND.diagnostics_plan(
            energy_unit,
            energy_context,
        )
        self.assertIsInstance(energy_diagnostics, KernelDiagnosticsPlan)
        self.assertEqual(energy_diagnostics.kind, "energy_soa")
        self.assertEqual(
            energy_diagnostics.public_names,
            (
                "neohookean_ogden_hex8_objective_soa",
                "neohookean_ogden_hex8_gradient_soa",
                "neohookean_ogden_hex8_apply_soa",
            ),
        )
        apply_entry = energy_diagnostics.entry("neohookean_ogden_hex8_apply_soa")
        self.assertIsInstance(apply_entry, KernelDiagnosticsEntryPlan)
        self.assertEqual(apply_entry.expression_name, "apply")
        self.assertEqual(apply_entry.mesh_signature.name, "neohookean_ogden_hex8")
        self.assertEqual(apply_entry.reference_dataset.stage, "isoparametric")
        self.assertTrue(apply_entry.uses_direction)

        residual_input = gen.UserInputStage.create(two_phase_flow, ("TRI3",), 16, None)
        residual_plan = gen.SpecializedFormManipulationStage(
            residual_input,
            gen._evaluate_forms(residual_input),
        ).run()
        residual_context = residual_input.element_contexts[0]
        residual_unit = residual_plan.emission_kernels_for_context(residual_context)[0]
        residual_diagnostics = gen.OPENMP_SOA_BACKEND.diagnostics_plan(
            residual_unit,
            residual_context,
        )
        self.assertEqual(residual_diagnostics.kind, "residual_soa")
        self.assertEqual(
            residual_diagnostics.public_names,
            ("two_phase_flow_tri3_residual_esoa", "two_phase_flow_tri3_jacobian_action_esoa"),
        )
        action_entry = residual_diagnostics.entry("two_phase_flow_tri3_jacobian_action_esoa")
        self.assertEqual(action_entry.expression_name, "jacobian_action")
        self.assertEqual(action_entry.reference_dataset.stage, "isoparametric")

        stokes_element = next(element for element in stokes.elements if element.name == "TRI6_TRI3")
        mixed_input = gen.UserInputStage.create(stokes, (stokes_element,), 16, None)
        mixed_plan = gen.SpecializedFormManipulationStage(
            mixed_input,
            gen._evaluate_forms(mixed_input),
        ).run()
        mixed_context = mixed_input.element_contexts[0]
        mixed_unit = mixed_plan.emission_kernels_for_context(mixed_context)[0]
        mixed_diagnostics = gen.OPENMP_SOA_BACKEND.diagnostics_plan(
            mixed_unit,
            mixed_context,
        )
        self.assertEqual(mixed_diagnostics.kind, "mixed_residual_soa")
        self.assertEqual(
            mixed_diagnostics.public_names,
            (
                "stokes_tri6_tri3_residual_esoa",
                "stokes_tri6_tri3_jacobian_action_esoa",
            ),
        )

    def test_openmp_backend_consumes_kernel_phase_plan(self):
        user_input = gen.UserInputStage.create(neohookean_ogden, ("TRI3",), 16, None)
        plan = gen.SpecializedFormManipulationStage(
            user_input,
            gen._evaluate_forms(user_input),
        ).run()
        unit = plan.units[0]
        context = user_input.element_contexts[0]
        specialized = plan.emission_kernels_for_context(context)[0]
        invalid_unit = gen.CodeGenerationUnit(
            name=unit.name,
            kind=unit.kind,
            form_collection=unit.form_collection,
            dim=unit.dim,
            mesh_phase_plans=(
                specialized.mesh_phase_plans[0],
                specialized.mesh_phase_plans[1],
            ),
            target=unit.target,
            payload=unit.payload,
            coupling=unit.coupling,
            material_name=unit.material_name,
            unit_name=unit.unit_name,
        )
        with self.assertRaisesRegex(ValueError, "mesh phase plan"):
            gen.OPENMP_SOA_BACKEND.emit(invalid_unit, context)

    def test_specialized_form_manipulation_returns_generation_plan(self):
        energy_input = gen.UserInputStage.create(neohookean_ogden, ("TRI3",), 16, None)
        energy_plan = gen.SpecializedFormManipulationStage(
            energy_input,
            gen._evaluate_forms(energy_input),
        ).run()
        self.assertIsInstance(energy_plan, GenerationPlan)
        self.assertTrue(all(isinstance(unit, gen.KernelPlan) for unit in energy_plan.units))
        self.assertEqual(
            energy_plan.units[0].mesh_phases,
            (
                gen.MeshPhase.GEOMETRY,
                gen.MeshPhase.LOCAL_CALL,
                gen.MeshPhase.SCATTER,
            ),
        )
        self.assertTrue(all(isinstance(phase, gen.MeshPhasePlan) for phase in energy_plan.units[0].mesh_phase_plans))
        self.assertTrue(energy_plan.units[0].mesh_phase_plans[0].is_geometry)
        self.assertTrue(energy_plan.units[0].mesh_phase_plans[1].is_local_call)
        self.assertTrue(energy_plan.units[0].mesh_phase_plans[2].is_scatter)
        self.assertTrue(
            all(
                isinstance(expression_plan, gen.KernelExpressionPlan)
                for expression_plan in energy_plan.units[0].expression_plans
            )
        )
        self.assertEqual(
            tuple(expression_plan.form_order for expression_plan in energy_plan.units[0].expression_plans),
            (gen.FormOrder.ZERO, gen.FormOrder.ONE, gen.FormOrder.TWO),
        )
        self.assertEqual(
            tuple(expression_plan.name for expression_plan in energy_plan.units[0].expression_plans),
            ("objective", "gradient", "apply"),
        )
        self.assertIsNone(energy_plan.units[0].payload)

        residual_input = gen.UserInputStage.create(two_phase_flow, ("TRI3",), 16, None)
        residual_plan = gen.SpecializedFormManipulationStage(
            residual_input,
            gen._evaluate_forms(residual_input),
        ).run()
        self.assertIsInstance(residual_plan, GenerationPlan)
        self.assertEqual(
            residual_plan.units[0].mesh_phases,
            (
                gen.MeshPhase.GATHER,
                gen.MeshPhase.GEOMETRY,
                gen.MeshPhase.LOCAL_CALL,
                gen.MeshPhase.SCATTER,
            ),
        )
        self.assertTrue(residual_plan.units[0].mesh_phase_plans[0].is_gather)
        self.assertTrue(residual_plan.units[0].mesh_phase_plans[1].is_geometry)
        self.assertTrue(residual_plan.units[0].mesh_phase_plans[2].is_local_call)
        self.assertTrue(residual_plan.units[0].mesh_phase_plans[3].is_scatter)
        self.assertTrue(residual_plan.units[0].is_monolithic)
        self.assertTrue(residual_plan.units[0].is_complete_system)
        self.assertTrue(
            all(
                isinstance(expression_plan, gen.KernelExpressionPlan)
                for expression_plan in residual_plan.units[0].expression_plans
            )
        )
        self.assertEqual(
            tuple(expression_plan.form_order for expression_plan in residual_plan.units[0].expression_plans),
            (gen.FormOrder.ONE, gen.FormOrder.TWO),
        )
        self.assertEqual(residual_plan.monolithic_kernels, residual_plan.units)
        self.assertEqual(residual_plan.complete_system_kernels, residual_plan.units)
        self.assertEqual(len(residual_plan.units[0].blocks), 6)
        self.assertEqual(len(residual_plan.units[0].block_kernels), 6)
        self.assertEqual(residual_plan.block_kernels, residual_plan.units[0].block_kernels)
        self.assertTrue(all(kernel.is_block for kernel in residual_plan.block_kernels))
        self.assertTrue(all(kernel.coupling is gen.KernelCoupling.BLOCK for kernel in residual_plan.block_kernels))
        self.assertEqual(
            tuple(
                tuple(
                    block.name
                    for expression_plan in kernel.expression_plans
                    for block in expression_plan.blocks
                )
                for kernel in residual_plan.block_kernels
            ),
            tuple((kernel.block.name,) for kernel in residual_plan.block_kernels),
        )
        self.assertEqual(
            tuple(
                tuple(len(expression_plan.coefficients) for expression_plan in kernel.expression_plans)
                for kernel in residual_plan.block_kernels
            ),
            tuple(
                tuple(1 if expression_plan.form_order is kernel.block.form_order else 0 for expression_plan in kernel.expression_plans)
                for kernel in residual_plan.block_kernels
            ),
        )
        self.assertEqual(
            tuple(kernel.block.name for kernel in residual_plan.block_kernels),
            (
                "form_1_p_w",
                "form_1_p_c",
                "form_2_p_w_p_w",
                "form_2_p_w_p_c",
                "form_2_p_c_p_w",
                "form_2_p_c_p_c",
            ),
        )
        self.assertEqual(
            tuple(kernel.mesh_phase_plans[2].blocks for kernel in residual_plan.block_kernels),
            tuple((kernel.block,) for kernel in residual_plan.block_kernels),
        )
        self.assertEqual(
            tuple(phase.phase for phase in residual_plan.block_kernels[0].block.local_phase_plans),
            (
                gen.LocalPhase.EVALUATE_TRIAL,
                gen.LocalPhase.TRANSFORM_REFERENCE,
                gen.LocalPhase.EVALUATE_MATERIAL,
                gen.LocalPhase.CONTRACT_TEST,
            ),
        )
        self.assertEqual(
            tuple(kernel.emission for kernel in residual_plan.block_kernels),
            (gen.KernelEmission.FILES,) * len(residual_plan.block_kernels),
        )
        self.assertEqual(
            tuple(
                kernel.name
                for kernel in residual_plan.emission_kernels_for_context(
                    residual_input.element_contexts[0],
                )
            ),
            tuple(
                kernel.name
                for unit in residual_plan.units
                for kernel in (unit,) + unit.block_kernels
            ),
        )

    def test_context_specialized_plan_exposes_geometry_and_basis_policy(self):
        hex_input = gen.UserInputStage.create(neohookean_ogden, ("HEX8",), 16, None)
        hex_plan = gen.SpecializedFormManipulationStage(
            hex_input,
            gen._evaluate_forms(hex_input),
        ).run()
        hex_unit = hex_plan.emission_kernels_for_context(hex_input.element_contexts[0])[0]
        geometry_phase = hex_unit.mesh_phase_plans[0]
        self.assertEqual(
            tuple(geometry.mode for geometry in geometry_phase.geometries),
            (gen.GeometryMode.AFFINE, gen.GeometryMode.ISOPARAMETRIC),
        )
        affine_geometry, iso_geometry = geometry_phase.geometries
        self.assertEqual(affine_geometry.node.jacobian_scope, "element")
        self.assertEqual(iso_geometry.node.jacobian_scope, "quadrature_point")
        self.assertFalse(affine_geometry.uses_sum_factorization)
        self.assertTrue(iso_geometry.uses_sum_factorization)
        self.assertEqual(affine_geometry.streams[0].name, "adjugate")
        self.assertEqual(affine_geometry.streams[1].name, "determinant")
        self.assertEqual(iso_geometry.streams[0].name, "coordinates")
        self.assertEqual(
            iso_geometry.node.sum_factorization_plan.operations[0].value,
            "geometry_jacobian",
        )
        hex_emission_plan = gen.emission_plan_from_unit_context(
            hex_unit,
            hex_input.element_contexts[0],
        )
        self.assertIsInstance(hex_emission_plan, ElementEmissionPlan)
        self.assertEqual(hex_emission_plan.family, "tensor_product")
        self.assertEqual(hex_emission_plan.basis_family, "tensor_product")
        self.assertEqual(hex_emission_plan.geometry_family, "tensor_product")
        self.assertTrue(hex_emission_plan.uses_tensor_product_geometry)
        self.assertTrue(hex_emission_plan.uses_tensor_product_basis)
        self.assertEqual(hex_emission_plan.affine_geometry, affine_geometry)
        self.assertEqual(hex_emission_plan.isoparametric_geometry, iso_geometry)
        direct_hex_emission_plan = gen.emission_plan_for_element("HEX8", 16)
        self.assertIsInstance(direct_hex_emission_plan, ElementEmissionPlan)
        self.assertEqual(direct_hex_emission_plan.family, "tensor_product")
        self.assertTrue(direct_hex_emission_plan.uses_tensor_product_geometry)
        self.assertTrue(direct_hex_emission_plan.uses_tensor_product_basis)
        mixed_policy_plan = ElementEmissionPlan(
            direct_hex_emission_plan.element_type,
            direct_hex_emission_plan.label,
            direct_hex_emission_plan.family,
            direct_hex_emission_plan.vector_size,
            direct_hex_emission_plan.affine_geometry,
            replace(
                direct_hex_emission_plan.isoparametric_geometry,
                evaluation=gen.GeometryEvaluation.SIMPLEX_REFERENCE,
                sum_factorization_plan=None,
            ),
            direct_hex_emission_plan.basis_plans,
            direct_hex_emission_plan.affine_specialization,
            direct_hex_emission_plan.isoparametric_specialization,
        )
        self.assertEqual(mixed_policy_plan.basis_family, "tensor_product")
        self.assertEqual(mixed_policy_plan.geometry_family, "simplex")
        self.assertTrue(mixed_policy_plan.uses_tensor_product_basis)
        self.assertFalse(mixed_policy_plan.uses_tensor_product_geometry)

        simplex_input = gen.UserInputStage.create(two_phase_flow, ("TRI3",), 16, None)
        simplex_plan = gen.SpecializedFormManipulationStage(
            simplex_input,
            gen._evaluate_forms(simplex_input),
        ).run()
        simplex_unit = simplex_plan.emission_kernels_for_context(
            simplex_input.element_contexts[0],
        )[0]
        simplex_emission_plan = gen.emission_plan_from_unit_context(
            simplex_unit,
            simplex_input.element_contexts[0],
        )
        self.assertEqual(simplex_emission_plan.family, "simplex")
        self.assertEqual(simplex_emission_plan.basis_family, "simplex")
        self.assertEqual(simplex_emission_plan.geometry_family, "simplex")
        self.assertFalse(simplex_emission_plan.uses_tensor_product_geometry)
        self.assertFalse(simplex_emission_plan.uses_tensor_product_basis)
        simplex_iso = simplex_unit.mesh_phase_plans[1].geometries[1]
        self.assertFalse(simplex_iso.uses_sum_factorization)
        first_block = simplex_unit.blocks[0]
        self.assertTrue(first_block.basis_plans)
        self.assertEqual(first_block.basis_plans[0].family.value, "simplex")
        self.assertEqual(
            first_block.local_phase_plans[0].basis_plans[0].data_layout.value,
            "qp_shape",
        )

        mixed_element = next(element for element in stokes.elements if element.name == "TRI6_TRI3")
        mixed_input = gen.UserInputStage.create(stokes, (mixed_element,), 16, None)
        mixed_plan = gen.SpecializedFormManipulationStage(
            mixed_input,
            gen._evaluate_forms(mixed_input),
        ).run()
        mixed_unit = mixed_plan.emission_kernels_for_context(mixed_input.element_contexts[0])[0]
        mixed_basis_elements = {
            basis.element_type
            for block in mixed_unit.blocks
            for basis in block.basis_plans
        }
        self.assertIn("TRI6", mixed_basis_elements)
        self.assertIn("TRI3", mixed_basis_elements)

    def test_generation_plan_validation_accepts_known_targets_and_rejects_bad_phases(self):
        context = gen.ElementGenerationContext.create("test_material", "TRI3", 16, None)
        user_input = gen.UserInputStage.create(neohookean_ogden, ("TRI3",), 16, None)
        form_collection = gen._evaluate_forms(user_input).by_dim[2].units[0].form_evaluation

        GenerationPlan((
            gen.KernelPlan(
                "cuda_kernel",
                "energy",
                form_collection,
                2,
                (gen.MeshPhase.LOCAL_CALL,),
                target=gen.KernelTarget.CUDA,
            ),
        )).validate_for_context(context)

        with self.assertRaisesRegex(ValueError, "mesh phases are not in canonical order"):
            GenerationPlan((
                gen.KernelPlan(
                    "bad_order",
                    "energy",
                    form_collection,
                    2,
                    (
                        gen.MeshPhase.SCATTER,
                        gen.MeshPhase.LOCAL_CALL,
                    ),
                ),
            )).validate_for_context(context)

        bad_block = gen.BlockPlan(
            "bad_field",
            "missing",
            "",
            gen.FormOrder.ONE,
            (gen.LocalPhase.EVALUATE_TRIAL,),
        )
        with self.assertRaisesRegex(ValueError, "row field 'missing'"):
            GenerationPlan((
                gen.KernelPlan(
                    "bad_block",
                    "energy",
                    form_collection,
                    2,
                    (gen.MeshPhase.LOCAL_CALL,),
                    blocks=(bad_block,),
                ),
            )).validate_for_context(context)

    def test_local_kernel_plan_names_by_dimension_and_family(self):
        simplex = gen.LocalKernelPlan("generated_material", 2, "simplex")
        tensor_product = gen.LocalKernelPlan("generated_material", 3, "tensor_product")
        mixed = gen.LocalKernelPlan("generated_material", 3, "tensor_product", "_mixed")

        self.assertEqual(simplex.name, "generated_material_d2_simplex")
        self.assertEqual(simplex.header, "generated_material_d2_simplex_local.hpp")
        self.assertEqual(tensor_product.name, "generated_material_d3_tensor_product")
        self.assertEqual(mixed.name, "generated_material_d3_tensor_product_mixed")
        self.assertEqual(mixed.header, "generated_material_d3_tensor_product_mixed_local.hpp")
        with self.assertRaisesRegex(ValueError, "unsupported local kernel family"):
            gen.LocalKernelPlan("generated_material", 2, "hex8")

    def test_mesh_kernel_plan_names_by_element_or_compatible_element(self):
        tri3 = gen.MeshKernelPlan("generated_material", "TRI3")
        taylor_hood = gen.MeshKernelPlan("generated_material", "TRI6_TRI3")

        self.assertEqual(tri3.name, "generated_material_tri3")
        self.assertEqual(tri3.source, "generated_material_tri3_operator.cpp")
        self.assertEqual(taylor_hood.name, "generated_material_tri6_tri3")
        self.assertEqual(taylor_hood.source, "generated_material_tri6_tri3_operator.cpp")
        with self.assertRaisesRegex(ValueError, "element label"):
            gen.MeshKernelPlan("generated_material", "tri6-tri3")

    def test_mesh_kernel_plan_from_context_centralizes_element_label_policy(self):
        energy_input = gen.UserInputStage.create(neohookean_ogden, ("HEX8",), 16, None)
        energy_plan = gen.SpecializedFormManipulationStage(
            energy_input,
            gen._evaluate_forms(energy_input),
        ).run()
        energy_context = energy_input.element_contexts[0]
        energy_unit = energy_plan.emission_kernels_for_context(energy_context)[0]
        energy_mesh = mesh_kernel_plan_from_context(energy_unit, energy_context, energy_unit.name)
        self.assertEqual(energy_mesh.name, "neohookean_ogden_hex8")

        stokes_element = next(element for element in stokes.elements if element.name == "TRI6_TRI3")
        mixed_input = gen.UserInputStage.create(stokes, (stokes_element,), 16, None)
        mixed_plan = gen.SpecializedFormManipulationStage(
            mixed_input,
            gen._evaluate_forms(mixed_input),
        ).run()
        mixed_context = mixed_input.element_contexts[0]
        mixed_unit = mixed_plan.emission_kernels_for_context(mixed_context)[0]
        mixed_mesh = mesh_kernel_plan_from_context(mixed_unit, mixed_context, mixed_unit.name)
        self.assertEqual(mixed_mesh.name, "stokes_tri6_tri3")

        diagonal_block = next(
            kernel
            for kernel in mixed_plan.emission_kernels_for_context(mixed_context)
            if kernel.is_block and kernel.block.name.endswith("_u_u")
        )
        diagonal_mesh = mesh_kernel_plan_from_context(
            diagonal_block,
            mixed_context,
            diagonal_block.name,
            element_label="TRI6",
        )
        self.assertEqual(diagonal_mesh.name, "%s_tri6" % diagonal_block.name)

    def test_generation_plan_dumps_json_for_inspection(self):
        residual_input = gen.UserInputStage.create(two_phase_flow, ("TRI3",), 16, None)
        residual_plan = gen.SpecializedFormManipulationStage(
            residual_input,
            gen._evaluate_forms(residual_input),
        ).run()
        dump = residual_plan.to_dict()
        parsed = json.loads(residual_plan.to_json())

        self.assertEqual(dump["stage"], gen.PipelineStage.SPECIALIZED_FORM_MANIPULATION.value)
        # Two monolithic kernels, not one: every material now carries a unit
        # for its whole residual, whose reason to exist is the residual merit.
        # Six block kernels, not twelve -- the merit unit publishes neither the
        # residual nor the Jacobian action, and therefore none of their blocks
        # either.  Both numbers matter: the first says the merit is generated
        # for this material, and the second says it did not bring a second copy
        # of the material with it.
        self.assertEqual(parsed["n_monolithic_kernels"], 2)
        self.assertEqual(parsed["n_block_kernels"], 6)
        self.assertEqual(parsed["n_complete_system_kernels"], 2)
        self.assertEqual(parsed["kernels"][0]["scope"], gen.KernelScope.MONOLITHIC.value)
        self.assertEqual(parsed["kernels"][0]["coupling"], gen.KernelCoupling.COMPLETE_SYSTEM.value)
        self.assertEqual(parsed["kernels"][0]["mesh_phases"], ["gather", "geometry", "local_call", "scatter"])
        self.assertEqual(
            tuple(block["name"] for block in parsed["kernels"][0]["blocks"]),
            (
                "form_1_p_w",
                "form_1_p_c",
                "form_2_p_w_p_w",
                "form_2_p_w_p_c",
                "form_2_p_c_p_w",
                "form_2_p_c_p_c",
            ),
        )
        self.assertEqual(
            tuple(kernel["selected_block"] for kernel in parsed["kernels"][0]["block_kernels"]),
            (
                "form_1_p_w",
                "form_1_p_c",
                "form_2_p_w_p_w",
                "form_2_p_w_p_c",
                "form_2_p_c_p_w",
                "form_2_p_c_p_c",
            ),
        )

    def test_rejects_equal_order_poro_hyperelastic_element(self):
        with tempfile.TemporaryDirectory() as out_dir:
            with self.assertRaisesRegex(ValueError, "not enabled"):
                gen.generate(
                    poro_hyperelasticity,
                    out_dir,
                    elements=("TRI3",),
                )

    def test_generates_taylor_hood_poro_hyperelastic_material(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                poro_hyperelasticity,
                out_dir,
                # TET10_TET4 rather than TET10_TRI3: 2D publishes only the
                # isoparametric variant now, and this test is about both.
                elements=("TET10",),
            )
            names = _relative_sources(result, out_dir)
            self.assertIn(
                "d3/tet10/poro_hyperelasticity_solid_tet10_operator.cpp",
                names,
            )
            self.assertIn(
                "d3/tet10_tet4/poro_hyperelasticity_poro_tet10_tet4_operator.cpp",
                names,
            )
            self.assertIn("op/sfem_GeneratedPoroHyperelasticity.cpp", names)
            self.assertIn("op/sfem_GeneratedPoroHyperelasticity.hpp", names)
            self.assertIn("op/sfem_GeneratedPoroHyperelasticity_c_abi.hpp", names)
            self.assertIn("op/sfem_GeneratedPoroHyperelasticity_diagnostics_dispatch.cpp", names)
            self.assertIn("op/sfem_GeneratedPoroHyperelasticity_manifest.json", names)
            self.assertIn("op/sfem_GeneratedPoroHyperelasticity_registration.cpp", names)
            wrapper = os.path.join(out_dir, "op", "sfem_GeneratedPoroHyperelasticity.cpp")
            with open(wrapper, encoding="utf-8") as input_file:
                wrapper_contents = input_file.read()
            self.assertIn("class GeneratedPoroHyperelasticity::Impl", wrapper_contents)
            self.assertIn(
                "poro_hyperelasticity_solid_gradient_3d_i_msoa",
                wrapper_contents,
            )
            self.assertIn(
                "poro_hyperelasticity_poro_residual_3d_i_msoa",
                wrapper_contents,
            )
            self.assertIn(
                "poro_hyperelasticity_poro_jacobian_action_3d_a_msoa",
                wrapper_contents,
            )
            for private_function in (
                "poro_hyperelasticity_solid_tet10_objective_a_msoa",
                "poro_hyperelasticity_solid_tet10_gradient_i_msoa",
                "poro_hyperelasticity_solid_tet10_apply_a_msoa",
                "poro_hyperelasticity_poro_tet10_tet4_residual_i_msoa",
                "poro_hyperelasticity_poro_tet10_tet4_jacobian_action_a_msoa",
                "poro_hyperelasticity_solid_tet10_gradient_soa_diagnostics()",
                "poro_hyperelasticity_poro_tet10_tet4_residual_esoa_diagnostics()",
            ):
                self.assertNotIn(private_function, wrapper_contents)
            self.assertIn(
                "poro_hyperelasticity_solid_gradient_3d_soa_diagnostics(domain.element_type)",
                wrapper_contents,
            )
            self.assertIn(
                "poro_hyperelasticity_poro_residual_3d_esoa_diagnostics(domain.element_type)",
                wrapper_contents,
            )
            c_abi = os.path.join(out_dir, "op", "sfem_GeneratedPoroHyperelasticity_c_abi.hpp")
            with open(c_abi, encoding="utf-8") as input_file:
                declarations = input_file.read()
            self.assertIn(
                "extern \"C\" const sfem::codegen::KernelDiagnostics *poro_hyperelasticity_solid_gradient_3d_soa_diagnostics",
                declarations,
            )
            self.assertNotIn(
                "extern \"C\" const sfem::codegen::KernelDiagnostics *poro_hyperelasticity_solid_tet10_gradient_soa_diagnostics",
                declarations,
            )
            self.assertIn(
                "extern \"C\" int poro_hyperelasticity_poro_residual_3d_a_msoa",
                declarations,
            )
            manifest = os.path.join(out_dir, "op", "sfem_GeneratedPoroHyperelasticity_manifest.json")
            with open(manifest, encoding="utf-8") as input_file:
                metadata = json.load(input_file)
            self.assertEqual(metadata["factory"]["class"], "sfem::GeneratedPoroHyperelasticity")
            self.assertEqual(
                metadata["registration"]["function"],
                "sfem::register_GeneratedPoroHyperelasticity_generated_op",
            )
            self.assertIn("d3/tet10_tet4", metadata["generated_include_paths"])
            self.assertIn(
                "poro_hyperelasticity_poro_residual_3d_a_msoa",
                {entry["name"] for entry in metadata["c_abi"]},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "gradient"),
                {"affine", "isoparametric"},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "residual"),
                {"affine", "isoparametric"},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "jacobian_action"),
                {"affine", "isoparametric"},
            )

    def test_poro_tensor_zero_block_does_not_force_empty_lane_loop(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                poro_hyperelasticity,
                out_dir,
                elements=("HEX27_HEX8",),
            )
            wrapper = os.path.join(out_dir, "op", "sfem_GeneratedPoroHyperelasticity.cpp")
            with open(wrapper, encoding="utf-8") as input_file:
                wrapper_contents = input_file.read()
            self.assertNotIn(
                "poro_hyperelasticity_solid_hex27_gradient_a_msoa(domain",
                wrapper_contents,
            )
            self.assertIn(
                "poro_hyperelasticity_poro_residual_3d_a_msoa(domain.element_type",
                wrapper_contents,
            )
            local = os.path.join(
                out_dir,
                "d3",
                "poro_hyperelasticity_poro_form_1_p_d3_tensor_product_mixed_local.hpp",
            )
            with open(local, encoding="utf-8") as input_file:
                contents = input_file.read()
            # The 1-form's block contracts nothing in the product: it publishes no kernel at
            # all, and no form publishes one whose loops are empty.
            self.assertIn(
                "poro_hyperelasticity_poro_form_1_p_d3_tensor_product_mixed_residual_block",
                contents,
            )
            self.assertNotIn("jacobian_action", contents)
            self.assertNotRegex(
                "\n".join(open(path, encoding="utf-8").read() for path in result.sources),
                r"for \(int \w+ = 0; [^{}]*\{\s*\}",
            )
            mesh = os.path.join(
                out_dir,
                "d3",
                "proteus_hex27_proteus_hex8",
                "poro_hyperelasticity_poro_form_1_p_proteus_hex27_proteus_hex8_operator.cpp",
            )
            with open(mesh, encoding="utf-8") as input_file:
                mesh_contents = input_file.read()
            self.assertGreater(_assert_lane_loops_request_simd(self, mesh), 0)
            self.assertIn(
                "const idx_t node = element_shape[evb + lane];\n"
                "        bcurrent[stream][lane] =",
                mesh_contents,
            )

    def test_generates_taylor_hood_stokes_material(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                stokes,
                out_dir,
                elements=("TRI6_TRI3",),
            )
            names = _relative_sources(result, out_dir)
            self.assertIn("d2/tri6_tri3/stokes_tri6_tri3_operator.cpp", names)
            self.assertIn("d2/stokes_d2_simplex_mixed_local.hpp", names)
            self.assertIn("kernel_diagnostics.hpp", names)
            self.assertIn("op/sfem_GeneratedStokes.cpp", names)
            self.assertIn("op/sfem_GeneratedStokes.hpp", names)
            self.assertIn("op/sfem_GeneratedStokes_c_abi.hpp", names)
            self.assertIn("op/sfem_GeneratedStokes_manifest.json", names)
            self.assertIn("op/sfem_GeneratedStokes_registration.cpp", names)
            self.assertIsInstance(result.plan, GenerationPlan)
            self.assertEqual(result.plan.units[0].name, "stokes")
            self.assertTrue(result.plan.units[0].is_complete_system)
            self.assertEqual(result.plan.complete_system_kernels, result.plan.units)
            self.assertEqual(
                tuple(block.name for block in result.plan.units[0].blocks),
                ("form_1_u", "form_1_p", "form_2_u_u", "form_2_u_p", "form_2_p_u"),
            )
            source = os.path.join(
                out_dir,
                "d2",
                "tri6_tri3",
                "stokes_tri6_tri3_operator.cpp",
            )
            with open(source) as input_file:
                contents = input_file.read()
            self.assertIn('#include "stokes_d2_simplex_mixed_local.hpp"', contents)
            self.assertIn("stokes_tri6_tri3_residual_i_msoa", contents)
            self.assertIn("stokes_tri6_tri3_jacobian_action_i_msoa", contents)
            self.assertIn(
                "stokes_tri6_tri3_residual_esoa_diagnostics",
                contents,
            )
            # The record is published; the helpers that take it are not
            # wrapped per kernel any more.  `KernelDiagnostics_print_rate` and
            # `_arithmetic_intensity` live in `kernel_diagnostics.hpp` and a
            # caller holding the record calls them directly.
            self.assertNotIn("_arithmetic_intensity(", contents)
            self.assertNotIn("_print_rate(", contents)
            self.assertIn("s_t *const RSTR u_out[2]", contents)
            self.assertNotIn("u0_out", contents)
            self.assertNotIn("u1_out", contents)
            self.assertIn("static constexpr int NC = 2;", contents)
            wrapper = os.path.join(out_dir, "op", "sfem_GeneratedStokes.cpp")
            with open(wrapper, encoding="utf-8") as input_file:
                wrapper_contents = input_file.read()
            self.assertIn("class GeneratedStokes::Impl", wrapper_contents)
            self.assertIn("stokes_residual_2d_i_msoa", wrapper_contents)
            self.assertIn("stokes_residual_2d_a_msoa", wrapper_contents)
            self.assertIn("stokes_jacobian_action_2d_a_msoa", wrapper_contents)
            self.assertIn("residual_uses_affine", wrapper_contents)
            self.assertIn("jacobian_action_uses_affine", wrapper_contents)
            self.assertIn("int cache_affine_geometry(", wrapper_contents)
            self.assertIn("const bool matched = set_affine_option", wrapper_contents)
            self.assertIn("const bool needs_affine_jacobian", wrapper_contents)
            self.assertIn("const bool needs_affine_metric", wrapper_contents)
            self.assertIn(
                "cache_affine_geometry(impl_->space,",
                wrapper_contents,
            )
            self.assertIn("&ret->impl_->jacobian_action_uses_affine", wrapper_contents)
            self.assertLess(
                wrapper_contents.index("read_affine_options(node"),
                wrapper_contents.index("if (ret->initialize(block_names)"),
            )
            self.assertIn("static constexpr ptrdiff_t FIELD_STRIDE = 3;", wrapper_contents)
            self.assertIn("const real_t *const RSTR u_data[2]", wrapper_contents)
            self.assertIn("real_t *const RSTR u_out[2]", wrapper_contents)
            c_abi = os.path.join(out_dir, "op", "sfem_GeneratedStokes_c_abi.hpp")
            with open(c_abi, encoding="utf-8") as input_file:
                declarations = input_file.read()
            self.assertIn(
                "extern \"C\" int stokes_residual_2d_i_msoa",
                declarations,
            )
            self.assertIn(
                "extern \"C\" int stokes_residual_2d_a_msoa",
                declarations,
            )
            self.assertIn(
                "extern \"C\" int stokes_form_2_u_p_jacobian_action_2d_a_msoa",
                declarations,
            )
            self.assertIn(
                "extern \"C\" int stokes_form_2_u_p_jacobian_action_2d_i_msoa",
                declarations,
            )
            manifest = os.path.join(out_dir, "op", "sfem_GeneratedStokes_manifest.json")
            with open(manifest, encoding="utf-8") as input_file:
                metadata = json.load(input_file)
            self.assertEqual(metadata["wrapper"]["source"], "op/sfem_GeneratedStokes.cpp")
            self.assertEqual(
                metadata["registration"]["source"],
                "op/sfem_GeneratedStokes_registration.cpp",
            )
            self.assertIn("d2/tri6_tri3", metadata["generated_include_paths"])
            self.assertIn(
                "stokes_form_2_u_p_jacobian_action_2d_i_msoa",
                {entry["name"] for entry in metadata["c_abi"]},
            )
            self.assertIn(
                "d2/tri6_tri3/stokes_form_2_u_p_tri6_tri3_operator.cpp",
                names,
            )
            self.assertIn(
                "d2/tri6/stokes_form_2_u_u_tri6_operator.cpp",
                names,
            )
            self.assertNotIn(
                "d2/tri6_tri3/stokes_form_2_u0_p_tri6_tri3_operator.cpp",
                names,
            )
            self.assertNotIn(
                "d2/tri6_tri3/stokes_form_2_u_u_tri6_tri3_operator.cpp",
                names,
            )
            self.assertNotIn(
                "d2/tri6_tri3/stokes_form_2_p_p_tri6_tri3_operator.cpp",
                names,
            )
            for field in result.plan.units[0].form_collection.fields:
                self.assertIn("%s_out" % field.name, contents)
            validate_stokes_m6_4(result)

    def test_stokes_validation_handles_multiple_dimensions(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                stokes,
                out_dir,
                elements=("TRI6_TRI3", "TET10_TET4"),
            )
            validate_stokes_m6_4(result)

    def test_stokes_tensor_product_local_uses_sum_factorization(self):
        require_configured_headers(self)
        with tempfile.TemporaryDirectory() as out_dir:
            gen.generate(
                stokes,
                out_dir,
                elements=("HEX27_HEX8",),
                compile=True,
            )
            local = os.path.join(
                out_dir,
                "d3",
                "stokes_d3_tensor_product_mixed_local.hpp",
            )
            with open(local) as input_file:
                contents = input_file.read()
            self.assertIn("field_shape_1d", contents)
            self.assertIn("field_grad_1d", contents)
            self.assertIn("tensor_evaluate<", contents)
            self.assertIn("tensor_integrate<", contents)
            self.assertIn("NQ1", contents)
            self.assertNotIn("field_shape[", contents)
            self.assertNotIn("fgref[", contents)
            self.assertNotIn("for (int trial", contents)
            self.assertNotIn("for (int test", contents)

    def test_stokes_tensor_product_operator_deduplicates_reference_data(self):
        with tempfile.TemporaryDirectory() as out_dir:
            gen.generate(
                stokes,
                out_dir,
                elements=("HEX27_HEX8",),
            )
            # The kernel lives with the Cartesian twin: `d3/hex27_hex8` is a
            # forwarding source that permutes the connectivity and calls this,
            # so it is here that the reference data has to be shared.
            operator = os.path.join(
                out_dir,
                "d3",
                "proteus_hex27_proteus_hex8",
                "stokes_proteus_hex27_proteus_hex8_operator.cpp",
            )
            with open(operator) as input_file:
                contents = input_file.read()
            self.assertNotIn("struct stokes_isoparametric_reference_data", contents)
            # Two bases at one rule: two headers, and one rule header between
            # them.  That is what dedup means now -- there is no per-kernel struct
            # left for the two to share.
            self.assertIn('#include "line_p2_q4.hpp"', contents)
            self.assertIn('#include "line_p1_q4.hpp"', contents)
            self.assertIn('#include "quad_line_q4.hpp"', contents)
            # The numbers are no longer here.  Deduplication used to mean "one
            # table per element type inside this struct"; it now means one table
            # in the whole tree, so what this source should show is the forward
            # into it -- and no literal of its own.
            self.assertNotIn("static const s_t data[", contents)
            self.assertIn("<s_t>::", contents)
            self.assertIn(
                "field_shape_1d[NC] = {sfem::codegen::ref_line_p2_q4<s_t>::shape_1d(), "
                "sfem::codegen::ref_line_p1_q4<s_t>::shape_1d()}",
                contents,
            )
            # A Cartesian kernel reorders nothing: the velocity space is the
            # cell, so it gathers straight through `elements[...]`. The one
            # array left names which of the cell's 27 nodes carry the coarser
            # pressure space, which is the element's shape and not an ordering.
            self.assertNotIn("field_0_elements[27]", contents)
            self.assertNotIn("field_1_elements[27]", contents)
            self.assertNotIn("field_2_elements[27]", contents)
            self.assertNotIn("coordinate_elements[27]", contents)
            self.assertIn(
                "const idx_t *const RSTR field_3_elements[8] = {"
                "elements[0], elements[2], elements[6], elements[8], "
                "elements[18], elements[20], elements[24], elements[26]}",
                contents,
            )
            self.assertIn(
                "stokes_d3_tensor_product_mixed_residual_block_contiguous",
                contents,
            )
            self.assertNotIn("bcurrent_streams[89]", contents)
            self.assertNotIn("bdirection_streams[89]", contents)
            self.assertNotIn("boutput_streams[89]", contents)
            self.assertIn("static constexpr int NC = 2;", contents)
            self.assertIn("s_t *const RSTR u_out[3]", contents)
            self.assertNotIn("u0_out", contents)
            self.assertNotIn("u1_out", contents)
            self.assertNotIn("u2_out", contents)
            self.assertNotIn("stokes_reference_data", contents)
            self.assertNotIn("stokes_cell_grad_ref", contents)
            self.assertNotIn("stokes_u0_shape_", contents)
            self.assertNotIn("stokes_u1_shape_", contents)
            self.assertNotIn("stokes_u2_shape_", contents)
            self.assertNotIn("stokes_u0_grad_ref", contents)
            self.assertNotIn("static const s_t shape_1d[", contents)
            self.assertNotIn("static const s_t grad_1d[", contents)

    def test_stokes_simplex_operator_deduplicates_reference_data(self):
        with tempfile.TemporaryDirectory() as out_dir:
            gen.generate(
                stokes,
                out_dir,
                elements=("TRI6_TRI3", "TET10_TET4"),
            )
            tri_source = os.path.join(
                out_dir,
                "d2",
                "tri6_tri3",
                "stokes_tri6_tri3_operator.cpp",
            )
            tet_source = os.path.join(
                out_dir,
                "d3",
                "tet10_tet4",
                "stokes_tet10_tet4_operator.cpp",
            )
            with open(tri_source) as input_file:
                tri = input_file.read()
            with open(tet_source) as input_file:
                tet = input_file.read()
            with open(
                os.path.join(
                    out_dir,
                    "d2",
                    "stokes_d2_simplex_mixed_local.hpp",
                )
            ) as input_file:
                tri_local = input_file.read()
            with open(
                os.path.join(
                    out_dir,
                    "d3",
                    "stokes_d3_simplex_mixed_local.hpp",
                )
            ) as input_file:
                tet_local = input_file.read()

            self.assertNotIn("struct stokes_isoparametric_reference_data", tri)
            self.assertIn('#include "tri6_q6.hpp"', tri)
            self.assertIn('#include "tri3_q6.hpp"', tri)
            self.assertIn('#include "quad_tri_q6.hpp"', tri)
            # The numbers are no longer here.  Deduplication used to mean "one
            # table per element type inside this struct"; it now means one table
            # in the whole tree, so what this source should show is the forward
            # into it -- and no literal of its own.
            self.assertNotIn("static const s_t data[", tri)
            self.assertIn("<s_t>::", tri)
            self.assertIn(
                "field_shape[NC] = {sfem::codegen::ref_tri6_q6<s_t>::shape(), "
                "sfem::codegen::ref_tri3_q6<s_t>::shape()}",
                tri,
            )
            self.assertIn(
                "isoparametric_cell_grad_ref_0 = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_x()",
                tri,
            )

            self.assertNotIn("struct stokes_isoparametric_reference_data", tet)
            self.assertIn('#include "tet10_q11.hpp"', tet)
            self.assertIn('#include "tet4_q11.hpp"', tet)
            self.assertIn('#include "quad_tet_q11.hpp"', tet)
            # The numbers are no longer here.  Deduplication used to mean "one
            # table per element type inside this struct"; it now means one table
            # in the whole tree, so what this source should show is the forward
            # into it -- and no literal of its own.
            self.assertNotIn("static const s_t data[", tet)
            self.assertIn("<s_t>::", tet)
            self.assertIn(
                "field_shape[NC] = {sfem::codegen::ref_tet10_q11<s_t>::shape(), "
                "sfem::codegen::ref_tet4_q11<s_t>::shape()}",
                tet,
            )
            self.assertIn(
                "isoparametric_cell_grad_ref_2 = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_z()",
                tet,
            )

            for contents in (tri, tet):
                self.assertNotIn("stokes_reference_data", contents)
                self.assertNotIn("stokes_cell_grad_ref", contents)
                self.assertNotIn("stokes_u0_shape_", contents)
                self.assertNotIn("stokes_u1_shape_", contents)
                self.assertNotIn("stokes_u2_shape_", contents)
                self.assertNotIn("stokes_u0_grad_ref", contents)
                self.assertNotIn("stokes_u1_grad_ref", contents)
                self.assertNotIn("stokes_u2_grad_ref", contents)
            for contents in (tri_local, tet_local):
                self.assertNotIn("for (int trial", contents)
                self.assertNotIn("for (int test", contents)

    def test_compiles_taylor_hood_stokes_operator(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                stokes,
                out_dir,
                elements=("TRI6_TRI3",),
            )
            source = os.path.join(
                out_dir,
                "d2",
                "tri6_tri3",
                "stokes_tri6_tri3_operator.cpp",
            )
            with open(source, encoding="utf-8") as input_file:
                operator_source = input_file.read()
            self.assertIn("const idx_t *const RSTR element_shape = elements[local_shape];", operator_source)
            self.assertIn("const idx_t node = element_shape[evb + lane];", operator_source)
            self.assertIn("out[element_shape[evb + scatter] * out_stride]", operator_source)
            self.assertNotIn("idx_t ev[VS * CELL_NS]", operator_source)
            self.assertNotIn("ev[lane * CELL_NS", operator_source)
            self.assertNotIn("ev[scatter * CELL_NS", operator_source)
            self.assertIn("const g_t *const affine_geometry_sources", operator_source)
            self.assertIn("for (int geometry_stream = 0;", operator_source)
            self.assertIn("bageom_streams[geometry_stream]", operator_source)
            self.assertNotIn("bjacobian_adjugate0_data", operator_source)
            self.assertNotIn("const s_t *const bjacobian_adjugate0", operator_source)
            self.assertIn("bdirection, mu, boutput", operator_source)
            self.assertNotIn("ContiguousBlockStreams", operator_source)
            self.assertNotIn("bdirection_streams[stream] = bdirection[stream]", operator_source)
            self.assertNotIn("boutput_streams[stream] = boutput[stream]", operator_source)
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp-simd",
                    "-Werror",
                    "-c",
                    source,
                    *("-I%s" % include_dir for include_dir in result.include_dirs),
                    "-o",
                    os.path.join(out_dir, "stokes.o"),
                ],
                check=True,
            )

    def test_compiles_taylor_hood_poro_residual_operator(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                poro_hyperelasticity,
                out_dir,
                elements=("TRI6_TRI3",),
            )
            source = os.path.join(
                out_dir,
                "d2",
                "tri6_tri3",
                "poro_hyperelasticity_poro_tri6_tri3_operator.cpp",
            )
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp-simd",
                    "-Werror",
                    "-c",
                    source,
                    *("-I%s" % include_dir for include_dir in result.include_dirs),
                    "-o",
                    os.path.join(out_dir, "poro_residual.o"),
                ],
                check=True,
            )

    def test_tet4_laplace_uses_metric_specialized_simplex_kernel(self):
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                laplace_residual_reference,
                out_dir,
                elements=("TET4",),
            )
            context = gen.UserInputStage.create(laplace_residual_reference, ("TET4",), 16, None).element_contexts[0]
            specialized_units = result.plan.emission_kernels_for_context(context)
            self.assertEqual(
                [unit.name for unit in specialized_units],
                ["laplace_residual_reference", "laplace_residual_reference_total"],
            )
            transform_phases = [
                phase
                for block in specialized_units[0].blocks
                for phase in block.local_phase_plans
                if phase.is_transform_reference
            ]
            self.assertEqual(len(transform_phases), 2)
            self.assertEqual(
                {phase.transformations[0].stream_group_name for phase in transform_phases},
                {"current", "direction"},
            )
            for phase in transform_phases:
                self.assertEqual(len(phase.transformations), 1)
                transform = phase.transformations[0]
                self.assertEqual(transform.affine_geometry_storage, "symmetric_metric_soa")
                self.assertEqual(transform.metric_components, 6)
                self.assertEqual(
                    transform.reference_gradients,
                    (
                        (sp.Integer(-1), sp.Integer(-1), sp.Integer(-1)),
                        (sp.Integer(1), sp.Integer(0), sp.Integer(0)),
                        (sp.Integer(0), sp.Integer(1), sp.Integer(0)),
                        (sp.Integer(0), sp.Integer(0), sp.Integer(1)),
                    ),
                )
                self.assertIn("geom_metric", {stream.name for stream in phase.streams})
                self.assertEqual(
                    phase.to_dict()["transformations"][0]["kind"],
                    "simplex_gradient_metric",
                )
            self.assertEqual(result.plan.block_kernels, ())
            self.assertEqual(result.plan.units[0].block_kernels, ())
            self.assertNotIn(
                os.path.join(out_dir, "d3", "laplace_residual_reference_form_1_u_d3_simplex_local.hpp"),
                result.sources,
            )
            self.assertNotIn(
                os.path.join(out_dir, "d3", "laplace_residual_reference_form_2_u_u_d3_simplex_local.hpp"),
                result.sources,
            )
            local = os.path.join(out_dir, "d3", "laplace_residual_reference_d3_simplex_local.hpp")
            with open(local) as source:
                local_source = source.read()

            generic_residual = local_source[
                local_source.index("laplace_residual_reference_d3_simplex_residual_block") :
                local_source.index("laplace_residual_reference_d3_simplex_tet4_residual_block")
            ]
            tet4_residual = local_source[
                local_source.index("laplace_residual_reference_d3_simplex_tet4_residual_block") :
                local_source.index("laplace_residual_reference_d3_simplex_jacobian_action_block")
            ]
            generic_action = local_source[
                local_source.index("laplace_residual_reference_d3_simplex_jacobian_action_block") :
                local_source.index("laplace_residual_reference_d3_simplex_tet4_jacobian_action_block")
            ]
            tet4_action = local_source[
                local_source.index("laplace_residual_reference_d3_simplex_tet4_jacobian_action_block") :
            ]

            for block in (generic_residual, generic_action):
                self.assertIn("const s_t *const RSTR determinant", block)
                self.assertIn("const s_t *const RSTR adjugate[9]", block)
                self.assertNotIn("const s_t *const RSTR shape,", block)
                self.assertIn("const s_t *const RSTR grad_ref_x", block)
                self.assertIn("for (int trial = 0; trial < NS; ++trial)", block)
                self.assertIn("grad_ref_x[q * NS + trial]", block)
                self.assertIn("test_grad0", block)
                self.assertNotIn("const s_t *const RSTR geom_metric[6]", block)

            for block in (tet4_residual, tet4_action):
                self.assertIn("geom_metric00", block)
                self.assertIn("geom_metric01", block)
                self.assertIn("geom_metric22", block)
                self.assertIn("const s_t *const RSTR geom_metric[6]", block)
                self.assertNotIn("const s_t *const RSTR shape", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_x", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_y", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_z", block)
                self.assertIn("const s_t metric_factor = (s_t(1) / s_t(6)) * (kappa);", block)
                self.assertNotIn("q_weight", block)
                self.assertNotIn("geometry_stride", block)
                self.assertIn("metric_factor * geom_metric[0][goff]", block)
                self.assertNotIn("for (int trial = 0; trial < NS; ++trial)", block)
                self.assertNotIn("grad_ref_x[q * NS + trial]", block)
                self.assertNotIn("test_grad0", block)
            self.assertIn(
                "const s_t u_grad_0_ref_value = -(coeff_current_u_0) + coeff_current_u_1;",
                tet4_residual,
            )
            self.assertIn("u_metric_grad_0_ref_value", tet4_residual)

            operator = os.path.join(
                out_dir,
                "d3",
                "tet4",
                "laplace_residual_reference_tet4_operator.cpp",
            )
            with open(operator) as source:
                operator_source = source.read()
            self.assertIn("const uint16_t *const RSTR field_shape = elements[shape];", operator_source)
            self.assertIn("bdirection[shape][lane] = pk_direction[field_shape[evb + lane]];", operator_source)
            self.assertIn("pk_out[field_shape[evb + lane]] += boutput[shape][lane];", operator_source)
            self.assertNotIn("idx_t ev[VS * NS]", operator_source)
            self.assertNotIn("ev[lane * NS", operator_source)
            self.assertNotIn("ev[scatter * NS", operator_source)
            affine_begin = operator_source.index(
                "laplace_residual_reference_tet4_residual_a_msoa_impl"
            )
            affine_end = operator_source.index(
                "laplace_residual_reference_tet4_residual_a_msoa("
            )
            affine_source = operator_source[affine_begin:affine_end]
            self.assertIn("g_met0", affine_source)
            self.assertIn("for (ptrdiff_t i = 0; i < nelements; ++i)", affine_source)
            self.assertIn("const idx_t ev0 = elements[0][i];", affine_source)
            self.assertIn("const idx_t ev3 = elements[3][i];", affine_source)
            self.assertIn("const s_t metric_factor = kappa;", affine_source)
            self.assertIn(
                "const s_t fff0 = metric_factor * s_t(g_met0[i]);",
                affine_source,
            )
            self.assertIn("const s_t t5 = fff2*t0 + fff4*t1 + fff5*t2;", affine_source)
            self.assertIn("const s_t e3 = t5;", affine_source)
            self.assertIn("u_out[ev0 * out_stride] += e0;", affine_source)
            self.assertNotIn("bcurrent", affine_source)
            self.assertNotIn("boutput", affine_source)
            self.assertNotIn("bgeom_metric", affine_source)
            self.assertNotIn("cached_affine_metric_q_weight", affine_source)
            self.assertNotIn("laplace_residual_reference_d3_simplex_tet4_residual_block<", affine_source)
            self.assertNotIn("affine_shape", affine_source)
            self.assertNotIn("affine_grad_ref", affine_source)
            self.assertNotIn("g_adj0", affine_source)
            self.assertNotIn("g_det0", affine_source)
            self.assertIn("laplace_residual_reference_tet4_residual_a_msoa_aos", operator_source)
            self.assertIn("laplace_residual_reference_tet4_residual_a_msoa_aos_unit", operator_source)
            self.assertIn(
                "fff[k] = s_t(g_met[i * 6 + k]);",
                operator_source,
            )

            # A P1 element's affine kernel is its only one, and the product's twins for a
            # caller's region walk the range they are given.
            self.assertNotIn("_i_msoa", operator_source)
            for name in ("a_msoa_aos_team(", "a_msoa_aos_unit_team("):
                self.assertIn("laplace_residual_reference_tet4_jacobian_action_%s" % name, operator_source)
            self.assertIn("for (ptrdiff_t i = element_begin; i < element_end; ++i)", operator_source)

            wrapper = os.path.join(out_dir, "op", "sfem_GeneratedLaplaceResidualReference.cpp")
            with open(wrapper) as source:
                wrapper_source = source.read()
            self.assertIn("metric_aos = smesh::FFF::create_AoS", wrapper_source)
            self.assertIn("geom_metric_aos", wrapper_source)
            self.assertIn(
                "laplace_residual_reference_jacobian_action_3d_a_msoa_aos_unit",
                wrapper_source,
            )

    def test_tet4_metric_kernels_agree(self):
        """The product through every layout of the metric, against `w kappa B^T (A A^T / d) B u`."""
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        check = r"""
#include "d3/tet4/laplace_residual_reference_tet4_operator.cpp"
int main() {
  constexpr double kappa = 1.0;
  const double A[9] = {1.3, 0.2, -0.1, 0.4, 0.9, 0.3, -0.2, 0.1, 1.1}, d = 0.7;
  const double u[4] = {0.3, -1.2, 0.8, 2.1};
  double metric[6], expected[4] = {}, flux[3], grad[3] = {u[1] - u[0], u[2] - u[0], u[3] - u[0]};
  geom_t aos[6];
  const geom_t *soa[6];
  for (int i = 0, k = 0; i < 3; ++i)
    for (int j = i; j < 3; ++j, ++k) {
      metric[k] = (A[3 * i] * A[3 * j] + A[3 * i + 1] * A[3 * j + 1] + A[3 * i + 2] * A[3 * j + 2]) / (6 * d);
      aos[k] = metric[k];
      soa[k] = &aos[k];
    }
  const int component[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
  for (int i = 0; i < 3; ++i) {
    flux[i] = 0;
    for (int j = 0; j < 3; ++j) flux[i] += kappa * metric[component[3 * i + j]] * grad[j];
    expected[i + 1] = flux[i];
    expected[0] -= flux[i];
  }
  idx_t nodes[4] = {0, 1, 2, 3};
  idx_t *elements[4] = {&nodes[0], &nodes[1], &nodes[2], &nodes[3]};
  double out[4][4] = {};
  const void *adjugate[9], *direction[4];
  void *output[4];
  for (int i = 0; i < 9; ++i) adjugate[i] = &A[i];
  for (int i = 0; i < 4; ++i) direction[i] = &u[i], output[i] = &out[3][i];
  int status = laplace_residual_reference_tet4_jacobian_action_a_msoa(
      8, 1, 4, elements, soa[0], soa[1], soa[2], soa[3], soa[4], soa[5], kappa, 1, u, 1, out[0]);
  status |= laplace_residual_reference_tet4_jacobian_action_a_msoa_aos(8, 1, 4, elements, aos, kappa, 1, u, 1, out[1]);
  status |= laplace_residual_reference_tet4_jacobian_action_a_msoa_aos_unit(8, 1, 4, elements, aos, u, out[2]);
  status |= laplace_residual_reference_tet4_jacobian_action_esoa(8, 1, &d, adjugate, direction, kappa, output);
  for (int kernel = 0; kernel < 4; ++kernel)
    for (int i = 0; i < 4; ++i)
      if (std::fabs(out[kernel][i] - expected[i]) > 1e-6) {
        std::printf("kernel %d node %d: %g != %g\n", kernel, i, out[kernel][i], expected[i]);
        status = 1;
      }
  // The part of a mesh a team is given, here none of it.
  double untouched[4] = {};
  status |= laplace_residual_reference_tet4_jacobian_action_a_msoa_aos_unit_team(8, 1, 0, 0, 4, elements, aos, u, untouched);
  for (double value : untouched) status |= value != 0;
  return status;
}
"""
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(laplace_residual_reference, out_dir, elements=("TET4",))
            source, binary = os.path.join(out_dir, "check.cpp"), os.path.join(out_dir, "check")
            with open(source, "w", encoding="utf-8") as output_file:
                output_file.write(check)
            for command in (
                [compiler, "-std=c++17", source, "-o", binary]
                + ["-I%s" % include_dir for include_dir in result.include_dirs],
                [binary],
            ):
                done = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_tri3_laplace_uses_metric_specialized_simplex_kernel(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                laplace_residual_reference,
                out_dir,
                elements=("TRI3",),
            )
            context = gen.UserInputStage.create(laplace_residual_reference, ("TRI3",), 16, None).element_contexts[0]
            specialized_units = result.plan.emission_kernels_for_context(context)
            transform_phases = [
                phase
                for block in specialized_units[0].blocks
                for phase in block.local_phase_plans
                if phase.is_transform_reference
            ]
            self.assertEqual(len(transform_phases), 2)
            for phase in transform_phases:
                self.assertEqual(len(phase.transformations), 1)
                transform = phase.transformations[0]
                self.assertEqual(transform.affine_geometry_storage, "symmetric_metric_soa")
                self.assertEqual(transform.metric_components, 3)
                self.assertEqual(
                    transform.reference_gradients,
                    (
                        (sp.Integer(-1), sp.Integer(-1)),
                        (sp.Integer(1), sp.Integer(0)),
                        (sp.Integer(0), sp.Integer(1)),
                    ),
                )
                self.assertIn("geom_metric", {stream.name for stream in phase.streams})

            local = os.path.join(out_dir, "d2", "laplace_residual_reference_d2_simplex_local.hpp")
            with open(local) as source:
                local_source = source.read()
            generic_residual = _source_between(
                local_source,
                "laplace_residual_reference_d2_simplex_residual_block",
                "laplace_residual_reference_d2_simplex_tri3_residual_block",
            )
            tri3_residual = _source_between(
                local_source,
                "laplace_residual_reference_d2_simplex_tri3_residual_block",
                "laplace_residual_reference_d2_simplex_jacobian_action_block",
            )
            generic_action = _source_between(
                local_source,
                "laplace_residual_reference_d2_simplex_jacobian_action_block",
                "laplace_residual_reference_d2_simplex_tri3_jacobian_action_block",
            )
            tri3_action = _source_between(
                local_source,
                "laplace_residual_reference_d2_simplex_tri3_jacobian_action_block",
            )
            for block in (generic_residual, generic_action):
                self.assertIn("const s_t *const RSTR determinant", block)
                self.assertIn("const s_t *const RSTR adjugate[4]", block)
                self.assertIn("const s_t *const RSTR grad_ref_x", block)
                self.assertIn("for (int trial = 0; trial < NS; ++trial)", block)
                self.assertIn("grad_ref_x[q * NS + trial]", block)
            for block in (tri3_residual, tri3_action):
                self.assertIn("const s_t *const RSTR geom_metric[3]", block)
                self.assertIn("geom_metric00", block)
                self.assertIn("geom_metric01", block)
                self.assertIn("geom_metric11", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_x", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_y", block)
                self.assertNotIn("for (int trial = 0; trial < NS; ++trial)", block)
                self.assertNotIn("grad_ref_x[q * NS + trial]", block)
            self.assertIn(
                "const s_t u_grad_0_ref_value = -(coeff_current_u_0) + coeff_current_u_1;",
                tri3_residual,
            )
            self.assertIn("u_metric_grad_0_ref_value", tri3_residual)

            operator = os.path.join(
                out_dir,
                "d2",
                "tri3",
                "laplace_residual_reference_tri3_operator.cpp",
            )
            with open(operator) as source:
                operator_source = source.read()
            affine_begin = operator_source.index(
                "laplace_residual_reference_tri3_residual_a_msoa_impl"
            )
            affine_end = operator_source.index(
                "laplace_residual_reference_tri3_residual_a_msoa("
            )
            affine_source = operator_source[affine_begin:affine_end]
            self.assertIn("g_met0", affine_source)
            self.assertIn("for (ptrdiff_t i = 0; i < nelements; ++i)", affine_source)
            self.assertIn("const idx_t ev0 = elements[0][i];", affine_source)
            self.assertIn("const idx_t ev2 = elements[2][i];", affine_source)
            self.assertIn("const s_t metric_factor = kappa;", affine_source)
            self.assertIn(
                "const s_t fff0 = metric_factor * s_t(g_met0[i]);",
                affine_source,
            )
            self.assertIn("const s_t t3 = fff1*t0 + fff2*t1;", affine_source)
            self.assertIn("const s_t e2 = t3;", affine_source)
            self.assertIn("u_out[ev0 * out_stride] += e0;", affine_source)
            self.assertNotIn("bcurrent", affine_source)
            self.assertNotIn("boutput", affine_source)
            self.assertNotIn("bgeom_metric", affine_source)
            self.assertNotIn("cached_affine_metric_q_weight", affine_source)
            self.assertNotIn("laplace_residual_reference_d2_simplex_tri3_residual_block<", affine_source)
            self.assertNotIn("affine_shape", affine_source)
            self.assertNotIn("affine_grad_ref", affine_source)
            self.assertNotIn("g_adj0", affine_source)
            self.assertNotIn("g_det0", affine_source)
            for kernel in ("a_msoa_impl(", "a_msoa_aos_tpl(", "a_msoa_aos_unit_tpl("):
                action = _source_between(
                    operator_source, "laplace_residual_reference_tri3_jacobian_action_%s" % kernel, "\n}\n"
                )
                self.assertNotIn("jacobian_action_block<", action)
            self.assertIn("laplace_residual_reference_tri3_residual_a_msoa_aos", operator_source)
            self.assertIn("laplace_residual_reference_tri3_residual_a_msoa_aos_unit", operator_source)

            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp-simd",
                    "-Werror",
                    "-c",
                    operator,
                    *("-I%s" % include_dir for include_dir in result.include_dirs),
                    "-o",
                    os.path.join(out_dir, "laplace_residual_reference_tri3.o"),
                ],
                check=True,
            )

    def test_tet4_linear_elasticity_uses_constant_p1_specialized_local_kernels(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                linear_elasticity,
                out_dir,
                elements=("TET4",),
            )
            local = os.path.join(
                out_dir,
                "d3",
                "linear_elasticity_d3_simplex_local.hpp",
            )
            with open(local) as source:
                local_source = source.read()

            generic_objective = _source_between(
                local_source,
                "linear_elasticity_d3_simplex_objective_block",
                "linear_elasticity_d3_simplex_tet4_objective_block",
            )
            tet4_objective = _source_between(
                local_source,
                "linear_elasticity_d3_simplex_tet4_objective_block",
                "linear_elasticity_d3_simplex_gradient_block",
            )
            generic_gradient = _source_between(
                local_source,
                "linear_elasticity_d3_simplex_gradient_block",
                "linear_elasticity_d3_simplex_tet4_gradient_block",
            )
            tet4_gradient = _source_between(
                local_source,
                "linear_elasticity_d3_simplex_tet4_gradient_block",
                "linear_elasticity_d3_simplex_apply_block",
            )
            generic_apply = _source_between(
                local_source,
                "linear_elasticity_d3_simplex_apply_block",
                "linear_elasticity_d3_simplex_tet4_apply_block",
            )
            tet4_apply = _source_between(
                local_source,
                "linear_elasticity_d3_simplex_tet4_apply_block",
            )

            for block in (generic_objective, generic_gradient, generic_apply):
                self.assertIn("const s_t *const RSTR grad_ref_x", block)
                self.assertIn("const s_t *const RSTR grad_ref_y", block)
                self.assertIn("const s_t *const RSTR grad_ref_z", block)
                self.assertIn("for (int shape = 0; shape < NS; ++shape)", block)
                self.assertIn("grad_ref_x[q * NS + shape]", block)

            for block in (tet4_objective, tet4_gradient, tet4_apply):
                self.assertNotIn("const s_t *const RSTR grad_ref_x", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_y", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_z", block)
                self.assertNotIn("for (int shape = 0; shape < NS; ++shape)", block)
                self.assertNotIn("grad_ref_x[q * NS + shape]", block)

            self.assertIn(
                "const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];",
                tet4_objective,
            )
            self.assertIn(
                "const s_t gu_ref8 = -(u_streams[2][lane]) + u_streams[11][lane];",
                tet4_gradient,
            )
            self.assertIn(
                "const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[3][lane];",
                tet4_apply,
            )
            self.assertIn(
                "const s_t grad_h_ref8 = -(h_streams[2][lane]) + h_streams[11][lane];",
                tet4_apply,
            )

            operator = os.path.join(
                out_dir,
                "d3",
                "tet4",
                "linear_elasticity_tet4_operator.cpp",
            )
            with open(operator) as source:
                operator_source = source.read()
            affine_begin = operator_source.index(
                "linear_elasticity_tet4_apply_a_msoa_impl"
            )
            affine_end = operator_source.index(
                "linear_elasticity_tet4_apply_a_msoa("
            )
            affine_source = operator_source[affine_begin:affine_end]
            for name in ("objective", "gradient", "apply"):
                self.assertIn(
                    "linear_elasticity_d3_simplex_tet4_%s_block<" % name,
                    operator_source,
                )
            self.assertIn(
                "linear_elasticity_tet4_gradient_a_msoa_aos_unit",
                operator_source,
            )
            self.assertIn(
                "linear_elasticity_tet4_apply_a_msoa_aos_unit",
                operator_source,
            )
            fast_apply = _source_between(
                operator_source,
                "linear_elasticity_tet4_apply_a_msoa_aos_unit_impl",
                'extern "C" int linear_elasticity_tet4_apply_a_msoa_aos_unit',
            )
            self.assertIn("g_adj_aos + element * 9", fast_apply)
            self.assertIn("const s_t q0 = a0 * m5 + a1 * m1 + a2 * m2;", fast_apply)
            self.assertNotIn("bh_data", fast_apply)
            self.assertNotIn("linear_elasticity_d3_simplex_tet4_apply_block<", fast_apply)
            self.assertIn(
                "linear_elasticity_d3_simplex_tet4_apply_block<",
                affine_source,
            )
            for call in re.findall(
                r"linear_elasticity_d3_simplex_tet4_(?:objective|gradient|apply)_block<[^;]+;",
                operator_source,
                flags=re.DOTALL,
            ):
                self.assertNotIn("affine_grad_ref", call)
                self.assertNotIn("isoparametric_grad_ref", call)

            wrapper = os.path.join(
                out_dir,
                "op",
                "sfem_GeneratedLinearElasticity.cpp",
            )
            with open(wrapper) as source:
                wrapper_source = source.read()
            self.assertIn("jacobian_aos", wrapper_source)
            self.assertIn("jacobian_adjugate_AoS", wrapper_source)
            self.assertIn(
                "linear_elasticity_apply_3d_a_msoa",
                wrapper_source,
            )
            self.assertIn(
                'linear_elasticity_gradient_3d_a_msoa_aos_unit(domain.element_type, real_type, domain.block->n_elements(), mesh->n_nodes(), element_connectivity(domain), adjugate_aos, determinant, domain.parameters->require_real_value("mu"), domain.parameters->require_real_value("lmbda"), 3, x + 0',
                wrapper_source,
            )
            self.assertIn("domain.element_type", wrapper_source)

            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp-simd",
                    "-Werror",
                    "-c",
                    operator,
                    *("-I%s" % include_dir for include_dir in result.include_dirs),
                    "-o",
                    os.path.join(out_dir, "linear_elasticity_tet4.o"),
                ],
                check=True,
            )

    def test_tri3_linear_elasticity_uses_constant_p1_specialized_local_kernels(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")

        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                linear_elasticity,
                out_dir,
                elements=("TRI3",),
            )
            local = os.path.join(
                out_dir,
                "d2",
                "linear_elasticity_d2_simplex_local.hpp",
            )
            with open(local) as source:
                local_source = source.read()

            generic_apply = _source_between(
                local_source,
                "linear_elasticity_d2_simplex_apply_block",
                "linear_elasticity_d2_simplex_tri3_apply_block",
            )
            tri3_objective = _source_between(
                local_source,
                "linear_elasticity_d2_simplex_tri3_objective_block",
                "linear_elasticity_d2_simplex_gradient_block",
            )
            tri3_gradient = _source_between(
                local_source,
                "linear_elasticity_d2_simplex_tri3_gradient_block",
                "linear_elasticity_d2_simplex_apply_block",
            )
            tri3_apply = _source_between(
                local_source,
                "linear_elasticity_d2_simplex_tri3_apply_block",
            )

            self.assertIn("const s_t *const RSTR grad_ref_x", generic_apply)
            self.assertIn("for (int shape = 0; shape < NS; ++shape)", generic_apply)
            for block in (tri3_objective, tri3_gradient, tri3_apply):
                self.assertNotIn("const s_t *const RSTR grad_ref_x", block)
                self.assertNotIn("const s_t *const RSTR grad_ref_y", block)
                self.assertNotIn("for (int shape = 0; shape < NS; ++shape)", block)
                self.assertNotIn("grad_ref_x[q * NS + shape]", block)
            self.assertIn(
                "const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[2][lane];",
                tri3_objective,
            )
            self.assertIn(
                "const s_t grad_h_ref3 = -(h_streams[1][lane]) + h_streams[5][lane];",
                tri3_apply,
            )

            operator = os.path.join(
                out_dir,
                "d2",
                "tri3",
                "linear_elasticity_tri3_operator.cpp",
            )
            with open(operator) as source:
                operator_source = source.read()
            for name in ("objective", "gradient", "apply"):
                self.assertIn(
                    "linear_elasticity_d2_simplex_tri3_%s_block<" % name,
                    operator_source,
                )
            for call in re.findall(
                r"linear_elasticity_d2_simplex_tri3_(?:objective|gradient|apply)_block<[^;]+;",
                operator_source,
                flags=re.DOTALL,
            ):
                self.assertNotIn("affine_grad_ref", call)
                self.assertNotIn("isoparametric_grad_ref", call)

            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp-simd",
                    "-Werror",
                    "-c",
                    operator,
                    *("-I%s" % include_dir for include_dir in result.include_dirs),
                    "-o",
                    os.path.join(out_dir, "linear_elasticity_tri3.o"),
                ],
                check=True,
            )

    def test_compiles_tet4_laplace_operator(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("c++ compiler is not available")
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(
                laplace,
                out_dir,
                elements=("TET4",),
            )
            source = os.path.join(
                out_dir,
                "d3",
                "tet4",
                "laplace_tet4_operator.cpp",
            )
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp-simd",
                    "-Werror",
                    "-c",
                    source,
                    *("-I%s" % include_dir for include_dir in result.include_dirs),
                    "-o",
                    os.path.join(out_dir, "laplace_tet4.o"),
                ],
                check=True,
            )

    def test_rejects_elements_outside_material_contract(self):
        with tempfile.TemporaryDirectory() as out_dir:
            with self.assertRaisesRegex(ValueError, "not enabled"):
                gen.generate(
                    two_phase_flow,
                    out_dir,
                    elements=("HEX27",),
                )

    def test_boundary_measure_marks_residual_form(self):
        system = gen.EquationSystemBuilder(3)
        V = gen.FunctionSpace(gen.VectorElement("Lagrange", degree=1))
        with gen.geometric_dimension_context(3):
            u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)
            v = gen.TestFunction(V, name="u_test")
            traction = sp.Matrix([gen.material_parameter("tx"), sp.S.Zero, sp.S.Zero])
            system.add_residual("traction", -gen.inner(traction, v) * gen.ds, fields=(u,))
        built = system.build()
        forms = built.form_collection("traction", orders=(gen.FormOrder.ONE,))
        self.assertEqual(forms.measure, "ds")
        self.assertEqual(forms.blocks_for(gen.FormOrder.ONE)[0].row_field, "u")

    def test_boundary_kernel_signatures_prune_unused_inputs(self):
        tx = gen.material_parameter("tx")
        system = gen.EquationSystemBuilder(2)
        V = gen.FunctionSpace(gen.VectorElement("Lagrange", degree=1))
        with gen.geometric_dimension_context(2):
            u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)
            v = gen.TestFunction(V, name="u_test")
            traction = sp.Matrix([tx, sp.S.Zero])
            system.add_boundary_residual("traction", -gen.inner(traction, v), fields=(u,))
        material = gen.CodeGenerator(
            "boundary_pruning",
            gen.EquationSystems(system.build()),
            elements=("TRI3",),
            parameter_defaults=(("tx", 1.0), ("unused", 2.0)),
        )

        forms = material.systems.for_dim(2).form_collection("traction")
        dependencies = forms.form_metadata(gen.FormOrder.ONE).dependencies
        self.assertEqual(dependencies.parameters, (tx.value,))
        self.assertFalse(dependencies.current)
        self.assertFalse(dependencies.previous)
        self.assertFalse(dependencies.direction)

        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(material, out_dir, elements=("TRI3",))
            boundary_context = gen.UserInputStage.create(
                material,
                ("TRI3",),
                gen.DEFAULT_VECTOR_SIZE,
                None,
            ).element_contexts[0]
            boundary_signatures = gen.OPENMP_SOA_BACKEND.local_signatures(
                result.plan.emission_kernels_for_context(boundary_context)[0],
                boundary_context,
            )
            self.assertEqual(len(boundary_signatures), 1)
            self.assertEqual(boundary_signatures[0].template_parameters[0], "typename s_t")
            self.assertIn("shape", boundary_signatures[0].argument_names)
            self.assertIn("output", boundary_signatures[0].argument_names)
            boundary_mesh_signature = gen.OPENMP_SOA_BACKEND.mesh_signature(
                result.plan.emission_kernels_for_context(boundary_context)[0],
                boundary_context,
            )
            self.assertIn("nelements", boundary_mesh_signature.argument_names)
            self.assertIn("elements", boundary_mesh_signature.argument_names)
            self.assertIn("coordinates", boundary_mesh_signature.argument_names)
            self.assertIn("output", boundary_mesh_signature.argument_names)
            expression_plan = next(
                expression_plan
                for expression_plan in result.plan.units[0].expression_plans
                if expression_plan.form_order is gen.FormOrder.ONE
            )
            self.assertEqual(len(expression_plan.coefficients), 2)
            self.assertEqual(
                tuple(coefficient.row_field for coefficient in expression_plan.coefficients),
                ("u0", "u1"),
            )
            source_path = os.path.join(
                out_dir,
                "d2",
                "tri3",
                "boundary_pruning_traction_tri3_boundary_operator.cpp",
            )
            self.assertIn(source_path, result.sources)
            with open(source_path, encoding="utf-8") as input_file:
                source = input_file.read()

        self.assertIn("const s_t tx", source)
        self.assertNotIn("unused", source)
        self.assertNotIn("_old", source)
        self.assertNotIn("_direction", source)
        self.assertNotRegex(source, r"const (?:real_t|float|s_t) u[0-9]")

    def test_generates_neumann_boundary_integral_kernel(self):
        with tempfile.TemporaryDirectory() as out_dir:
            # PROTEUS_HEX27 is supported but outside the shipped set.
            result = gen.generate(
                dataclasses.replace(neumann, elements=gen.sfem_supported_element_types()),
                out_dir,
                elements=("QUAD4", "HEX8", "PROTEUS_HEX27"),
            )
            names = _relative_sources(result, out_dir)
            self.assertIn(
                os.path.join("d2", "quad4", "neumann_quad4_boundary_operator.cpp"),
                names,
            )
            self.assertIn(
                os.path.join("d2", "proteus_quad4", "neumann_proteus_quad4_boundary_operator.cpp"),
                names,
            )
            self.assertIn(
                os.path.join("d3", "hex8", "neumann_hex8_boundary_operator.cpp"),
                names,
            )
            self.assertIn(
                os.path.join("d3", "proteus_hex8", "neumann_proteus_hex8_boundary_operator.cpp"),
                names,
            )
            self.assertIn(
                os.path.join("d3", "proteus_hex27", "neumann_proteus_hex27_boundary_operator.cpp"),
                names,
            )
            with open(
                os.path.join(
                    out_dir,
                    "d2",
                    "quad4",
                    "neumann_quad4_boundary_operator.cpp",
                ),
                encoding="utf-8",
            ) as input_file:
                quad_source = input_file.read()
            with open(
                os.path.join(
                    out_dir,
                    "d2",
                    "proteus_quad4",
                    "neumann_proteus_quad4_boundary_operator.cpp",
                ),
                encoding="utf-8",
            ) as input_file:
                proteus_quad_source = input_file.read()
            with open(
                os.path.join(
                    out_dir,
                    "d3",
                    "hex8",
                    "neumann_hex8_boundary_operator.cpp",
                ),
                encoding="utf-8",
            ) as input_file:
                source = input_file.read()
            with open(
                os.path.join(
                    out_dir,
                    "d3",
                    "proteus_hex8",
                    "neumann_proteus_hex8_boundary_operator.cpp",
                ),
                encoding="utf-8",
            ) as input_file:
                proteus_hex8_source = input_file.read()
            with open(
                os.path.join(
                    out_dir,
                    "d3",
                    "proteus_hex27",
                    "neumann_proteus_hex27_boundary_operator.cpp",
                ),
                encoding="utf-8",
            ) as input_file:
                proteus_source = input_file.read()
            self.assertIn("neumann_quad4_edgeshell2_boundary_residual_ss_soa", quad_source)
            self.assertNotIn("for (int qy = 0; qy < NQ1; ++qy)", quad_source)
            self.assertIn("idx_t *proteus_elements[4] = {", quad_source)
            self.assertIn("neumann_proteus_quad4_edgeshell2_boundary_residual_ss_soa", quad_source)
            self.assertIn("#pragma omp simd", proteus_quad_source)
            self.assertIn("neumann_hex8_quadshell4_boundary_residual_soa", source)
            self.assertIn("neumann_hex8_quadshell4_boundary_residual_ss_soa", source)
            self.assertIn("neumann_proteus_hex27_proteus_quadshell9_boundary_residual_soa", proteus_source)
            self.assertIn("#pragma omp simd", source)
            self.assertIn("#pragma omp simd", proteus_source)
            self.assertIn("static const s_t *shape_1d()", source)
            self.assertIn("static const s_t *grad_1d()", source)
            self.assertIn("static const s_t *weight_1d()", source)
            self.assertIn("static const s_t *shape_1d()", proteus_source)
            self.assertIn('#include "kernel_math.hpp"', source)
            self.assertIn("for (int qy = 0; qy < NQ1; ++qy)", source)
            self.assertIn("for (int qx = 0; qx < NQ1; ++qx)", source)
            self.assertIn("const element_idx_t *const RSTR parent", source)
            self.assertIn("const int16_t *const RSTR side_idx", source)
            self.assertIn("elements[side_nodes[side * n_shape + i]][parent_element]", source)
            self.assertIn("const s_t coeff0 = -t0;", source)
            self.assertIn("const s_t coeff1 = -t1;", source)
            self.assertIn("const s_t coeff2 = -t2;", source)
            self.assertIn("return sqrt(c0 * c0 + c1 * c1 + c2 * c2);", source)
            self.assertIn(
                os.path.join("op", "sfem_GeneratedNeumann.cpp"),
                names,
            )
            self.assertIn(
                os.path.join("op", "sfem_GeneratedNeumann_manifest.json"),
                names,
            )
            self.assertIn(
                os.path.join("op", "sfem_GeneratedNeumann_registration.cpp"),
                names,
            )
            with open(
                os.path.join(out_dir, "op", "sfem_GeneratedNeumann.cpp"),
                encoding="utf-8",
            ) as input_file:
                op_source = input_file.read()
            self.assertIn("class GeneratedNeumann::Impl", op_source)
            self.assertIn('#include "sfem_NeumannConditions.hpp"', op_source)
            self.assertIn("std::vector<NeumannConditions::Condition> conditions;", op_source)
            self.assertIn("void GeneratedNeumann::add_condition", op_source)
            self.assertIn("condition.values = create_host_buffer<real_t>(MAX_PARAMETERS);", op_source)
            self.assertIn("const auto sideset = condition.sidesets.empty() ? nullptr : condition.sidesets[0];", op_source)
            self.assertIn("condition.values->data()[0]", op_source)
            self.assertIn("void GeneratedNeumann::add_sideset", op_source)
            ryaml_idx = op_source.index("#ifdef SFEM_ENABLE_RYAML")
            material_defaults_idx = op_source.index("void material_defaults")
            self.assertLess(
                material_defaults_idx,
                ryaml_idx,
                "material_defaults must be available when SFEM_ENABLE_RYAML is disabled",
            )
            self.assertIn(
                "neumann_quadshell4_boundary_residual_3d_ss_soa",
                op_source,
            )
            self.assertIn("sideset_from_yaml", op_source)
            self.assertIn("neumann_conditions", op_source)
            self.assertNotIn("boundary_conditions", op_source)
            with open(
                os.path.join(out_dir, "op", "sfem_GeneratedNeumann_c_abi.hpp"),
                encoding="utf-8",
            ) as input_file:
                c_abi = input_file.read()
            self.assertIn(
                "neumann_quadshell4_boundary_residual_3d_ss_soa",
                c_abi,
            )
            self.assertIn("const smesh::ElemType element_type", c_abi)
            with open(
                os.path.join(out_dir, "op", "sfem_GeneratedNeumann_manifest.json"),
                encoding="utf-8",
            ) as input_file:
                metadata = json.load(input_file)
            self.assertEqual(metadata["factory"]["class"], "sfem::GeneratedNeumann")
            self.assertEqual(
                metadata["registration"]["function"],
                "sfem::register_GeneratedNeumann_generated_op",
            )
            self.assertIn("d3/hex8", metadata["generated_include_paths"])
            self.assertIn(
                "neumann_quadshell4_boundary_residual_3d_ss_soa",
                {entry["name"] for entry in metadata["c_abi"]},
            )
            self.assertEqual(
                _manifest_runtime_variants(metadata, "boundary_residual"),
                {"sideset"},
            )

    def test_generates_ufl_style_coordinate_neumann_boundary_integral(self):
        system = gen.EquationSystemBuilder(2)
        V = gen.FunctionSpace(gen.VectorElement("Lagrange", degree=1))
        with gen.geometric_dimension_context(2):
            u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)
            v = gen.TestFunction(V, name="u_test")
            x = gen.SpatialCoordinate()
            traction = sp.Matrix([x[0] * x[0], x[1]])
            system.add_residual("", -gen.inner(traction, v) * gen.ds, fields=(u,))

        systems = gen.EquationSystems(system.build())
        material = gen.CodeGenerator("coordinate_neumann", systems, elements=("TRI3",))
        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(material, out_dir, elements=("TRI3",))
            source_path = os.path.join(
                out_dir,
                "d2",
                "tri3",
                "coordinate_neumann_tri3_boundary_operator.cpp",
            )
            self.assertIn(source_path, result.sources)
            with open(source_path, encoding="utf-8") as input_file:
                source = input_file.read()

        self.assertIn("x0 += s_t(points[0][node]) * phi;", source)
        self.assertIn("x1 += s_t(points[1][node]) * phi;", source)
        self.assertIn('#include "kernel_math.hpp"', source)
        self.assertIn("const s_t coeff0 = -pow_2(x0);", source)
        self.assertIn("const s_t coeff1 = -x1;", source)
        self.assertNotIn("static SFEM_INLINE T pow_2", source)
        self.assertNotIn("const s_t x0,", source)

    def test_neumann_general_polynomial_order_controls_coefficients(self):
        from ..materials.neumann_general import create_material

        material = create_material(polynomial_order=1)
        parameter_names = tuple(name for name, _ in material.parameter_defaults)
        self.assertIn("t0_100", parameter_names)
        self.assertIn("t0_010", parameter_names)
        self.assertIn("t0_001", parameter_names)
        self.assertNotIn("t0_020", parameter_names)

        with tempfile.TemporaryDirectory() as out_dir:
            result = gen.generate(material, out_dir, elements=("TRI3",))
            source_path = os.path.join(
                out_dir,
                "d2",
                "tri3",
                "neumann_general_tri3_boundary_operator.cpp",
            )
            self.assertIn(source_path, result.sources)
            with open(source_path, encoding="utf-8") as input_file:
                source = input_file.read()

        self.assertIn("const s_t coeff0 = t0 + t0_010*x1 + t0_100*x0;", source)
        self.assertNotIn("pow_2", source)
        self.assertNotIn("t0_020", source)


if __name__ == "__main__":
    unittest.main()
