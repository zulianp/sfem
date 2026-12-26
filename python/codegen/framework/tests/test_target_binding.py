"""The target is chosen above emission, not inside it.

``targets/`` (L5) defines OpenMP, AVX512, ARM SVE/SME, CUDA and HIP targets,
and ``pipeline/driver.py`` maps a ``KernelTarget`` onto a backend built with
one of them.  That decision was then discarded: three emitter modules each
defined a private ``_target()`` returning ``OpenMPTarget()``, so the residual
path printed OpenMP no matter which backend was driving it.  The backend's
target reached a language check and the energy emitter, and nothing else.

``targets/context.py`` closes that: a backend binds its target for the
duration of ``emit``, and the emitters read it.  These tests pin both halves
-- that the binding works and is properly scoped, and that it actually
reaches the generated text through the real backend.

The last test is a ratchet on what is *not* fixed.  Sixty-six OpenMP pragmas
were written as string literals in the emitters, bypassing the target
entirely; twenty-four of them, the ones with an exact accessor, are now
converted.  The rest are counted here so the number can only fall.
"""

import ast
import os
import unittest

from codegen.framework.targets import (
    AVX512Target,
    CUDATarget,
    OpenMPTarget,
    current_target,
    use_target,
)
from codegen.framework.targets.targets import ARMSVETarget, HIPTarget, MESH_BLOCK_SIZE
from codegen.framework.emitters.ast_printer import element_loop_lines, mesh_loop_lines
from codegen.framework.emitters.energy import (
    CUDAEnergySoASourceBuilder,
    OpenMPEnergySoASourceBuilder,
)


EMITTERS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "emitters"
)


def _target_constructions(tree):
    """Yield ``(call, allowed)`` for every concrete target constructed in ``tree``.

    A construction is allowed when the caller can still override it: as a
    default in a function signature, as a dataclass field default in a class
    body, or as the fallback half of ``X() if arg is None else arg``.
    """
    injectable = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for default in list(args.defaults) + [d for d in args.kw_defaults if d]:
                injectable.update(id(c) for c in ast.walk(default))
        elif isinstance(node, ast.ClassDef):
            for statement in node.body:
                if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value:
                    injectable.update(id(c) for c in ast.walk(statement.value))
        elif isinstance(node, ast.IfExp):
            injectable.update(id(c) for c in ast.walk(node))

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.endswith("Target")
        ):
            yield node, id(node) in injectable


class TargetBindingTest(unittest.TestCase):
    def test_defaults_to_openmp(self):
        """What every caller got when the emitters hardcoded it."""
        self.assertIsInstance(current_target(), OpenMPTarget)

    def test_binds_and_restores(self):
        with use_target(CUDATarget()):
            self.assertIsInstance(current_target(), CUDATarget)
        self.assertIsInstance(current_target(), OpenMPTarget)

    def test_nests(self):
        with use_target(CUDATarget()):
            with use_target(AVX512Target()):
                self.assertIsInstance(current_target(), AVX512Target)
            self.assertIsInstance(current_target(), CUDATarget)

    def test_none_leaves_the_outer_binding_alone(self):
        """A backend built without an explicit target must not clobber one."""
        with use_target(CUDATarget()):
            with use_target(None):
                self.assertIsInstance(current_target(), CUDATarget)

    def test_restores_even_when_the_block_raises(self):
        with self.assertRaises(RuntimeError):
            with use_target(CUDATarget()):
                raise RuntimeError("boom")
        self.assertIsInstance(current_target(), OpenMPTarget)


class EmittersFollowTheBindingTest(unittest.TestCase):
    """All three emitter modules read the binding rather than choosing."""

    def test_residual_emitter_follows(self):
        from codegen.framework.emitters import residual_codegen

        self.assertEqual(residual_codegen._function_qualifier(), "static SFEM_INLINE")
        self.assertEqual(residual_codegen._vectorize_pragma(), "#pragma omp simd")
        with use_target(CUDATarget()):
            self.assertEqual(
                residual_codegen._function_qualifier(),
                "__host__ __device__ __forceinline__",
            )
            self.assertIsNone(residual_codegen._vectorize_pragma())

    def test_boundary_emitter_follows(self):
        from codegen.framework.emitters import boundary_codegen

        with use_target(CUDATarget()):
            self.assertEqual(
                boundary_codegen._function_qualifier(),
                "__host__ __device__ __forceinline__",
            )

    def test_tensor_product_geometry_follows(self):
        from codegen.framework.emitters import tensor_product_geometry

        self.assertEqual(tensor_product_geometry._target_work_item_index(), "lane")
        with use_target(CUDATarget()):
            self.assertEqual(tensor_product_geometry._target_work_item_index(), "0")

    def test_no_emitter_chooses_a_target(self):
        """The defect itself, stated precisely.

        Naming a concrete target is not automatically wrong: a dataclass field
        default and a ``target=None`` parameter fallback both leave the choice
        with the caller, and that is the pattern the residual path is moving
        toward -- ``emitters/energy.py`` and ``emitters/kernel_codegen.py``
        already use it.  What is wrong is constructing one where no caller can
        override it, which is a target decision made at L6.  This test allows
        the first and rejects the second.
        """
        offenders = []
        for name in sorted(os.listdir(EMITTERS)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(EMITTERS, name)
            with open(path, encoding="utf-8") as handle:
                tree = ast.parse(handle.read(), filename=path)
            for node, allowed in _target_constructions(tree):
                if not allowed:
                    offenders.append(
                        "%s:%d %s()" % (name, node.lineno, node.func.id)
                    )
        self.assertEqual(
            offenders,
            [],
            "an emitter constructs a target no caller can override; read the "
            "binding with current_target() instead",
        )


class BackendBindsItsTargetTest(unittest.TestCase):
    """The half that matters: does the binding reach the generated text?"""

    def test_backend_target_reaches_the_residual_emitters(self):
        from sfem import gen
        from codegen.framework.backends.openmp import OpenMPSoABackend
        from codegen.framework.materials.laplace import material

        class ProbeTarget(OpenMPTarget):
            """Distinguishable only by its vectorize pragma."""

            def vectorize_pragma(self):
                return "#pragma probe simd"

        def build():
            user_input = gen.UserInputStage.create(material, ("TET4",), 8, None)
            form_evaluation = gen._evaluate_forms(user_input)
            plan = gen.SpecializedFormManipulationStage(
                user_input, form_evaluation
            ).run()
            return gen.CodeGenerationStage(user_input, plan).run()

        baseline = build()
        saved = gen.BACKENDS_BY_TARGET[gen.KernelTarget.OPENMP]
        gen.BACKENDS_BY_TARGET[gen.KernelTarget.OPENMP] = OpenMPSoABackend(
            target=ProbeTarget()
        )
        try:
            probed = build()
        finally:
            gen.BACKENDS_BY_TARGET[gen.KernelTarget.OPENMP] = saved

        baseline_text = "\n".join(baseline.values())
        probed_text = "\n".join(probed.values())
        self.assertEqual(baseline_text.count("#pragma probe simd"), 0)
        self.assertGreater(
            probed_text.count("#pragma probe simd"),
            0,
            "the backend's target never reached the emitters",
        )
        self.assertLess(
            probed_text.count("#pragma omp simd"),
            baseline_text.count("#pragma omp simd"),
            "the probe target replaced no OpenMP pragma",
        )


class HardcodedPragmaRatchetTest(unittest.TestCase):
    """What still bypasses the target.  Shrink-only.

    A literal pragma in an emitter is a target decision made at L6 by writing
    it down.  ``residual_codegen`` had 41 and now has 17: the twenty-four with
    an exact accessor were converted.  ``energy_codegen`` had 25 and now has
    14, its eleven leaf pragmas moved onto the ``source_builder`` it already
    receives.

    The fourteen that remain are not oversights, and three separate reasons
    keep them:

    ``#pragma omp parallel`` (4) and ``#pragma omp for schedule(static)`` (3)
    come in pairs that open a parallel region with its own brace and put a
    work-sharing construct inside it.  They are *structure*, not spelling.
    An accessor returning nothing for CUDA would leave a bare block around a
    serial loop -- code that compiles and is quietly wrong -- which hides the
    portability gap instead of closing it.  Restructuring is the real fix.

    Four ``#pragma omp atomic update`` sit in the ``_sfem_soa_hessian_scatter_*``
    helpers for CRS, DIA and COO.  These were recorded as blocked on threading
    a ``source_builder`` through seven functions; the target binding removed
    that blocker, since a helper reads ``current_target()`` directly.  Three
    are already gone -- ``block_diag_sym``, ``patch`` and ``bsr`` are built
    from IR nodes and take their atomic from the target through
    ``ScatterNode(atomic=True)``.

    The three that remain are the non-BSR formats, which are not the target
    for vector problems, so they are left as strings rather than migrated for
    parity's sake.

    One ``#pragma omp parallel`` is in ``_sfem_packed_thread_scratch_header_source``,
    which preallocates thread-local scratch.  That is OpenMP-specific
    infrastructure rather than a pragma spelling, and porting it is a design
    question about what per-thread scratch means on a GPU.
    """

    #: file -> literal pragmas remaining.  Lower these; never raise them.
    #: 15 -> 9 in the residual emitter when the three Laplacian special cases
    #: went: each carried its own `#pragma omp parallel` and `#pragma omp for`,
    #: written out rather than asked of the target, because each was a
    #: hand-shaped kernel rather than something the emitters build.  Removing a
    #: path that bypassed the target binding is the cheapest way to improve this
    #: budget, and the least informative -- the six that left were never going
    #: to be ported, they were going to be deleted.
    #: 9 -> 8 in the residual emitter when the mesh-kernel lowering moved onto
    #: `TargetPlatform`.  The one that left was the element loop the matrix
    #: assembly opens; the remaining eight are the pack loop, the ghost-reduce
    #: loop, the parallel-region pairs and the three non-BSR matrix scatters
    #: described above.
    BUDGET = {
        "residual_codegen.py": 3,
        "energy_codegen.py": 7,
    }

    def _literal_pragmas(self, name):
        path = os.path.join(EMITTERS, name)
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
        return sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("#pragma omp")
        )

    def test_literal_pragma_budget_only_shrinks(self):
        for name, budget in sorted(self.BUDGET.items()):
            with self.subTest(module=name):
                found = self._literal_pragmas(name)
                self.assertLessEqual(
                    found,
                    budget,
                    "%s gained a hardcoded pragma; route it through the target"
                    % name,
                )
                self.assertEqual(
                    found,
                    budget,
                    "%s now has %d literal pragmas, budget says %d -- lower the "
                    "budget to lock the improvement in" % (name, found, budget),
                )

    def test_no_other_emitter_hardcodes_pragmas(self):
        for name in sorted(os.listdir(EMITTERS)):
            if not name.endswith(".py") or name in self.BUDGET:
                continue
            with self.subTest(module=name):
                self.assertEqual(
                    self._literal_pragmas(name),
                    0,
                    "%s hardcodes a pragma; route it through the target" % name,
                )


class MeshLoweringAccessorTest(unittest.TestCase):
    """What each target answers for the pass over the mesh, spelled out.

    Beside `WorkItemAccessorTest`, which does the same for the scope *inside*
    one block.  These five answers are what an emitter used to write by hand,
    and writing them by hand is how a `__global__` kernel came to contain
    `#pragma omp parallel for` (which vanishes, leaving a serial walk of every
    element) and `return SFEM_SUCCESS;` (which does not compile, and is the
    only reason the first case was ever noticed).

    The loops come back as IR and `emitters/ast_printer` spells them, because
    `targets` is index 4 and `ir` is index 3: a target may build a node and may
    not spell one.
    """

    def test_openmp_walks_the_mesh_in_blocks_on_the_host(self):
        target = OpenMPTarget()
        loop, extent = mesh_loop_lines(target)
        self.assertEqual(loop, "  for (ptrdiff_t evb = 0; evb < nelements; evb += VS) {")
        self.assertEqual(
            extent, "    const int ne = (int)MIN((ptrdiff_t)VS, nelements - evb);"
        )
        self.assertEqual(target.mesh_function_line("k"), "static SFEM_INLINE int k(")
        self.assertEqual(target.success_return_lines(), ("  return SFEM_SUCCESS;",))
        self.assertEqual(
            target.mesh_launch_lines("k", "double, geom_t", ("a", "b")),
            ("  return sfem::codegen::k<double, geom_t>(a, b);",),
        )

    def test_a_team_body_walks_its_callers_element_range(self):
        # The `_team` twin of a kernel walking the mesh is given the elements to walk; the
        # plain name passes the whole mesh (`runtime_typed_entry_point_lines`).
        from codegen.framework.plans.conventions import with_team_element_range

        target = OpenMPTarget().running_in_a_team()
        loop, extent = mesh_loop_lines(target)
        self.assertEqual(loop, "  for (ptrdiff_t evb = element_begin; evb < element_end; evb += VS) {")
        self.assertEqual(
            extent, "    const int ne = (int)MIN((ptrdiff_t)VS, element_end - evb);"
        )
        params = ["const ptrdiff_t nelements", "const ptrdiff_t nnodes"]
        self.assertEqual(
            with_team_element_range(params, target),
            [
                "const ptrdiff_t nelements",
                "const ptrdiff_t element_begin",
                "const ptrdiff_t element_end",
                "const ptrdiff_t nnodes",
            ],
        )
        # A kernel walking packs, and every kernel outside a team, keeps its parameters.
        packed = ["const ptrdiff_t n_packs", "const ptrdiff_t nelements"]
        self.assertEqual(with_team_element_range(packed, target), packed)
        self.assertEqual(with_team_element_range(params, OpenMPTarget()), params)
        # A target without regions has no twin: its team body walks the mesh.
        cuda = CUDATarget().running_in_a_team()
        self.assertEqual(with_team_element_range(params, cuda), params)

    def test_cuda_walks_the_mesh_with_a_grid_of_threads(self):
        target = CUDATarget()
        (loop,) = mesh_loop_lines(target)
        self.assertIn("blockIdx.x * blockDim.x + threadIdx.x", loop)
        self.assertIn("evb += (ptrdiff_t)blockDim.x * gridDim.x", loop)
        # and no count beside the loop: one element per thread, so there is no
        # block to count and every kernel this pass calls takes no count.
        self.assertEqual(len(mesh_loop_lines(target)), 1)
        # the bound HIP allocates registers for is the block the launch asks for
        self.assertEqual(
            target.mesh_function_line("k"),
            "__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(%d) k(" % MESH_BLOCK_SIZE,
        )
        # a `__global__` kernel returns void, so there is no status to give
        self.assertEqual(target.success_return_lines(), ())
        launch = target.mesh_launch_lines("k", "double", ("a",))
        # a mesh without elements launches nothing: CUDA refuses a grid of no blocks
        self.assertEqual(launch[0], "  if (nelements <= 0) return SFEM_SUCCESS;")
        self.assertIn("  const int block_size = %d;" % MESH_BLOCK_SIZE, launch)
        # the stream the caller handed the entry point, not the default one:
        # every `cu_` entry point in SFEM takes a stream and its Op holds one
        self.assertIn("<<<grid_size, block_size, 0, (cudaStream_t)stream>>>", launch[-2])
        # The launch's own status, not an unconditional success.  A device
        # launch reports failure through `cudaGetLastError`, and returning
        # `SFEM_SUCCESS` without asking turns a refused kernel into a call that
        # claims to have computed something -- after which the sticky error
        # makes every later CUDA call in the process return garbage, far from
        # the kernel that caused it.
        self.assertEqual(launch[-1], '  return sfem::codegen::launch_status("k");')

    def test_the_device_abi_is_named_the_way_sfem_names_its_own(self):
        """`cu_` and a trailing stream, which is not decoration.

        SFEM's hand-written device kernels are `cu_laplacian_apply`,
        `cu_laplacian_crs`, `cu_linear_elasticity_apply`, and that prefix is
        what lets a host and a device implementation of one operator sit in one
        library.  A generated device tree that reused the host names could not
        be linked beside the host tree at all.
        """
        self.assertEqual(OpenMPTarget().entry_point_name("laplace_gradient"), "laplace_gradient")
        self.assertEqual(CUDATarget().entry_point_name("laplace_gradient"), "cu_laplace_gradient")
        self.assertEqual(OpenMPTarget().entry_point_suffix_parameters(), ())
        self.assertEqual(CUDATarget().entry_point_suffix_parameters(), ("void *const stream",))

    def test_a_device_op_reads_device_buffers(self):
        """Where a generated `Op` finds its connectivity and its geometry."""
        self.assertEqual(
            OpenMPTarget().element_connectivity_accessor(), "domain.block->elements()->data()"
        )
        # the cast is the point: `device_elements_SoA()` hands back
        # `idx_t *const *` and the C ABI takes `idx_t **`, and the const is the
        # buffer's rather than the kernel's
        self.assertEqual(
            CUDATarget().element_connectivity_accessor(),
            "const_cast<idx_t **>(domain.block->device_elements_SoA()->data())",
        )
        self.assertEqual(OpenMPTarget().geometry_memory_space(), "smesh::MEMORY_SPACE_HOST")
        self.assertEqual(CUDATarget().geometry_memory_space(), "smesh::MEMORY_SPACE_DEVICE")

    def test_the_scalar_pass_follows_the_same_split(self):
        openmp = element_loop_lines(OpenMPTarget())
        self.assertEqual(openmp[0], "#pragma omp parallel for schedule(static)")
        self.assertEqual(
            openmp[1], "  for (ptrdiff_t element = 0; element < nelements; ++element) {"
        )
        cuda = element_loop_lines(CUDATarget())
        # no pragma to drop, and the loop itself is the grid stride
        self.assertEqual(len(cuda), 1)
        self.assertIn("blockIdx.x * blockDim.x + threadIdx.x", cuda[0])

    def test_the_scatter_is_one_decision_not_two(self):
        # a target without an atomic pragma does not want the pragma dropped
        # and the `+=` kept; it wants `atomicAdd`
        self.assertEqual(
            OpenMPTarget().scatter_add_lines("out[i]", "e", "    "),
            ("    #pragma omp atomic update", "    out[i] += e;"),
        )
        self.assertEqual(
            CUDATarget().scatter_add_lines("out[i]", "e", "    "),
            ("    atomicAdd(&(out[i]), e);",),
        )

    def test_the_energy_source_builders_forward_rather_than_repeat(self):
        """The builders answer exactly what their target does.

        They each held their own copy of these five before, which is how the
        constant-P1 simplex paths came to have a third spelling written inline
        in `energy_codegen`.
        """
        for builder, target in (
            (OpenMPEnergySoASourceBuilder(), OpenMPTarget()),
            (CUDAEnergySoASourceBuilder(), CUDATarget()),
        ):
            with self.subTest(target=target.name):
                self.assertEqual(builder.mesh_loop_lines(), mesh_loop_lines(target))
                self.assertEqual(builder.element_loop_lines(), element_loop_lines(target))
                self.assertEqual(
                    builder.mesh_function_line("k"), target.mesh_function_line("k")
                )
                self.assertEqual(
                    builder.success_return_lines(), target.success_return_lines()
                )
                self.assertEqual(
                    builder.wrapper_call_lines("k", "double", ", geom_t", ("a",)),
                    target.mesh_launch_lines("k", "double, geom_t", ("a",)),
                )


class WorkItemAccessorTest(unittest.TestCase):
    """What each target answers for the work item, spelled out.

    Worth pinning explicitly rather than inferring from generated output,
    because the generated tree is OpenMP only: every SIMT answer below is
    otherwise never evaluated by anything, and would first be exercised by
    whoever eventually runs a CUDA build of the residual or inexact families.
    """

    def test_cpu_answers_are_the_literals_the_emitters_write_today(self):
        for target in (OpenMPTarget(), AVX512Target()):
            with self.subTest(target=target.name):
                self.assertEqual(target.work_item_index(), "lane")
                self.assertEqual(target.work_item_subscript(), "[lane]")
                self.assertEqual(target.work_item_offset("q", "VS"), "q * VS + lane")
                self.assertEqual(
                    target.work_item_offset("q", "geometry_stride"),
                    "q * geometry_stride + lane",
                )
                self.assertEqual(target.element_index(), "evb + lane")
                self.assertEqual(target.work_item_name("adj", 0), "adj_lane0")
                self.assertEqual(
                    target.work_item_prologue_lines("  "),
                    ("  const int lane = 0;",),
                )

    def test_sve_carries_its_index_type_into_the_prologue(self):
        """The one policy field that differs on a shipping CPU target."""
        self.assertEqual(
            ARMSVETarget().work_item_prologue_lines(),
            ("const ptrdiff_t lane = 0;",),
        )

    def test_simt_answers_drop_the_work_item_rather_than_name_it(self):
        for target in (CUDATarget(), HIPTarget()):
            with self.subTest(target=target.name):
                self.assertEqual(target.work_item_index(), "0")
                # A staged buffer has no slot per work item here, because the
                # work item *is* the element -- so there is no subscript to
                # write.  `[0]` would be the lane dimension surviving under
                # another name, and the buffer it indexes is a scalar.
                self.assertEqual(target.work_item_subscript(), "")
                self.assertEqual(target.work_item_extent(), "")
                self.assertEqual(target.staged_buffer_address("bdet0"), "&bdet0")
                # The stride survives; only the `+ lane` term goes.  Four of the
                # seven offset sites stride by `geometry_stride`, a runtime mesh
                # parameter, so dropping the stride would be wrong arithmetic.
                self.assertEqual(
                    target.work_item_offset("q", "geometry_stride"),
                    "q * geometry_stride",
                )
                # The block offset is the other case: its stride *is* the width,
                # and with no width there is no block to stride over either.
                self.assertEqual(target.work_item_block_offset("q"), "q")
                self.assertEqual(target.work_item_block_offset_at(3, "scatter"), "3")
                self.assertEqual(target.element_index(), "evb")
                self.assertEqual(target.work_item_prologue_lines("  "), ())

    def test_the_scope_is_a_loop_on_a_lane_target_and_a_block_on_a_thread_one(self):
        from codegen.framework.ir.kernel_ast import BlockNode, LoopKind, LoopNode

        cpu = OpenMPTarget().work_item_scope_node(())
        self.assertIsInstance(cpu, LoopNode)
        self.assertIs(cpu.loop_kind, LoopKind.SIMD)
        self.assertEqual(cpu.iterator.symbol.name, "lane")
        self.assertEqual(cpu.iterator.index_type.name, "int")
        self.assertTrue(cpu.vectorized)

        self.assertIsInstance(CUDATarget().work_item_scope_node(()), BlockNode)

    def test_the_serial_scope_is_never_vectorized(self):
        """A scatter two work items can collide in must not get a simd pragma.

        The packed scatters are serial on purpose -- two lanes of one block can
        land on the same node -- so this is the one accessor where getting it
        wrong produces a data race rather than a diff, and `check-tree` would
        pass while the answer became nondeterministic.
        """
        from codegen.framework.ir.kernel_ast import BlockNode, LoopNode

        for target in (OpenMPTarget(), AVX512Target(), ARMSVETarget()):
            with self.subTest(target=target.name):
                node = target.serial_work_item_scope_node(())
                self.assertIsInstance(node, LoopNode)
                self.assertFalse(node.vectorized)
                self.assertTrue(target.work_item_scope_node(()).vectorized)
        self.assertIsInstance(CUDATarget().serial_work_item_scope_node(()), BlockNode)


class InexactFamilyUnderACudaTargetTest(unittest.TestCase):
    """The stored-tangent family under a CUDA target.

    The family's generated half is per-element headers -- the material at one
    point, the element's stages and tables, the contraction -- and its stores
    and traversals are library code (`src/frontend/ops/inexact/`, and `cuda/`
    for the device).  Under CUDA the same emitters print the device twins: the
    work item is the element, so nothing spells a lane, and a source per unit
    instantiates the library's device stores for it.
    """

    @staticmethod
    def _emit(target):
        import dataclasses

        from sfem import gen
        from codegen.framework.emitters.inexact_codegen import inexact_unit_files
        from codegen.framework.materials.linear_elasticity import material

        unit_material = dataclasses.replace(material, inexact_apply=True)
        user_input = gen.UserInputStage.create(unit_material, ("TET4",), 8, None)
        form_evaluation = gen._evaluate_forms(user_input)
        plan = gen.SpecializedFormManipulationStage(user_input, form_evaluation).run()
        context = user_input.element_contexts[0]
        unit = list(plan.emission_kernels_for_context(context))[0]
        with use_target(target):
            return dict(inexact_unit_files(unit_material, unit, context)), unit_material, unit, context

    def test_the_cuda_backend_publishes_the_device_twins(self):
        from codegen.framework.backends.cuda import CUDASoABackend

        _emitted, material, unit, context = self._emit(OpenMPTarget())
        files = CUDASoABackend(CUDATarget()).emit_inexact(material, unit, context)
        paths = sorted(generated.path for generated in files)
        self.assertEqual(
            [p.rsplit(".", 1)[-1] for p in paths], ["cuh", "cu", "cuh", "cuh"],
            "the unit, its store source, and the shared contraction and element: %s" % paths,
        )
        for generated in files:
            self.assertNotIn("lane", generated.source, generated.path)
            self.assertNotIn("SFEM_INLINE", generated.source, generated.path)
        store = [g for g in files if g.path.endswith("_store.cu")]
        self.assertEqual(len(store), 1)
        self.assertIn("inexact::cuda::create_store<", store[0].source)

    def test_the_cpu_emission_spells_lanes(self):
        emitted, _material, _unit, _context = self._emit(OpenMPTarget())
        self.assertTrue(any("lane" in source for source in emitted.values()))


class WorkItemLoweringRatchetTest(unittest.TestCase):
    """How much of the emitted text still spells the work item by hand.

    The conversion this counts cannot be measured by `codegen_snapshot
    check-tree`.  The shipped tree is generated for OpenMP only, and OpenMP's
    answer for the work item *is* the literal the emitters write today, so a
    correct conversion moves no byte and byte-identity stays true by
    construction at every step.  That makes it the right regression gate -- it
    is byte-exact over 387 files and catches the dropped space in a `%s` splice
    that is the realistic failure mode -- and no kind of progress gate.

    So generate twice: once normally, once against a target identical to OpenMP
    but for the name it gives the work item.  A site that asks the target
    follows the rename; a site that writes `lane` does not.  What survives is
    exactly the text that would still say `lane` on a GPU, which is what
    `backends/cuda.py` rejects and what keeps four of five targets from
    shipping.

    Unlike a literal count over the Python sources this cannot be gamed by
    tidying, and it is also where the work really is:
    `inexact_apply_codegen.py` held 19 of the 124 literal `lane` strings in the
    emitters and produced 398 of the tokens, because its literals sit inside
    loops over nodes and components.

    **Two materials, because one was not enough.**  This started measuring
    linear elasticity alone, which reaches the energy and inexact emitters and
    never touches `residual_codegen.py` -- so it reported the defect as 470
    tokens when the residual path alone carries 1195 more.  A single-material
    counter is the same mistake as a single-size benchmark: it is not wrong, it
    is narrow, and it made the largest surface invisible.  TRI3 keeps the
    residual material cheap; TET4 is the smallest element that exercises the
    inexact, energy and operator paths at once.
    """

    #: material -> element -> generated file -> tokens that ignore the target.
    #: Only ever down, and it is down to nothing.
    #:
    #: 1665 -> 0 over four commits.  linear_elasticity 470 -> 72 when
    #: `inexact_apply_codegen.py` converted, 72 -> 0 when `energy_codegen.py`
    #: did; two_phase_flow 1195 -> 0 when `residual_codegen.py` did.  The empty
    #: entries are kept rather than deleted: an empty budget with the file set
    #: asserted is what says these materials are converted, and it fails the
    #: moment a hand-spelled work item comes back.
    #:
    #: What is *not* claimed: two materials on two elements is not the whole
    #: tree.  It is the pair that reaches all three emitters, which is a
    #: different thing from exhaustive, and adding a material here is cheap if
    #: one is ever suspected.
    BUDGET = {
        ("linear_elasticity", "TET4"): {},
        ("two_phase_flow", "TRI3"): {},
    }

    def _probe(self, material_name, element):
        import dataclasses
        import importlib

        from sfem import gen
        from codegen.framework.backends.openmp import OpenMPSoABackend

        class LaneProbe(OpenMPTarget):
            """OpenMP in every respect but the name it gives the work item."""

            def loop_lowering_policy(self):
                policy = super().loop_lowering_policy()
                return dataclasses.replace(policy, lane_index="wi")

        module = importlib.import_module(
            "codegen.framework.materials.%s" % material_name
        )
        material = module.material
        if material_name == "linear_elasticity":
            material = dataclasses.replace(material, inexact_apply=True)

        saved = gen.BACKENDS_BY_TARGET[gen.KernelTarget.OPENMP]
        gen.BACKENDS_BY_TARGET[gen.KernelTarget.OPENMP] = OpenMPSoABackend(
            target=LaneProbe()
        )
        try:
            user_input = gen.UserInputStage.create(material, (element,), 8, None)
            form_evaluation = gen._evaluate_forms(user_input)
            plan = gen.SpecializedFormManipulationStage(user_input, form_evaluation).run()
            return gen.CodeGenerationStage(user_input, plan).run()
        finally:
            gen.BACKENDS_BY_TARGET[gen.KernelTarget.OPENMP] = saved

    def test_work_item_budget_only_shrinks(self):
        import re

        word = re.compile(r"\blane\b")
        for (material, element), budget in sorted(self.BUDGET.items()):
            probed = self._probe(material, element)
            found = {}
            for path, source in probed.items():
                count = len(word.findall(source))
                if count:
                    found[os.path.basename(path)] = count

            with self.subTest(material=material, element=element):
                self.assertEqual(
                    sorted(found),
                    sorted(budget),
                    "the set of files with hand-spelled work items changed for "
                    "%s; update the budget and say which file moved" % material,
                )
                for name in sorted(budget):
                    self.assertLessEqual(
                        found[name],
                        budget[name],
                        "%s gained %d work-item tokens that ignore the target; "
                        "ask the target for the index instead of writing `lane`"
                        % (name, found[name] - budget[name]),
                    )
                    self.assertEqual(
                        found[name],
                        budget[name],
                        "%s is down to %d hand-spelled work items and the budget "
                        "still says %d -- lower it to lock the improvement in"
                        % (name, found[name], budget[name]),
                    )

    def test_the_probe_would_notice_a_conversion(self):
        """The counter is only meaningful if the rename reaches anything at all.

        Most of the tree already follows the target.  Pinning that the probe has
        an effect is what stops the budget above from passing because the target
        binding broke rather than because the emitters improved.
        """
        import re

        probed = self._probe("linear_elasticity", "TET4")
        renamed = sum(len(re.findall(r"\bwi\b", source)) for source in probed.values())
        self.assertGreater(
            renamed,
            1000,
            "renaming the work item changed almost nothing -- the target "
            "binding is broken, not the emitters",
        )


if __name__ == "__main__":
    unittest.main()
