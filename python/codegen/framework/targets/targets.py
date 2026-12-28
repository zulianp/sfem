from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from enum import Enum

from codegen.framework.plans.conventions import TEAM_ELEMENT_RANGE_ARGUMENTS
from codegen.framework.ir.kernel_ast import (
    BlockNode,
    BufferDeclNode,
    LoopHeaderNode,
    LoopKind,
    LoopNode,
    add_assign_increment,
    expr_ref,
    iteration_range,
    iterator,
    pre_increment,
)


class TargetLanguage(Enum):
    CPP = "c++"
    CUDA = "cuda"
    HIP = "hip"


class ExecutionModel(Enum):
    VECTOR_LANES = "vector_lanes"
    VECTOR_LENGTH_AGNOSTIC = "vector_length_agnostic"
    SIMT_THREADS = "simt_threads"


class MatrixUnitKind(Enum):
    NONE = "none"
    ARM_SME = "arm_sme"
    CUDA_TENSOR_CORES = "cuda_tensor_cores"
    HIP_MATRIX_CORES = "hip_matrix_cores"


@dataclass(frozen=True)
class KernelVariantPolicy:
    mesh_layouts: tuple = ("standard",)
    thread_variants: tuple = ()
    warp_variants: tuple = ()
    packed_mesh_passes: tuple = ()

    @property
    def supports_packed_mesh(self):
        return "packed" in self.mesh_layouts


@dataclass(frozen=True)
class LoopLoweringPolicy:
    execution_model: ExecutionModel = ExecutionModel.VECTOR_LANES
    emits_lane_loop: bool = True
    maps_lane_to_thread: bool = False
    vectorize_lane_loop: bool = False
    parallel_element_loop: bool = False
    supports_shared_memory: bool = False
    lane_index: str = "lane"
    lane_index_type: str = "int"
    vector_size_symbol: str = "VS"
    thread_index: str = "threadIdx.x"
    block_index: str = "blockIdx.x"
    block_dim: str = "blockDim.x"
    grid_dim: str = "gridDim.x"
    vector_isa: str = ""
    vector_length_aware: bool = False
    preferred_vector_bits: int = 0
    matrix_unit: MatrixUnitKind = MatrixUnitKind.NONE


#: What a work item holds, as the two answers every consumer of the width is
#: already keyed on.  `False` is not a second kind of target: it is this target
#: with the block taken away, which is what an element-matrix kernel runs on.
_WORK_ITEM_WIDTH = {True: "VS", False: None}


@dataclass(frozen=True)
class TargetPlatform:
    name: str
    language: TargetLanguage
    default_alignment: int = 64
    #: Whether a work item of this target holds a block of elements.
    #:
    #: True for a CPU target, where a work item is one lane of `VS`.  False for a
    #: device thread -- and false for any kernel that holds a single element
    #: whatever it runs on, which is what `holding_one_element` returns.  Every
    #: answer that depends on having a width already reads
    #: `kernel_vector_width`, so turning this off is the whole of it: no width
    #: constant, no `[VS]` extent, no work-item loop, no slot to index and the
    #: scalar rendering of the shared micro-kernels.
    work_item_holds_a_block: bool = True
    #: Whether the kernel body being emitted runs on the threads of a parallel
    #: region its caller opened (a solver's region, sfem_TeamOperator.hpp) rather
    #: than opening one.  Its loops are then shared out by worksharing constructs
    #: that bind to that region -- `omp for` without `parallel` -- and a block
    #: that would open a region is one every thread runs.  The kernel's entry
    #: point opens the region itself (`team_region_pragma`) for a caller outside
    #: one, and its `_team` twin is the call from inside.
    team_body: bool = False

    def running_in_a_team(self):
        """This target for a body that runs on its caller's region (`team_body`)."""
        return dataclass_replace(self, team_body=True)

    def walks_an_element_range(self):
        """Whether the mesh pass being emitted walks its caller's element range.

        A team body does, on a target with regions: its `_team` twin takes
        [`element_begin`, `element_end`) (TEAM_ELEMENT_RANGE_PARAMETERS) and the
        plain entry point passes the whole mesh, so that a distributed operator
        applies the elements away from its interface while the halo is in flight
        and the others after (sfem_ElementScope.hpp).  The elements stay
        indexed by their number in the block: the range moves no array.
        """
        return self.team_body and self.team_region_pragma() is not None

    def mesh_element_bounds(self):
        """The first element of the mesh pass, and the end of it."""
        if self.walks_an_element_range():
            return TEAM_ELEMENT_RANGE_ARGUMENTS
        return ("0", "nelements")

    def holding_one_element(self):
        """This target with the block taken away.

        An element-matrix kernel holds one element on every target: `plans` says
        assembly has one element in hand, and the scatter that reads the matrix
        has no lane index to give it.  Emitting it under this target is what
        stops it declaring `VS = 1`, sizing its tiles `[1]` and opening a lane
        loop that runs once -- all of which is the width surviving at one, which
        is the thing it does not have.
        """
        return dataclass_replace(self, work_item_holds_a_block=False)

    @property
    def generated_language(self):
        return self.language.value

    def includes(self):
        return ()

    def function_qualifier(self):
        return "static inline"

    def inline_qualifier(self):
        return "inline"

    def lane_function_qualifier(self):
        """The qualifier of a function a loop over a block's lanes calls: a loop with a call in it
        is not vectorized, and gcc leaves a tangent of 1300 operations out of line when it may."""
        return self.inline_qualifier()

    def library_local_type_prefix(self):
        """What a header-only type's declaration starts with so that its members bind
        inside the library that compiles them, or nothing."""
        return ""

    def inline_definition_lines(self, inline_definition="inline"):
        return ()

    def restrict_qualifier(self):
        return ""

    def restrict_definition(self):
        """What `SFEM_RESTRICT` expands to in a generated header.

        Empty on a host target, which is the CPU tree's own choice; a device
        target spells the real qualifier.  Distinct from
        `restrict_qualifier`, which is the *name* a generated declaration uses.
        """
        return ""

    def parallel_for_pragma(self, schedule=None, reduction=None):
        return None

    def parallel_region_pragma(self):
        """The pragma opening a parallel region, or `None`.

        Distinct from `parallel_for_pragma` because a kernel that stages through
        thread-private scratch has to open the region *before* the loop, allocate
        into it, and only then share the iterations out -- which is one pragma too
        few for the combined form.  A target without one emits neither and runs
        the loop serially, which is correct if slow.
        """
        return None

    def worksharing_for_pragma(self, schedule=None, reductions=()):
        """The pragma sharing a loop's iterations inside an open region."""
        return None

    def single_pragma(self):
        """The pragma that has one thread of an open region run the statement below it."""
        return None

    def team_barrier_pragma(self):
        """What ends a team body that split its elements itself: its threads added to nodes
        without atomics, which whatever comes next may take for its own.  None where the end of
        a region does it."""
        return None

    def team_region_pragma(self):
        """The pragma a team kernel's entry point opens its region with, or `None`.

        Not `parallel_region_pragma`: that one answers for the body being
        emitted, which in a team body opens none.
        """
        return None

    def atomic_write_pragma(self):
        return None

    def vectorize_pragma(self):
        return None

    def atomic_update_pragma(self):
        return None

    def alignment_assumption(self, pointer, alignment=None):
        return str(pointer)

    def math_header(self):
        return "kernel_math.hpp"

    def math_helper_name(self, function, exponent=None):
        function = str(function)
        if function == "pow" and exponent is not None:
            return _pow_helper_name(exponent)
        return function

    def diagnostics_header(self):
        return "kernel_diagnostics.hpp"

    def diagnostic_print_function(self):
        return "sfem::codegen::KernelDiagnostics_print_rate"

    def kernel_launch_style(self):
        return "host_function"

    def wrapper_style(self):
        return "c_abi"

    def loop_lowering_policy(self):
        return LoopLoweringPolicy()

    def work_item_index(self):
        policy = self.loop_lowering_policy()
        return policy.lane_index if policy.emits_lane_loop else "0"

    def work_item_name(self, name, component):
        return "%s_%s%d" % (str(name), self.work_item_index(), int(component))

    def work_item_scope_node(self, body=()):
        """One work-item scope: a lane loop, or a bare block where it is a thread.

        The decision -- loop or block, which index, which type, vectorized or
        not -- belongs to the target and is made once, here.  It comes back as a
        node rather than as text because `emitters/ast_printer.py` owns the
        spelling; `targets` may import `ir` (index 4 over index 3) and may not
        import `emitters`, which is exactly the split this returns.

        Lifted out of `residual_codegen._work_item_loop_node`, which was the
        only one of six re-spellings that was both policy-driven and IR-shaped.
        The other five differed from it by return type, not by decision.
        """
        policy = self.loop_lowering_policy()
        if not policy.emits_lane_loop:
            return BlockNode(body=tuple(body))
        index = iterator(policy.lane_index, policy.lane_index_type)
        pragma = self.vectorize_pragma() if policy.vectorize_lane_loop else None
        return LoopNode(
            LoopKind.SIMD,
            index,
            iteration_range(0, expr_ref("ne", "tile_extent")),
            pre_increment(index),
            body=tuple(body),
            vectorized=bool(pragma),
        )

    def serial_work_item_scope_node(self, body=()):
        """The same scope, never vectorized.

        A scatter that two work items can land on the same node in is serial on
        purpose -- the packed scatters say so in their own docstrings.  Routing
        one through `work_item_scope_node` on a target whose policy vectorizes
        would add a `#pragma omp simd` that is not there today: a data race, and
        a quiet one, since the answer only changes when two lanes collide.
        """
        node = self.work_item_scope_node(body)
        if isinstance(node, LoopNode):
            return dataclass_replace(node, vectorized=False)
        return node

    def work_item_prologue_lines(self, indent=""):
        """Bind the work-item name where there is no loop to bind it.

        The one-element-in-hand kernels -- matrix assembly, which scatters into
        a sparse row and has nowhere to put a block -- run the blocked
        arithmetic with a single work item and declare the name themselves.
        That declaration is not the work-item *index* and must not be routed
        through `work_item_index()`: on a CPU target that returns the name, so
        the site would emit `const int lane = lane;`, and on a SIMT target it
        returns `0` and the site would emit `const int 0 = 0;`.
        """
        policy = self.loop_lowering_policy()
        if not policy.emits_lane_loop:
            return ()
        return (
            "%sconst %s %s = 0;" % (indent, policy.lane_index_type, policy.lane_index),
        )

    def kernel_vector_width(self):
        """What a kernel calls the number of elements one work item holds.

        `VS` where a work item strides over a block of them, so the kernel is
        parameterised by how many and sizes its buffers in terms of it.  `None`
        where a work item *is* one element -- a device thread, or any kernel
        emitted under `holding_one_element` -- and there is no width to be
        parameterised by: no template argument, no width-sized buffers, no tile
        loop over blocks of that width, and the scalar rendering of the shared
        micro-kernels rather than the blocked one.
        """
        return _WORK_ITEM_WIDTH[self.work_item_holds_a_block]

    def work_item_extent(self):
        """The trailing extent of a staged buffer: `[VS]`, or nothing.

        A buffer holds one slot per work item, and where a work item *is* one
        element there is no slot to hold -- the buffer is the value.  Spelling
        that as `[1]` type-checks and is the width surviving under another name,
        which is what `kernel_vector_width` says a target without a width does
        not have.
        """
        width = self.kernel_vector_width()
        return "[%s]" % width if width is not None else ""

    def work_item_subscript(self):
        """How a staged buffer is indexed at this work item: `[lane]`, or nothing.

        Paired with `work_item_extent`: a buffer with no trailing extent has no
        trailing subscript either, and the two have to move together or the
        kernel indexes a scalar.
        """
        if self.kernel_vector_width() is None:
            return ""
        return "[%s]" % self.work_item_index()

    def staged_buffer_address(self, name):
        """The pointer to a staged buffer: the array, or the scalar's address.

        A buffer with a slot per work item is an array and decays to a pointer
        on its own.  Where a work item *is* one element the buffer is the value,
        so the pointer is its address -- which is the whole difference between
        the two spellings at a call boundary that takes `s_t *`.
        """
        if self.kernel_vector_width() is None:
            return "&%s" % name
        return name

    def work_item_block_offset_at(self, outer, index):
        """Where `outer`'s slot of the work item at `index` sits in a staged block.

        `outer * VS + index` where a work item is a lane of a block of `VS`
        elements, and `outer` alone where a work item *is* the element: the
        array holds one entry per `outer` and there is no lane to add.  The
        index is a parameter because the loop that supplies it is not always the
        work-item loop -- a scatter walks the same block by its own name.
        """
        width = self.kernel_vector_width()
        if width is None:
            return str(outer)
        return "%s * %s + %s" % (outer, width, index)

    def work_item_block_offset(self, outer):
        """A flat offset into a per-point block of work items.

        `q * VS + lane` where a work item is one lane of a block of `VS`
        elements, and `q` alone where a work item *is* the element: there is no
        block to stride over and no lane to add, so neither term is spelled.
        Distinct from `work_item_offset`, whose stride is usually a runtime mesh
        parameter that survives however wide a work item is.
        """
        width = self.kernel_vector_width()
        if width is None:
            return outer
        return self.work_item_offset(outer, width)

    def work_item_offset(self, outer, stride):
        """A flat offset into a per-point, per-work-item stream.

        `q * VS + lane` where the work items are lanes of one block, and
        `q * VS` where the index is zero.  The `+ lane` term is what vanishes --
        not the stride, which is often `geometry_stride`, a runtime mesh
        parameter rather than the block width.
        """
        policy = self.loop_lowering_policy()
        base = "%s * %s" % (outer, stride)
        if not policy.emits_lane_loop:
            return base
        return "%s + %s" % (base, policy.lane_index)

    def element_index(self, block="evb"):
        """The element this work item holds: `evb + lane`, or `evb` itself."""
        policy = self.loop_lowering_policy()
        if not policy.emits_lane_loop:
            return block
        return "%s + %s" % (block, policy.lane_index)

    def work_item_loop_lines(self, indent):
        policy = self.loop_lowering_policy()
        if not policy.emits_lane_loop:
            return ("%s{" % indent,)
        lines = []
        pragma = self.vectorize_pragma() if policy.vectorize_lane_loop else None
        if pragma:
            lines.append("%s%s" % (indent, pragma))
        index = policy.lane_index
        lines.append(
            "%sfor (%s %s = 0; %s < ne; ++%s) {"
            % (indent, policy.lane_index_type, index, index, index)
        )
        return tuple(lines)

    def parallel_element_loop_lines(self, schedule=None, reduction=None):
        pragma = self.parallel_for_pragma(schedule, reduction)
        return () if pragma is None else (pragma,)

    def mesh_loop_nodes(self):
        """The blocked pass over the mesh: `VS` elements per iteration.

        Beside `work_item_scope_node`, which opens the scope *inside* one
        block.  This opens the block loop itself and declares how many elements
        it actually holds, which is `VS` except at the tail.

        It belongs to the target for the same reason the work item does:
        whether a mesh is walked by a host loop or by a grid of threads is a
        target fact, and an emitter that writes the loop itself produces, on a
        device target, a `__global__` kernel in which every thread walks every
        element.  Nodes rather than text, because `targets` is index 4 and `ir`
        is index 3: a target may build a node and may not spell one.
        `emitters/ast_printer.mesh_loop_lines` spells it.
        """
        tile_iterator = iterator("evb", "ptrdiff_t")
        first, end = self.mesh_element_bounds()
        return (
            LoopHeaderNode(
                LoopNode(
                    LoopKind.TILE,
                    tile_iterator,
                    iteration_range(
                        expr_ref(first, "first_element"),
                        expr_ref(end, "element_count"),
                    ),
                    add_assign_increment(tile_iterator, expr_ref("VS", "vector_width")),
                )
            ),
            BufferDeclNode(
                "const int", "ne", (), "(int)MIN((ptrdiff_t)VS, %s - evb)" % end
            ),
        )

    def element_loop_nodes(self, index="element", extent="nelements"):
        """The scalar pass over the mesh: one element per iteration.

        The other shape is `mesh_loop_nodes`.  A constant-P1 simplex takes this
        one -- its staging is the whole of its cost, so it works an element at a
        time rather than blocking.

        `index` and `extent` are parameters because the boundary emitter walks
        sides rather than elements and calls its counter `s`; what the target
        decides is how the pass is opened, not what it counts.
        """
        element_iterator = iterator(index, "ptrdiff_t")
        first = "0"
        if extent == "nelements":
            first, extent = self.mesh_element_bounds()
        return (
            LoopHeaderNode(
                LoopNode(
                    LoopKind.KERNEL,
                    element_iterator,
                    iteration_range(
                        expr_ref(first, "first_element"),
                        expr_ref(extent, "element_count"),
                    ),
                    pre_increment(element_iterator),
                )
            ),
        )

    def op_class_prefix(self):
        """What a generated `Op` class is called here.

        SFEM names its device Ops for the device -- `GPULaplacian`,
        `GPULinearElasticity` -- so a host and a device
        Op for one material are two classes rather than one name fought over.
        """
        return ""

    def op_registration_prefix(self):
        """The key the factory answers to.  `gpu:Laplacian`, `gpu:em:Laplacian`."""
        return ""

    def op_file_suffix(self):
        """What keeps the two wrappers' translation units apart."""
        return ""

    def mesh_source_extension(self):
        """What this target's mesh translation unit is called.

        The backends each answered this themselves, which was one answer per
        backend for a fact about the target -- and the consumers that needed it
        outside a backend could not ask at all, so they assumed `cpp`.  Two of
        them did: the tensor-product alias replacement in `pipeline/driver` and
        the test that reads it back in `package/op_wrappers`.  On a device
        target neither fired, so the mesh-order element kept a full duplicate
        kernel set instead of delegating to its PROTEUS twin, and the `Op`
        emitted a `case smesh::HEX8` twice -- once alone and once beside
        `PROTEUS_HEX8` -- which does not compile.
        """
        return "cpp"

    def effective_vector_size(self, vector_size):
        """How many elements one work item of this target processes at once.

        The plan's width is a tuning choice for a CPU kernel, where one work
        item strides over a block of elements.  A device work item is a thread
        and owns exactly one element, so the width there is 1 whatever the plan
        says -- and a kernel that takes the plan's 16 anyway declares
        sixteen-lane arrays, fills lane zero, and hands VS=16 to every
        micro-kernel it calls.  The energy builders each answered this; the
        residual family never asked, which is why its device kernels ran with
        fifteen lanes of uninitialised local memory.
        """
        return int(vector_size)

    def execution_space(self):
        """The `sfem::ExecutionSpace` enumerator a generated `Op` runs in here.

        A generated `Op` allocates its own per-element scratch for the merit,
        and where that memory lives is not a property of the material.  While
        the wrapper spelled `new real_t[n]` for every target, the device `Op`
        handed a *host* pointer to a device kernel as the per-element output
        and then read the result back from it -- a merit computed from memory
        no kernel had written.
        """
        return "EXECUTION_SPACE_HOST"

    def supports_inexact_apply(self):
        """Whether this target has a lowering for the inexact-apply family.

        The material says whether it *wants* the split; this says whether the
        target can produce it.  Both have to hold, and conflating them is how
        the device `Op` came to declare `inexact_supported`, `inexact_update`
        and `inexact_apply` in its header while its source defined none of
        them: the declaration asked the material, the definitions needed
        kernels this target does not emit.  Three undefined vtable slots, and
        nothing noticed until an executable was linked against the library.
        """
        return True

    def source_subdirectory(self):
        """Where this target's sources sit inside the directory they mirror.

        SFEM keeps device sources in a local `cuda/` folder beside the host
        sources of the same module: `operators/tet4/tet4_laplacian.cpp` is
        mirrored by `operators/tet4/cuda/tet4_laplacian_cuda.cu`, and the same
        shape holds in `operators/hex8`, `operators/tet10`, `algebra`,
        `resampling`, `frontend` and inside `external/smesh`.  The generated
        tree follows the repository rather than inventing its own placement.

        Nothing for the host, whose sources are the ones being mirrored.
        """
        return ""

    def points_accessor(self):
        """Where a generated `Op` reads the mesh geometry from.

        The companion of `element_connectivity_accessor`, and it was the one
        that never became a fact.  Connectivity and cached geometry both moved
        onto the target; `points` stayed spelled `mesh->points()->data()`
        everywhere, so a device `Op` handed its `__global__` kernels a *host*
        pointer.  `compute-sanitizer` named it exactly -- "Invalid __global__
        read of size 8 bytes ... Address 0xd8433f8 is out of bounds" in
        `objective_steps` and in `gradient` -- and on a Grace Hopper node the
        read sometimes succeeds through address translation, which is why the
        merit came out exact at one mesh size and nonsense at the next.
        """
        return "mesh->points()->data()"

    def graph_host_view(self):
        """Source lines giving a generated `Op`'s `check_graph` host views of the graph it checks.

        `check_graph` walks `rowptr` and `colidx` on the host, and names them `h_rowptr` and
        `h_colidx`.  On the host they are the arrays the assembly was handed.
        """
        return (
            "      const count_t *const h_rowptr = rowptr;",
            "      const idx_t *const h_colidx = colidx;",
        )

    def permuted_connectivity_preamble(self):
        """Source lines a file of permuting forwarders needs once, above them."""
        return ()

    def permuted_connectivity(self, pointer_type, shape_order, name="proteus_elements"):
        """A forwarder's connectivity table in another node order.

        Returns (lines before the call, lines after it).  The table is named
        `name` and holds `elements[shape_order[k]]` at position `k`.  On the
        host it is an array on the stack: the table `elements` points to is in
        host memory, so the pointers are read and reordered in place.
        """
        lines = ["    %s *%s[%d] = {" % (pointer_type, name, len(shape_order))]
        for idx, source_index in enumerate(shape_order):
            comma = "," if idx + 1 < len(shape_order) else ""
            lines.append("        elements[%d]%s" % (source_index, comma))
        lines.append("    };")
        return tuple(lines), ()

    def element_connectivity_accessor(self):
        """Where a generated `Op` reads its connectivity from.

        The mesh's own SoA on the host.  A device target reads the block's
        device copy -- `device_elements_SoA()` -- which is what every `gpu:` Op
        in SFEM hands its kernels, and what a `__global__` body can dereference.
        """
        return "domain.block->elements()->data()"

    def geometry_memory_space(self):
        """Where a generated `Op` asks smesh to leave its cached geometry.

        `JacobianAdjugateAndDeterminant::create_SoA` and `FFF::create_SoA` both
        end in `to_memory_space(buffer, space)`, so a device Op needs no copy of
        its own: it asks for the space it wants and gets a device array of
        device pointers, which is the shape the kernels already read.
        """
        return "smesh::MEMORY_SPACE_HOST"

    def geometry_tables_on_device(self):
        """Whether the pointer table of a cached SoA geometry is device memory the `Op` cannot read."""
        return False

    def op_stream_arguments(self):
        """What a generated `Op` passes after a kernel's own arguments."""
        return ()

    def entry_point_name(self, public_name):
        """What this target calls a public `extern "C"` symbol.

        Unchanged on the host.  A device target prefixes, because the host and
        the device implementation of one operator are two symbols in one
        library and SFEM names its own device kernels that way throughout.
        """
        return public_name

    def entry_point_suffix_parameters(self):
        """Parameters every public entry point takes here, after its own.

        Empty on the host.  Every `cu_` entry point in SFEM ends with a
        `void *stream`, and an `Op` holds one and hands it to each call.
        """
        return ()

    def header_name(self, stem):
        """What a generated header is called here.

        Beside `mesh_function_line`: the name of a translation unit is a target
        fact.  A device generation that writes `kernel_math.hpp` has not just
        chosen an inconvenient name -- it has written a file that collides by
        path with the CPU tree's file of the same name and different contents.
        """
        return "%s.hpp" % stem

    def header_guard_suffix(self):
        return "HPP"

    def mesh_function_line(self, implementation_name):
        """How the mesh kernel itself is declared."""
        return "%s int %s(" % (self.function_qualifier(), implementation_name)

    def success_return_lines(self, indent="  "):
        """The mesh kernel's status return, where it has one to give."""
        return ("%sreturn SFEM_SUCCESS;" % indent,)

    def mesh_launch_lines(
        self, implementation_name, template_args, arguments, indent="  ", extent="nelements"
    ):
        """How the `extern \"C\"` entry point reaches the mesh kernel.

        `extent` is how many work items there are.  A host target does not use
        it -- the kernel's own loop reads it -- but a device target sizes its
        grid from it, and the boundary family's sideset entry points count
        `nsides` rather than `nelements`.
        """
        return (
            "%sreturn sfem::codegen::%s<%s>(%s);"
            % (indent, implementation_name, template_args, ", ".join(arguments)),
        )

    def cooperative_mesh_function_line(self, implementation_name, n_qp):
        """How a kernel run a block of threads per `sfem::cooperative::ELEMENTS` elements, a thread
        per element and point, is declared; only a device runs one."""
        raise NotImplementedError("%s has no cooperative mesh kernels" % type(self).__name__)

    def cooperative_mesh_launch_lines(
        self, implementation_name, template_args, arguments, indent="  ", extent="nelements", n_qp=None
    ):
        """The launch of a `cooperative_mesh_function_line` kernel."""
        raise NotImplementedError("%s has no cooperative mesh kernels" % type(self).__name__)

    def scatter_add_lines(self, lhs, rhs, indent, pragma_indent=None):
        """One accumulation into a node several elements may share.

        The pragma and the `+=` are one decision: a target without an atomic
        pragma does not want the pragma dropped and the `+=` kept.

        `pragma_indent` exists only because the tracked tree spells this pragma
        at column 0 in the matrix-scatter sites and at the statement's own
        indent everywhere else.  It reproduces an inconsistency faithfully
        rather than deciding it.
        """
        pragma = self.atomic_update_pragma()
        lines = []
        if pragma:
            lines.append(
                "%s%s" % (indent if pragma_indent is None else pragma_indent, pragma)
            )
        lines.append("%s%s += %s;" % (indent, lhs, rhs))
        return tuple(lines)

    def host_function_qualifier(self):
        """How to spell a function that runs on the host and nowhere else.

        Most of what a kernel touches has to compile for the device too, and
        `inline_qualifier()` answers for those.  A few things must not: the
        dispatch reporter is called from the `extern "C"` launcher and never
        from a kernel, and its body prints to `stderr`, which device code has no
        notion of.  Marking it `__host__ __device__` because that is what
        everything else gets is how it came to be compiled for a device that
        cannot run it.
        """
        return self.inline_qualifier()

    def kernel_callable_qualifier(self):
        """What a shared helper needs in order to be callable from a kernel here.

        Empty on a CPU target, and that is not an oversight: a host function
        called from host code needs nothing said about it.  A device kernel can
        only call a function the compiler was told to compile for the device, so
        a target that has device kernels answers with its inline qualifier.

        The reference tables are what forced this.  Their accessors carried no
        qualifier at all -- correct for the only target that had ever read them
        -- and `__global__` bodies call them, so a CUDA generation produced 36
        of its 37 nvcc errors from that one omission.
        """
        return self.inline_qualifier() if self.supports_device_kernels else ""

    @property
    def supports_device_kernels(self):
        return False

    def vectorization_diagnostic_flags(self, compiler="c++"):
        compiler = str(compiler)
        if "clang" in compiler or compiler in ("c++", "cc"):
            return ("-Rpass=loop-vectorize", "-Werror=pass-failed")
        if "gcc" in compiler or "g++" in compiler:
            return ("-fopt-info-vec-optimized",)
        return ()

    def target_compile_flags(self):
        return ()

    def variant_policy(self):
        return KernelVariantPolicy()

    @property
    def supports_matrix_units(self):
        return self.loop_lowering_policy().matrix_unit is not MatrixUnitKind.NONE


@dataclass(frozen=True)
class OpenMPTarget(TargetPlatform):
    name: str = "openmp"
    language: TargetLanguage = TargetLanguage.CPP
    default_alignment: int = 64

    def includes(self):
        return (
            "#ifdef _OPENMP",
            "#include <omp.h>",
            "#endif",
        )

    def function_qualifier(self):
        return "static SFEM_INLINE"

    def inline_qualifier(self):
        return "SFEM_INLINE"

    def lane_function_qualifier(self):
        return "inline __attribute__((always_inline))"

    def library_local_type_prefix(self):
        # In a shared libsfem a member the compiler leaves out of line is otherwise called
        # through the PLT: the lane contraction, once per block of the stored-tangent apply.
        return '__attribute__((visibility("hidden"))) '

    def inline_definition_lines(self, inline_definition="inline"):
        return (
            "#ifndef SFEM_INLINE",
            "#define SFEM_INLINE %s" % str(inline_definition),
            "#endif",
        )

    def restrict_qualifier(self):
        return "RSTR"

    def parallel_for_pragma(self, schedule=None, reduction=None):
        if self.team_body:
            # A reduction into the body's locals would be private to each thread
            # of the caller's region; a team body takes none.
            if reduction:
                raise ValueError("a team body takes no reduction clause (%s)" % reduction)
            return self.worksharing_for_pragma(schedule)
        pragma = "#pragma omp parallel for"
        if schedule:
            pragma += " schedule(%s)" % str(schedule)
        if reduction:
            pragma += " reduction(%s)" % str(reduction)
        return pragma

    def parallel_region_pragma(self):
        return None if self.team_body else "#pragma omp parallel"

    def team_region_pragma(self):
        return "#pragma omp parallel"

    def team_barrier_pragma(self):
        return "#pragma omp barrier" if self.team_body else None

    def atomic_write_pragma(self):
        return "#pragma omp atomic write"

    def worksharing_for_pragma(self, schedule=None, reductions=()):
        pragma = "#pragma omp for"
        if schedule:
            pragma += " schedule(%s)" % str(schedule)
        return pragma + "".join(" reduction(%s)" % reduction for reduction in reductions)

    def single_pragma(self):
        return "#pragma omp single"

    def vectorize_pragma(self):
        return "#pragma omp simd"

    def atomic_update_pragma(self):
        return "#pragma omp atomic update"

    def alignment_assumption(self, pointer, alignment=None):
        alignment = self.default_alignment if alignment is None else int(alignment)
        return "__builtin_assume_aligned(%s, %d)" % (str(pointer), alignment)

    def loop_lowering_policy(self):
        # The lane loop is the block being walked, so a work item that holds no
        # block opens no loop -- one element, written where it is.  The rest of
        # the policy is unchanged: the *element* loop is still parallel, which is
        # what an assembly kernel runs over.
        return LoopLoweringPolicy(
            execution_model=ExecutionModel.VECTOR_LANES,
            emits_lane_loop=self.work_item_holds_a_block,
            maps_lane_to_thread=False,
            vectorize_lane_loop=self.work_item_holds_a_block,
            parallel_element_loop=True,
            supports_shared_memory=False,
        )


@dataclass(frozen=True)
class AVX512Target(OpenMPTarget):
    name: str = "avx512"
    default_alignment: int = 64

    def loop_lowering_policy(self):
        return LoopLoweringPolicy(
            execution_model=ExecutionModel.VECTOR_LANES,
            emits_lane_loop=True,
            maps_lane_to_thread=False,
            vectorize_lane_loop=True,
            parallel_element_loop=True,
            supports_shared_memory=False,
            vector_isa="avx512",
            preferred_vector_bits=512,
        )

    def target_compile_flags(self):
        return ("-mavx512f",)

    def variant_policy(self):
        return KernelVariantPolicy(
            mesh_layouts=("standard", "packed"),
            packed_mesh_passes=("one_pass", "two_pass"),
        )


@dataclass(frozen=True)
class ARMSVETarget(OpenMPTarget):
    name: str = "arm_sve"
    default_alignment: int = 64

    def loop_lowering_policy(self):
        return LoopLoweringPolicy(
            execution_model=ExecutionModel.VECTOR_LENGTH_AGNOSTIC,
            emits_lane_loop=True,
            maps_lane_to_thread=False,
            vectorize_lane_loop=True,
            parallel_element_loop=True,
            supports_shared_memory=False,
            lane_index_type="ptrdiff_t",
            vector_isa="arm_sve",
            vector_length_aware=True,
        )

    def target_compile_flags(self):
        return ("-march=armv8-a+sve",)

    def variant_policy(self):
        return KernelVariantPolicy(
            mesh_layouts=("standard", "packed"),
            packed_mesh_passes=("one_pass", "two_pass"),
        )


@dataclass(frozen=True)
class ARMSMETarget(ARMSVETarget):
    name: str = "arm_sme"

    def loop_lowering_policy(self):
        return LoopLoweringPolicy(
            execution_model=ExecutionModel.VECTOR_LENGTH_AGNOSTIC,
            emits_lane_loop=True,
            maps_lane_to_thread=False,
            vectorize_lane_loop=True,
            parallel_element_loop=True,
            supports_shared_memory=False,
            lane_index_type="ptrdiff_t",
            vector_isa="arm_sme",
            vector_length_aware=True,
            matrix_unit=MatrixUnitKind.ARM_SME,
        )

    def target_compile_flags(self):
        return ("-march=armv9-a+sme",)


#: The threads a block of a device mesh kernel's launch (`mesh_launch_lines`), and the launch bound
#: its declaration carries for HIP (`mesh_function_line`, `SFEM_GENERATED_LAUNCH_BOUNDS`).
MESH_BLOCK_SIZE = 256


@dataclass(frozen=True)
class CUDATarget(TargetPlatform):
    name: str = "cuda"
    language: TargetLanguage = TargetLanguage.CUDA
    default_alignment: int = 16

    def includes(self):
        return ("#include <cuda_runtime.h>",)

    def function_qualifier(self):
        return "__host__ __device__ __forceinline__"

    def inline_qualifier(self):
        return "__host__ __device__ __forceinline__"

    def restrict_qualifier(self):
        return "__restrict__"

    def restrict_definition(self):
        return "__restrict__"

    def parallel_for_pragma(self, schedule=None, reduction=None):
        return None

    def vectorize_pragma(self):
        return None

    def alignment_assumption(self, pointer, alignment=None):
        alignment = self.default_alignment if alignment is None else int(alignment)
        return "__builtin_assume_aligned(%s, %d)" % (str(pointer), alignment)

    def kernel_launch_style(self):
        return "cuda_grid_stride"

    def wrapper_style(self):
        return "cuda_launcher"

    def loop_lowering_policy(self):
        return LoopLoweringPolicy(
            execution_model=ExecutionModel.SIMT_THREADS,
            emits_lane_loop=False,
            maps_lane_to_thread=True,
            vectorize_lane_loop=False,
            parallel_element_loop=False,
            supports_shared_memory=True,
            vector_isa="cuda",
            matrix_unit=MatrixUnitKind.CUDA_TENSOR_CORES,
        )

    def host_function_qualifier(self):
        return "__host__ __forceinline__"

    def work_item_name(self, name, component):
        return "%s_value%d" % (str(name), int(component))

    def scatter_add_lines(self, lhs, rhs, indent, pragma_indent=None):
        """`pragma_indent` is accepted and ignored: there is no pragma to place."""
        return ("%satomicAdd(&(%s), %s);" % (indent, lhs, rhs),)

    def mesh_loop_nodes(self):
        """A grid-stride pass over the mesh, one element per thread.

        It declares no work-item count.  The count exists for the lane loop and
        for the kernels that loop to it, and here the block is one thread: the
        work-item scope below opens no loop, and every kernel this pass calls
        has stopped taking a count.  Declaring `ne = 1` anyway left it dead in
        88 device kernels.
        """
        return self._grid_stride_nodes("evb", ())

    def element_loop_nodes(self, index="element", extent="nelements"):
        return self._grid_stride_nodes(index, (), extent)

    def _grid_stride_nodes(self, index, trailing, extent="nelements"):
        kernel_iterator = iterator(index, "ptrdiff_t")
        return (
            LoopHeaderNode(
                LoopNode(
                    LoopKind.KERNEL,
                    kernel_iterator,
                    iteration_range(
                        expr_ref(
                            "(ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x",
                            "cuda_thread_start",
                        ),
                        expr_ref(extent, "element_count"),
                    ),
                    add_assign_increment(
                        kernel_iterator,
                        expr_ref("(ptrdiff_t)blockDim.x * gridDim.x", "cuda_grid_stride"),
                    ),
                )
            ),
            *trailing,
        )

    def op_class_prefix(self):
        return "GPU"

    def op_registration_prefix(self):
        return "gpu:"

    def op_file_suffix(self):
        return "_cuda"

    def mesh_source_extension(self):
        return "cu"

    def effective_vector_size(self, vector_size):
        #: One thread, one element.
        return 1

    def kernel_vector_width(self):
        #: And so no width: see `Target.kernel_vector_width`.
        return None

    def execution_space(self):
        return "EXECUTION_SPACE_DEVICE"


    def source_subdirectory(self):
        return "cuda"

    def points_accessor(self):
        #: `device_points_SoA()` is smesh's device copy of the same array.
        return "mesh->device_points_SoA()->data()"

    def graph_host_view(self):
        #: A device assembly is handed the graph's device arrays, which the host must not
        #: dereference (on a Grace Hopper node it segfaults).  The check reads a host copy,
        #: taken once per graph: `check_graph` returns before this for a graph it has passed.
        return (
            "      std::vector<count_t> rowptr_copy(n_rows + 1);",
            "      if (cudaMemcpy(rowptr_copy.data(), rowptr, rowptr_copy.size() * sizeof(count_t), cudaMemcpyDeviceToHost) != cudaSuccess ||",
            "          rowptr_copy[n_rows] < 0) {",
            "        return SFEM_FAILURE;",
            "      }",
            "      std::vector<idx_t> colidx_copy(rowptr_copy[n_rows]);",
            "      if (cudaMemcpy(colidx_copy.data(), colidx, colidx_copy.size() * sizeof(idx_t), cudaMemcpyDeviceToHost) != cudaSuccess) {",
            "        return SFEM_FAILURE;",
            "      }",
            "      const count_t *const h_rowptr = rowptr_copy.data();",
            "      const idx_t *const h_colidx = colidx_copy.data();",
        )

    def element_connectivity_accessor(self):
        #: `device_elements_SoA()` hands back `idx_t *const *` where the C ABI
        #: takes `idx_t **`, and the const is the buffer's rather than the
        #: kernel's -- `GPULaplacian` passes its own device elements to
        #: `cu_laplacian_apply` the same way.
        return "const_cast<idx_t **>(domain.block->device_elements_SoA()->data())"

    def geometry_memory_space(self):
        return "smesh::MEMORY_SPACE_DEVICE"

    def geometry_tables_on_device(self):
        return True

    def permuted_connectivity_preamble(self):
        return (
            "#include <unordered_map>",
            "",
            "#include \"sfem_device_thread_scratch.hpp\"",
            "",
            "namespace {",
            "  //! Reorder a device table of connectivity rows on the device.",
            "  template <int N>",
            "  struct ConnectivityOrder {",
            "    int source[N];",
            "  };",
            "",
            "  template <typename T, int N>",
            "  __global__ void permute_connectivity(T *const *const elements,",
            "                                       const ConnectivityOrder<N> order,",
            "                                       T **const permuted) {",
            "    const int k = threadIdx.x;",
            "    if (k < N) permuted[k] = elements[order.source[k]];",
            "  }",
            "",
            "  //! The permuted table's storage: one per host thread and stream, kept for the process and",
            "  //! rewritten in stream order before each kernel that reads it. A graph's loop takes no",
            "  //! stream-ordered allocation (HIP 6.4 captures none at all: a crash in the runtime), and",
            "  //! captured products and gradients allocate nothing this way. The first",
            "  //! call on a stream allocates, in relaxed capture mode: a capture under way on this thread",
            "  //! would otherwise refuse the allocation and be invalidated.",
            "  //! The tables of N rows, owned by device_thread_scratch.",
            "  template <typename T, int N>",
            "  struct PermutedConnectivityTables {",
            "    std::unordered_map<cudaStream_t, T **> tables;",
            "    PermutedConnectivityTables() = default;",
            "    PermutedConnectivityTables(const PermutedConnectivityTables &) = delete;",
            "    PermutedConnectivityTables &operator=(const PermutedConnectivityTables &) = delete;",
            "    PermutedConnectivityTables &operator=(PermutedConnectivityTables &&other) noexcept {",
            "      if (this != &other) {",
            "        release();",
            "        tables.swap(other.tables);",
            "      }",
            "      return *this;",
            "    }",
            "    ~PermutedConnectivityTables() { release(); }",
            "    void release() {",
            "      for (auto &entry : tables)",
            "        if (entry.second) cudaFree(entry.second);",
            "      tables.clear();",
            "    }",
            "  };",
            "",
            "  template <typename T, int N>",
            "  T **permuted_connectivity_table(const cudaStream_t stream) {",
            "    T **&table = sfem::device_thread_scratch<PermutedConnectivityTables<T, N>>().tables[stream];",
            "    if (!table) {",
            "      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;",
            "      cudaThreadExchangeStreamCaptureMode(&mode);",
            "      if (cudaMalloc((void **)&table, N * sizeof(T *)) != cudaSuccess) table = nullptr;",
            "      cudaThreadExchangeStreamCaptureMode(&mode);",
            "      sfem::device_thread_scratch_allocated<PermutedConnectivityTables<T, N>>(\"permuted connectivity table\");",
            "    }",
            "    return table;",
            "  }",
            "}  // namespace",
            "",
        )

    def permuted_connectivity(self, pointer_type, shape_order, name="proteus_elements"):
        #: The connectivity table a device `Op` passes -- `device_elements_SoA()` --
        #: is itself in device memory, so the host cannot read its rows to reorder
        #: them: that read was a segmentation fault on every HEX8 device kernel.
        #: The reordered table is built on the device instead, in stream order
        #: before the call, so nothing synchronises.
        #: The table is the thread's and stream's (permuted_connectivity_table), so a captured
        #: product allocates nothing.
        n = len(shape_order)
        stream = "(cudaStream_t)stream"
        before = (
            "    %s **%s = permuted_connectivity_table<%s, %d>(%s);" % (pointer_type, name, pointer_type, n, stream),
            "    if (!%s) return SFEM_FAILURE;" % name,
            "    const ConnectivityOrder<%d> %s_order{{%s}};"
            % (n, name, ", ".join(str(index) for index in shape_order)),
            "    permute_connectivity<%s, %d><<<1, %d, 0, %s>>>(elements, %s_order, %s);"
            % (pointer_type, n, n, stream, name, name),
        )
        return before, ()

    def op_stream_arguments(self):
        return ("stream",)

    def entry_point_name(self, public_name):
        return "cu_%s" % public_name

    def entry_point_suffix_parameters(self):
        return ("void *const stream",)

    def header_name(self, stem):
        return "%s.cuh" % stem

    def header_guard_suffix(self):
        return "CUH"

    def mesh_function_line(self, implementation_name):
        return "__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(%d) %s(" % (MESH_BLOCK_SIZE, implementation_name)

    def cooperative_mesh_function_line(self, implementation_name, n_qp):
        #: Its registers bounded for `MIN_BLOCKS` resident blocks: unbounded, the point's tangent
        #: took 255 and two blocks fit (TET10, 10.9 ms); bounded for three, 9.2 ms; for six, 12.9.
        return (
            "__global__ void __launch_bounds__(sfem::cooperative::threads<%d>(), sfem::cooperative::MIN_BLOCKS) %s("
            % (n_qp, implementation_name)
        )

    def cooperative_mesh_launch_lines(
        self, implementation_name, template_args, arguments, indent="  ", extent="nelements", n_qp=None
    ):
        return (
            "%sif (%s <= 0) return SFEM_SUCCESS;" % (indent, extent),
            "%sconst int block_size = sfem::cooperative::threads<%d>();" % (indent, n_qp),
            "%sconst int grid_size = (int)((%s + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);"
            % (indent, extent),
            "%ssfem::codegen::%s<%s><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(%s);"
            % (indent, implementation_name, template_args, ", ".join(arguments)),
            '%sreturn sfem::codegen::launch_status("%s");' % (indent, implementation_name),
        )

    def success_return_lines(self, indent="  "):
        """Nothing: a `__global__` kernel returns void."""
        return ()

    def mesh_launch_lines(
        self, implementation_name, template_args, arguments, indent="  ", extent="nelements"
    ):
        return (
            #: A part of a mesh without elements (a rank holding none of a block) has nothing to
            #: launch, and CUDA refuses a grid of zero blocks.
            "%sif (%s <= 0) return SFEM_SUCCESS;" % (indent, extent),
            "%sconst int block_size = %d;" % (indent, MESH_BLOCK_SIZE),
            "%sconst int grid_size = (int)((%s + block_size - 1) / block_size);"
            % (indent, extent),
            #: The stream the caller handed the entry point.  SFEM's own device
            #: kernels all take one and an `Op` holds one; a launch that ignored
            #: it would serialise onto the default stream and silently undo the
            #: caller's ordering.
            "%ssfem::codegen::%s<%s><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(%s);"
            % (indent, implementation_name, template_args, ", ".join(arguments)),
            #: Ask whether the launch started.  Returning `SFEM_SUCCESS` for a
            #: launch nobody checked turns a refused kernel into a silent
            #: no-op, and the sticky error it leaves makes every later CUDA
            #: call in the process return garbage.
            '%sreturn sfem::codegen::launch_status("%s");' % (indent, implementation_name),
        )

    @property
    def supports_device_kernels(self):
        return True

    def vectorization_diagnostic_flags(self, compiler="nvcc"):
        return ()

    def variant_policy(self):
        return KernelVariantPolicy(
            mesh_layouts=("standard", "packed"),
            thread_variants=("per_thread",),
            warp_variants=("per_warp",),
            packed_mesh_passes=("one_pass", "two_pass"),
        )


@dataclass(frozen=True)
class HIPTarget(CUDATarget):
    name: str = "hip"
    language: TargetLanguage = TargetLanguage.HIP

    def includes(self):
        return ("#include <hip/hip_runtime.h>",)

    def mesh_source_extension(self):
        return "hip"

    def supports_inexact_apply(self):
        #: The device stores the generated units instantiate are CUDA
        #: (`frontend/ops/inexact/cuda`); no HIP build of them exists.
        return False

    def source_subdirectory(self):
        #: The repository has no `hip/` folder to follow, so this names the
        #: target rather than copying `cuda/`: two device trees in one
        #: directory would collide the way the host and device trees did.
        return "hip"

    def kernel_launch_style(self):
        return "hip_grid_stride"

    def wrapper_style(self):
        return "hip_launcher"

    def loop_lowering_policy(self):
        return LoopLoweringPolicy(
            execution_model=ExecutionModel.SIMT_THREADS,
            emits_lane_loop=False,
            maps_lane_to_thread=True,
            vectorize_lane_loop=False,
            parallel_element_loop=False,
            supports_shared_memory=True,
            vector_isa="hip",
            matrix_unit=MatrixUnitKind.HIP_MATRIX_CORES,
        )


#: Every target, by the name it answers to.
#:
#: A record that outlives the generation which wrote it -- an Op manifest -- has
#: to say which target produced it, because what it holds is only readable under
#: that target: a `c_abi` entry pairs a logical name with an emitted
#: declaration, and only the target knows the prefix between them.
def _targets_by_name():
    return {
        target.name: target
        for target in (
            OpenMPTarget(),
            AVX512Target(),
            ARMSVETarget(),
            ARMSMETarget(),
            CUDATarget(),
            HIPTarget(),
        )
    }


def target_for_name(name):
    """The target that answers to `name`.

    The host target when the name is missing, so a record written before the
    field existed still reads -- it was written by the host generation, which is
    the only one that produced tracked output then.
    """
    if not name:
        return OpenMPTarget()
    targets = _targets_by_name()
    if name not in targets:
        raise ValueError(
            "unknown target '%s'; known targets are %s"
            % (name, ", ".join(sorted(targets)))
        )
    return targets[name]


def _pow_helper_name(exponent):
    if isinstance(exponent, int):
        value = exponent
    else:
        try:
            value = int(exponent)
        except (TypeError, ValueError):
            return "pow"
        if value != exponent:
            return "pow"
    if value < 0:
        return "pow_m%d" % abs(value)
    return "pow_%d" % value
