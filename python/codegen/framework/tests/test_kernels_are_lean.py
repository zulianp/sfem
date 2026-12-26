"""A generated kernel contains the computation and not much else.

The standing rule for this tree is that emitted kernels stay lean: no
validation inside the element loop, no temporaries nothing reads, no wrappers
that publish a name for a call the caller can spell.  Three departures from it
were found by surveying the shipped tree, and this gates each so that none can
come back quietly.

`tools/lean_audit.py` is the measurement; the numbers below are the budgets.
They are ratchets: a change that lowers one should lower the number here too,
and a change that raises one has to say why.
"""

import collections
import os
import unittest

from codegen.framework.tools.lean_audit import survey, unused_constants


def _generated_tree():
    return os.path.normpath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "..",
            "src",
            "frontend",
            "ops",
            "generated",
        )
    )


#: Assignments whose result nothing reads, transitively.
#:
#: This was 1557 before the emitters started asking, per field rather than per
#: system, which of a field's value and gradient a form reads -- and before
#: `plans/dependencies.py` kept the symbols it was already computing and then
#: discarding in an `any(...)`.  Then the geometry preamble stopped being
#: declared unconditionally by four sites that could have asked
#: `local_geometry_quantities`, and the test value stopped being declared by a
#: form that contracts only test gradients: 375 -> 127.
#:
#: What is left is three paths, each wanting the same kind of fix: the
#: inexact-apply tangent gathers connectivity it never scatters through (29),
#: the mixed local bodies map a physical gradient per field rather than per
#: component read (56), and their geometry preamble is still unconditional
#: (42).  A ratchet to drive down, not a target that has been met.
#:
#: 127 -> 87 when the `(void)name;` discards went: the scan counts a mention as
#: a read, so every discard was keeping its own subject alive.
#:
#: 87 -> 66 when the inexact-apply tangent stopped forming the element's full
#: reference gradients.  It left this list entirely: the 29 it contributed are
#: gone, and what remains is 58 in the mixed local bodies and 8 elsewhere.
#:
#: 66 -> 10 when the mixed local bodies stopped mapping a physical gradient per
#: field and started mapping one per component read -- the cause
#: ARCHITECTURE.html OP 11 named, fixed with the information OP 11 said the
#: emitter already had and ignored.  `_physical_gradient_nodes` looped
#: `range(dim)` whenever a field's gradient was read at all, so Navier-Stokes'
#: pressure form, which contracts the divergence, built all nine components of a
#: 3D velocity gradient and read three.
#:
#: `plans.streams.FieldStreamUsage.gradient_components` is the per-direction
#: answer, in the same function whose docstring already described this defect
#: one level coarser -- per system against per field, where this is per field
#: against per component.  The reference components stay whole: a physical
#: direction combines every reference direction, so narrowing the outer loop
#: must not narrow the staging feeding it.
#:
#: This is the first step here that broke byte-identity on purpose.  The proof
#: is that deleting work nothing reads cannot move a number: the diff is 56
#: deletions and no insertions, and `reproducibility --all` returned all 53
#: digests and 28 parity pairs unchanged.
#:
#: 10 -> 2.  The 8 were `const ptrdiff_t evb = element;` and `const int ne = 1;`
#: in the MRKV viscous operators, a single-element path declaring the block-loop
#: variables it does not use -- and the count became dead in two more of them
#: once the assembly kernels stopped taking a work-item count, which is how a
#: tolerated defect turned into one that had to be fixed.  Both now go through
#: `kernel_local`, so the existing liveness pass over deferred declarations
#: drops them wherever the scope never mentions them, rather than a predicate
#: per declaration shape.  The 2 left are stragglers in one tensor-product body.
DEAD_ASSIGNMENT_BUDGET = 2

#: Runs of back-to-back single-statement `#pragma omp simd` lane loops.  A run
#: longer than one is N loops and N pragmas where one loop with N statements
#: does the same stores.  There were 186 runs of nine, 156 of four and 130 of
#: three; the Jacobian zero-fill and accumulation account for almost all of
#: them and are now fused, leaving 7 nines and 7 fours in paths that build the
#: same values a different way.  A ratchet, not a target that has been met.
#: 9 -> 3 and 36 -> 20 when the reference-gradient accumulation stopped opening
#: a lane loop per component.  A 3D vector field contracted nine products of a
#: stream and a reference gradient, each in its own `#pragma omp simd` region;
#: the nine share a bound, a pragma and a trip count, so they are now nine
#: statements in one region.  The same change hoisted `grad_ref_*[q * NS +
#: shape]` and the stream's base address above the loop, which is ISSUES.md
#: item 3 -- the two are one defect seen from either end, and fixing the loop
#: structure is what made the hoist possible.
#: 3 -> 1 and 20 -> 0 when the contraction onto the test functions followed --
#: the snippet ISSUES.md item 3 actually quotes.  Nothing in the generated tree
#: now opens a second single-statement lane loop where the first would do, so
#: this is a floor that has been reached rather than a ratchet with room left.
LONGEST_LANE_LOOP_RUN = 1
LANE_LOOP_RUNS_LONGER_THAN_ONE = 0

#: Runs a measurement keeps.  The stored tangent's lane contraction opens a loop
#: per row: merged into one loop of nine statements, gcc on Grace ran the point
#: stores 5-20% slower (f64 1.15-1.20, i8md 1.05-1.13 against the spike's
#: per-row form, 2026-10-30, ab_library.sbatch).  Each must still be there: an
#: exception that no longer applies is removed, not kept.
MEASURED_LANE_LOOP_RUNS = {
    os.path.join("reference", "inexact_contract_d3.hpp"),
}

#: `(void)name;` statements, and the declarations that made them necessary.
#:
#: A discard exists to stop `-Wextra -Werror` -- which `SFEM_ENABLE_DEV_MODE`
#: turns on -- complaining about a name nothing reads, so its presence says the
#: declaration was the mistake.  There were 463 discards and 648 constants that
#: no kernel read: `ND` in every kernel handed an adjugate it never
#: differentiates, `NQ1`/`NS1` wherever the point count is a literal rather than
#: an `integer_root`, `N_FIELD_STREAMS` in every local body, and `nnodes`, which
#: no kernel in the tree has ever read.
#:
#: Both are zero and must stay zero: the emitters now compose a prologue from
#: the names their own body mentions, and a parameter the body ignores is
#: emitted without a name -- which is what the boundary emitter always did.
VOID_DISCARD_BUDGET = 0
UNUSED_CONSTANT_BUDGET = 0

#: Named parameters no body reads, with no discard to excuse them.  This is
#: what `-Wextra` rejects and it is unchanged by the work that cleared the two
#: budgets above -- these were never marked, so nothing pointed at them.  Almost
#: all are one shape: the matrix-assembly kernel takes every sparse format's
#: parameters and emits only the selected format's branch, so `diag_offsets`,
#: `ndiag` and the five `coo_*` arrays go unread in 15 kernels each.
#:
#: 179 -> 74 once those were marked: the assembly signature carries every
#: format's arrays so the dispatch can call it whatever the format is, and the
#: resolver checks each against the body the kernel ends up with, so the ones a
#: given format does read keep their names.  What is left is the simplex local
#: kernels, whose reference-basis streams go unread when the kernel is handed a
#: cached metric instead -- the fix there is for the plan to stop putting the
#: stream on the boundary, not for emission to unname it.  A ratchet to drive
#: down, not a target that has been met.
#:
#: 74 -> 56 with the same change: a tangent that reads no field no longer names
#: the one-dimensional basis tables its contraction would have used.  All 56
#: that remain are the simplex local kernels described above.
#: 56 -> 64 when the generated device tree was staged into the repository.  The
#: eight are one per material: `sfem_<Op>_cuda.cpp` names `space` and does not
#: read it, exactly as its host twin does and is already counted for.  The tree
#: grew a second target, so a defect that exists on both is now counted twice --
#: which is the honest number, and the budget still only shrinks from here.
#: 64 -> 66 with the `body_force` material: one `space` per target, the rate
#: every other material's wrapper already paid.
#: 66 -> 48, because those eighteen were never real.  `lean_audit` read a
#: constructor's member-initialiser list as part of its parameter list and its
#: body as empty, so `Impl(const T &space) : space(space) {}` -- which every
#: generated `Op` has, on both targets -- looked like a parameter nothing reads.
#: The compiler this audit speaks for counts an initialiser as a use, so the
#: eighteen were the tool's mistake rather than the tree's, and the 64 recorded
#: above was already sixteen too high.  What is left is the simplex local
#: kernels described at the top, which are real.
#: 48 -> 12.  The simplex local kernels described above are fixed rather than
#: tolerated, and the fix is the one recorded there: the plan stopped putting
#: the streams on the boundary.  `_local_function` had been leaving two of
#: `local_kernel_stream_plans`' questions at their defaults, so the shape table
#: went to every kernel whether or not the form contracts a test value, and the
#: reference gradients went to the constant-P1 expansion, which emits them as
#: literals because they are the same number at every quadrature point.  Asking
#: both questions clears all 32 `shape` and all 40 `grad_ref_*` entries.
#: Signature and body now read one predicate, `_folds_reference_gradients`, so
#: they cannot disagree about which tables the kernel wants.
#: What remains is `geometry_stride` and `q_weight`, 6 each, which are a
#: different shape and still a ratchet to drive down.
UNUSED_PARAMETER_BUDGET = 0

#: Index arithmetic inside a work-item loop that the work item does not enter.
#:
#: The work-item loop is the vectorised inner loop, so an address it does not
#: appear in is the same address every iteration: `grad_ref_x[q * NS + test]` is
#: one value and `bout_data[shape * NC + d]` is one row of the tile.  Both belong
#: above the loop, named once -- which is the standing shape rule for this tree,
#: and was Patrick's `q * NS + should be done outside`.
#:
#: There were 4923, in 112 files.  What is left has a shape rather than a site:
#: ten in the shared micro-kernel templates, whose scalar rendering is produced
#: by a textual expansion that rewrites `streams[..][0]` and would have to
#: rewrite a hoisted pointer with it.
#: 23 -> 10 when the thirteen writes into `element_matrix` went away with the
#: loop around them.  They were the shape this comment said should be fixed by
#: removing the loop rather than the address: an assembly kernel holds one
#: element, so it is emitted for a target that holds one element and opens no
#: work-item loop at all.
LANE_LOOP_INVARIANT_BUDGET = 10

#: Node-ordering permutations built inside a kernel.
#:
#: A micro-kernel is written against the lexicographic basis, so an element
#: whose mesh numbers its nodes otherwise reconciles the two in a forwarding
#: wrapper -- `QUAD4` and `HEX8` always did, `HEX27` now does too -- and the
#: kernel itself reorders nothing.  There were 81, all in `two_phase_flow`,
#: `navier_stokes` and `stokes`.
#:
#: A selection is not a permutation and is not counted: the pressure of a
#: lexicographic HEX27_HEX8 pair lives on cell nodes 0, 2, 6, 8, 18, 20, 24 and
#: 26, which says which nodes carry the space rather than reordering it.  The
#: same array was a permutation before this work and is a selection after, so
#: the measure tells them apart by their indices rather than by their name.
KERNEL_PERMUTATION_BUDGET = 0

#: Lane-indexed reads whose base is fixed for the whole loop were 2016 and are
#: 35.  The 35 are the `test`/`integrate` reductions in
#: `tensor_product_kernels.hpp`, whose base moves with the reduction variable;
#: naming it needs the loop nest interchanged, which was measured on Grace and
#: costs up to 14% (see the note at the head of
#: `emitters/tensor_product_kernels.py`).  There is no budget for them here
#: because they are not the defect this file gates -- they are the shape a
#: strided reduction has.

#: `extern "C"` wrappers around a `KernelDiagnostics` free function.  There
#: were 1400 of them and nothing referenced any.
WRAPPED_HELPER_BUDGET = 0


#: The device sources held their own copy of every measurement here, unmeasured,
#: because the survey read only `.cpp` and `.hpp`.  278 device kernels named a
#: work-item count nothing read and 88 declared `ne = 1` for a block that is one
#: thread, all while the host budgets stood at zero -- so the budget was not
#: being met, it was being applied to half the tree.  Both are now the same
#: numbers as the host: the `ne` the lane loop read is gone wherever there is no
#: lane loop, and what remains is the two `det` stragglers in one Navier-Stokes
#: body, which the host survey counts too.
DEVICE_DEAD_ASSIGNMENT_BUDGET = 2
DEVICE_UNUSED_PARAMETER_BUDGET = 0

#: Loop-structure names a body reads without declaring them or being given them.
#:
#: A floor, not a ratchet: source that reads an undeclared name does not
#: compile, so the only correct number is zero.  It exists because nothing here
#: measured that direction -- `unused_parameters` catches declared-and-unread,
#: and its mirror had no instrument.  Removing the work-item count left
#: `ageom_stream` taking an `ne` the SIMT mesh loop no longer declares, and 11
#: device translation units failed on nvcc while every host gate was green,
#: because the host mesh loop still declares it.  Adding this measurement then
#: found 42 more reads in the mixed-order device operators that the failing
#: build had not yet reached.
UNDECLARED_LOOP_NAME_BUDGET = 0


class TheSurveyKnowsAMemberTest(unittest.TestCase):
    """A constant of a generated struct is read where the hand-written code names it."""

    SOURCE = """
struct material {
  static constexpr int NC = 3;
  static constexpr int DIM = 3;
  static void point(int) {}
};
struct element {
  static constexpr int NC = 3;
  static constexpr int DIM = 3;
};
void kernel() {
  static constexpr int NC = 3;
}
"""

    def test_a_member_is_read_under_a_name_its_struct_goes_by(self):
        reads = frozenset((("M", "NC"), ("El", "DIM")))
        self.assertEqual(
            list(unused_constants(self.SOURCE, reads)),
            [("DIM", 4), ("NC", 8), ("NC", 12)],
        )

    def test_without_a_reader_every_one_is_reported(self):
        self.assertEqual(len(list(unused_constants(self.SOURCE))), 5)


class KernelsAreLeanTest(unittest.TestCase):
    def setUp(self):
        self.survey = survey(_generated_tree())
        self.device_survey = survey(_generated_tree(), device=True)

    def test_no_device_kernel_computes_a_value_nothing_reads(self):
        dead = self.device_survey["dead"]
        self.assertLessEqual(
            len(dead),
            DEVICE_DEAD_ASSIGNMENT_BUDGET,
            "these device assignments are never read:\n%s"
            % "\n".join(
                "  %s: %s: %s" % (row[0], row[1], row[3][:100]) for row in dead[:20]
            ),
        )

    def test_no_kernel_reads_a_loop_name_it_was_never_given(self):
        for label, measured in (
            ("host", self.survey),
            ("device", self.device_survey),
        ):
            names = measured["undeclared_work_item_names"]
            with self.subTest(sources=label):
                self.assertLessEqual(
                    len(names),
                    UNDECLARED_LOOP_NAME_BUDGET,
                    "these %s bodies read a loop name nothing declares:\n%s"
                    % (label, "\n".join("  %s: %s" % row for row in names[:20])),
                )

    def test_no_device_kernel_names_a_parameter_it_ignores(self):
        parameters = self.device_survey["unused_parameters"]
        self.assertLessEqual(
            len(parameters),
            DEVICE_UNUSED_PARAMETER_BUDGET,
            "these device parameters are named and never read:\n%s"
            % "\n".join("  %s: %s" % row for row in parameters[:20]),
        )

    def test_no_kernel_computes_a_value_nothing_reads(self):
        dead = self.survey["dead"]
        self.assertLessEqual(
            len(dead),
            DEAD_ASSIGNMENT_BUDGET,
            "these assignments are never read:\n%s"
            % "\n".join(
                "  %s: %s: %s" % (row[0], row[1], row[3][:100]) for row in dead[:20]
            ),
        )

    def test_lane_loops_are_not_opened_one_per_component(self):
        runs = collections.Counter(self.survey["lane_loop_runs"])
        self.assertTrue(runs, "no lane loops were found; the survey is not reading the tree")
        by_file = self.survey["lane_loop_runs_by_file"]
        for path in sorted(MEASURED_LANE_LOOP_RUNS):
            self.assertIn(path, by_file, "%s no longer opens a loop per row; drop its exception" % path)
            for length in by_file[path]:
                runs[length] -= 1
        runs = +runs
        longest = max(runs)
        self.assertLessEqual(longest, LONGEST_LANE_LOOP_RUN)
        # The count matters more than the maximum: one long run left in a
        # corner is a smaller problem than many.
        long_runs = sum(count for length, count in runs.items() if length > 1)
        self.assertLessEqual(
            long_runs,
            LANE_LOOP_RUNS_LONGER_THAN_ONE,
            "%d places open a fresh lane loop per component; one loop with that "
            "many statements does the same stores in one SIMD region" % long_runs,
        )

    def test_nothing_is_declared_that_nothing_reads(self):
        discards = self.survey["void_discards"]
        with self.subTest("discards"):
            self.assertLessEqual(
                len(discards),
                VOID_DISCARD_BUDGET,
                "these kernels discard a name instead of not declaring it:\n%s"
                % "\n".join("  %s: (void)%s;" % row for row in discards[:20]),
            )
        constants = self.survey["unused_constants"]
        with self.subTest("constants"):
            self.assertLessEqual(
                len(constants),
                UNUSED_CONSTANT_BUDGET,
                "these constants are declared and never read:\n%s"
                % "\n".join("  %s:%d: %s" % (row[0], row[2], row[1]) for row in constants[:20]),
            )

    def test_no_kernel_names_a_parameter_it_ignores(self):
        parameters = self.survey["unused_parameters"]
        self.assertLessEqual(
            len(parameters),
            UNUSED_PARAMETER_BUDGET,
            "these parameters are named and never read:\n%s"
            % "\n".join("  %s: %s" % row for row in parameters[:20]),
        )

    def test_no_lane_loop_computes_an_address_it_could_hoist(self):
        invariants = self.survey["lane_loop_invariants"]
        self.assertLessEqual(
            len(invariants),
            LANE_LOOP_INVARIANT_BUDGET,
            "these subscripts are computed inside a work-item loop and do not "
            "depend on it:\n%s"
            % "\n".join("  %s: %s: %s" % row for row in invariants[:20]),
        )

    def test_no_kernel_reorders_its_own_nodes(self):
        permutations = self.survey["kernel_permutations"]
        self.assertLessEqual(
            len(permutations),
            KERNEL_PERMUTATION_BUDGET,
            "these kernels permute their own connectivity instead of being "
            "handed it in the order they are written for:\n%s"
            % "\n".join("  %s: %s[%d]" % row for row in permutations[:20]),
        )

    def test_no_kernel_wraps_a_shared_diagnostics_helper(self):
        wrappers = self.survey["wrapped_helpers"]
        self.assertLessEqual(
            len(wrappers),
            WRAPPED_HELPER_BUDGET,
            "these entry points only wrap a KernelDiagnostics helper: %s"
            % ", ".join(name for _path, name in wrappers[:10]),
        )


if __name__ == "__main__":
    unittest.main()
