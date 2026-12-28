"""Which geometry variants a form publishes on an element, and why.

An operator does not emit one kernel per form.  It emits a cross-product: the
form, times the geometry the kernel reads (a precomputed affine adjugate, a
cached metric, or coordinates evaluated per quadrature point), times the mesh
layout (standard, packed one-pass, packed two-pass), times the scalar
precision.  That cross-product is most of the generated surface, and until now
every factor of it was decided by a guard inside the emitter -- a
``geometry_mode == "affine" and specialized_prefix is not None`` here, an
``_sfem_soa_has_adjugate_geometry_inputs`` there -- so the answer to "what does
this element publish?" existed only as the union of conditions scattered across
two ten-thousand-line modules.

This is that answer, in one place, as a value.  The emitters read it; they no
longer work it out.

The policy has three parts, and each is a claim about the mathematics rather
than a preference:

**A constant-P1 simplex needs one kernel, not two.**  TRI3 and TET4 have a
Jacobian that is constant over the cell, so the isoparametric kernel -- which
rebuilds that Jacobian at every quadrature point from the coordinates -- computes
the same numbers as the affine one, more slowly.  Emitting both doubles the
kernel bodies to no end.

**The cached metric replaces the adjugate where the contraction factors through
it.**  For a P1 simplex whose flux is a uniform scalar multiple of the field
gradient, ``grad(v) . flux`` is ``B^T (kappa*FFF) B``: six symmetric metric
components instead of nine adjugate ones and a determinant.  That is a property
of the lowered form, which is why it is asked of the form and not of the
material.

**Two dimensions is not where the performance is.**  The 2D elements exist to
keep the framework honest about dimension-independence, not to run production
problems, so they carry the isoparametric standard-layout kernel and nothing
else.  This is the one part of the policy that is a scope decision rather than a
mathematical one, and it is the part to revisit first when 2D matters again.
"""

from dataclasses import dataclass

from codegen.framework.plans.form_transformations import (
    _is_constant_p1_simplex_rule,
    cached_metric_geometry,
)


#: The geometry of the affine mode's packed kernels, by whether it comes from the vertices.
PACKED_AFFINE_GEOMETRY = {True: "isoparametric", False: "affine"}

#: How a pack's elements are walked, by whether the element is a simplex of constant P1
#: gradients whose geometry comes from the vertices: such an element reads each node of the
#: pack once, so a lane reads the pack itself, and staging it in a block's arrays first is
#: a third of the time of a TET4.
PACKED_ELEMENT_LOOP = {True: "merged", False: "staged"}

#: The function of smesh that forms a linear simplex's stored Jacobian, by the dimension,
#: in `smesh_<element>_inline.hpp`.  A merged loop calls it on the pack's vertices, so that
#: its geometry is that of the kernels that read the stored one, the energy's among them, up
#: to how the compiler fuses the products.
SIMPLEX_JACOBIAN = {2: "tri3_adjugate_and_det", 3: "tet4_adjugate_and_det"}


def simplex_jacobian_header(dim):
    return "smesh_%s_inline.hpp" % SIMPLEX_JACOBIAN[dim].split("_")[0]


#: The lanes of a merged loop.  Only the element's outputs are staged, 12 streams on a TET4.
MERGED_LOOP_LANES = 64


@dataclass(frozen=True)
class GeometryVariantPlan:
    """What one form publishes on one element."""

    #: The kernel that reads a precomputed adjugate, or the cached metric.
    emits_affine: bool
    #: The kernel that builds its geometry from coordinates per quadrature point.
    emits_isoparametric: bool
    #: The packed-mesh entry points, one-pass and two-pass.
    emits_packed: bool
    #: `CachedMetricGeometry` when the affine contraction factors through `FFF`,
    #: otherwise None.  Only the affine variant can use it: an isoparametric
    #: kernel holds an adjugate, so the two modes need different kernels rather
    #: than different arguments.
    cached_metric: object = None
    #: Whether this form also emits matrix-assembly kernels.
    assembles_matrix: bool = False
    #: Whether the element is a simplex of constant P1 gradients.
    constant_p1: bool = False

    @property
    def emits_metric(self):
        return self.cached_metric is not None

    @property
    def packed_mesh_layouts(self):
        """The packed layouts to emit, as a sequence rather than a flag.

        Emission iterates this; it does not test it.  A branch reading a plan
        is still emission choosing what to emit, which is the distinction
        `test_emission_is_a_printer` measures and the reason this is a tuple:
        an empty one emits nothing without anybody deciding anything at the
        point of emission.
        """
        return ("packed",) if self.emits_packed else ()

    @property
    def packed_geometry(self):
        """What each mode's packed kernels read their geometry from, by the mode.

        A linear simplex takes it from the vertices, which its pack has gathered: they
        are its Jacobian, and six elements to a node stream 240 bytes of stored adjugates
        where the vertices are 12.  Its packed kernels are thereby the isoparametric ones.
        The cached metric stays: its kernel is a closed form of six numbers.
        """
        return {
            "affine": PACKED_AFFINE_GEOMETRY[self.constant_p1 and not self.emits_metric],
            "isoparametric": "isoparametric",
        }

    @property
    def packed_element_loop(self):
        return PACKED_ELEMENT_LOOP[self.constant_p1 and not self.emits_metric]

    @property
    def affine_modes(self):
        """`("affine",)` or `()`, for the same reason `packed_mesh_layouts` is a
        sequence: emission iterates, it does not test."""
        return ("affine",) if self.emits_affine else ()

    @property
    def isoparametric_modes(self):
        """`("isoparametric",)` or `()`.  Empty for a constant-P1 simplex, whose
        affine kernel already computes what this one would."""
        return ("isoparametric",) if self.emits_isoparametric else ()

    @property
    def assembly_modes(self):
        """The matrix-assembly kernel to emit, as a sequence.

        Assembly used to be emitted inside the isoparametric mesh operator, so
        a form that published no isoparametric mode lost `hessian_crs` and
        `hessian_bsr` with it -- which is why the P1 rule had to keep that mode
        alive for anything that assembles.  It is its own axis now, and the
        matrix-free rule can say what it means.

        Exactly one mode, and it is the element's own.  Fixing it at
        `isoparametric` made a constant-P1 simplex affine in every kernel it
        publishes and isoparametric in the one that assembles its matrix, so
        the element's Jacobian was cached once and then rebuilt from the
        coordinates a second time -- the two spellings ISSUES.md item 1 names.
        An element with an isoparametric kernel assembles through it; one
        without has an affine kernel that computes the same numbers, and
        assembles through that.
        """
        if not self.assembles_matrix:
            return ()
        return self.isoparametric_modes or self.affine_modes

    @property
    def nodal_diagonal_modes(self):
        """The kernels of the nodes' own blocks (`plans/nodal_diagonal.py`): where a matrix is
        assembled, one in each geometry the matrix-free product has."""
        return self.affine_modes + self.isoparametric_modes if self.assembles_matrix else ()

    @property
    def affine_assembly_modes(self):
        """Where the element matrix may have a closed form: with an affine product (whether it
        has one is the form's to say, `AffineModeKernelPlan.element_matrix`)."""
        return self.affine_modes if self.assembles_matrix else ()

    @property
    def geometry_modes(self):
        """The geometry kernels to emit, in the order they are emitted.

        Same reasoning as `packed_mesh_layouts`.  A constant-P1 simplex yields
        one mode where every other element yields two, which is the whole of
        the "no need for both kernels" rule expressed as data.
        """
        modes = []
        if self.emits_affine:
            modes.append("affine")
        if self.emits_isoparametric:
            modes.append("isoparametric")
        return tuple(modes)

    def to_dict(self):
        return {
            "emits_affine": self.emits_affine,
            "emits_isoparametric": self.emits_isoparametric,
            "emits_packed": self.emits_packed,
            "emits_metric": self.emits_metric,
        }


def packed_is_worth_emitting(dim):
    """Whether a packed-mesh variant is worth emitting at this dimension.

    Named rather than written twice: the inexact apply grew a packed variant of
    its own and needs the same answer, and two copies of a scope decision are two
    things to remember to change together.  Two dimensions is not where the
    performance is -- see this module's docstring; it is the part of the policy to
    revisit first when 2D matters again.
    """
    return int(dim) == 3


#: The residual path's form names, and which of them publish a packed-mesh
#: kernel.  Only the Jacobian action does, and the reason is what packing is
#: for: it removes the scatter from a matrix-free apply, which is where the
#: apply spends most of its traffic.  A residual scatters once per Newton step
#: and an objective scatters nothing at all, so neither has the cost packing
#: exists to remove.
PACKED_KERNEL_FORMS = ("jacobian_action",)


#: The forms a solver applies inside its Krylov loop: the operator's product,
#: `apply` on the energy path and `jacobian_action` on the residual path
#: (CONVENTIONS.md).  The loop runs on the threads of one region the solver
#: opened (sfem_TeamOperator.hpp), so these forms' mesh kernels are team bodies
#: with region-opening entry points and `_team` twins; the others -- a residual
#: once per Newton step, an objective, an assembly -- open their own regions.
TEAM_KERNEL_FORMS = ("apply", "jacobian_action")


def kernel_target(form, target):
    """The target a form's mesh kernels are printed for: `target` in a team
    (`TargetPlatform.running_in_a_team`) for the forms of `TEAM_KERNEL_FORMS`."""
    name = str(getattr(form, "name", form))
    return target.running_in_a_team() if name in TEAM_KERNEL_FORMS else target


def packed_kernel_forms(form):
    """That form's packed kernels, as a sequence: one entry or none.

    A sequence rather than a predicate for the reason `packed_mesh_layouts`
    above is one -- three sites in `emitters/residual_codegen.py` asked
    `form == "jacobian_action"` and appended a source, which is a decision taken
    where the form's name is a string to be compared rather than a plan to be
    read.
    """
    return (str(form),) if str(form) in PACKED_KERNEL_FORMS else ()


def geometry_variant_plan(weak_form, rule, *, specialized=True, assembles_matrix=False):
    """The variants this form publishes on the element `rule` describes.

    `specialized` is the emitter's own answer to whether it has a specialized
    kernel prefix to hang the metric off; it is passed rather than guessed
    because it is a fact about the emission unit, not about the form.

    `assembles_matrix` says whether this form also emits matrix-assembly
    kernels.  Assembly used to ride inside the isoparametric mesh operator, so
    a P1 element that published no isoparametric mode lost `hessian_crs` and
    `hessian_bsr` along with the matrix-free kernel it meant to drop.  It has
    `assembly_modes` of its own now, which is what lets `emits_isoparametric`
    say what it means: a constant Jacobian makes the two matrix-free kernels
    compute the same numbers, so only one is worth emitting.
    """
    if rule is None:
        return GeometryVariantPlan(True, True, True, None, assembles_matrix)
    dim = int(rule.dim)
    constant_p1 = _is_constant_p1_simplex_rule(rule)
    metric = cached_metric_geometry(weak_form, rule) if specialized else None
    return GeometryVariantPlan(
        emits_affine=constant_p1 or dim == 3,
        emits_isoparametric=not constant_p1,
        emits_packed=packed_is_worth_emitting(dim),
        cached_metric=metric,
        assembles_matrix=assembles_matrix,
        constant_p1=constant_p1,
    )
