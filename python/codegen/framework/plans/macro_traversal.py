"""Which kernels walk a semi-structured mesh macro element by macro element.

A semi-structured hexahedron or tetrahedron of level L is L^3 micro elements on
one lattice, a quadrilateral L^2.  A kernel that is handed its micro elements as a mesh gathers every
node once per micro element that touches it -- eight times for a hexahedron -- and
scatters it as often, atomically.  Walked macro element by macro element, a node
is gathered once per macro element, the micro elements read the thread's copy in
place along the lines of the lattice, and only the nodes on the surface of the
macro element are shared with another thread.

A mesh of elements is the same walk at level 1, of any element: an element without
a lattice is its own macro element.  So one kernel serves both meshes, and what it
does about nodes that threads share it does once (`element_share.hpp`).  The level of a
mesh of elements is known when the kernel is compiled: the lattice is its template
argument.

The kernel is the element's own: its block, called on lanes that are macro elements.
What this module decides is which elements and forms have such a traversal, and what
the traversal reads.
"""

from dataclasses import dataclass

from codegen.framework.plans import quadrature_fields
from codegen.framework.plans.form_emission import FormContraction, form_contraction, form_is_integrated

#: The lattice of the macro element whose micro elements are of this type, by the
#: name of its class in the runtime header (`macro_lattice.hpp`).  HEX8 reads the
#: lattice in the tensor-product order, as PROTEUS_HEX8 does: there is no mesh
#: connectivity of the micro elements whose order it would have to follow.
_MACRO_LATTICE = {
    "HEX8": "MacroHexahedron",
    "PROTEUS_HEX8": "MacroHexahedron",
    "TET4": "MacroTetrahedron",
    "QUAD4": "MacroQuadrilateral",
    "PROTEUS_QUAD4": "MacroQuadrilateral",
}

#: Those a device's walk is written for; the micro elements of the others are a mesh there.
_DEVICE_LATTICES = ("MacroHexahedron", "MacroTetrahedron")

#: The nodes of a macro element of level L, by the class of its lattice.
_MACRO_NODES = {
    "MacroHexahedron": lambda level: (level + 1) ** 3,
    "MacroTetrahedron": lambda level: (level + 1) * (level + 2) * (level + 3) // 6,
}

#: The most numbers of its nodes a device's thread keeps of a whole macro element, read and added.  A hexahedron
#: of level 2 in three components has 162 and is 1.3 times as fast as a thread per column or cell of it (GH200):
#: more do not fit a thread's registers.  With the coordinates it has 243, still 1.2 to 1.3 times as fast where
#: the block takes a point at a time, but not where that point's tangent is a state's (0.8 to 0.9).
_NUMBERS_OF_A_THREAD = 162
_NUMBERS_BESIDE_A_POINT = 243

#: What a form leaves behind: a nodal field, or a number per element and step.
_NODAL_FORMS = ("gradient", "apply", "hessian_diag", "hessian_block_diag_sym")
_STEPS_FORMS = ("objective_steps",)


@dataclass(frozen=True)
class MacroTraversalPlan:
    """The macro-element kernel of one form on one element."""

    form_name: str
    lattice: str
    #: Whether the micro elements of one shape share one Jacobian, cached per macro
    #: element, or the geometry is computed from the coordinates of the lattice.
    affine: bool
    uses_current: bool
    uses_direction: bool
    #: Whether the element has a lattice, and its kernel semi-structured meshes: an
    #: element without one is its own macro element, of whatever level.
    is_lattice: bool = True
    on_device: bool = False
    #: Whether the block takes one quadrature point at a time (`emitters/device_points.py`).
    by_points: bool = False
    #: Whether the block is a closed form of a linear flux (`plans/affine_modes.py`).
    closed_form: bool = False
    #: Whether a device's mesh kernel is another element's too, whose nodes come in an order of its own: told
    #: that, it needs no table of the connectivity permuted before every call, a launch more (2 us on a GH200).
    takes_order: bool = False

    @property
    def node_order(self):
        """The order of the nodes in a mesh's entry point: its parameter, or the element's own."""
        return "order" if self.takes_order else "nullptr"

    @property
    def macro_entries(self):
        """`("macro",)` where semi-structured meshes have an entry point of their own."""
        return ("macro",) if self.is_lattice else ()

    @property
    def mesh_entries(self):
        """`("mesh",)`: the walk is the kernel of a mesh of elements too."""
        return ("mesh",)

    def single_level(self, n_read, n_added):
        """Up to which level a device's thread takes a macro element, which has `n_read` numbers per node
        to read and `n_added` to add; 0 for none."""
        of_a_tangent = self.uses_current and self.form_name not in ("gradient",) + _STEPS_FORMS
        most = _NUMBERS_BESIDE_A_POINT if self.by_points and not of_a_tangent else _NUMBERS_OF_A_THREAD
        level = 0
        while self.is_lattice and _MACRO_NODES[self.lattice](max(level, 1) + 1) * (n_read + n_added) <= most:
            level = max(level, 1) + 1
        return level

    @property
    def fixed_levels(self):
        """Whether a device's kernel is also compiled for the levels 4 and 8 alone, where the walk is
        a larger part of the work: 1.05 to 1.5 times as fast with the affine blocks."""
        return self.is_lattice and self.affine

    @property
    def cached_geometry(self):
        """`("cached",)` or `()`: emission walks what a kernel has, as it does the outputs."""
        return ("cached",) if self.affine else ()

    @property
    def computed_geometry(self):
        return () if self.affine else ("computed",)

    @property
    def nodal_outputs(self):
        """`("out",)` for a form that scatters a field, none for the others."""
        return ("out",) if self.form_name in _NODAL_FORMS else ()

    @property
    def steps_outputs(self):
        return ("value",) if self.form_name in _STEPS_FORMS else ()

    @property
    def energy_numbers(self):
        """How many numbers a device's thread adds up of the energies along a direction: the coefficients of a
        quadratic in the step, or 0, an energy per step, however many."""
        return 3 if self.closed_form else 0

    @property
    def gathers(self):
        """`("nodes",)` for a kernel that reads something at the nodes."""
        return ("nodes",) if self.fields or self.computed_geometry else ()

    @property
    def is_uniform(self):
        """Whether the micro elements of one shape all add the same: one geometry, and no field read."""
        return self.is_lattice and bool(self.nodal_outputs) and not self.gathers

    @property
    def optional_fields(self):
        """The fields a call may leave unread: the direction of an energy asked for at the state alone."""
        return ("h",) if self.steps_outputs else ()

    @property
    def fields(self):
        """The nodal fields gathered: the prefix of their streams and their thread buffer."""
        return tuple(
            (name, slot)
            for name, slot, used in (("u", 1, self.uses_current), ("h", 2, self.uses_direction))
            if used
        )


def lattice_of(element_type, on_device):
    """The lattice semi-structured elements of this type are walked on, or None."""
    lattice = _MACRO_LATTICE.get(str(element_type).upper())
    return lattice if not on_device or lattice in _DEVICE_LATTICES else None


def walk_plan(
    form,
    operation,
    element_type,
    n_nodes,
    geometry_mode,
    uses_current,
    uses_direction=False,
    *,
    on_device=False,
    line_table_points=0,
    closed_form=False,
):
    """The walk of `operation` over a mesh of this element.

    A form that reads a field stored per quadrature point walks elements only: the store
    is laid out for the micro elements as a mesh.

    `line_table_points`: the points of the rule its block integrates with by the 1D tables of a tensor-product
    basis, or 0.  On a device the block of a trilinear element with the rule of two points along each axis takes
    one point at a time: what all its points need at once, some 250 numbers, does not fit a thread's registers.
    """
    lattice = lattice_of(element_type, on_device)
    walks_lattice = lattice is not None and not quadrature_fields.quadrature_field_streams(form)
    return MacroTraversalPlan(
        operation,
        lattice if walks_lattice else "OneElement<%d>" % n_nodes,
        geometry_mode == "affine",
        bool(uses_current),
        bool(uses_direction),
        walks_lattice,
        on_device,
        on_device and line_table_points == 8 and lattice == "MacroHexahedron",
        closed_form,
        on_device and str(element_type).upper().startswith("PROTEUS_"),
    )


def walk_plans(
    form,
    form_name,
    element_type,
    n_nodes,
    geometry_mode,
    uses_current,
    uses_direction,
    on_device,
    line_table_points=0,
    closed_form=False,
):
    """The walk that is this form's mesh kernel: one, or none.

    None for a form that is not a deferred flux over the element: those keep the loop over
    elements of their own.
    """
    if (
        form.weak_form is None
        or form_name not in ("gradient", "apply") + _STEPS_FORMS
        or form_contraction(form) is FormContraction.POINTWISE
        or not form_is_integrated(form)
    ):
        return ()
    plan = walk_plan(
        form,
        form_name,
        element_type,
        n_nodes,
        geometry_mode,
        uses_current,
        uses_direction,
        on_device=on_device,
        line_table_points=line_table_points,
        closed_form=closed_form,
    )
    return (plan,) * bool(plan.macro_entries or plan.mesh_entries)


def replaced_loops(walks):
    """One per walk that is the kernel of a mesh of elements: the loop over elements it stands in for."""
    return tuple(entry for plan in walks for entry in plan.mesh_entries)
