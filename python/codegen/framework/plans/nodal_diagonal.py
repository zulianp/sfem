"""Which kernels form the nodes' own blocks of an element matrix, and from what.

A Jacobi or block-Jacobi smoother reads nothing else of the matrix: ``NC (NC + 1) / 2``
numbers per node, or ``NC``.  Taken out of the assembled element matrix they cost all of
it.  Here they are a nodal output like a gradient's, and their kernel has a gradient's
shape: a block of elements side by side, the tangent at each point, one contraction.

The contraction is with products of two derivatives of the *same* basis function,
``d_i(phi_a) d_j(phi_a)``, which are symmetric in the axes.  So a point contributes one
number per pair of axes ``i <= j`` and per entry of the block (`pulled_back_tangent`), and
the elements differ only in how they sum those over the points: a shape function at a time
on a simplex, one direction at a time on a tensor product, not at all where the geometry
is affine and the flux linear (`AffineModeKernelPlan.diagonal`).
"""

from dataclasses import dataclass

import sympy as sp

from codegen.framework.plans.macro_traversal import lattice_of

#: The operations.  The blocks of a tangent projected to positive semidefinite at every point
#: (`hessian_block_diag_sym_psd`) are the assembly's: the projection is most of their cost.
_OPERATIONS = ("hessian_diag", "hessian_block_diag_sym")


def diagonal_entries(operation, n_components):
    """The entries of a node's block, as pairs of components, in the order they are stored."""
    if operation == "hessian_diag":
        return tuple((c, c) for c in range(n_components))
    return tuple((c, d) for c in range(n_components) for d in range(c, n_components))


def axis_pairs(dim):
    """The pairs of axes ``i <= j``, in the order the contractions take them."""
    return tuple((i, j) for i in range(dim) for j in range(i, dim))


@dataclass(frozen=True)
class NodalDiagonalPlan:
    """One of those kernels, for one form on one element."""

    operation: str
    entries: tuple


def nodal_diagonal_plans(form, matrix_formats, *, by_points=False):
    """The kernels this form publishes: none where it publishes no diagonal blocks.

    A scalar field's blocks are its diagonal: it needs no second kernel for that.  Nor has
    the kernel of the blocks an element whose blocks are formed `by_points`.
    """
    if form.name != "apply" or form.weak_form is None or "block_diag_sym" not in matrix_formats:
        return ()
    components = int(form.weak_form.n_field_components)
    return tuple(
        NodalDiagonalPlan(operation, diagonal_entries(operation, components))
        for operation in _OPERATIONS
        if (components > 1 or operation != "hessian_diag") and not (by_points and operation == "hessian_block_diag_sym")
    )


def forms_blocks_by_points(admitted, element_type, closed_form):
    """Whether a device forms this element's diagonal blocks a thread per point, from the points'
    tangents, where it can (`admitted`, `direct_assembly.block_diagonal_admits`): an element of high
    order integrating in curved geometry.  The others have a closed form, or walk macro elements."""
    return bool(admitted and not closed_form and not lattice_of(element_type, on_device=True))


def tangent_entries(plan, dim):
    """The entries ``((c, e), (d, f))`` of the point's tangent the blocks need."""
    return tuple(
        ((c, e), (d, f)) for c, d in plan.entries for e in range(dim) for f in range(dim)
    )


def pulled_back_tangent(plan, tangent, adjugate, dim):
    """``sum_ef adj[i][e] D[(c, e), (d, f)] adj[j][f]``, and its transpose in ``(i, j)`` added
    for ``i < j``, for every entry ``(c, d)`` and pair of axes: straight-line steps, then the
    outputs, entry by entry, each a multiple and what it multiplies.

    `tangent` maps the entries of `tangent_entries` to a symbol, or to zero where the material
    has none.  A diagonal entry's ``D`` is symmetric, and so its transpose is itself.
    """
    steps, outputs = [], []
    for c, d in plan.entries:
        half = {}
        for i in range(dim):
            for f in range(dim):
                terms = [adjugate(i, e) * tangent[(c, e), (d, f)] for e in range(dim)]
                symbol = sp.Symbol("half_%d%d_%d%d" % (c, d, i, f))
                expression = sp.Add(*terms)
                half[i, f] = symbol if expression != 0 else expression
                if expression != 0:
                    steps.append((symbol, expression))

        def pair(i, j):
            return sp.Add(*(half[i, f] * adjugate(j, f) for f in range(dim)))

        for i, j in axis_pairs(dim):
            if i == j:
                outputs.append((1, pair(i, i)))
            elif c == d:
                outputs.append((2, pair(i, j)))
            else:
                outputs.append((1, pair(i, j) + pair(j, i)))
    return tuple(steps), tuple(outputs)
