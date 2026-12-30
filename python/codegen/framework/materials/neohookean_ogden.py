#!/usr/bin/env python3
from pathlib import Path

import sympy as sp

from sfem import gen


mu = gen.material_parameter("mu")
lmbda = gen.material_parameter("lmbda")
element = gen.VectorElement("Lagrange")
V = gen.FunctionSpace(element)


def _build_system(dim):
    system = gen.EquationSystemBuilder(dim)
    with gen.geometric_dimension_context(dim):
        u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)

        F = gen.variable(
            gen.Identity(dim) + gen.grad(u),
            name="F",
            qualifier=gen.DEFORMATION_GRADIENT,
        )
        J = gen.det(F)
        psi = (
            mu * (gen.inner(F, F) - dim) / 2
            - mu * sp.log(J)
            + lmbda * sp.log(J) ** 2 / 2
        )

        system.add_energy("", psi, fields=(u,), variables=(F,))
    return system.build()


systems = gen.EquationSystems()
for dim in (2, 3):
    systems.add(_build_system(dim))


material = gen.CodeGenerator(
    "neohookean_ogden",
    systems,
    # The default set plus the higher-order elements the V&V patch and mode
    # cases verify this material on.
    elements=gen.sfem_default_element_types() + ("TRI6", "HEX27", "PROTEUS_HEX27"),
    op_name="NeoHookeanOgden",
    parameter_defaults=(("mu", 1.0), ("lmbda", 1.0)),
    matrix_formats=("bsr", "block_diag_sym"),
    # The split apply is part of what this material ships, so it is declared
    # here rather than flipped at the call site -- the same reasoning as
    # linear_elasticity. It is what the BDF2 driver's Newton step applies
    # through: assemble the tangent once, apply it for every CG iteration.
    inexact_apply=True,
    # Newton's retry on the tangent projected to positive semidefinite per quadrature
    # point (solver.newton.tangent_projection): under compression it is indefinite, the
    # more so the closer to incompressible.
    tangent_projection=True,
)


if __name__ == "__main__":
    gen.run(material, Path(__file__).with_name("generated") / material.name)
