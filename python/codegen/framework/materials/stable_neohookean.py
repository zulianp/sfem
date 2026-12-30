#!/usr/bin/env python3
"""Stable Neo-Hookean (Smith, de Goes and Kim 2018), without the barrier-like logarithm:

    psi = mu/2 (F:F - d) + lmbda/2 (J - 1 - mu/lmbda)^2 - mu^2 / (2 lmbda)

Finite through J <= 0 and stress-free at rest. Its small-strain Lame parameters are mu and lmbda - mu.
"""
from pathlib import Path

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
        # lmbda/2 (J - 1 - mu/lmbda)^2 - mu^2/(2 lmbda), multiplied out: no division by lmbda.
        volume = gen.det(F) - 1
        psi = mu * (gen.inner(F, F) - dim) / 2 - mu * volume + lmbda * volume**2 / 2

        system.add_energy("", psi, fields=(u,), variables=(F,))
    return system.build()


systems = gen.EquationSystems()
systems.add(_build_system(3))


material = gen.CodeGenerator(
    "stable_neohookean",
    systems,
    elements=("TET4", "TET10", "HEX8"),
    op_name="StableNeoHookean",
    parameter_defaults=(("mu", 1.0), ("lmbda", 1.0)),
    matrix_formats=("bsr", "block_diag_sym"),
    inexact_apply=True,
    small_strain_lame=((1, 0), (1, 1)),
    # Newton's retry on the tangent projected to positive semidefinite per quadrature
    # point (solver.newton.tangent_projection).
    tangent_projection=True,
)


if __name__ == "__main__":
    gen.run(material, Path(__file__).with_name("generated") / material.name)
