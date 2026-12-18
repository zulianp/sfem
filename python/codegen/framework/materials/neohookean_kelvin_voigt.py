#!/usr/bin/env python3
"""Compressible neo-Hookean elasticity with a variational Kelvin-Voigt viscosity.

The whole material is one energy, so the generated operator has a value for a
line search and a symmetric tangent that can be projected to positive
semidefinite (`tangent_projection`) -- which is what an incremental-potential
solver needs (the augmented-Lagrangian self-contact solver, `ALBody`).
`mooney_rivlin_kelvin_voigt` carries its viscosity as a residual instead, and
has neither.

The energy density of a step is

    psi(F) + phi(Ed) / s,
    psi = mu / 2 (|F|^2 - d) - mu log J + lambda / 2 log^2 J      (as neohookean_ogden)
    phi = eta_s |Ed|^2 + (eta_b - 2 eta_s / d) / 2 tr(Ed)^2

with `s` the time scheme's shift and `Ed` the discrete strain rate dC/dt / 2.
The rate of the deformation gradient is the scheme's, `gen.grad(gen.dt(u))`,
which is `s grad(u) + grad(z)` with `z` the scheme's history; restated on F it
is `Fdot = s F + Z` with `Z = grad(z) - s I`, and

    Ed = sym(F^T Fdot) - Fdot^T Fdot / (2 s) = (s C - Z^T Z / s) / 2.

Writing the rate on F keeps the energy a function of the one staged variable
plus a history stream, which is what the energy path lowers.  Ed is affine in
C = F^T F with a history fixed over the step, so its variation is
s sym(F^T dF) and the force of phi / s is exactly F Sv(Ed),
Sv = 2 eta_s Ed + (eta_b - 2 eta_s / d) tr(Ed) I: the Kelvin-Voigt stress, with
no term of the discretisation in it, and phi / s is convex in C.  Under
backward Euler (Z = -F_n / dt) Ed is (C - C_n) / (2 dt) exactly; under a
multistep method of higher order it differs from the rate of C by
O(dt |Fdot|^2), so the order of the scheme is kept.
"""
from pathlib import Path

import sympy as sp

from sfem import gen
from codegen.framework.symbolic.fields import QuadratureField


mu = gen.material_parameter("mu")
lmbda = gen.material_parameter("lmbda")
eta_s = gen.material_parameter("eta_s")
eta_b = gen.material_parameter("eta_b")
shift = gen.material_parameter("kv_shift")
HISTORY = "kv_rate_offset"
element = gen.VectorElement("Lagrange", degree=1)
V = gen.FunctionSpace(element)


def _neohookean(F, dim):
    J = gen.det(F)
    return mu * (gen.inner(F, F) - dim) / 2 - mu * sp.log(J) + lmbda * sp.log(J) ** 2 / 2


def _kelvin_voigt(F, dim):
    Fv = F.value
    H = QuadratureField(HISTORY, dim).value
    Ed = (shift * Fv.T * Fv + H) / 2
    trEd = sum(Ed[i, i] for i in range(dim))
    phi = eta_s * gen.inner(Ed, Ed) + (eta_b - 2 * eta_s / dim) / 2 * trEd**2
    return phi / shift


def _build_system(dim):
    system = gen.EquationSystemBuilder(dim)
    with gen.geometric_dimension_context(dim):
        u = gen.Function(V, "u", qualifier=gen.DISPLACEMENT)
        F = gen.variable(
            gen.Identity(dim) + gen.grad(u),
            name="F",
            qualifier=gen.DEFORMATION_GRADIENT,
        )
        psi = _neohookean(F, dim) + _kelvin_voigt(F, dim)
        system.add_energy("", psi, fields=(u,), variables=(F,))
    return system.build()


systems = gen.EquationSystems()
for dim in (2, 3):
    systems.add(_build_system(dim))


material = gen.CodeGenerator(
    "neohookean_kelvin_voigt",
    systems,
    elements=gen.sfem_default_element_types(),
    # The rate's history lives at one rule's points, and TET10's affine and
    # isoparametric routes integrate with different rules: pinned to the
    # isoparametric one, as `mooney_rivlin_prony` does.
    quadrature_settings=(("TET10", 4),),
    op_name="GeneratedNeoHookeanKelvinVoigt",
    parameter_defaults=(
        ("lmbda", 1.0),
        ("mu", 1.0),
        ("eta_s", 0.1),
        ("eta_b", 0.0),
        ("kv_shift", 1.0),
    ),
    # The block diagonal for a block-Jacobi preconditioner.
    matrix_formats=("bsr", "block_diag_sym"),
    # Projected Newton: the assembly on the tangent projected to positive
    # semidefinite per quadrature point, beside the exact one (BSR and block
    # diagonal).
    tangent_projection=True,
)


if __name__ == "__main__":
    gen.run(material, Path(__file__).with_name("generated") / material.name)
