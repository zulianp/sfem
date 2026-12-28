# Poisson problems

`poisson` solves `-div(kappa grad u) = s`, with `u` or its flux prescribed on the boundary, from a
YAML case:

```bash
poisson case.yaml [--set key.path=value]... [--dry-run]
```

`--set` overrides a key of the case; `--dry-run` prints the case as resolved and stops. The cases of
`workflows/poisson`: `poisson.yaml` (a cube between two values) and `checkerboard.yaml` (two
conductivities, a source in one of the blocks, multigrid). `workflows/poisson/poisson.sh` runs a case
and writes `u.xdmf` for ParaView; `bench.sh` times the operator's application.

```yaml
execution_space: host                    # or device, on one rank
mesh:
  box: {type: HEX8, n: [40, 40, 40]}
  sidesets:
    - {name: bottom, plane: {axis: z, at: min}}
    - {name: top, plane: {axis: z, at: max}}
material: {kappa: 2}
loads:
  source: {value: 1}
  neumann:
    - {type: sideset, format: name, name: top, value: 0.5, component: 0}
dirichlet_conditions:
  - {type: sideset, format: name, name: bottom, value: 0, component: 0}
solver:
  linear: {preconditioner: auto, rtol: 1e-8}
output: {path: output_poisson}
```

A misspelt key is an error. These sections are the playground's, and
[its reference](playground/case-reference.md) describes them: `execution_space`, `nccl`,
[`mesh`](playground/case-reference.md#mesh),
[`dirichlet_conditions`](playground/case-reference.md#dirichlet_conditions),
[`loads.neumann`](playground/case-reference.md#loads), `solver.linear` and `log`. The conditions have
one component, 0, and no `profile`: the problem has no time. What differs:

| Key | Default | Meaning |
|---|---|---|
| `material.type` | `Laplace` | An operator of a scalar field. On a semi-structured mesh whose macro elements are affine, `Laplace` takes its affine kernels. |
| `material.kappa` | `1` | The coefficient. |
| `material.blocks` | | `[{name, kappa}]`: the coefficient per block. The others take `material.kappa`, which has to be given then. |
| `loads.source.value` | `0` | `s`, constant. |
| `loads.source.blocks` | | `[{name, value}]`: the source of single blocks; the others keep `loads.source.value`. |
| `loads.neumann[].value` | | The flux `kappa du/dn` into the domain. |
| `dirichlet_conditions` | **required** | They fix the solution's constant. |
| `solver.linear.format` | `MF` | An assembled format (`CRS`, `SELL`, `DIA`, ...) runs on one rank and on the host; on the device only `CRS`, in a build with `SFEM_ENABLE_CUSPARSE`. |
| `solver.linear.rtol` | `1e-8`; float32 `1e-5` | On the residual, relative to that of the prescribed values alone. CG stops on `sqrt(r . z)`, `z` the preconditioned residual; where the residual is not there yet, it goes on with what is left. |
| `solver.linear.max_it` | `10000` | Of the whole solve, also where CG goes on. |
| `output.path` | none | `<path>/mesh` and `<path>/out/u.000000000.float64`: on a semi-structured mesh its micro elements; on several ranks one mesh and one field, written by all. |

The run prints the elements, dofs, iterations, the relative residual, and the times of the set-up and
the solve. It fails where the residual stays above `rtol`; the output is written all the same. Where rounding
keeps the residual above a tight `rtol`, 1e-6 is enough: the coordinates are in single precision. And where a
further solve would only change the last digits of `u`, the solution is as good as `real_t` allows, whatever its
residual.

In a float32 build the residual's rounding grows with the square of the cells along a side and of the elements'
aspect. On a box 50 times flatter than wide, 16 cells through its thickness, the solution is 2 % off, and the run
says that it did not converge: use float64 there.

A semi-structured mesh (`mesh.semistructured_level`) is not a refined one: its elements are those of
`mesh.box` or `mesh.path`, HEX8 or TET4, each with a lattice of nodes, and the operator works on them as
a whole. The number of dofs is that of the lattices. `mesh.basis` is `micro`; it runs on several ranks.

On any mesh, `solver.linear.preconditioner: amg` preconditions CG with one cycle of algebraic multigrid, on one
rank.

Geometric multigrid over the levels of the lattice solves the problem by itself, or preconditions CG
with one cycle:

```yaml
mesh: {box: {type: HEX8, n: [20, 20, 20]}, semistructured_level: 8}
solver:
  linear:
    type: multigrid              # or: type: cg, preconditioner: multigrid
    rtol: 1e-8
    multigrid: {smoother: chebyshev, smoothing_steps: 5, cycle: V, coarse_format: MF}
```

Iterations of 4 x 4 x 4 cells with a lattice of the level in each, `rtol` 1e-8. The box is a unit cube or a
quarter as high; `u` is 0 on two of its faces, with a source and fluxes on two others:

| Elements | Solver | Cube, level 2 | 4 | 8 | 16 | Flat, level 2 | 4 | 8 | 16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HEX8 | CG, `jacobi` | 31 | 61 | 120 | 248 | 76 | 165 | 335 | 674 |
| HEX8 | `multigrid` | 5 | 5 | 5 | 5 | 9 | 11 | 11 | 12 |
| HEX8 | `multigrid`, `smoother: jacobi` | 5 | 5 | 6 | 6 | 31 | 37 | 38 | 39 |
| HEX8 | CG, `multigrid` | 3 | 3 | 3 | 3 | 5 | 6 | 6 | 6 |
| TET4 | CG, `jacobi` | 67 | 138 | 284 | 571 | 110 | 245 | 513 | 1058 |
| TET4 | `multigrid` | 6 | 6 | 7 | 7 | 10 | 18 | 22 | 29 |
| TET4 | `multigrid`, `smoother: jacobi` | 8 | 10 | 10 | 11 | 29 | 44 | 52 | 63 |
| TET4 | CG, `multigrid` | 4 | 4 | 4 | 4 | 6 | 8 | 10 | 11 |

Choose macro elements close to cubes, with `mesh.box.n` or in the mesh of `path`: their lattice has the same
number of cells in every direction, so its elements are as flat as they are. The smoother hardly reduces what
alternates along the wide directions, and the cycles grow with the square of the ratio of width to thickness.
A box of 1 x 1 and thickness `t` with 4 x 4 x 4 HEX8 of level 4, fixed on a narrow side:

| Width : thickness of an element | 4 | 10 | 20 | 50 |
|---|---:|---:|---:|---:|
| `multigrid` | 13 | 89 | 361 | 2266 |
| CG, `multigrid` | 6 | 15 | 29 | 71 |

The last box with `n: [1, 16, 16]` (21,125 dofs, not 4,913) takes 8 cycles, or 4 iterations of CG.

On flat tetrahedra the cycles grow with the level. CG with a multigrid cycle is then the better choice. The
micro elements of a tetrahedron are the least flat when the diagonal between the middles of its edges 0-2 and 1-3
is the shortest of the three: those of `mesh.box` are numbered so, a mesh from `path` is taken as it is.

The levels end at the elements of the mesh itself, which CG solves: `mesh.box.n` or the mesh in `path` should be
coarse, and `semistructured_level` a power of two.
