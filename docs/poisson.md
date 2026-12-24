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
material: {type: GeneratedLaplace, kappa: 2}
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
| `material.type` | `GeneratedLaplace` | An operator of a scalar field. |
| `material.kappa` | `1` | The coefficient. |
| `material.blocks` | | `[{name, kappa}]`: the coefficient per block. Every block of the mesh is listed; one without `kappa` takes `material.kappa`. |
| `loads.source.value` | `0` | `s`, constant. |
| `loads.source.blocks` | | `[{name, value}]`: the source of single blocks; the others keep `loads.source.value`. |
| `loads.neumann[].value` | | The flux `kappa du/dn` into the domain. |
| `dirichlet_conditions` | **required** | They fix the solution's constant. |
| `solver.linear.format` | `MF` | An assembled format (`CRS`, `SELL`, `DIA`, ...) runs on one rank and on the host; on the device only `CRS`, in a build with `SFEM_ENABLE_CUSPARSE`. |
| `solver.linear.rtol` | `1e-8` | On the residual, relative to that of the prescribed values alone. |
| `solver.linear.max_it` | `10000` | |
| `output.path` | none | `<path>/mesh` and `<path>/out/u.000000000.float64`. Under MPI for a mesh read from a `path`. |

The run prints the elements, dofs, iterations, the relative residual, and the times of the set-up and
the solve. It fails where the solver stops short of its tolerance; the output is written all the same.

A refined mesh (`mesh.refine`) is of HEX8 elements with `mesh.basis: micro`: `GeneratedLaplace` has no
kernels for refined TET4 or for `high_order`.

`preconditioner: multigrid` (one V-cycle over the levels of the macro elements) needs `mesh.refine`.
On cubes its iterations do not grow with the refinement, where Jacobi's double with each halving of the
element size. On flat elements they grow, more slowly than Jacobi's.
