# A learned optimizer for SFEM's time steps

An adaptation of NeDO, the Neural Deformable Optimizer ([code](https://github.com/zhojyu/nedo)), to
SFEM. A small graph network takes Newton's place in an implicit time step: it reads the gradient of
the incremental potential at the nodes and proposes the next update of the displacement,

$$x^{k+1} = x^k + e^{s^k} d^k, \qquad (d^k, s^k) = \mathrm{net}_\theta(\nabla G(x^k), \text{history}),$$

one gradient per iteration, no Hessian and no linear solve. It is trained without data: the loss is
$G(x^{k+1})$ itself, on simulations the network advances.

## What is SFEM's and what is new

| | |
|---|---|
| Meshes, materials, loads, conditions, time stepping, output | SFEM: the case is a [Playground](../../docs/playground/case-reference.md) file |
| $G$, $\nabla G$ | SFEM: `Function` with `dynamics: {scheme: bdf2, max_order: 1}` (implicit Euler) |
| The derivative of the loss | SFEM's $\nabla G(x^{k+1})$, chained by hand through $e^{s} d$; autodiff covers the network only |
| `src/ml_Network` | the network, LibTorch |
| `src/ml_NeuralSolver` | a `NonlinearSolver`: the network alone, behind `Stepper::set_solver` |
| `src/ml_StepStart` | NeDO's velocity damping and starting guess (`ml_run --damping`, `--start`), through the Stepper's hooks |
| `src/ml_CascadeSolver` | a `NonlinearSolver`: the network until the residual has dropped by a given factor, then the case's Newton |
| `src/ml_Trainer`, `src/ml_Muon` | the episode pool and the optimizer |

Everything that runs is C++. Python delivers LibTorch (its wheel has the Metal and CUDA backends)
and three helper scripts: `scripts/import_weights.py` converts the authors' checkpoints,
`scripts/nedo_beam.py` writes the mesh of their beams,
`tests/reference_from_nedo.py` writes the reference values `ml_test` compares with.

Changes the spike made in the library: `Stepper::set_solver`, NeDO's material
`GeneratedStableNeoHookean`, and `solver.linear.preconditioner:
block_jacobi` (the 3 × 3 diagonal blocks), the baseline it is measured against.

## Build and run

```bash
spikes/ml/scripts/setup_laptop.sh            # Mac: Metal; into ../sfem-workspace/ml
uenv run --view=default prgenv-gnu/24.11:v2 -- spikes/ml/scripts/setup_alps.sh $SCRATCH/sfem-ml

ml_train   cases/train.yaml --out runs/a --device mps      # or cuda, cpu; --resume runs/a goes on
ml_run     cases/cantilever.yaml --weights runs/a/weights.pt
ml_run     cases/cantilever.yaml --weights runs/a/weights.pt --solver cascade --rtol 0.1
ml_compare cases/cantilever.yaml --weights runs/a/weights.pt --budgets 10,30 --switches 0.5,1e-1
sbatch -A <account> spikes/ml/scripts/train_alps.sbatch $SCRATCH/sfem-ml train.yaml runs/a
```

- **Laptop**: SFEM evaluates the gradients on the CPU in double precision, the network runs on the
  GPU in single (Metal has no other).
- **Alps**: `--device cuda --set execution_space=device`: both on the GPU. The network reads SFEM's
  device buffers in place.

`cases/train.yaml` documents the training's parameters.

## NeDO's own examples

`cases/nedo/` holds three of the authors' five volumetric examples, with their mesh, material, time step, damping
and starting guess. Compared with the authors' code (unmodified, on a GH200, single precision) and,
for the beam, with a converged Newton solve in double precision written apart from both codes. The authors' weights
(2026-12-05) in all.

```bash
PYTHONPATH=external/smesh/python/smesh spikes/ml/scripts/nedo_beam.py <nedo>/examples/configs/beam-stiffness-ratio.yaml beam-stiffness-ratio
ml_run spikes/ml/cases/nedo/beam-stiffness-ratio.yaml --weights nedo-2026-12-05.pt --iterations 15 --start adaptive --damping 8 \
       --set mesh.path=$PWD/beam-stiffness-ratio
```

**beam-stiffness-ratio**: a cantilever of 10 kPa and 1 MPa bands, 384 TET4, 459 dofs, deflected by 588 mm. SFEM's
Newton agrees with the reference to 3e-5 mm. Mean node error against it at t = 2 s, and the mean distance
between the two codes over all frames:

| iterations per step | this spike | NeDO's code | between them | the paper's Fig. 27a |
|---:|---:|---:|---:|---:|
| 5 | 79.7 mm | 79.4 mm | 0.8 mm | 5.7 mm |
| 10 | 20.1 mm | 20.9 mm | 1.2 mm | 3.1 mm |
| 15 | 5.3 mm | 5.3 mm | 0.5 mm | 1.0 mm |
| 30 | 0.31 mm | 0.35 mm | 0.3 mm | |

The figure's beam is not the published example's (it is drawn shorter and thicker, on a finer mesh), and its
setup is not given.

**teapot-flat, teapot-random**: 6 288 TET4, 4 530 dofs, released from a flattened state and from random vertex
positions. Both codes return to the rest shape, to 0.04 mm and better; from the random start the free bodies
end up in different places. SFEM's Newton recovers the flattened one as well, with one step cut in half.

Not here yet: `beam-mass-ratio` (a density per block), `squishy-ball` (contact in the potential). The ten
cloth examples need a shell model.

## Results so far

Cantilever (HEX8, Neo-Hookean, E = 1e5 unless said, 10 steps). One network, trained on a GH200 for
100 000 steps (11 min). Newton: CG with block Jacobi, to rtol 1e-6. Energy gap: the part of the
step's decrease of $G$ still missing, geometric mean over the steps, the worst step in brackets;
Newton's is at round-off (1e-14) throughout. Time: median per step.

**The network alone, 30 iterations.** GH200: SFEM and the network on the GPU. M1 Max: SFEM on 8
threads, the network on the GPU.

| dofs | dt | energy gap | GH200, network | Newton | M1 Max, network | Newton |
|---:|---|---:|---:|---:|---:|---:|
| 1 275 | 1/300 | 5e-14 (1e-13) | 21.9 ms | 4.3 ms | 54 ms | 9.5 ms |
| 8 019 | 1/300 | 4e-13 (2e-12) | 21.4 ms | 4.6 ms | 87 ms | 26 ms |
| 56 355 | 1/300 | 4e-9 (4e-8) | 33.6 ms | 7.1 ms | 249 ms | 100 ms |
| 421 443 | 1/300 | 1e-3 (6e2) | 164 ms | 33.6 ms | | |
| 1 275 | 1/60 | 3e-7 (2e-6) | 21.9 ms | 5.0 ms | 55 ms | 15 ms |
| 8 019 | 1/60 | 2e-3 (5e-3) | 21.1 ms | 7.8 ms | 90 ms | 53 ms |
| 56 355 | 1/60 | 0.25 (0.7) | 34.0 ms | 15.2 ms | 253 ms | 258 ms |
| 421 443 | 1/60 | 0.86 (1.1) | 164 ms | 103 ms | | |

- At dt = 1/300, the step NeDO is trained at, the network solves up to 56 355 dofs well. At 1/60 it
  is accurate on the coarse mesh only: at a fixed number of iterations it loses accuracy with the
  mesh size and the time step.
- At 421 443 dofs and 1/300 some steps blow up (a gap above 1 is an energy above the start's). The
  authors' weights do not (2e-4, worst 3e-4).
- Newton is more accurate everywhere, and 2.5 to 6 times faster wherever the gap is below 1e-6.

### The cascade

The network runs until the residual is `--rtol` (0.1) times the step's first, at most 30 iterations;
Newton finishes to its own tolerance, still relative to the step's start. The network's state is
dropped when it raised the energy, and Newton starts over from the step's start when it fails from it.

GH200, median ms per step; "reached": the steps in which the network met the reduction.

| dofs | E, dt | Newton its / CG its | ms | network its | reached | then Newton its / CG its | ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 275 | 1e5, 1/300 | 2.9 / 8 | 4.3 | 5.6 | 10/10 | 2.0 / 8 | 8.0 |
| 8 019 | 1e5, 1/300 | 3.0 / 19 | 4.6 | 7.6 | 10/10 | 3.0 / 22 | 11.1 |
| 56 355 | 1e5, 1/300 | 3.0 / 39 | 7.1 | 10.5 | 10/10 | 3.0 / 45 | 19.1 |
| 421 443 | 1e5, 1/300 | 3.0 / 80 | 33.6 | 20.8 | 8/10 | 3.0 / 88 | 135 |
| 1 275 | 1e5, 1/60 | 3.0 / 51 | 5.0 | 9.9 | 10/10 | 3.0 / 56 | 13.0 |
| 8 019 | 1e5, 1/60 | 3.7 / 128 | 7.8 | 29.8 | 3/10 | 3.0 / 107 | 27.6 |
| 56 355 | 1e5, 1/60 | 4.0 / 285 | 15.2 | 30 | 0/10 | 4.0 / 276 | 49.6 |
| 421 443 | 1e5, 1/60 | 4.0 / 577 | 103 | 30 | 0/10 | 4.0 / 535 | 262 |
| 1 275 | 1e4, 1/10 | 5.3 / 157 | 9.1 | 20.6 | 7/10 | 3.4 / 113 | 19.1 |
| 8 019 | 1e4, 1/10 | 5.9 / 354 | 12.6 | 30 | 0/10 | 4.5 / 266 | 32.5 |
| 56 355 | 1e4, 1/10 | 5.9 / 628 | 25.2 | 30 | 0/10 | 5.8 / 668 | 66.2 |
| 421 443 | 1e4, 1/10 | 4.5 / 977 | 177 | 30 | 0/12 | 4.5 / 976 | 351 |

- It is slower than Newton alone in every row.
- It takes most work off Newton on small meshes with hard steps (E = 1e4, dt = 1/10): up to two of
  five iterations and a quarter of the CG iterations.
- At dt = 1/300 the network reaches the switch at almost every step, but Newton needs three
  iterations with or without it: there is little left to save.
- On fine meshes with hard steps it does harm: Newton started over in 4 of 10 solves at 56 355 dofs
  and in 8 of 12 at 421 443. E = 1e4 with dt = 1/10 is outside the range of time steps it is
  trained on.

## Limits

- One rank, three displacement dofs per node.
- Training: implicit Euler, conditions constant in time, no contact.
- `ml_run` accepts a step after a fixed number of iterations, as the network is trained; `--rtol`
  makes it a tolerance, and a step that misses it is cut back.
