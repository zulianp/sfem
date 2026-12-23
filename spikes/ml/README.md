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
| `src/ml_FusedNetwork`, `src/cuda/` | the network as four CUDA kernels, for `ml_NeuralSolver` on an H100, H200 or GH200 |
| `src/ml_StepStart` | NeDO's velocity damping and starting guess (`ml_run --damping`, `--start`), through the Stepper's hooks |
| `src/ml_CascadeSolver` | a `NonlinearSolver`: the network until the residual has dropped by a given factor, then the case's Newton |
| `src/ml_Trainer`, `src/ml_Muon` | the episode pool and the optimizer |

Everything that runs is C++. Python delivers LibTorch (its wheel has the Metal and CUDA backends)
and three helper scripts: `scripts/import_weights.py` converts the authors' checkpoints,
`scripts/nedo_beam.py` writes the mesh of their beams,
`tests/reference_from_nedo.py` writes the reference values `ml_test` compares with.

Changes the spike made in the library: `Stepper::set_solver`, NeDO's material
`GeneratedStableNeoHookean`, a density per block (`dynamics.blocks`, `loads.body_force.blocks`), and
the 3 × 3 diagonal blocks as preconditioner (`solver.linear.preconditioner: block_jacobi`, the default for
3 dofs per node), the baseline it is measured against.

## Build and run

```bash
spikes/ml/scripts/setup_laptop.sh            # Mac: Metal; into ../sfem-workspace/ml
uenv run --view=default prgenv-gnu/24.11:v2 -- spikes/ml/scripts/setup_alps.sh $SCRATCH/sfem-ml

ml_train   cases/train.yaml --out runs/a --device mps      # or cuda, cpu; --resume runs/a goes on
ml_run     cases/cantilever.yaml --weights runs/a/weights.pt
ml_run     cases/cantilever.yaml --weights runs/a/weights.pt --solver cascade --rtol 0.1
ml_compare cases/cantilever.yaml --weights runs/a/weights.pt --budgets 10,30 --switches 0.5,1e-1 --formats BSR,INEXACT
sbatch -A <account> spikes/ml/scripts/train_alps.sbatch $SCRATCH/sfem-ml train.yaml runs/a
```

- **Laptop**: SFEM evaluates the gradients on the CPU in double precision, the network runs on the
  GPU in single (Metal has no other).
- **Alps**: `--device cuda --set execution_space=device`: both on the GPU. The network reads SFEM's
  device buffers in place and runs in its fused kernels; `ml_run --fused 0` runs it in LibTorch, which
  also does the training and every other GPU.

`cases/train.yaml` documents the training's parameters.

## NeDO's own examples

`cases/nedo/` holds four of the authors' five volumetric examples, with their mesh, material, time step, damping
and starting guess. Compared with the authors' code (unmodified, on a GH200, single precision) and,
for the beams, with a converged Newton solve in double precision written apart from both codes. The authors' weights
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

**beam-mass-ratio**: the same beam hanging, bands of 10 and 1 000 kg/m³, stretched by 7.2 mm at most. SFEM's Newton agrees
with the reference to 3e-6 mm. Mean node error against it over all frames:

| iterations per step | this spike | NeDO's code | between them |
|---:|---:|---:|---:|
| 5 | 0.316 mm | 0.331 mm | 0.030 mm |
| 10 | 0.072 mm | 0.082 mm | 0.018 mm |
| 15 | 0.037 mm | 0.034 mm | 0.016 mm |
| 30 | 0.007 mm | 0.009 mm | 0.004 mm |

The fused kernels, in half precision as the authors', leave the same errors: 5.5 mm at t = 2 s with 15 iterations
on the stiffness beam, 0.031 mm over all frames on the mass beam.

**Time.** The stiffness beam and its uniform refinements on a GH200, ms per step, steps 120 to 240, median of 3 runs, both
codes on the same node:

| dofs | iterations | LibTorch | fused kernels | NeDO's code | fused / NeDO's |
|---:|---:|---:|---:|---:|---:|
| 459 | 15 | 10.9 | 1.06 | 0.91 | 1.16 |
| 459 | 100 | 70.7 | 5.73 | 5.28 | 1.08 |
| 2 475 | 15 | 11.0 | 1.15 | 0.92 | 1.24 |
| 15 795 | 15 | 11.5 | 1.16 | 0.99 | 1.17 |
| 111 843 | 15 | 21.9 | 2.05 | 2.30 | 0.89 |
| 839 619 | 15 | 118 | 9.52 | 11.5 | 0.83 |

(LibTorch: measured before SFEM kept the body force's load instead of assembling it at every gradient.) The solve is one
CUDA graph, a loop that stops itself, as in the authors' code: the update, SFEM's gradient and the residual's judgement run
without the host. It is recorded once per solve where every operator and condition allows it
(`Function::gradient_recordable`); otherwise, and with `--recorded 0`, the kernels are launched one by one, to the same
result. What is left on the small meshes is a fixed cost per step: recording the graph (some 40 µs) and the time scheme's
own launches.

**teapot-flat, teapot-random**: 6 288 TET4, 4 530 dofs, released from a flattened state and from random vertex
positions. Both codes return to the rest shape, to 0.04 mm and better; from the random start the free bodies
end up in different places. SFEM's Newton recovers the flattened one as well, with one step cut in half.

Not here yet: `squishy-ball` (contact in the potential). The ten
cloth examples need a shell model.

## Results so far

Cantilever (HEX8, Neo-Hookean, E = 1e5 unless said, 10 steps). One network, trained on a GH200 for
100 000 steps (11 min). Newton: CG with block Jacobi, to rtol 1e-6, with the tangent format that is fastest
on the machine: stored at the integration points in single precision (`solver.linear.format: INEXACT`) on the
GH200, assembled (`BSR`) on the laptop. Energy gap: the part of the
step's decrease of $G$ still missing, geometric mean over the steps, the worst step in brackets;
Newton's is at round-off (1e-14) throughout. Time: median per step.

**The network alone, 30 iterations.** GH200: SFEM and the network (fused kernels) on the GPU. M1 Max: SFEM on 8
threads, the network on the GPU.

| dofs | dt | energy gap | GH200, network | Newton | M1 Max, network | Newton |
|---:|---|---:|---:|---:|---:|---:|
| 1 275 | 1/300 | 5e-14 (1e-13) | 2.3 ms | 2.9 ms | 54 ms | 9.5 ms |
| 8 019 | 1/300 | 4e-13 (5e-12) | 2.5 ms | 3.2 ms | 87 ms | 26 ms |
| 56 355 | 1/300 | 2e-9 (6e-8) | 3.1 ms | 4.2 ms | 249 ms | 100 ms |
| 421 443 | 1/300 | 1e-3 (3e1) | 12.6 ms | 15.5 ms | | |
| 1 275 | 1/60 | 2e-7 (1e-6) | 2.3 ms | 3.8 ms | 55 ms | 15 ms |
| 8 019 | 1/60 | 2e-3 (3e-3) | 2.5 ms | 6.6 ms | 90 ms | 53 ms |
| 56 355 | 1/60 | 0.27 (1.2) | 3.3 ms | 11.5 ms | 253 ms | 258 ms |
| 421 443 | 1/60 | 0.78 (1.1) | 13.4 ms | 69.7 ms | | |

Newton by tangent format, GH200, ms per step at rtol 1e-6, the CG iterations equal to 0.3 %:

| dofs | dt | CG its | BSR | matrix-free | stored |
|---:|---|---:|---:|---:|---:|
| 1 275 | 1/300 | 8 | 4.2 | 3.3 | 2.9 |
| 8 019 | 1/300 | 19 | 4.5 | 3.9 | 3.2 |
| 56 355 | 1/300 | 39 | 6.9 | 5.3 | 4.2 |
| 421 443 | 1/300 | 80 | 31.7 | 26.2 | 15.5 |
| 1 275 | 1/60 | 51 | 4.8 | 5.3 | 3.8 |
| 8 019 | 1/60 | 128 | 7.6 | 10.4 | 6.6 |
| 56 355 | 1/60 | 285 | 14.9 | 20.2 | 11.5 |
| 421 443 | 1/60 | 577 | 101 | 145 | 69.7 |

- At dt = 1/300, the step NeDO is trained at, the network solves up to 56 355 dofs well. At 1/60 it
  is accurate on the coarse mesh only: at a fixed number of iterations it loses accuracy with the
  mesh size and the time step.
- At 421 443 dofs and 1/300 some steps blow up (a gap above 1 is an energy above the start's). The
  authors' weights do not (2e-4, worst 3e-4).
- The times above are not at equal accuracy. Accuracy against time on the GH200, both solvers stopped earlier
  (energy gap @ ms per step; Newton 1: one iteration, CG capped at 10 or 30; Newton 2: to rtol 1e-3):

| dofs | dt | network, 10 its | 20 its | 30 its | Newton 1, 10 CG its | 30 CG its | Newton 2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 275 | 1/300 | 1e-7 @ 0.8 | 5e-12 @ 1.5 | 5e-14 @ 2.3 | 2e-10 @ 1.2 | 2e-10 @ 1.4 | 7e-11 @ 1.9 |
| 8 019 | 1/300 | 1e-6 @ 0.9 | 5e-10 @ 1.7 | 4e-13 @ 2.5 | 2e-8 @ 1.2 | 9e-10 @ 1.6 | 7e-11 @ 2.1 |
| 56 355 | 1/300 | 2e-2 @ 1.1 | 3e-7 @ 2.1 | 3e-9 @ 3.2 | 7e-6 @ 1.4 | 2e-9 @ 1.9 | 2e-10 @ 2.8 |
| 421 443 | 1/300 | 0.2 @ 4.4 | 3e-3 @ 8.5 | 8e-4 @ 12.6 | 2e-4 @ 3.6 | 2e-7 @ 5.6 | 3e-10 @ 9.9 |
| 1 275 | 1/60 | 4e-3 @ 0.8 | 9e-6 @ 1.6 | 2e-7 @ 2.3 | 4e-4 @ 1.2 | 6e-6 @ 1.5 | 1e-9 @ 2.6 |
| 8 019 | 1/60 | 0.1 @ 0.9 | 1e-2 @ 1.7 | 2e-3 @ 2.5 | 6e-3 @ 1.2 | 4e-5 @ 1.6 | 2e-9 @ 3.4 |

  At 1/300 the network is ahead on the coarsest mesh and about level at 8 019 dofs; from 56 355 dofs on Newton is
  ahead. At 1/60 the two are level on the coarsest mesh and Newton is ahead on the others. Below about 1.2 ms, the
  least a Newton iteration takes, there is only the network. On the M1 Max Newton is ahead throughout.

### The cascade

The network runs until the residual is `--rtol` (0.1) times the step's first, at most 30 iterations;
Newton finishes to its own tolerance, still relative to the step's start. The network's state is
dropped when it raised the energy, and Newton starts over from the step's start when it fails from it.

GH200, fused kernels, median ms per step; "reached": the steps in which the network met the reduction.

| dofs | E, dt | Newton its / CG its | ms | network its | reached | then Newton its / CG its | ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 275 | 1e5, 1/300 | 2.9 / 8 | 2.9 | 5.6 | 10/10 | 2.0 / 8 | 3.1 |
| 8 019 | 1e5, 1/300 | 3.0 / 19 | 3.2 | 7.8 | 10/10 | 3.0 / 21 | 4.5 |
| 56 355 | 1e5, 1/300 | 3.0 / 39 | 4.2 | 10.1 | 10/10 | 3.0 / 45 | 6.0 |
| 421 443 | 1e5, 1/300 | 3.0 / 80 | 15.5 | 26.3 | 5/10 | 3.1 / 89 | 29.0 |
| 1 275 | 1e5, 1/60 | 3.0 / 51 | 3.8 | 9.9 | 10/10 | 3.0 / 56 | 5.2 |
| 8 019 | 1e5, 1/60 | 3.7 / 128 | 6.6 | 30 | 3/10 | 3.0 / 107 | 8.1 |
| 56 355 | 1e5, 1/60 | 4.0 / 285 | 11.5 | 30 | 0/10 | 4.0 / 280 | 15.2 |
| 421 443 | 1e5, 1/60 | 4.0 / 578 | 69.7 | 30 | 0/10 | 4.0 / 534 | 78.2 |
| 1 275 | 1e4, 1/10 | 5.3 / 157 | 7.7 | 20.5 | 7/10 | 3.4 / 112 | 7.6 |
| 8 019 | 1e4, 1/10 | 6.6 / 372 | 11.1 | 30 | 0/10 | 4.6 / 274 | 12.7 |
| 56 355 | 1e4, 1/10 | 6.6 / 675 | 24.5 | 30 | 0/10 | 5.4 / 576 | 26.6, one step failed |
| 421 443 | 1e4, 1/10 | 5.0 / 1006 | 127 | 30 | 0/13 | 8.7 / 1038 | 155 |

- It takes 1.0 to 1.9 times as long as Newton alone.
- It takes most work off Newton on small meshes with hard steps (E = 1e4, dt = 1/10): up to two of
  five iterations and a quarter of the CG iterations.
- At dt = 1/300 the network reaches the switch at almost every step, but Newton needs three
  iterations with or without it, except on the coarsest mesh: there is little left to save.
- On fine meshes with hard steps it saves nothing: at E = 1e4 with dt = 1/10 Newton restarted from the
  step's own start in 3 of 10 solves at 56 355 dofs and in 4 of 13 at 421 443. In a second run the times
  there differed by up to 13 % and the Newton iterations by more, and Newton alone failed up to 2 of
  12 steps: a single failed step does not tell the two apart. E = 1e4 with dt = 1/10 is outside the
  range of time steps it is trained on.

## Limits

- One rank, three displacement dofs per node.
- Training: implicit Euler, conditions constant in time, no contact.
- `ml_run` accepts a step after a fixed number of iterations, as the network is trained; `--rtol`
  makes it a tolerance, and a step that misses it is cut back.
