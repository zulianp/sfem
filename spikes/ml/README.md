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
| `src/ml_CascadeSolver` | a `NonlinearSolver`: the network until the residual has dropped by a given factor, then the case's Newton |
| `src/ml_Trainer`, `src/ml_Muon` | the episode pool and the optimizer |

Everything that runs is C++. Python delivers LibTorch (its wheel has the Metal and CUDA backends)
and two helper scripts: `scripts/import_weights.py` converts the authors' checkpoints,
`tests/reference_from_nedo.py` writes the reference values `ml_test` compares with.

Changes the spike made in the library: `Stepper::set_solver`, and `solver.linear.preconditioner:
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

## Results so far

Cantilever (HEX8, Neo-Hookean, dt = 1/60 s, 10 steps) on an M1 Max: SFEM on 8 threads, the network
on the GPU, trained there for 60 000 steps (18 min). Energy gap: the part of the step's decrease of
$G$ still missing (geometric mean); time: median per step.

| dofs | network, 30 iterations | | Newton, block Jacobi CG | |
|---:|---:|---:|---:|---:|
| 1 275 | 3.2e-7 | 66 ms | 1.1e-9 | 12 ms |
| 8 019 | 2.3e-3 | 123 ms | 1.9e-9 | 33 ms |
| 56 355 | 1.9e-1 | 412 ms | 2.7e-9 | 157 ms |

Newton is more accurate and faster at every size. At a fixed number of iterations the network loses
accuracy as the mesh is refined, and so do the authors' weights (1.3e-1 at 56 355 dofs).

### The cascade

The network runs until the residual is `--rtol` (0.1) times the step's first, at most 30 iterations;
Newton finishes to its own tolerance, still relative to the step's start. The network's state is
dropped when it raised the energy, and Newton starts over from the step's start when it fails from it.

Cantilever on one GH200, SFEM and the network on the GPU, network trained there for 100 000 steps
(11 min), Newton to rtol 1e-6, 10 steps, switch at 0.1, median ms per step:

| dofs | E, dt | Newton its / CG its | ms | network its | then Newton its / CG its | ms |
|---:|---|---:|---:|---:|---:|---:|
| 1 275 | 1e5, 1/60 | 3.0 / 51 | 5.0 | 10.4 | 3.0 / 55 | 13.7 |
| 1 275 | 1e4, 1/10 | 5.3 / 157 | 9.2 | 20.2 | 3.5 / 117 | 21.7 |
| 56 355 | 1e5, 1/60 | 4.0 / 285 | 15.5 | 30 | 3.7 / 258 | 49.3 |
| 56 355 | 1e4, 1/10 | 5.4 / 544 | 24.9 | 30 | 6.9 / 563 | 64.5 |
| 421 443 | 1e5, 1/60 | 4.0 / 577 | 103 | 30 | 4.0 / 577 | 265 |
| 421 443 | 1e4, 1/10 | 4.9 / 991 | 176 | 30 | 6.8 / 1023 | 355 |

- On the small mesh the network does take work off Newton, up to two of five iterations, but its
  iterations cost more than those it saves.
- From 56 355 dofs on it does not reach the reduction within 30 iterations. It is then useless
  (421 443 dofs, dt = 1/60: every state dropped) or harmful (dt = 1/10: Newton started over in 3 of
  12 and 8 of 13 solves).

## Limits

- One rank, three displacement dofs per node.
- Training: implicit Euler, conditions constant in time, no contact.
- `ml_run` accepts a step after a fixed number of iterations, as the network is trained; `--rtol`
  makes it a tolerance, and a step that misses it is cut back.
