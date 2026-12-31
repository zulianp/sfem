# Playground case reference

Every key a playground case accepts, by section. Keys are optional unless marked
**required**. Relative paths are read against the case file's directory.

The schema (`src/frontend/mech/sfem_ElasticityCase.cpp`) rejects unknown keys everywhere except
in the subtrees marked *passed through* below, which their own readers interpret.

- [Execution](#execution)
- [mesh](#mesh)
- [material](#material)
- [loads](#loads)
- [dirichlet_conditions](#dirichlet_conditions)
- [constraints](#constraints)
- [fields](#fields)
- [initial_conditions](#initial_conditions)
- [time](#time)
- [dynamics](#dynamics)
- [contact](#contact)
- [solver](#solver)
- [output](#output)
- [Profiles](#profiles)
- [Restrictions](#restrictions)

## Execution

| Key | Values | Default | Meaning |
|---|---|---|---|
| `execution_space` | `host`, `device` | `host` | `device` runs on the GPU; needs a CUDA build. |
| `nccl` | bool | `false` | With `device` and more than one rank: the exchange and the contact QP's reductions within a node go through NCCL. Its set-up costs about 3 s once and pays off from about 90,000 QP iterations (measured on Alps). Needs a build with `SFEM_ENABLE_NCCL` that found NCCL. |
| `regime` | `steady`, `quasi_static`, `dynamic` | `steady` | `steady` is one solve (`dt = 1`, one step). `quasi_static` steps through time without inertia; `dynamic` with it (see [dynamics](#dynamics)). |
| `restart` | path | none | Go on from a checkpoint (`output.checkpoint`): a checkpoint folder (its newest, named in `latest`) or a `step_<n>.ckpt` file. The run continues from the checkpoint's step on the same time grid to this case's `t_end`, its output and history appended after the checkpoint. Needs the ranks the checkpoint was written on, each holding the same nodes (the same mesh and partition). Not with `steady`. |

## mesh

**Required**, with either `path` or `box`.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `path` | path | | An SFEM (smesh) raw mesh folder. |
| `blocks` | list of names | all | With `path`: read only these blocks and their nodes. The written mesh's `node_mapping` gives each node's id in the file. |
| `box.n` | `[nx, ny, nz]` | `[1, 1, 1]` | A box mesh with `n` cells per axis, instead of `path`. |
| `box.type` | `HEX8`, `TET4` | `HEX8` | Its elements. |
| `box.checkerboard` | bool | `false` | HEX8 cells that alternate between two blocks, `white` and `black`; `n` is even. |
| `box.min`, `box.max` | `[x, y, z]` | `[0, 0, 0]`, `[1, 1, 1]` | The box's corners. |
| `reorder` | `none`, `hilbert3`, `morton3` | `none` | Reorder elements and nodes along a space-filling curve. The nodes keep their numbers in the mesh file, for lists of nodes and `initial_conditions`; the elements do not: sidesets are planes then, and those from files are refused. With `semistructured_level` or `promote_to_p2` lists of nodes are refused too. |
| `promote_to_p2` | bool | `false` | TET4 to TET10. Not with `semistructured_level`; one rank only. |
| `semistructured_level` | int | `0` | `L > 0`: a semi-structured mesh, whose elements stay those of the mesh and hold a lattice of `L`³ micro elements each (HEX8 or TET4); the connectivity is that of the macro elements, not of a refined mesh. One rank only (not in [`poisson`](../poisson.md)). |
| `basis` | `micro`, `high_order` | `micro` | On a refined mesh: trilinear micro elements, or one Lagrange element of the level per macro element. |
| `packed` | bool | `true` | The packed element layout (faster operators). Not for `semistructured_level` with the basis `micro`, whose elements have no packs. |
| `renumber` | bool | `true` | Packing renumbers the nodes; `false` keeps the numbering of the file, for results compared node by node with it (refused if packing would have to move nodes). |
| `sidesets` | list | | Named boundaries for conditions, constraints and the obstacle; see below. |

Each entry of `sidesets` has a **required** `name` and either a `file` (a sideset folder of the mesh in
`path`; with `blocks`, of one of the blocks read) or a
`plane`. An empty sideset is an error.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `plane.axis` | `x`, `y`, `z` (or `0`, `1`, `2`) | **required** | The plane's normal axis. |
| `plane.at` | `min`, `max` or a coordinate | **required** | Where, against the mesh's bounding box. |
| `plane.tol` | real | `1e-6` | Tolerance, relative to the box's extent along `axis`. |
| `plane.block` | name | | Only faces of this block's elements. |
| `plane.center`, `plane.radius` | `[x, y, z]`, real > 0 | | Only faces whose centre lies within `radius` of `center` (a disc). Both or neither. |

## material

**Required**. Passed through to the operator factory; `type` names the operator.

| `type` | Parameters (default) |
|---|---|
| `LinearElasticity` | `mu` (1), `lmbda` (1) |
| `NeoHookeanOgden` | `mu` (1), `lmbda` (1) |
| `StableNeoHookean` | `mu` (1), `lmbda` (1): mu/2 (F:F - 3) + lmbda/2 (J - 1 - mu/lmbda)^2, finite for flattened and inverted elements; its small-strain Lame parameters are `mu` and `lmbda - mu`. TET4, TET10, HEX8 |
| `MooneyRivlinProny` | `C10` (1), `C01` (0), `K` (1), `relaxation` |
| `LinearKelvinVoigt` | `mu`, `lmbda`, `eta_s` (0.1), `eta_b` (0), `u_dt_shift` (1) |
| `MooneyRivlinKelvinVoigt` | as `LinearKelvinVoigt`; its small-strain Lame parameters are `4 mu` and `lmbda - 2 mu` |
| `NeoHookeanKelvinVoigt` | `mu`, `lmbda`, `eta_s`, `eta_b`: a viscous stress in the rate of C, which the step reads from the time scheme's past states (set at each step's start). `regime: dynamic` with `bdf2` or `backward_euler`; TET4 or HEX8 (on HEX8 the rate is taken at the 2 x 2 x 2 Gauss points). |
| `NeoHookeanOgdenActiveStrainPacked` | `mu`, `lambda` |

For all but the active-strain one:

- `lambda` is another name of `lmbda`;
- parameters may also sit under `parameters:`;
- any two of `young_modulus` (or `E`), `poisson_ratio` (or `nu`, 0 <= nu < 0.5), `bulk_modulus`,
  `shear_modulus` and `first_lame_parameter` can replace `mu` and `lmbda` for linear elasticity, the
  Neo-Hookean and the Kelvin-Voigt materials, which then have them at small strain (giving `mu` or
  `lmbda` too is an error);
- `blocks: [{name: B, <parameters>}]` overrides parameters per block. A block that is left out, or listed
  without parameters, takes those of `material`: they have to be given then;
- `assume_affine: true` (and `objective_assume_affine`, `gradient_assume_affine`,
  `hessian_action_assume_affine`, `apply_assume_affine`) selects the affine-element kernels.

Unknown parameters are ignored: check their spelling.

**Prony relaxation** (`MooneyRivlinProny`, group `iso`):

```yaml
material:
  type: MooneyRivlinProny
  C10: 0.5
  C01: 0.1
  K: 50
  relaxation:
    iso:
      prony: [{g: 0.3, tau: 0.1}, {g: 0.2, tau: 1.0}]
      integrator: linear            # or midpoint
      history_storage: full         # full | float32 | float16 | float16_scaled | int16_scaled | int8_scaled
                                    # | float16_md | int8_md (a float mean per group, the deviations coded)
                                    #   (not on a refined mesh with the micro basis)
                                    # | quant_grid (int32 codes on one power-of-two grid per stored term)
                                    # | quant_block (quant_grid's codes packed per block of 128 elements)
      history_tolerance: 1e-5       # quant_grid, quant_block: rounding error at most this times each term's running max
      history_rounding: nearest     # integer formats: nearest | stochastic (unbiased; hashed, repeatable)
      history_error_budget: 0       # quant_block with stochastic rounding: the RMS stress error (stress units)
                                    # the store may add by the horizon; each term's step is then chosen from it
                                    # and the variance its rounding has added so far, not from history_tolerance
      history_error_horizon: 0.08   # the time that budget holds at; default the run's end
      history_elements_per_mean: 16 # *_md on one-point elements: the elements a mean is taken over (power of two, <= 64)
      stress_storage: full          # the relaxed stresses (evaluated at each step's ends, not kept) and R: full | float32
      remainder_horizon: 0.18       # reduced history_storage: the terms with tau a_T above it (s) are stored
                                    # as remainders G = H - g (S_n - R); default the run's span, 0 for none
      wlf: {C1: 17.4, C2: 51.6, T_ref: 20}   # optional time-temperature shift
      temperature: 20
```

Unknown keys under `relaxation.<group>` and undeclared groups are errors. A history-dependent
material needs `quasi_static` or `dynamic`; `dynamic` needs a material that supports time
stepping.

## loads

| Key | Type | Default | Meaning |
|---|---|---|---|
| `body_force.g` | list, one entry per component | **required** with `body_force` | Acceleration, e.g. `[0, 0, -9.81]`. |
| `body_force.density` | real | `1` | |
| `body_force.blocks` | list of `{name, density}` | | The density of single blocks of the mesh; the others keep `body_force.density`. |
| `neumann` | list, or `{file: f.yaml}` | | Tractions and pressures; passed through. The file form reads the file's `neumann_conditions` key. |
| `profile` | [profile](#profiles) | constant 1 | Scales every Neumann condition, on top of each condition's own `profile`. |

A `neumann` entry:

- `type: sideset`, or `type: pressure` for a follower pressure with a scalar `value`;
- `format: name` with `name` (a sideset of `mesh.sidesets`), or `format: file` with `path`;
- `component` (int or list), `value` (scalar, list, or `{path: values.raw}` for one component: a value per
  face, on a refined mesh per face of a macro element; not with `mesh.basis: high_order`);
- an optional `profile`.

```yaml
loads:
  neumann:
    - {type: sideset, format: name, name: right, component: 2, value: -0.01}
  profile: {type: linear_ramp, start_time: 0, end_time: 1}
```

## dirichlet_conditions

A list, or `{file: f.yaml}` whose file holds a `dirichlet_conditions` key; passed through.
Each entry:

- **on a sideset**: `type: sideset`, `format: name` with `name`, or `format: file` with `path`;
- **on a node set**: no `type`, and `nodes: [...]` or `format: file` with `path`. Node ids are
  the file's numbering; they are mapped through packing;
- `component` (int or list), `value` (scalar, list, or `{path: values.raw}` with one value per
  node of the set), and an optional `profile` (host only).

```yaml
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
  - {type: sideset, format: name, name: right, component: 0, value: 0.1,
     profile: {type: linear_ramp, start_time: 0, end_time: 1}}
```

## constraints

Rigid rotations of a sideset (host only).

| Key | Type | Default | Meaning |
|---|---|---|---|
| `type` | `rotation` | **required** | |
| `sideset` | name | **required** | |
| `axis` | `x`, `y`, `z` | **required** | |
| `center` | `[x, y, z]` | `[0, 0, 0]` | A point on the axis. |
| `angle` | real | | The angle, times `profile(t)`. Exactly one of `angle` or `control`. |
| `control.torque` | real, not 0 | **required** with `control` | The angle is found at which the reaction torque is `torque * profile(t)`. At most one rotation may be torque-controlled. |
| `control.tol`, `control.max_it` | real, int | `1e-6` (float32: `1e-5`; relative to the larger of the target and `torque`), `20` | |
| `profile` | [profile](#profiles) | constant 1 | |
| `release` | time | | The constraint is removed from the first step that ends at or after this time. |
| `hold_axial` | bool | `false` | The face also keeps its position along the axis (otherwise free); a release frees it too. |

```yaml
constraints:
  - {type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.5,
     profile: {type: linear_ramp, start_time: 0, end_time: 1}, release: 2}
```

## fields

Fields handed to the material (`Op::set_field`), each with a **required** `name` and either:

- `file`: a raw `real_t` file with `values_per_element` (default 9) values per element, in the order
  of the mesh file, block after block (not with `mesh.reorder`);
- `inclusion`: an active strain `diag(a, 1, 1)` in a ball, `a(t) = 1 - (1 - a11) profile(t) > 0`,
  with `a11` (default 0.5), `radius` (default a quarter of the box's smallest side), `center`
  (default the box's centre) and `volume_preserving` (default `false`; `true`:
  `diag(a, a^-1/2, a^-1/2)`). It is the shape a free element takes without stress;

and, for an inclusion, an optional `profile`.

## initial_conditions

`displacement`, `velocity` and `acceleration`, each `{file: f.raw}` (interleaved, one value per
component per node) or `{components: [u.0.raw, u.1.raw, u.2.raw]}`. Values are in the mesh file's
node numbering. With `semistructured_level` they are in that of the mesh in the output of a run with the same
`mesh` options: `reorder` and `blocks` change it, and files from a run with others are not recognised.

- `velocity` needs `dynamic` with Newmark or BDF2; `acceleration` Newmark.
- What is not given, under Newmark: the prescribed nodes start with the velocity and acceleration of
  their prescribed motion, the others at rest and with the acceleration that balances the forces
  present at the start. The scheme is then second order from its first step.
- With a displacement, history-dependent materials start relaxed in that state.
- Under MPI every rank reads the whole file.

## time

| Key | Type | Default | Meaning |
|---|---|---|---|
| `dt` | real > 0 | **required** (not for `steady`) | Step length. |
| `steps` | int | | Number of steps; takes precedence over `t_end`. |
| `t_end` | real | | Final time; `steps = round(t_end / dt)`. One of `steps` or `t_end` is **required**. |
| `max_cutbacks` | int | `4` | A failed step is retried with half its length, this many times; the rest of its interval follows in steps of at most that length, so the run reaches the same times `t0 + k dt`. |
| `grow_after` | int | `0` (off) | Halvings kept from step to step: the steps are `dt / 2^level`; a failed step raises the level (at most `max_cutbacks`), after `grow_after` steps accepted in a row it drops by one where a step of the longer length ends (so a step is at most twice the last), a retry is at most half the failed step, and a step that would pass `t0 + k dt` ends there. For runs of hard steps (contact): the run stays at the length it needed instead of halving every interval anew. |
| `predictor` | `scheme`, `last`, `constraint_blend` | `scheme` | Where each step's solve starts. `scheme`: the time scheme's start (the last state without one); `last`: the last state; `constraint_blend`: with two `rotation` constraints about one axis and center, every node of the last state turned by their angle increments over the step, blended linearly along the axis between the two faces (a twisted bar: the twist's rigid part), constrained values set. Host only. |

## dynamics

Used when `regime: dynamic`.

| Key | Values | Default | Meaning |
|---|---|---|---|
| `scheme` | `newmark`, `bdf2`, `backward_euler` | `newmark` | |
| `density` | real | `1` | |
| `blocks` | list of `{name, density}` | | The density of single blocks of the mesh; the others keep `density`. |
| `mass` | `lumped`, `consistent` | `lumped` | `consistent` is refused with `backward_euler` and with contact. |
| `max_order` | `1`, `2` | `2` | `bdf2` only: `1` makes every step BDF2's startup step, the elastodynamic backward Euler (`backward_euler` is first order without inertia). |
| `beta`, `gamma` | real | `0.25`, `0.5` | Newmark parameters; `gamma >= 0.5` and `beta >= gamma / 2` are required. `beta = (gamma + 1/2)^2 / 4` damps high frequencies. |

With an obstacle (`contact`), Newmark becomes the contact-stabilised Newmark scheme.

## contact

Contact, solved by one backend (`contact.backend`). Each backend checks what it supports and
refuses the rest, naming the key; keys of another backend's block (`contact.<backend>`) are
refused. `node_sdf` and `ssmgc`: a rigid obstacle the body must not penetrate, which needs a 3D mesh
and an SFEM built with `SFEM_ENABLE_SRESAMPLE`. The body approaches it along
`contact.obstacle.direction`, from its positive side. `al_self`: the body's skin against itself.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `backend` | `node_sdf`, `ssmgc`, `al_self` | `node_sdf` | `node_sdf`: every contact node against the SDF's cubic B-spline, a projected-gradient QP (MPRGP) per Newton step. `ssmgc`: the shifted-penalty multigrid on a semi-structured mesh. `al_self`: self-contact with friction by the augmented Lagrangian over surface pairs found by continuous collision detection (sccd); it solves the steps itself, in place of Newton (`solver.*` is not read). |
| `nodes` | `skin` or a sideset name | `skin` | The contact nodes. `node_sdf` with a sideset needs `mesh.packed: false` or `mesh.renumber: false`. |
| `obstacle.direction` | `x`, `y`, `z` | `z` | |
| `obstacle.sdf.file` | path | | An SDF grid folder (`meta.yaml` + samples), instead of `shape`. `node_sdf` also takes a list, `sdf: [{file: a}, {file: b}]`, their union. |
| `obstacle.shape.type` | `plane`, `slope`, `staircase`, `hemisphere` | `hemisphere` | An analytic obstacle, sampled to a grid. |
| `obstacle.shape.plane` | real | `0` | The plane's height, or the top of the hemisphere. |
| `obstacle.shape.slope`, `obstacle.shape.slope_axis` | real, axis | `0.2`, the first tangential axis | `slope`. |
| `obstacle.shape.step_width`, `obstacle.shape.step_drop` | real | `0.25`, `-0.05` | `staircase` (`step_drop < 0`). |
| `obstacle.shape.radius`, `obstacle.shape.center` | real, `[x, y, z]` | a quarter of the footprint's smaller side; under the body | `hemisphere`. |
| `obstacle.shape.fillet` | real | the step depth (staircase), `radius / 2` (otherwise) | Rounds edges. |
| `obstacle.shape.grid_cells` | int | `128` | Grid resolution along the longest side (finer if the fillet needs it). |

`contact.node_sdf`:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `curvature` | bool | `true` | The obstacle's curvature in the Newton tangent. |
| `gap_tol` | length | `1e-10` × extent; float32 `1e-6` | Admitted penetration. |
| `shift` | real | `0` | A clearance kept from the obstacle. |
| `cutoff` | real | `10000` | No contact for a node farther than this. |
| `release` | [profile](#profiles) | | A start inside the obstacle is let out of it as the profile goes from 0 to 1. Every node keeps its own share of the depth meanwhile, a rough obstacle: fewer steps are the easier ones, and without `release` Newton goes the whole way at once. |
| `qp.max_it`, `qp.rtol` | int, real | `20000`, `1e-10`; float32 `1e-6` | The QP's limits. |
| `qp.solver` | `mprgp`, `multigrid`, `nonlinear_multigrid` | `mprgp` | `multigrid`: an active set method on algebraic multigrid with affine coarse spaces (`solver.linear.amg` sets its levels), for a symmetric tangent on one rank, host or device. Newton takes about as many iterations as with `mprgp`, more in some steps of a body that falls onto the obstacle; the time was 1.3 to 10 times less on pump valves of TET4 and HEX8, and 11 to 100 times on TET10, for more device memory (0.5 GB on TET10 with 3.3M unknowns and `linear.format: INEXACT`). It gives up by itself, where the gradient falls no more for eight iterations or after 60; `qp.max_it` does not apply to it. `nonlinear_multigrid`: no QP but cycles on these levels on the nonlinear problem itself, for operators with the diagonal blocks of their tangent. A load step is one Newton iteration then, taken whole whatever the line search; a step that the cycles do not solve goes on with `multigrid`. On a GH200 it was 1.3 to 2.1 times faster than that on pump valves, most with load steps on TET4, and as fast on a membrane pump, which it also solved with Poisson ratios up to 0.485, where that failed in two runs of three. |
| `qp.accept_capped` | bool | `false` | Accept a QP stopped by `max_it` (`multigrid`: after 60 iterations) as the step. |
| `qp.capped_projects` | bool | `false` | With `solver.newton.tangent_projection: on_failure`: a QP that `max_it` stopped on the tangent itself counts as negative curvature, and Newton repeats the iteration on the projected tangent (MPRGP can stall on an indefinite tangent without meeting a direction of negative curvature). It comes before `accept_capped`, which then takes a capped QP on the projected tangent. The step that carries a prescribed boundary increment, which Newton takes whole, falls back as without it (curvature projected, diagonal shifted). Ignored, with a message, without `on_failure`. |

`contact.ssmgc`:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `gap` | `nodal`, `dual_weighted` | `nodal` | The gap at each node, or weighted over its surface patch. |
| `curvature` | bool | `true` with the nodal gap | The obstacle's curvature in the Newton tangent (nodal gap only). |
| `gap_tol` | length | `1e-8` × extent; float32 `1e-6` | Admitted penetration. |
| `solver` | map | | Passed through to SSMGC (e.g. `penalty_param`, `coarse_op_type`, `nlsmooth_steps`), over the step's own settings. |

`contact.al_self` (Zheng, Luo and Li's incremental-potential augmented Lagrangian: each step an
outer loop of multiplier updates around a Newton solve of the subproblem, every iterate kept
penetration free by CCD). On a quad skin a vertex pair's closest point on the bilinear face is
frozen at each linearisation, as the triangle's is, and `check_intersections` tests edges against
the bilinear faces and checks HEX8 elements for inversion at their corners, centre and Gauss points:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `delta` | length | **required** | The contact offset: the distance the surfaces keep. |
| `tol` | real | **required** | The subproblems' gradient tolerance (absolute). |
| `friction` | real | `0` | Coulomb's coefficient. |
| `C_mu` | real | `0.1` | The penalty mu0: `C_mu` times the largest diagonal entry of the projected tangent at the step's start. |
| `mu_slow`, `mu_grow` | real | `0.5`, `32` | mu doubles when the multiplier change shrinks by less than `mu_slow`, up to `mu_grow` mu0. |
| `mu_stall`, `mu_stall_factor`, `mu_stall_max` | int, real, real | `5`, `2`, `1024` | A cycling outer loop (its damping on the floor `mu_stall` iterations; `0`: off) scales mu by `mu_stall_factor`: above 1 up to `mu_stall_max` mu0, below 1 down to `mu_balance_min` mu0. |
| `mu_balance`, `mu_balance_min` | real | `0` (off), `0.0625` | Residual balancing of mu with this factor, in place of the `mu_slow` rule; its lower bound times mu0. |
| `pair_growth` | real | `0` (off) | A step is given up (and retried shorter) once its pairs exceed `pair_growth` times the larger of its starting pairs and 10⁴. |
| `Gamma` | real | `0.9` | The decay of an inactive pair's weight; pairs leave below 0.01. |
| `ccd_fraction` | real in (0, 1] | `0.9` | The fraction of the earliest time of impact a step of the path takes. |
| `new_pairs` | `earliest`, `all` | `earliest` | The impacts that join the active set: each vertex's earliest, or all. |
| `eps`, `kmin` | real, int | `1e-3`, `2` | The outer loop ends once the product of (1 − α_k) over the iterations from `kmin` on (α_k: the path's advance) is below `eps`, ... |
| `converge`, `tol_rel`, `tol_len_rel` | bool, real, real | `true`, `1e-2`, `1e-2` | ... and, with `converge`, the step has settled: the multipliers change by at most `tol_rel` of the largest, the path has caught up and complementarity holds to `tol_len_rel delta` (`false`: the paper's inexact scheme). |
| `max_outer`, `max_newton` | int | `300`, `30` | |
| `trust_radius`, `trust_adaptive` | real, bool | `0` (off), `true` | Full solves stay within `trust_radius` h of the path (h: the median surface edge length); adaptive: halved or doubled at the next CCD, within [delta, h]. |
| `ccd.max_depth`, `ccd.tol` | int, real | `69`, `1e-8` | sccd's root finding. |
| `ccd.face_face` | bool | `true` | Quad skins (HEX8): also sccd's face-face query. Bilinear faces are curved, so an edge can first touch a face, or a face a face, inside both, where vertex-face and edge-edge see nothing; the query finds those contacts and names them by their closest features (vertex-face, edge-edge, edge-face, face-face pairs). `false`: vertex-face and edge-edge only (incomplete on curved faces). |
| `ccd.witness` | real >= 0 | `0.5` | The face-face query's witness distance, times `delta`: two faces coming within it report that time (never later than their contact). Exact search for tangential first contacts costs ~ curvature L^2 / `ccd.tol` boxes; the constraint keeps the surfaces `delta` apart, so a pair found within a fraction of `delta` is a pair anyway. |
| `check_intersections` | bool | `true` | Every committed step is checked for a surface crossing (an edge through a face; on quad skins with `ccd.face_face`, also two faces cutting each other along a loop no edge crosses) and an inverted element; either fails the run. |
| `linear.type` | `auto`, `cholmod`, `cg` | `auto` | The Newton systems: `auto` takes CHOLMOD below `cg_min_dofs` (default `10000`), CG (block Jacobi) above; CG always in a build without `SFEM_ENABLE_CHOLMOD`, and on the device (`cholmod` is refused there). |
| `linear.rtol`, `linear.atol`, `linear.max_it` | | `1e-6` (float32: `1e-4`), `1e-10`, `1000` | CG's. |
| `linear.storage` | `f64`, `f32`, `qbsr16`, `qbsr8`, `qbsr32` | `f64` | CG's tangent: double, single, or the material's quantized BSR beside the contact blocks. On the device: the function's BSR tangent (f64, f32) or the device's quantized store, the pairs' operator matrix-free beside it. |
| `linear.fused` | bool | `false` | A fused CG pass (host only; ignored on the device, whose CG runs batches of iterations as one graph). |
| `verbose` | int | `0` | `1`: outer iterations, `2`: Newton, `3`: CG residuals. |

Its history columns (`output.probes: [{type: contact}]`): `al_outer`, `al_newton`, `al_pairs`,
`al_active`, `al_added`, `al_mu`, `al_beta`, `al_linear_its`, `al_trust_hits`, `al_mu_stalls`,
`al_mu_balanced`, `al_min_distance`, `al_crossings`, `al_inverted`.

Where each backend applies:

- `node_sdf`: every regime. In `dynamic`, with Newmark or BDF2.
- `ssmgc`: `dynamic` with Newmark, one rank, `mesh.semistructured_level >= 2` with the `micro` basis, and a
  linear material.
- `al_self`: `dynamic` with `bdf2` (`max_order: 1` for backward Euler) and the lumped mass, one
  rank, TET4 (triangle skin) or HEX8 (quad skin: vertex-quad, edge-edge, edge-face and face-face pairs on
  the bilinear faces),
  `contact.nodes: skin`, no obstacle, no torque-controlled rotation. Needs
  SFEM built with `SFEM_ENABLE_SCCD` (and `SFEM_ENABLE_CHOLMOD` for `linear.type: cholmod`).
  With `execution_space: device` (one GPU) every loop of a step runs there: the pairs' linearisation,
  energy, forces and operator, the active-set merge, CCD (sccd's device queries), the multiplier update,
  CG and the intersection check of each committed step; the host keeps the checkpoint's copy of the
  pairs. The linear solve is CG (`linear.storage` f64, f32 or a quantized store; the block Jacobi's inverse
  blocks in single precision, `SFEM_AL_JACOBI_F32=0` for real_t), and
  HEX8 needs 32-bit indices (`SFEM_IDX_TYPE` int32, sccd's quad queries).

```yaml
contact:
  backend: node_sdf
  obstacle:
    direction: z
    shape: {type: hemisphere, plane: 0, radius: 0.25}
```

```yaml
contact:
  backend: al_self
  al_self: {delta: 2e-3, tol: 1e-3, friction: 0.2, linear: {type: cholmod}}
```

## solver

| Key | Default | Meaning |
|---|---|---|
| `newton.max_it` | `30` | |
| `newton.atol`, `newton.rtol` | `1e-9`, `1e-8`; float32 `1e-6`, `1e-5` | Converged when the residual measure is below `max(atol, rtol × first)`, or where rounding lets neither the merit nor the residual fall further (`converged_at_resolution`). |
| `newton.divergence_factor` | `1e4` | |
| `newton.merit` | `auto` | `auto` (the energy where every operator has one, else the residual), `energy`, `residual`. |
| `newton.fixed_iterations` | `false` | `true` accepts the state after `max_it` iterations. |
| `newton.tangent_projection` | `auto` | `auto`: `on_failure` where the material and the format can (below), else `none`. `on_failure`: where CG meets negative curvature or the line search finds no decrease along Newton's direction, the iteration is repeated from the same state on the tangent projected to positive semidefinite at every quadrature point (its eigenvalues replaced by their absolute values), kept until the line search takes a full step; the tangent itself is then taken back, and failing again, taken back once the residual has fallen to a tenth. `always`: the projected tangent at every iteration. With a `node_sdf` obstacle the trigger is the contact QP meeting negative curvature (or, with `contact.node_sdf.qp.capped_projects`, stopped by its `max_it`), and the obstacle's curvature is projected too, node by node (its negative eigenvalues dropped). `newton.project_below_alpha` adds a step the line search shortened below that fraction to the triggers. Needs `linear.format: BSR`, or `INEXACT` for a material whose tangent it stores (below; every store; projected per point at its set-up, its apply unchanged), and a material that projects: NeoHookeanOgden, StableNeoHookean, SaintVenantKirchhoff, ModifiedMooneyRivlin, NeoHookeanKelvinVoigt, MooneyRivlinProny, ContinuedMooneyRivlinProny (not MooneyRivlinKelvinVoigt, whose viscous tangent is not symmetric); host or device. |
| `newton.project_below_alpha` | `0` | With `tangent_projection: on_failure`: a step the line search shortened below this fraction (in [0, 1)) is not taken, and the iteration is repeated on the projected tangent, as for no decrease. On an indefinite tangent Newton's direction can stay a direction of descent only barely, and Newton then creeps on with tiny steps. The iteration's line reads `discarded, projected`. With `fixed_iterations` the short step of the last iteration is taken, no iteration being left to repeat it. `0`: off. Ignored, with a message, without `on_failure` and under `line_search.rule: damped`, whose step length does not measure the merit. Above the largest of `line_search.steps` it would discard every step, and is refused. |
| `newton.verbose` | `true` | One line per Newton iteration. |
| `newton.line_search.enabled` | on for nonlinear materials | |
| `newton.line_search.steps` | `[1, 1/2, ..., 1/128]` | The first that decreases the merit. With an obstacle, whose merit is the residual, a step is also taken where the residual rises but the energy falls along it, by its slopes at both ends (`descent` in the iteration's line): the first of the schedule, or, where none decreases the residual, the first of the others. |
| `newton.line_search.c1` | `1e-4` | |
| `newton.line_search.nonmonotone` | `5` | Where no step of the schedule decreases the merit, Armijo against the largest merit of the step's last this-many iterates (Grippo-Lampariello-Lucidi); every other step is the monotone rule's. `1` is the monotone rule. |
| `newton.line_search.batched` | `true` | |
| `newton.line_search.rule` | `armijo` | Or `damped`: `damping` (in (0, 1]) times the step, shortened only past an inverted element. |
| `linear.type` | `cg` | Or `bcgs`, or `cholmod`: the sparse direct solver (SFEM built with `SFEM_ENABLE_CHOLMOD`), on `format: BSR` with `storage_bytes: 8`, host, one rank. Each linearisation is factorised (supernodal Cholesky; an indefinite tangent counts as negative curvature for `tangent_projection: on_failure` and is solved by LDLᵀ where it can be); `preconditioner`, `rtol`, `atol` and `max_it` do not apply. Or `multigrid`: cycles over the levels of a mesh with `mesh.semistructured_level` (`linear.multigrid`) to `rtol` or `atol`, for a linear problem, with `format: MF` and no preconditioner. |
| `linear.format` | `BSR` | The tangent's format: `MF` (matrix-free), `BSR`, `CRS`, `CRS_SYM`, `SPLITCRS`, `ALIGNEDCRS`, `DIA`, `COO_SYM`, `SPLITDACRS`, `SELL`, `INEXACT`. `SELL` on a vector problem is the assembled tangent in SELL-C-σ of 3×3 blocks (`linear.sell`), in the difference form: host C = 16, σ = 512 (a symmetric tangent's pairs stored once), device C = 32, σ = 1024; on a scalar problem the scalar SELL-C. |
| `linear.preconditioner` | `auto` | `auto`: `block_jacobi` for 3 dofs per node, `jacobi` otherwise and where the format is not `BSR` and an operator does not generate its diagonal blocks. `block_jacobi`: the inverses of the 3 × 3 diagonal blocks. `jacobi`: the diagonal. `multigrid`: one cycle over the levels of a mesh with `mesh.semistructured_level` (`linear.multigrid`), for a linear problem. `amg`: one cycle of algebraic multigrid (smoothed aggregation, with the rigid body modes for a displacement), for a symmetric tangent, linear or not, host or device, on any number of ranks; its levels serve the following linearisations until these take markedly more iterations, and `auto`'s choice takes over where a tangent is indefinite. For static problems: a bar of 4 × 1 × 1 bent in 6 steps, 0.8 to 1.6 million dofs on a GH200, takes 0.6 to 0.7 s where `block_jacobi` takes 4 to 23 s. `none`. |
| `linear.amg.coarse_space` | `smoothed_modes` | The levels of `preconditioner: amg`. `affine`: affine functions on groups of 64 nodes that depend on the mesh alone. A new set-up takes a quarter to three quarters of the time, a solve up to twice the iterations, over four times on thin membranes, and more on a body that is barely held. Up to twice as fast on TET4 and HEX8 where every solve has a new matrix, a sixth on TET10; within a tenth in Newton's method, which keeps its levels, but a third slower on host TET10; slower on thin membranes. One rank. |
| `linear.amg.group_nodes`, `linear.amg.group_groups` | `64`, `4` (device `16`) | With `affine`, and for `contact.node_sdf.qp.solver: multigrid` and `nonlinear_multigrid`: the nodes in a group, at least 12, and the groups in one of the next level. |
| `linear.amg.coarsest_dofs` | `400`; `affine` on the device `2500` | A level with this many unknowns or fewer has none below it, and is inverted. |
| `linear.multigrid.smoother` | `chebyshev` | `chebyshev`: the Chebyshev polynomial of the operator with Jacobi as its preconditioner (`block_jacobi` for 3 dofs per node). `jacobi`: these sweeps, damped by the largest eigenvalue estimated on each level. |
| `linear.multigrid.smoothing_steps` | `5` | Before and after each coarse correction. |
| `linear.multigrid.cycle` | `V` | Or `W`. |
| `linear.multigrid.coarse_format` | `MF` | The operator of the coarsest level, the mesh's own elements, which CG solves: a `linear.format` other than `INEXACT`. The finer levels are matrix-free. |
| `linear.rtol` | `1e-3` (nonlinear), `newton.rtol` (linear) | |
| `linear.atol` | `1e-16` | |
| `linear.max_it` | `2000` | |
| `linear.storage_bytes` | `8` | `4` stores the BSR tangent in single precision (`node_sdf`'s too); `2` in half precision (host, without constraints or obstacle). |
| `linear.sell.encoding` | `f32` | With `format: SELL` on a vector problem: `f32`, `f16` (one power-of-two scale per row's window), `i8` (a scale per block). The same matrix as `inexact.store: bsr` with `inexact.layout: sell`, so contact, the obstacle QP and the tangent projection take it as they take the stored tangent. |
| `linear.sell.inertia` | `auto` | With `format: SELL`: where a time scheme's inertia goes, as `linear.inexact.inertia`. |
| `linear.inexact.store` | `points` | With `format: INEXACT`, what the material's operator stores of its tangent: `points` (the tangent at every quadrature point, moments on TET10), `element_matrix` (element matrices in difference form), or `bsr` (its assembled tangent, quantized). `auto` (with `encoding: auto`) takes the format measured fastest to a Newton solution for the element and the execution space: `bsr f16` on TET4 and on host TET10, `bsr i8` on device TET10 and on HEX8, `element_matrix f16` on host HEX27, `points f16` on device HEX27; where algebraic multigrid solves (`qp.solver: multigrid` or `nonlinear_multigrid`, `preconditioner: amg`), with few products per tangent, TET10 and HEX8 take `points f16` on the device and `points i8md` on the host. It is printed at the first linearisation. |
| `linear.inexact.encoding` | `f32` | `auto` with `store: auto`. `points`: `f64`, `f32`, `f16`, `i8md` (int8 deviations from an f32 element mean). `element_matrix`: `f64`, `f32`, `f16`, `i8pair` (int8 with a factor per node pair). `bsr`: `f32`, `f16`, `i8` (a scale per block). |
| `linear.inexact.fold` | `auto` | The folded point store of the hexahedra (exact, fewer numbers): `auto`, `on`, `off`. On the device only HEX8 folds. |
| `linear.inexact.layout` | `auto` | `store: bsr` only: `sell` (SELL-C-σ, a thread per block row on the device) or `rows` (the node graph's rows, 4–8 threads each, device only); `auto` is SELL on the host, and on the device SELL from 2^20 block rows (about 3·10^6 dof) and the rows below: the rows are up to 5× faster under 4·10^5 dof, SELL 3–36% faster on structured meshes from 3·10^6 dof and within 4% of the rows on unstructured ones in locality order. |
| `linear.inexact.inertia` | `auto` | `store: bsr`: the stored tangent holds the material's tangent alone, whose rows sum to zero, so its difference form is exact; a time scheme's inertia is applied beside it. `auto`, `fused`: a lumped inertia (a vector) is added in the store's own pass; `separate`: the inertia is a pass of its own (always for a consistent mass). The other stores apply it as a pass of their own. |
| `linear.inexact.traversal` | `auto` | `packed` (the packed mesh, deterministic) when the space has one, `atomic` otherwise. On the device the store chooses (`auto` only). |

With an obstacle, the obstacle's step replaces the linear solver; of `linear` it reads `format`,
`inexact` and `storage_bytes`. `BSR` assembles the QP's tangent with the obstacle's curvature in
it. `INEXACT` and `MF` apply it term by term: the material through its stored tangent (or
matrix-free, which needs an operator with a diagonal: the generated materials have none), the
curvature as a 3x3 block per contact node, its spectrum bounded by the power method instead of
Gershgorin's rows. They run on one process, host or device.

`format: INEXACT` applies the stored tangent of every operator that has one (NeoHookeanOgden,
StableNeoHookean, LinearElasticity, LinearKelvinVoigt, MooneyRivlinKelvinVoigt,
MooneyRivlinProny, ContinuedMooneyRivlinProny, on the 3D elements each is generated for) and the exact apply of the
others. The
stored tangent is the exact one up to its encoding's rounding: `f64` gives BSR's iterations. A
material whose tangent is not symmetric (Mooney-Rivlin Kelvin-Voigt) needs `linear.type: bcgs`.

```yaml playground
mesh:
  box: {n: [4, 4, 4]}
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: NeoHookeanOgden, young_modulus: 1, poisson_ratio: 0.3}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
  - {type: sideset, format: name, name: right, component: [0], value: [0.1]}
regime: steady
solver:
  linear: {format: INEXACT, preconditioner: none, inexact: {store: points, encoding: f16}}
```

## output

| Key | Default | Meaning |
|---|---|---|
| `path` | none: no field output | Where the mesh, fields and obstacle grid go. Needed by `fields` and `quantities`. |
| `export_freq` | `1` | Write every k-th step (the initial and the last state always). |
| `export_dt` | | Instead of `export_freq`: write at every step that passes a multiple of this time (and the last), so the frames are evenly spaced in time whatever the step lengths. |
| `history_csv` | none | A CSV row per step: status, iterations and probe values. Independent of `path`. |
| `fields` | `[]` | Written beside the displacement: `velocity`, `acceleration` (dynamic), `material_reaction`, `gap`, `contact_force` (with an obstacle). |
| `quantities` | `false` | `path/quantities.yaml`: objective and reaction resultants per step; one rank only. |
| `history_snapshots` | none | `{times: [...], path}`: the Prony history at those step times, per block and group the history the kernels read and each stored term, averaged per element (`<path>/<k>/<block>.<group>.{Shist,H<i>}.float64`, `.float32` in a float32 build, [component][element]; `path` defaults to `path/history`). One rank, a Prony material. |
| `probes` | `[]` | Columns of the history; see below. |
| `checkpoint` | none | `{path, every_steps, every_seconds, keep, wall_limit, async, io}`: checkpoints a run can be restarted from (`restart`); see below. Not with `steady`. |

Probes, each with a `type` and an optional `name` that prefixes its columns:

| `type` | Keys | Columns |
|---|---|---|
| `control_point` | `at: [x, y, z]` (the nearest node), `rates` (default `true` in `dynamic`) | `ux, uy, uz`, and `vx..vz, ax..az` with rates |
| `torque` | `constraint` (index into `constraints`, default 0) | `angle, released, torque` |
| `contact` | | `reaction_x, reaction_y, reaction_z, touched` (with an obstacle); `al_outer, al_newton, al_pairs, ...` (`al_self`, see [contact](#contact)) |
| `timing` | | `seconds`: the wall-clock time of the step's solve on rank 0 (from the last row to its solution, attempts and predictor included, its output not); 0 on the first row, step 0 or the first after a restart |
| `prony` | | `<group>_gamma`, `<group>_H<k>`, `<group>_stored` (terms holding a tensor), `bytes_history, bytes_reference, bytes_frozen, bytes_previous` (persistent bytes over all ranks, `bytes_previous` the displacement the last step started from, held while a term relaxed completely in it; with a Prony material), `bytes_history_packed` (what the history's integer codes would take packed by frame of reference in blocks of 128 elements; host stores, else 0); `updates, updates_lost` when built with `SFEM_ENABLE_PRONY_DIAGNOSTICS` (history values `advance` meant to change, and those the storage format rounded away; cumulative, host only) |
| `memory` | | `host_peak_rss, device_used_peak, device_used_now` (bytes over all ranks; the device's total minus free, at step ends), `device_pool_peak` (the stream-ordered pool's high-water mark: buffers an update holds only while it runs), and what the solve keeps between steps by category, `bytes_<category>` on the host and `bytes_<category>_device`: `mesh, geometry, graph, tangent_values, tangent_structure, tangent_work, step, contact, obstacle_grid, scheme, newton` (the Prony state is the `prony` probe's; with `contact.backend: al_self` its system, vectors, surface and pairs fill `tangent_*`, `geometry`, `step` and `contact`, without the CCD's and CHOLMOD's own allocations) |

See [outputs](outputs.md) for the files.

### Checkpoints

| Key | Default | Meaning |
|---|---|---|
| `path` | `checkpoint` | Folder of `step_<n>.ckpt` files and `latest`, the names of those kept, newest last. |
| `every_steps` | `0` | A checkpoint every this many committed steps (0: not by steps). |
| `every_seconds` | `0` | A checkpoint at the first committed step this many wall-clock seconds after the last (0: not by time). |
| `keep` | `2` | The newest this many are kept; older ones are removed once a new one is complete. |
| `wall_limit` | `0` | After this many wall-clock seconds, a checkpoint at the next committed step and the run stops with exit status 3 (0: no limit). SIGTERM (a job's time limit, `scancel`) does the same. |
| `async` | `true` | The file is written while the run goes on, from one copy of the state (as much memory again as the checkpoint); completed at the next checkpoint or at the end. |
| `io` | `posix` | How each rank writes its part of the file. `posix`: by itself with POSIX I/O; with `async`, a thread of the rank (no MPI calls), which overlaps with any MPI library. `mpiio`: collective MPI-IO; with `async`, a nonblocking collective write, which overlaps only where the MPI library moves it in the background (Open MPI, not MPICH or Cray MPICH, where the run waits for the whole write). Without MPI both are POSIX I/O. |

A checkpoint is also written at the last step. It holds every rank's state in one file: the
solution, the time scheme's state, the material's history, the solver's carried state (the
obstacle step's reference stiffness, the torque control's estimate), the stepper's position, and
the lengths of the files the run appends to. It is written as `.tmp` and renamed when complete, so a
job killed while writing keeps the previous one. A job script that starts from the checkpoint
when there is one and resubmits itself while the run stops at its limit:

```sh
restart=""; [ -f checkpoint/latest ] && restart="--set restart=checkpoint"
srun playground case.yaml $restart
[ $? -eq 3 ] && sbatch job.sh
```

On Lustre, stripe the checkpoint folder before the run (`lfs setstripe -c 16 -S 4M checkpoint`):
on Alps (capstor) a file on one storage target takes about 3.5 GB/s whatever the node count; striped
over 16, four nodes wrote 32 GiB at 14 GB/s. With `async` a run waits only for the copy (0.4 s for
8 GiB per node).

A restarted run reproduces the run it continues to the bit on one thread; with OpenMP threads,
any two runs differ in the last bits (threaded sums).

## Profiles

Every `profile` (and `loads.profile`, `contact.node_sdf.release`) is a map with a **required** `type`:

| `type` | Keys (default) | Value at time t |
|---|---|---|
| `constant` | `value` (1) | `value` |
| `linear_ramp` (or `ramp`) | `start_time` (0), `end_time` (1), `start_value` (0), `end_value` (1) | linear between the two, constant outside |
| `smooth_ramp` | as `linear_ramp` | cosine blend |
| `hold` | `start_time` (0), `before_value` (0), `value` (1) | `before_value`, then `value` from `start_time` |
| `pulse` | `start_time` (0), `end_time` (1), `before_value` (0), `value` (1), `after_value` (0) | |
| `sine` | `value` (1), `start_time` (0), `period` (1), `end_time` (infinite) | `value sin(2 pi (t - start_time) / period)`, 0 after `end_time` |
| `tabulated` | `path` (**required**) | Linear interpolation of a file of `time, value` lines (commas or spaces, `#` comments, increasing times), constant beyond its ends. |

## Restrictions

**Under MPI** (more than one rank):

- `mesh.semistructured_level` and `mesh.promote_to_p2` are not available;
- `contact.backend: ssmgc` is not available;
- `output.path` needs `mesh.path`, because rank 0 gathers the fields onto the file's mesh;
- `output.quantities` is not available;
- `initial_conditions` need the mesh's node ids;
- `newton.merit: energy` is not available: `auto` is the residual there.

**On the device** (`execution_space: device`):

- a torque-controlled or released rotation is not available.
