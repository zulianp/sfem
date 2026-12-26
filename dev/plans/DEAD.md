# Dead code: removal checklist

Tick `[x]` to approve removing an item. Leave it unticked to keep it. Edit the line to add a note.
After approval, the ticked items under each heading are removed together, one commit per heading.
Evidence verified with grep/find on commit `717c5cfbf` (branch tight-api; build*/, external/, venv, .git and wip/ excluded).
"N lines, 0 code" means every line is a comment or blank. "Not compiled" means no SFEM_MODULES, SFEM_DRIVER_MODULES, unit-test or per-folder CMake entry globs the file.

## Empty or fully commented-out files

- [x] `frontend/ops/sfem_PackedLaplacian_trials.cpp`: old packed-Laplacian trials. 645 lines, 0 code, still compiled (frontend/ops module); the name is referenced nowhere.
- [x] `operators/tet4/tet4_viscous_power_density_curnier.{cpp,hpp}`: viscous power density (Curnier). The cpp has 1377 lines, 0 code. Nothing includes the hpp, and its symbol `tet4_viscous_power_density_curiner_assemble_hessian` appears nowhere else.
- [x] `operators/sshex8/sshex8_neohookean_ogden_active_strain.{cpp,hpp}`: 753 + 111 lines, 0 code. Nothing includes the header.
- [x] `operators/macro_tet4/macro_tet4_laplacian_simd.cpp`: 606 lines, 0 code. The name is referenced nowhere.
- [x] `operators/sstet4/sstet4_sampling.{cpp,hpp}`: 442 + 22 lines, 0 code. Only its own cpp includes the header.
- [x] `operators/boundary_conditions/neumann.{cpp,hpp}`: 455 + 34 lines, 0 code. `#include "neumann.hpp"` still appears in 13 files: drivers stokes, stokes_check, taylor_hood_navier_stokes, cvfem_assemble; frontend sfem_ContactConditions, sfem_Function, sfem_NeumannConditions; boundary_condition{,_io}.cpp; examples/*. Those lines go too, and they bring in nothing.
- [x] `mesh/sfem_hex8_mesh_graph.cpp`: 1637 lines, 0 code. The name is referenced nowhere.
- [x] `mesh/sfem_clustering.{cpp,hpp}`: 370 + 74 lines, 0 code. Only its own cpp includes the header.
- [x] `mesh/sfem_sshex8_skin.{cpp,hpp}`: 231 + 31 lines, 0 code. The only other reference is a commented-out include at `frontend/sfem_ContactSurface.cpp:6`.
- [x] `algebra/multiblock_crs_graph.{cpp,hpp}`: 289 + 50 lines, 0 code. The live version is `smesh::create_multiblock_crs_graph` (`frontend/sfem_FunctionSpace.cpp:208`).
- [x] `algebra/sfem_mask.cpp`: 22 lines, 0 code. `sfem_mask.hpp` stays (15 includers).
- [x] `drivers/contact/self_contact.exe.cpp`: 521 lines. The only live line is `int main() { return 0; }`, so it builds a no-op exe. No script uses it.
- [x] `drivers/mesh_self_intersect.exe.cpp`: a 1-line stub `int main() { return 0; }` that builds a no-op exe. No script uses it.
- [x] Zero-byte C++: `algebra/openmp/sfem_BLAS_openmp.cpp` (the hpp stays), `frontend/sfem_SelfContact.cpp`, `operators/tet4/tet4_neohookean_active_strain.{cpp,hpp}` (that name is referenced nowhere).
- [x] `python/sfem/__main__.py`: zero bytes, so `python -m sfem` does nothing.
- [x] `frontend/sfem_SelfContact.hpp`: a 6-line forwarder to `contact/sfem_SelfContact.hpp`. Both includers still work without it: `frontend/contact/sfem_MaMAL.cpp:11` finds the header in its own folder, and `frontend/distances/tests/sfem_TwoBodyContactTest.exe.cpp:17` is built only with SSDF, which puts frontend/contact on the include path.
- [x] `frontend/distances/sfem_MeshDistances.{cpp,hpp}`: declares an empty `class MeshDistances {}`. The cpp holds only two includes, and `MeshDistances` appears nowhere else.
- [x] `resampling/data_structures/sfem_queue.hpp`: an include guard and nothing else. No includer.

## Not compiled

- [x] `operators/tet20/` (`tet20_laplacian.{cpp,hpp}`): not in SFEM_MODULES. Nothing outside the folder uses the `tet20_laplacian_*` symbols. Keep `python/codegen/tet20.py`: `laplace_op.py` and 11 other codegen scripts import it (see the codegen section).
- [x] `operators/hex8/dg/`, `operators/quad4/dg/`, `operators/spectral_hex/dg/`: their module entries are commented out at `CMakeLists.txt:101-106` ("FIXME DG is yet to be implemented"). Nothing outside these folders includes them. `dg_hex8_symmetric_interior_penalty.hpp` is zero bytes, `dg_quad4_symmetric_interior_penalty_inline.hpp` has no includer at all, and `spectral_hex_lax_friedrichs_flux.cpp` is a single include.
- [x] `operators/tet4/drafts/tet4_cuda_laplacian{,_2,_3}.cu`: operators/tet4 is globbed non-recursively, so these never build, and the name is referenced nowhere. `_2.cu` also holds a 326-line `#if 0` (353-678).
- [x] `drivers/metis/partition_mesh_based_on_operator.exe.cpp`: `metis` is missing from SFEM_DRIVER_MODULES (`CMakeLists.txt:350`). Its only caller, `workflows/decomposition/partition_mesh_based_on_operator.sh:33`, is therefore already broken (the call in `test/test.sh:46` is commented out).
- [x] `examples/` (run_poisson.cpp, run_poisson_cuda.cpp, run_convection_diffusion.cpp and 3 .sh): the driver glob covers `drivers/examples`, which does not exist, and nothing globs top-level `examples/`. Only its own .sh files use these.
- [x] `viz/` (`quad4_viz.exe.cpp`, `run.sh`): in no CMake list. Only its own run.sh uses it.
- [ ] `cuda/shuffles/width.cu`, `cuda/tensorcore/{mma_fp64_test.cu,mma_fp64_test.py,wmma_example.cu}`: standalone micro-tests. Nothing references them except the exclusion in `check_streams.py`. Kept on purpose.
- [x] `resampling/test_grid/`: a standalone experiment built by its own Makefile (`CC = g++-13`), outside CMake. It also commits `perf.data` and `perf.data.old`.
- [x] `notebook/symbtrafo/main.cpp`, `matlab/projectedSSOR.cpp`: loose sources that no build or script references.
- [x] CMake entries for directories that do not exist: SFEM_MODULES `operators/hierarchical` (`:69`) and `graphs` (`:142`, METIS); SFEM_UNIT_TESTS `operators/ssquad4/tests`, `operators/sshex8/tests`, `mesh/tests` (`:450-453`); SFEM_DRIVER_MODULES `mesh examples mesh_functions sdf` (`:351`).
- [ ] The cuSPARSE and cuBLAS branches: `SFEM_ENABLE_CUSPARSE` (`configuration/sfem_config.h.in:10`) and `SFEM_ENABLE_CUBLAS` have no CMake option, so both are undefined in every build (the Alps CUDA build's `sfem_config.h` has `/* #undef SFEM_ENABLE_CUSPARSE */`). Never compiled: `algebra/cuda/sfem_crs_spmv_cuda.cpp:13-495` (the cuSPARSE CRS, symmetric-COO and BSR SpMV, with a static handle and no stream) and `algebra/cuda/sfem_BLAS_cuda.cu:30-219` plus the `#ifdef` arms at 565 and 626 (cuBLAS). What is compiled instead: `d_bsr_spmv` runs the library's kernel; `d_crs_spmv` and `d_sym_coo_spmv` are `SFEM_ERROR("Not implemented!")` stubs, reached from `frontend/sfem_LinearOperatorFactory.cpp:417,452`, `drivers/bench/bench_spmv.exe.cpp` and `drivers/sym_spmv_bench.exe.cpp`. Removing the branches also removes the `#warning "No CUSPARSE installation!"` every CUDA build prints. The alternative, an option that turns them on, is Stage H.
- [x] Stale SFEM_EXCLUDED_EXEC names: `heat_equation` (listed twice, `:364`), `lapl_matrix_free` and `linear_elasticity_matrix_free` (`:387`) have no source. `run_poisson_cuda` lives only in the unglobbed examples/.

## Backups and deprecated copies

- [x] `resampling/deprecated/` (`sfem_resample_field_V4.c_dep`, `sfem_resample_field_V8.c_dep`): the `.c_dep` extension is never globbed, and neither name is referenced.
- [x] `resampling/tet10/deprecated_bk/` (`tet10_resample_field_DEP.{c,h}_dep`): same.
- [x] `python/codegen/framework/retired/` (9 docs, about 210 KB): superseded design documents. Its own README says they are kept for their reasoning. They are cited by `framework/README.md:43`, `ARCHITECTURE.html` and a docstring in `tests/test_plans_are_consumed.py`. Tick only if you no longer want them.

## Large `#if 0` blocks

Each line removes only the dead `#if 0` branch. Where an `#else` branch exists it stays, with its guards dropped.

- [x] `operators/tet4/tet4_neohookean_ogden.cpp:423-437`: "Old implementation" of the hessian apply. The `#else` branch at 438-478 stays.
- [x] `tet4_neohookean_ogden_diag` (`operators/tet4/tet4_neohookean_ogden.cpp:646`, declared at `tet4_neohookean_ogden.hpp:90`): no caller, and its element kernel was never written; it added uninitialised values to the output until Stage H made it an error.
- [x] `algebra/crs/sfem_CRS.hpp:366-381`: plain CRS SpMV loop. The `#else` branch at 381-419 ("20-27% faster on M1") stays.
- [x] `operators/tet10/tet10_laplacian_inline_cpu.hpp:43-67`: reference-gradient loop. The `#else` branch at 68-91 stays.
- [x] `operators/hex8/hex8_neohookean_ogden_active_strain.cpp:637-647` (centroid sampling) and `:731-738` ("Slower than other variant"). The `#else` branches at 648-682 and 739-748 stay.
- [x] `operators/hex8/hex8_neohookean_ogden.cpp:334-344` (centroid sampling) and `:426-433` ("Slower than other variant"). The `#else` branches at 345-377 and 434-443 stay.
- [x] `operators/tet10/tet10_neohookean_ogden.cpp:389-398` (centroid sampling) and `:461-468` ("Slower than other variant"). The `#else` branches at 399-411 and 469-478 stay.
- [x] `operators/sshex8/sshex8_interpolate.cpp`: eight debug `printf` dumps, 12 lines each, at 319-330, 357-368, 389-400, 421-432, 459-470, 497-508, 535-546 and 575-586.

## Headers nothing includes

No `#include` of the basename exists anywhere in C/C++/CUDA/CMake/python/bindings.

- [x] `operators/tet4/tet4_partial_assembly_pa_inline.hpp` (636 lines)
- [x] `operators/tet4/tet4_neohookean_ogden_active_strain_local.hpp` (925 lines)
- [x] `operators/tet4/tet4_partial_assembly_neohookean_ogden_active_strain_inline.hpp` (1359 lines)
- [x] `operators/tet4/cuda/tet4_linear_elasticity_inline_cuda.hpp` (90 lines)
- [x] `operators/hex8/hex8_mooney_rivlin_visco_unique_Hi_standard.hpp` (4483 lines): the only include, at `hex8_mooney_rivlin_visco_flexible.cpp:19`, is commented out. It is output of `sr_visco_hyper_unique_Hi.py`, whose live sibling `_unique_Hi_local.hpp` stays.
- [x] `operators/stencil/sshex8_skeleton_offdiag_stencil.hpp` (1718 lines): the only include, at `operators/sshex8/sshex8_laplacian.cpp:8`, is commented out.
- [x] `algebra/openmp/sfem_openmp_ShiftableJacobi_SoA.hpp` (231 lines): the name `ShiftableJacobi_SoA` appears nowhere else.
- [x] `algebra/sfem_MPIType.hpp` (31 lines): `MPIType` appears nowhere else.
- [x, refactor into the saprate class file] `algebra/sfem_SparseBlockVector.hpp` (22 lines): a stale duplicate of `SparseBlockVector`. The live class is in `algebra/sfem_MatrixFreeLinearSolver.hpp:26`.
- [x] `mesh/point_triangle_distance.hpp` (202 lines): `point_triangle_distance` appears nowhere else.
- [x] `resampling/rule35.{hpp,csv}`, `resampling/rule56.{hpp,csv}`: `rule35` and `rule56` appear nowhere else.

## Functions with no caller

Each name appears only at its own declaration and definition, checked across C/C++/CUDA, python/bindings/pysfem.cpp, drivers/, spikes/, workflows/ and tests.

- [x] `operators/tet4/cuda/cu_tet4_fff.{cu,hpp}` (`cu_tet4_fff_allocate`, `cu_tet4_fff_fill`, `elements_to_device`): the whole file is dead. Also drop the unused include at `frontend/cuda/sfem_Function_incore_cuda.cpp:34`.
- [x] `operators/hex8/cuda/cu_hex8_fff.{cu,hpp}` (`cu_hex8_fff_allocate`, `cu_hex8_fff_fill`): the whole file is dead. Also drop the include at `sfem_Function_incore_cuda.cpp:28`.
- [x] `operators/tet4/cuda/cu_tet4_adjugate.{cu,hpp}` (`cu_tet4_adjugate_allocate`, `cu_tet4_adjugate_fill`): the whole file is dead. Also drop the include at `sfem_Function_incore_cuda.cpp:33`.
- [x] `operators/hex8/cuda/cu_hex8_adjugate.{cu,hpp}` (`cu_hex8_adjugate_allocate`, `cu_hex8_adjugate_fill`): the whole file is dead. Also drop the include at `sfem_Function_incore_cuda.cpp:27`.
- [x] `operators/tet4/tet4_adjugate.{cpp,hpp}` (`tet4_adjugate_{fill,create,destroy}`, `tet4_adjugate_t`): nothing outside the pair uses them.
- [x] `operators/hex8/hex8_jacobian.{cpp,hpp}`: its only function, `hex8_adjugate_and_det_fill`, has no caller. Also drop the unused includes in `frontend/sfem_DirichletConditions.cpp`, `sfem_Function.cpp` and `sfem_NeumannConditions.cpp`.
- [x] `operators/sstet4/cuda/` (`cu_sstet4_laplacian.{cu,hpp}`, `cu_sstet4_laplacian_apply`): the whole module is dead. Also drop `CMakeLists.txt:176`.
- [x] `operators/spectral_hex/spectral_hex_mass.{cpp,hpp}` (`spectral_hex_mass_apply`, `lagrange_hex_mass_apply`): only its own cpp includes the header.
- [x] `operators/quadshell4/cuda/cu_quadshell4_integrate_values.{cu,hpp}` (`cu_quadshell4_integrate_value`, `cu_quadshell4_integrate_values`): only its own cu includes the header.
- [x] Helpers with no caller: `create_hierarchical_restriction_from_graph` (`frontend/sfem_Transfer.cpp:477-526`), `create_hierarchical_prolongation_from_graph` (`frontend/sfem_Transfer.cpp:528-583`), `make_linear_op_variant` (`frontend/sfem_LinearOperatorFactory.cpp:393-401`), `sshex8_derefine_element_connectivity` (`frontend/sfem_API.hpp:123-186`), `create_skin_sideset` (`frontend/sfem_API.hpp:189-191`), `create_zero_constraints_op` (`frontend/sfem_LinearOperatorFactory.cpp:619-622`). `sshex8_derefine_element_connectivity` is superseded by `smesh::derefine_elements` and `smesh::sshex8_device_elements_view`.
- [x] `frontend/sfem_API.hpp:91-121`: four commented-out `create_buffer` overloads.

## Environment-driven factories (create_from_env) and their remaining users

- [ ] `ContactConditions::create_from_env` (`frontend/sfem_ContactConditions.cpp:591`, `.hpp:87`): no caller.
- [ ] `NeumannConditions::create_from_env` (`frontend/sfem_NeumannConditions.cpp:289`, `.hpp:48`): its only user is `drivers/assemble.exe.cpp:40`, which scripts still use (see "Checked, still used"), so assemble.exe must be migrated first.
- [ ] `DirichletConditions::create_from_env` (`frontend/sfem_DirichletConditions.cpp:283`, `.hpp:47`): used by `drivers/assemble.exe.cpp:37` and by `create_dirichlet_conditions_from_env` (`frontend/sfem_DirichletConditions.cpp:781`). That wrapper is called by drivers sdf_obstacle.exe, test_galerkin_assembly and steady_state_sim, which must be migrated first.
- [ ] `AxisAlignedContactConditions::create_from_env` (`frontend/sfem_ContactConditions.cpp:169`, `.hpp:18`), called through `create_contact_conditions_from_env` (`frontend/sfem_ContactConditions.cpp:990`): no caller, and it ends in `SFEM_ERROR("REFACTOR ME!")`.
- For information only: `smesh::SFC::create_from_env` lives in smesh. It is used by 7 drivers/bench, `bench/cuda/bench_packed_laplacian.cpp`, `drivers/simulations/poisson.exe.cpp`, `frontend/tests/sfem_MatrixFormatsTest.cpp` and 5 spike drivers.

## Legacy implementations and drivers

- x ] Legacy tet4 NeoHookean assembly: `neohookean_assemble_{hessian,gradient,value,hessian_soa}` in `operators/tet4/tet4_neohookean.cpp`, declared in `.hpp`. None has a caller; the only call is commented out at `drivers/assemble3.exe.cpp:102`. `neohookean_assemble_hessian` is defined twice (`tet4_neohookean.cpp:921` and `vectorized/tet4_simd_neohookean.cpp:901`), and both compile under the default `SFEM_ENABLE_EXPLICIT_VECTORIZATION=ON`. Remove the 4 functions and the whole `tet4_simd_neohookean.cpp`, whose name is referenced nowhere. The stress and von Mises functions stay: drivers cauchy_stress, vonmises and cprincipal_stresses use them.
- [x] `drivers/assemble4.exe.cpp` together with `operators/tet4/tet4_isotropic_phasefield_for_fracture.cpp` and `operators/isotropic_phasefield_for_fracture.hpp`: no script or doc names assemble4, and only assemble4 uses the phase-field code. Also drop `assemble4` from `CMakeLists.txt:363`.
- [x] `drivers/bgs.exe.cpp`: no script or doc reference.
- [x] `drivers/crs_apply_dirichlet.exe.cpp`: no script or doc reference.
- [x] `drivers/sym_spmv_bench.exe.cpp`: referenced only by the exclusion list at `CMakeLists.txt:386`.
- [x] The dynamic plug-in path: `operators/generated/CMakeLists.txt`, `frontend/ops/sfem_PlugInOp.{cpp,hpp}` and the `"plugin:"` branch at `frontend/ops/sfem_OpFactory.cpp:131-136`. Its `add_subdirectory` is commented out (`CMakeLists.txt:345`), the CMake globs a `tpl/hyperelasticity` directory that does not exist at the repo root, and no `plugin:` op name is used anywhere.

## Legacy codegen scripts (python/codegen/*.py, outside framework/)

The framework imports none of these. Its `fields`, `linear_elasticity`, `navier_stokes` and `stokes` imports resolve to its own `symbolic/`, `materials/` and `generators/` modules. No CMake or shell script runs any of them, apart from the dead `operators/generated` CMake.

- [x] 75 leaf scripts that nothing imports and nothing names as `X.py`: PhaseField boundary_mass bspline bspline5 cdiv cgrad cgrad_op clagrangian_strain cu_ssquad4_interp cu_ssquad4_restrict cvfem_quad4_convection cvfem_quad4_laplacian cvfem_tri3_convection div_op dsfe ediv fe_taylor_expansion gpu_lapl gpu_lapl_apply gpu_linear_kv_integral_cuda_op grad_and_project_op hyperelasticity inverse isotropic_phase_field isotropic_phase_field_generic lagrange_legendre_gauss_lobatto lapl linear_ela_test_op linear_elasticity_op linear_kv_op lumped_boundary_mass lumped_mass macro_simplex macro_tet4 macro_tri3 make_fe mass neohookean nitsche_op p0_to_p1 p0_u_dot_grad_q p1_u_dot_grad_q parallel_eval phase_field_for_fracture_op projection_op proteus3D quad4_cvfem_flow quadrature_laplace_op rigid_body_modes simple_linear_elasticity sip_dg spectral_hex sshex8_resampling sstet4 sstet4_to_hex8_resampling stokes2 surface_integral_element surface_outflux surface_outflux_op surface_p0_to_p1 test_stencil tet10_lapl tet4_cvfem_flow tet4_lapl tri10 tri3_cvfem_flow u_dot_grad_q_op voigt_mapping volume wssmag. Five more appear only in prose, never imported: linear_elasticity navier_stokes stokes, gpu_linear_elasticity_op (in `framework/retired/PRD.md`) and cvfem_tet4_convection (in `spikes/cvfem/python/README.md`, which says the spike does not use it).
- [x] 16 helper modules imported only by the scripts in the previous item: PhaseFieldBase bubble div fe_material fields lagrange_triangle mass_op mini phase_field_for_fracture_op_base quadrature real1 shear symbolic_fe tri1 viscous_power_density_curnier vonmises.
- [x] `sr_hyperelasticity.py`, `pa_hyperelasticity.py`, `neohookean_partial_assembly.py`, `tpl_hyperelasticity.py` (zero bytes) and `tpl/hyperelasticity/symbolic_regression.pdf` (396 KB, the only file in tpl/): their only consumer is the dead `operators/generated/CMakeLists.txt`.
- [x] `franetg/` (`__init__.py`, `franetg_gen.py`, `sfem_symbolic.py`), `next/looper.py`, `intersect/tri3_line2.py`: nothing outside their own folder references them.

## Stray artifacts in source folders

- [x] `resampling/test_grid/perf.data`, `perf.data.old` (tracked, 28 KB each). They are already gone if the test_grid/ item above is ticked.
- [x] `smesh.trace.csv` (repo root) and `spikes/inexact_apply_compare/smesh.trace.csv`: tracked trace output.
- [x] `spmg_stats.csv` (repo root): tracked runtime output, written to `./spmg_stats.csv` by default (`algebra/sfem_ShiftedPenaltyMultigrid.hpp:1152`).
- [x] `docs/partial_assembly.aux`: tracked LaTeX build product of `docs/partial_assembly.tex`.

## Functions without a caller (audit of 2026-12-24)

Evidence verified on branch `audit-tests`: outside comments, the name appears only in its definition and its header, across src, drivers, python, spikes, benchmark, tests, workflows. 68 functions; paths are below `src/`.

- [x] `operators/neohookean_ogden.cpp` (3 of 20 functions): `neohookean_ogden_value_soa`, `neohookean_ogden_hessian_soa`, `neohookean_ogden_value_aos`.
- [x] `operators/sshex8/sshex8_interpolate.cpp` (6 of 6 functions): `sshex8_hierarchical_restriction`, `sshex8_hierarchical_prolongation`, `sshex8_element_node_incidence_count`, `sshex8_prolongate`, `print_stuff`, `sshex8_restrict`. The whole file goes with its header.
- [x] `operators/boundary_conditions/boundary_condition.cpp` (5 of 7 functions): `boundary_condition_init`, `apply_dirichlet_condition_vec`, `apply_zero_dirichlet_condition_vec`, `copy_at_dirichlet_nodes_vec`, `apply_dirichlet_condition_to_hessian_crs_vec`.
- [x] `operators/linear_elasticity.cpp` (2 of 21 functions): `linear_elasticity_is_opt`, `linear_elasticity_assemble_gradient_aos`.
- [x] `operators/stencil/sshex8_stencil_element_matrix_apply.cpp` (5 of 14 functions): `sshex8_linear_elasticity_category_stencils_to_tensor_coeffs`, `sshex8_linear_elasticity_element_matrix_to_tensor_coeffs`, `sshex8_stencil_element_matrix_apply3_hyteg`, `sshex8_stencil_element_matrix_apply3_hyteg_tensor`, `sshex8_stencil_eleme`.
- [x] `pizzastack/grid.cpp` (5 of 8 functions): `gridz_create`, `gridz_synchronize_field`, `gridz_read_field`, `gridz_write_field`, `gridz_z_ownership_ranges`.
- [x] `operators/navier_stokes/navier_stokes.cpp` (4 of 8 functions): `navier_stokes_assemble_value_aos`, `navier_stokes_assemble_gradient_aos`, `navier_stokes_assemble_hessian_aos`, `navier_stokes_apply_aos`.
- [x] `operators/sshex8/sshex8_laplacian.cpp` (3 of 12 functions): `print_matrix`, `affine_sshex8_laplacian_stencil_apply`, `affine_sshex8_laplacian_substructuring_inner_fff`.
- [x] `operators/hex8/hex8_neohookean_ogden_active_strain.cpp` (2 of 13 functions): `hex8_neohookean_ogden_active_strain_compressed_partial_assembly_apply`, `hex8_neohookean_ogden_active_strain_partial_assembly_diag`.
- [x] `operators/laplacian.cpp` (1 of 11 functions): `laplacian_assemble_gradient`.
- [x] `operators/macro_tet4/macro_tet4_laplacian.cpp` (2 of 8 functions): `macro_tet4_laplacian_crs_opt`, `macro_tet4_laplacian_diag_opt`.
- [x] `operators/macro_tet4/macro_tet4_linear_elasticity.cpp` (2 of 6 functions): `macro_tet4_linear_elasticity_apply_opt`, `macro_tet4_linear_elasticity_diag_opt`.
- [x] `operators/macro_tri3/macro_tri3_laplacian.cpp` (2 of 8 functions): `macro_tri3_laplacian_crs_opt`, `macro_tri3_laplacian_diag_opt`.
- [x] `operators/sstet4/sstet4_laplacian.cpp` (2 of 21 functions): `sstet4_txe`, `sstet4_laplacian_apply_elementwise`.
- [x] `operators/stokes_mini.cpp` (2 of 6 functions): `stokes_mini_assemble_gradient_aos`, `stokes_mini_apply_aos`.
- [x] `operators/tet10/tet10_linear_elasticity.cpp` (2 of 6 functions): `tet10_linear_elasticity_apply_opt`, `tet10_linear_elasticity_diag_opt`.
- [x] `amg/smoother.cpp` (1 of 2 functions): `l1_smoother`.
- [x] `operators/beam2/beam2_mass.cpp` (1 of 5 functions): `beam2_assemble_mass`.
- [x] `operators/boundary_conditions/dirichlet.cpp` (1 of 14 functions): `constraint_nodes_copy`.
- [x] `operators/hex8/hex8_linear_elasticity.cpp` (1 of 13 functions): `affine_hex8_linear_elasticity_apply`.
- [x] `operators/spectral_hex/spectral_hex_laplacian.cpp` (1 of 1 functions): `classical_lapl`. The whole file goes with its header.
- [x] `operators/tet10/tet10_laplacian.cpp` (1 of 8 functions): `tet10_laplacian_diag_opt`.
- [x] `operators/tet4/tet4_laplacian.cpp` (1 of 8 functions): `tet4_laplacian_diag_opt`.
- [x] `operators/tet4/tet4_neohookean_ogden.cpp` (1 of 12 functions): `tet4_neohookean_ogden_hessian`.
- [x] `operators/tri3/tri3_laplacian.cpp` (1 of 8 functions): `tri3_laplacian_diag_opt`.
- [x] `operators/tri6/tri6_laplacian.cpp` (1 of 8 functions): `tri6_laplacian_diag_opt`.
- [x] The `_team` entry points (9), which only the OpenMP team work would call: `operators/neohookean_ogden.cpp`: `neohookean_ogden_apply_aos_team`, `neohookean_ogden_partial_assembly_apply_team`, `neohookean_ogden_compressed_partial_assembly_apply_team`; `operators/linear_elasticity.cpp`: `linear_elasticity_apply_aos_team`, `linear_elasticity_apply_adjugate_aos_team`, `linear_elasticity_apply_adjugate_soa_team`; `operators/laplacian.cpp`: `laplacian_apply_team`; `operators/mass.cpp`: `apply_mass_team`; `operators/vector_laplacian.cpp`: `vector_laplacian_apply_team`.

- [x] `Function::linear_op_variant` (`frontend/sfem_Function.cpp`), and with it `Op::clone()` and its 18 host and 4 device implementations: nothing else calls them but `sfem_InertiaPotentialTest`.

### Functions in headers

Found the same way for `static` and `inline` functions, which the list above left out: 57 functions, 7,247 lines.

- [x] `operators/tet10/tet10_partial_assembly_neohookean_ogden_inline.hpp` (3386 lines): `tet10_ref_inc_grad`, `tet10_Zpkmn`, `tet10_SdotZ`, `tet10_expand_S`, `tet10_SdotZ_expanded`, `tet10_neohookean_ogden_hessian_from_S_ikmn`, `tet10_apply_S_ikmn`.
- [x] `operators/hex8/hex8_partial_assembly_neohookean_inline.hpp` (1054 lines): `hex8_ref_inc_grad`, `hex8_Zpkmn`, `hex8_SdotZ`, `hex8_expand_S`, `hex8_SdotZ_expanded`, `hex8_apply_S_ikmn`.
- [x] `operators/hex8/hex8_linear_elasticity_inline_cpu.hpp` (818 lines): `hex8_linear_elasticity_matrix_coord_taylor_sym`, `hex8_strain`.
- [x] `operators/tet4/tet4_linear_elasticity_inline_cpu.hpp` (445 lines): `tet4_linear_elasticity_apply_add_adj`, `tet4_linear_elasticity_crs_points`, `tet4_linear_elasticity_crs_adj_less_registers`.
- [x] `operators/tet10/tet10_neohookean_ogden_local.hpp` (244 lines): `tet10_neohookean_hessian_diag`.
- [x] `operators/sshex8/cuda/sshex8_inline_cuda.hpp` (205 lines): `cu_sshex8_txe`, `cu_sshex8_gather_flat`, `cu_sshex8_scatter_flat_add`.
- [x] `operators/hex8/hex8_inline_cpu.hpp` (165 lines): `hex8_ref_shape`, `hex8_surface_element_0`, `hex8_surface_element_1`, `hex8_surface_element_2`, `hex8_surface_element_3`, `hex8_surface_element_4`, `hex8_surface_element_5`.
- [x] `operators/hex8/cuda/hex8_linear_elasticity_matrix_inline_cuda.hpp` (148 lines): `cu_hex8_ref_shape_fun`, `cu_hex8_ref_shape_grads`, `cu_linear_elasticity_matrix_diag_block`.
- [x] `operators/tet4/vectorized/vtet4_laplacian_inline_cpu.hpp` (141 lines): `vtet4_laplacian_diag_fff`, `vtet4_laplacian_diag_add_fff`, `vtet4_laplacian_apply_add_fff`, `vtet4_laplacian_apply_points`, `vtet4_laplacian_value_points`, `vtet4_laplacian_hessian_points`, `vtet4_laplacian_diag_points`.
- [x] `operators/hex8/hex8_mass_inline_cpu.hpp` (127 lines): `hex8_mass_sum_factorization`.
- [x] `operators/tet4/cuda/tet4_inline_cuda.hpp` (50 lines): `cu_tet4_adjugate_and_det`.
- [x] `operators/spectral_hex/cuda/spectral_hex_laplacian_inline_cuda.hpp` (77 lines): `cu_spectral_hex_laplacian_apply`.
- [x] `operators/hex8/hex8_laplacian_inline_cpu.hpp` (59 lines): `hex8_laplacian_matrix_fff_taylor`, `hex8_laplacian_apply_fff_taylor`.
- [x] `operators/spectral_hex/spectral_hex_laplacian.cpp` (58 lines): `reference_lapl`.
- [x] `operators/tet4/vectorized/vtet4_inline_cpu.hpp` (53 lines): `vtet4_det_fff`, `vtet4_adjugate_and_det`.
- [x] `operators/hex8/cuda/hex8_laplacian_inline_cuda.hpp` (52 lines): `cu_hex8_laplacian_matrix_fff_taylor`.
- [x] `operators/spectral_hex/cuda/lagrange_hex_laplacian_inline_cuda.hpp` (46 lines): `cu_lagrange_hex_laplacian_apply`.
- [x] `mesh/sshex_side_code.hpp` (41 lines): `sshex_coords_from_side_code`, `sshex_side_code_from_coords`.
- [x] `operators/hex8/hex8_mooney_rivlin_visco_flexible.hpp` (28 lines): `precompute_prony_coeffs`, `history_size_per_qp_flexible`.
- [x] `operators/hex8/hex8_mooney_rivlin_visco_unique_Hi_local.hpp` (21 lines): `hex8_mooney_rivlin_update_Hi_single`.
- [x] `operators/tri3/tri3_laplacian_inline_cpu.hpp` (15 lines): `tri3_laplacian_energy_add_fff`.
- [x] `algebra/cuda/mask_cuda.cuh` (14 lines): `cu_mask_set`, `cu_mask_unset`.

## Device kernels that give wrong results (audit of 2026-12-24, CU-13)

No default selects them. Each is reached only through its environment variable, and the default kernel of the same operator is right on the same case. Ticking removes the kernel and its variable.

- [x] `SFEM_AFFINE_HEX8_TILED=1`: Laplacian HEX8, tiled (relative error 1.8 on a regular grid).
- [x] `SFEM_ENABLE_TAYLOR_EXPANSION=1`: Laplacian HEX8 from a Taylor expansion (0.093 on a sheared mesh).
- [x] `SFEM_HEX8_LINEAR_ELASTICITY_LEVEL8_KERNEL=0` and `=1`: elasticity on level 8, segmented (0.040 on a sheared mesh with lambda != mu).
  - They are the only users of `cu_hex8_linear_elasticity_matrix_block_*` in `operators/hex8/cuda/hex8_linear_elasticity_inline_cuda.hpp` (2,340 lines), which go with them.
- [x] `operators/hex8/cuda/hex8_linear_elasticity_integral_inline_cuda.hpp` (3,111 lines) and the `HEX8_SEGMENTED_SYMBOLIC` branches of the kernel 0 above: nothing defines that macro.
- [x] `SFEM_HEX8_LINEAR_ELASTICITY_LEVEL8_KERNEL=2`: elasticity on level 8, by warps; its launch fails.
- [Fix it] `SFEM_AFFINE_HEX8_ELEMENTAL_MATRIX_WARP=1`: em:Laplacian HEX8, by warps; it drops the last `nelements % 8` elements.

## The old resampling module (audit of 2026-12-24, M9 and M10)

- [x] `src/resampling/`, `drivers/resampling/grid_to_mesh.exe.cpp`, `workflows/resample/` and `SFEM_ENABLE_RESAMPLING` (OFF by default), 28,600 lines. Every mesh-level transfer ends the job on TET4 and TET10, the only elements the driver takes, and behind that the default TET10 kernel samples up to a cell off. The code is kept in `external/sresample/legacy/`, whose `src/` has the exact TET4 and HEX8 transfers; TET10 is not ported.

## Checked, still used (You can remove them and their use)

- [x] `drivers/assemble.exe.cpp` is run by `benchmark/initialize.sh:83,150` and `gpu_test/test_assemble.sh:36`.
- [x] `drivers/assemble3.exe.cpp` is run by `benchmark/initialize.sh:84,151` and `tests/macro_fem/macro_fem_elast.sh:56-57`.
- [x] `drivers/cvfem_assemble.exe.cpp` is run by `tests/cvfem3/cvfem3.sh:33` and `data/benchmarks/4_rectangle/run_cvfem_rectangle.sh:28`.
- [x] `drivers/lapl.exe.cpp` is run by `gpu_test/test_apply.sh:39` and `data/benchmarks/1_darcy_cube/post_process.sh:29`. `laplacian_apply.exe` is run by `tests/hex8_laplacian/hex8_laplacian.sh`, so both stay until those scripts are migrated.
- [x] `operators/tet4/vectorized/vtet4_laplacian.*` is used by `tet4_laplacian.cpp`; only `tet4_simd_neohookean.cpp` is listed above.
- [x] `operators/generic/generic_hyperelasticity.cpp` is a 1-line include of a header-only file, which `frontend/ops/sfem_Hyperelasticity.cpp` uses.
- [x] Codegen keep set:
  - [x] `sr_visco_hyper_unique_Hi.py` generates the live `hex8_mooney_rivlin_visco_unique_Hi_local.hpp` and is cited in `workflows/prony_torsion/SPIKE.md:418`.
  - [x] `laplace_op.py` is named as the generator in the headers of the live tri3, tri6 and tet10 laplacians.
  - [x] Their import closure stays with them: aahex8 canon edge2 fe hex27 hex8 lagrange quad4 sfem_codegen stensor tet10 tet20 tet4 tri3 tri6 weighted_fe.
- [x] `benchmark/baseline.cu` is built by `benchmark/measure_perf.sh`.
- [x] `workflows/ldp_containment/omp/*.c` are standalone libgomp measurements driven by their own sbatch files.
- [x] `spikes/cvfem/docs/*.pdf` are built from tracked .tex beside them and are kept as reports.
- [x] `spikes/cvfem/subpar/` is the intentional quarantine (gated by the `cvfem_subpar_compiles` ctest). Keep it.
- These exist only in the main checkout (`../sfem`, untracked) and are absent from this worktree: `algebra/accelerate/`, `frontend/contact/*.bak_20260831_200801` (3 files), the root files `-h` and `arning:p`, `python/sfem/CMakeCache.txt`, `data/vtk/sfem.trace.csv`. Delete them there by hand if wanted.

## Applied (2026-10-26)

The ticked items are removed on branch `dead-code`, one commit per heading. Where the result differs from the lines above:

- Paths after the RENAME.md file renames: the CUDA fff and adjugate fills are `operators/{tet4,hex8}/cuda/{tet4,hex8}_{fff,adjugate}_cuda.{cu,hpp}`, the sstet4 Laplacian is `sstet4_laplacian_cuda.{cu,hpp}`, the quadshell4 integrals are `quadshell4_integrate_values_cuda.{cu,hpp}`.
- Module entries for folders the removals emptied leave `CMakeLists.txt` too: driver module `contact`, and `operators/sstet4/cuda` and `operators/quadshell4/cuda`.
- `algebra/sfem_SparseBlockVector.hpp` now holds the live `SparseBlockVector` and `create_sparse_block_vector`, moved out of `sfem_MatrixFreeLinearSolver.hpp`, which includes it.
- `resampling/rule_T.m` is removed with `rule56.csv`: it only reads and plots that rule.
- The 75-script line names 70 scripts; with the five prose-only ones, 75 go.
- A removed `#else` line's trailing comment stays as a comment line (`// 20-27% faster on M1`, `// New partial assembly implementation`).
- Left as they are: the commented-out includes of removed headers (`hex8_mooney_rivlin_visco_flexible.cpp:19`, `sshex8_laplacian.cpp:8`), the docstring of `tests/test_plans_are_consumed.py` and the history in `ARCHITECTURE.html` that name `retired/` files, `.vscode/launch.json`'s test_grid path, and `workflows/decomposition/partition_mesh_based_on_operator.sh`, which calls the removed metis driver (it was already not built).

## Applied (2026-12-24)

The items ticked after the audit are removed on branch `audit-tests`, one commit per heading. Where the result differs from the lines above:

- The nine `_team` entry points stay: the line is wrong. `SFEM_TEAM_KERNEL(TEAM, name)` (`base/sfem_team.h`) builds `name##_team`, so `Laplacian`, `LinearElasticity`, `Mass`, `NeoHookeanOgden` and `VectorLaplacian` call them although no text search finds the names.
- `operators/spectral_hex/spectral_hex_laplacian.cpp` stays without `classical_lapl` and `reference_lapl`: `spectral_hex_laplacian_apply` in it is used.
- `SFEM_HEX8_LINEAR_ELASTICITY_LEVEL8_KERNEL` accepts 3 to 7; the removed 0, 1 and 2 are refused.
- `SFEM_AFFINE_HEX8_ELEMENTAL_MATRIX_WARP=1` is fixed: the element count is rounded up to whole warps. `sfem_CudaEMVectorWarpOpTest` compares it with the default kernel for 5, 45, 320 and 605 elements.
- `gap_from_sdf` and `geometry_aware_gap_from_sdf` were built with the old resampling module but use `sresample`. They are now built with it, so by default.
- `operators/tet4/vectorized` was wrong, not only unused: with `SFEM_ENABLE_V=1` the Laplacian on TET4 has a relative error of 1.0. `SFEM_ENABLE_EXPLICIT_VECTORIZATION` switched nothing else and goes with it.
- Scripts that only ran a removed driver are gone (`dev/gpu_test/`, `dev/perf/compare_perf.sh`, `dev/matlab/square/create_problem.sh`, six under `dev/tests/`, seven under `data/benchmarks/`). `dev/benchmark/initialize.sh`, `data/benchmarks/1_darcy_cube/post_process.sh`, `dev/tests/hex8_laplacian/hex8_solve.sh` and `dev/tests/compare/verify.sh` lose that one step.
- Not of the lists above: the drivers `mgsolve`, `multiblock_ssgmg_poisson` and `obstacle` are gone, their problems being cases of `poisson` and `playground` (`obstacle` ended in "REFACTOR ME!"), with the scripts that did nothing but run them: `dev/tests/hex8_obstacle/`, `dev/tests/pump/`, `dev/tests/hex8_laplacian/hex8_solve.sh`, `dev/tests/steady_state/steady_state_mg.sh` and `dev/tests/test_linear_elasticity_cuda.sh`.
- Headers and documents that name a removed generator script give the commit that has it (`d6460d82f`).
- `spikes/cvfem/subpar/README.md` is now `spikes/cvfem/docs/RETIRED_VARIANTS.md`: the measurements that decided against each variant stay. The options `CVFEM_ENABLE_SUBPAR`, `CVFEM_ENABLE_SUBPAR_EM` and `CVFEM_ENABLE_BLAS` are gone, and the generator no longer writes the third header. `--partial-assembly`, whose kernels are not in `subpar/`, runs again instead of being refused.

Left over by these removals:

- [ ] Functions whose last caller was a removed driver: `cvfem_tri3_diffusion_assemble_hessian` (`operators/cvfem/cvfem_tri3_diffusion.*`), `laplacian_is_opt` (`operators/laplacian.*`), `tet4_fff_create` and `tet4_fff_destroy`, `write_crs` (`algebra/crs/sfem_CRS.*`).
- [ ] `operators/boundary_conditions/boundary_condition_io.*` (`read_boundary_conditions`, its only function) and what is left of `pizzastack/grid.*` (`grid1_synchronize`, `read_raw_file`, `write_raw_file`): no caller.
- [ ] `spikes/inexact_apply_compare` without its `qp/`, `*.md` and `measured_*.json`: harnesses around the `*_inexact_apply_*_impl` kernels that `93c1e11e3` replaced with the library's stored-tangent operator. It does not configure since; `drivers/bench/bench_inexact` measures the same formats from the library.
- [ ] `python/codegen/framework/tools/roofline.py` with `tests/test_roofline.py`: it reads kernels in `*.hpp`, and since the mesh kernels are in `*_operator.cpp` it finds none. Pointed at those it sees 4 to 12 bytes per element, because their gathers are staged. Only `spikes/inexact_apply_compare/run_roofline.sh` runs it.
- [ ] `dev/tests/ref/oracle.py`, `dev/tests/skewed/oracle.py`, `dev/perf/usolve.sh` and `dev/tests/macro_fem/macro_fem.sh`: the scripts beside them are gone.
- [ ] `data/vtk/joint-hex.sh`, `data/benchmarks/meshes/create_cyclic_ss_mesh.sh` and `data/exodus/LeakageTest_Fluid*.sh`: they made the meshes of the removed `obstacle` and `mgsolve` scripts.
- [ ] The device branch of `hessian_coo_sym` (`src/frontend/sfem_LinearOperatorFactory.cpp`) with `d_sym_coo_spmv` (`src/algebra/cuda/sfem_crs_spmv_cuda.*`): `create_linear_operator` refuses `COO_SYM` on the device before it gets there, as it does `CRS_SYM`. No test runs it, and it hands cuSPARSE the host's column indices.
- [ ] `drivers/mech/al_twist.exe.cpp` with `src/frontend/al_contact/sfem_ALSelfContact.*` and `sfem_ALBody.*`: a second implementation of the self-contact solver, which only this driver and `sfem_ALSelfContactCheckpointTest` use. The playground runs the same sheet (`workflows/twist`) with `ALSelfContactSolver`. Only `al_twist` has the Anderson acceleration and the energy balance.
