#ifndef SFEM_OPERATOR_CONSISTENCY_TABLE_HPP
#define SFEM_OPERATOR_CONSISTENCY_TABLE_HPP

// The outcomes of sfem_OperatorConsistencyTest, one row per operator and element; checks that do not apply are left out.
//   ok       within the tolerance
//   WRONG    a success status with a wrong result: a defect
//   refused  a failure status
//   abort    the process ended itself, with a message
//   CRASH    the process ended in a memory error, or hung: a defect
// WRONG, CRASH and abort are the known failures.  `sfem_OperatorConsistencyTest print` writes the rows; their number may only
// shrink.
static const char *const operator_consistency_table = R"table(
Laplacian TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
Laplacian TRI6 apply=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
Laplacian QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Laplacian QUAD9 create=abort
Laplacian TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
Laplacian TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
Laplacian HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=abort CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian HEX27 create=abort
Laplacian SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Laplacian SSTET4 apply=ok adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Laplacian MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=abort CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
Laplacian TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=abort CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
PackedLaplacian TRI3 create=abort
PackedLaplacian TRI6 create=abort
PackedLaplacian QUAD4 create=abort
PackedLaplacian QUAD9 create=abort
PackedLaplacian TET4 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
PackedLaplacian TET10 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
PackedLaplacian HEX8 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
PackedLaplacian HEX27 create=abort
PackedLaplacian SSHEX8 create=abort
PackedLaplacian SSTET4 create=abort
PackedLaplacian MIXED apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
PackedLaplacian TWOBLOCK apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
PackedLaplacian SSTWOBLOCK create=abort
SpectralElementLaplacian TRI3 create=refused
SpectralElementLaplacian TRI6 create=refused
SpectralElementLaplacian QUAD4 create=refused
SpectralElementLaplacian QUAD9 create=refused
SpectralElementLaplacian TET4 create=refused
SpectralElementLaplacian TET10 create=refused
SpectralElementLaplacian HEX8 create=refused
SpectralElementLaplacian HEX27 create=refused
SpectralElementLaplacian SSHEX8 apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
SpectralElementLaplacian SSTET4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort derefine_to_2=abort derefine_to_1=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
SpectralElementLaplacian MIXED create=refused
SpectralElementLaplacian TWOBLOCK create=refused
SpectralElementLaplacian SSTWOBLOCK apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort derefine_to_2=abort derefine_to_1=abort derefine_block=abort CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
em:Laplacian TRI3 create=refused
em:Laplacian TRI6 create=refused
em:Laplacian QUAD4 create=refused
em:Laplacian QUAD9 create=refused
em:Laplacian TET4 create=refused
em:Laplacian TET10 create=refused
em:Laplacian HEX8 create=refused
em:Laplacian HEX27 create=refused
em:Laplacian SSHEX8 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
em:Laplacian SSTET4 create=abort
em:Laplacian MIXED create=refused
em:Laplacian TWOBLOCK create=refused
em:Laplacian SSTWOBLOCK apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
VectorLaplacian TRI3 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
VectorLaplacian TRI6 create=abort
VectorLaplacian QUAD4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
VectorLaplacian QUAD9 create=abort
VectorLaplacian TET4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
VectorLaplacian TET10 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
VectorLaplacian HEX8 apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
VectorLaplacian HEX27 create=abort
VectorLaplacian SSHEX8 apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort BSR_SYM=abort
VectorLaplacian SSTET4 create=abort
VectorLaplacian MIXED apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
VectorLaplacian TWOBLOCK apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
VectorLaplacian SSTWOBLOCK apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort BSR_SYM=abort
Mass TRI3 apply=ok adds=ok symmetry=ok value=refused steps=abort diag=abort packed_apply=ok packed_gradient=ok packed_value=refused CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
Mass TRI6 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass QUAD4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass QUAD9 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass TET4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass TET10 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass HEX8 apply=ok adds=ok symmetry=ok value=refused steps=abort diag=abort packed_apply=ok packed_gradient=ok packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass HEX27 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass SSHEX8 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused derefine_to_2=refused derefine_to_1=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass SSTET4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused derefine_to_2=refused derefine_to_1=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass MIXED apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass TWOBLOCK apply=ok adds=ok symmetry=ok value=refused steps=abort diag=abort packed_apply=ok packed_gradient=ok packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass SSTWOBLOCK apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused derefine_to_2=refused derefine_to_1=refused derefine_block=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
LumpedMass TRI3 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass TRI6 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass QUAD4 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass TET4 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass TET10 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass HEX8 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass HEX27 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass SSHEX8 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=abort BSR_SYM=abort
LumpedMass SSTET4 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=abort BSR_SYM=abort
LumpedMass MIXED apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass TWOBLOCK apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort BSR_SYM=abort
LumpedMass SSTWOBLOCK apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused derefine_block=refused BSR=abort BSR_SYM=abort
InertiaPotential TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential QUAD4 create=refused
InertiaPotential QUAD9 create=refused
InertiaPotential TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
InertiaPotential SSTET4 create=refused
InertiaPotential MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
InertiaPotential SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
LinearElasticity TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=abort BSR_SYM=abort
LinearElasticity TRI6 create=abort
LinearElasticity QUAD4 create=abort
LinearElasticity QUAD9 create=abort
LinearElasticity TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
LinearElasticity TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort BSR=abort BSR_SYM=abort
LinearElasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=WRONG
LinearElasticity HEX27 create=abort
LinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
LinearElasticity SSTET4 apply=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort BSR=abort BSR_SYM=abort
LinearElasticity MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
LinearElasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=WRONG
LinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
LinearElasticityHyTeG TRI3 create=refused
LinearElasticityHyTeG TRI6 create=refused
LinearElasticityHyTeG QUAD4 create=refused
LinearElasticityHyTeG QUAD9 create=refused
LinearElasticityHyTeG TET4 create=refused
LinearElasticityHyTeG TET10 create=refused
LinearElasticityHyTeG HEX8 create=refused
LinearElasticityHyTeG HEX27 create=refused
LinearElasticityHyTeG SSHEX8 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort BSR_SYM=abort
LinearElasticityHyTeG SSTET4 create=abort
LinearElasticityHyTeG MIXED create=refused
LinearElasticityHyTeG TWOBLOCK create=refused
LinearElasticityHyTeG SSTWOBLOCK apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort BSR_SYM=abort
em:LinearElasticity TRI3 create=refused
em:LinearElasticity TRI6 create=refused
em:LinearElasticity QUAD4 create=refused
em:LinearElasticity QUAD9 create=refused
em:LinearElasticity TET4 create=refused
em:LinearElasticity TET10 create=refused
em:LinearElasticity HEX8 create=refused
em:LinearElasticity HEX27 create=refused
em:LinearElasticity SSHEX8 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort BSR_SYM=abort
em:LinearElasticity SSTET4 apply=abort reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort BSR=abort BSR_SYM=abort
em:LinearElasticity MIXED create=refused
em:LinearElasticity TWOBLOCK create=refused
em:LinearElasticity SSTWOBLOCK apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort BSR_SYM=abort
NeoHookeanOgden TRI3 create=abort
NeoHookeanOgden TRI6 create=abort
NeoHookeanOgden QUAD4 create=abort
NeoHookeanOgden QUAD9 create=abort
NeoHookeanOgden TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgden TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgden HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgden HEX27 create=abort
NeoHookeanOgden SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=abort BSR_SYM=abort
NeoHookeanOgden SSTET4 create=abort
NeoHookeanOgden MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgden TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgden SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort BSR_SYM=abort
NeoHookeanOgdenPacked TRI3 create=abort
NeoHookeanOgdenPacked TRI6 create=abort
NeoHookeanOgdenPacked QUAD4 create=abort
NeoHookeanOgdenPacked QUAD9 create=abort
NeoHookeanOgdenPacked TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgdenPacked TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgdenPacked HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgdenPacked HEX27 create=abort
NeoHookeanOgdenPacked SSHEX8 create=abort
NeoHookeanOgdenPacked SSTET4 create=abort
NeoHookeanOgdenPacked MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgdenPacked TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgdenPacked SSTWOBLOCK create=abort
NeoHookeanOgdenActiveStrainPacked TRI3 create=abort
NeoHookeanOgdenActiveStrainPacked TRI6 create=abort
NeoHookeanOgdenActiveStrainPacked QUAD4 create=abort
NeoHookeanOgdenActiveStrainPacked QUAD9 create=abort
NeoHookeanOgdenActiveStrainPacked TET4 create=abort
NeoHookeanOgdenActiveStrainPacked TET10 create=abort
NeoHookeanOgdenActiveStrainPacked HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
NeoHookeanOgdenActiveStrainPacked HEX27 create=abort
NeoHookeanOgdenActiveStrainPacked SSHEX8 create=abort
NeoHookeanOgdenActiveStrainPacked SSTET4 create=abort
NeoHookeanOgdenActiveStrainPacked MIXED create=abort
NeoHookeanOgdenActiveStrainPacked TWOBLOCK create=abort
NeoHookeanOgdenActiveStrainPacked SSTWOBLOCK create=abort
MooneyRivlinActiveStrainPacked TRI3 create=abort
MooneyRivlinActiveStrainPacked TRI6 create=abort
MooneyRivlinActiveStrainPacked QUAD4 create=abort
MooneyRivlinActiveStrainPacked QUAD9 create=abort
MooneyRivlinActiveStrainPacked TET4 create=abort
MooneyRivlinActiveStrainPacked TET10 create=abort
MooneyRivlinActiveStrainPacked HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
MooneyRivlinActiveStrainPacked HEX27 create=abort
MooneyRivlinActiveStrainPacked SSHEX8 create=abort
MooneyRivlinActiveStrainPacked SSTET4 create=abort
MooneyRivlinActiveStrainPacked MIXED create=abort
MooneyRivlinActiveStrainPacked TWOBLOCK create=abort
MooneyRivlinActiveStrainPacked SSTWOBLOCK create=abort
Hyperelasticity TRI3 create=abort
Hyperelasticity TRI6 create=abort
Hyperelasticity QUAD4 create=abort
Hyperelasticity QUAD9 create=abort
Hyperelasticity TET4 create=abort
Hyperelasticity TET10 create=abort
Hyperelasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=abort BSR_SYM=abort
Hyperelasticity HEX27 create=abort
Hyperelasticity SSHEX8 create=abort
Hyperelasticity SSTET4 create=abort
Hyperelasticity MIXED create=abort
Hyperelasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=abort BSR_SYM=abort
Hyperelasticity SSTWOBLOCK create=abort
GeneratedLaplace TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace TRI6 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused CRS=refused SELL=refused CRS_SYM=abort COO_SYM=abort SPLITCRS=refused
GeneratedLaplace QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace QUAD9 apply=refused reference=abort reference_gradient=abort adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused CRS=refused SELL=refused CRS_SYM=abort COO_SYM=abort SPLITCRS=refused
GeneratedLaplace TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace HEX27 apply=refused reference=abort reference_gradient=abort adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused CRS=refused SELL=refused CRS_SYM=abort COO_SYM=abort SPLITCRS=refused
GeneratedLaplace SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace SSTET4 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused CRS=refused SELL=refused CRS_SYM=abort COO_SYM=abort SPLITCRS=refused
GeneratedLaplace MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedLaplace SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=ok SELL=ok CRS_SYM=abort COO_SYM=abort SPLITCRS=ok
GeneratedVectorMass TRI3 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass TRI6 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused BSR_SYM=abort
GeneratedVectorMass QUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass QUAD9 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused BSR_SYM=abort
GeneratedVectorMass TET4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass TET10 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass HEX8 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass HEX27 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass SSHEX8 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass SSTET4 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedVectorMass MIXED apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass TWOBLOCK apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedVectorMass SSTWOBLOCK apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity TRI6 apply=ok reference=abort reference_gradient=abort adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity QUAD4 apply=ok reference=abort reference_gradient=abort adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity QUAD9 apply=refused reference=abort reference_gradient=abort adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused BSR_SYM=abort
GeneratedLinearElasticity TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity HEX27 apply=ok reference=abort reference_gradient=abort adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity SSTET4 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=abort block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedLinearElasticity MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedLinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt TRI3 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt TRI6 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused BSR_SYM=abort
GeneratedLinearKelvinVoigt QUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt QUAD9 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused BSR_SYM=abort
GeneratedLinearKelvinVoigt TET4 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt TET10 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt HEX8 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt HEX27 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt SSHEX8 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt SSTET4 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedLinearKelvinVoigt MIXED apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt TWOBLOCK apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedLinearKelvinVoigt SSTWOBLOCK apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused BSR_SYM=abort
GeneratedNeoHookeanOgden TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden SSTET4 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedNeoHookeanOgden MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanOgden SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedStableNeoHookean TRI3 create=abort
GeneratedStableNeoHookean TRI6 create=abort
GeneratedStableNeoHookean QUAD4 create=abort
GeneratedStableNeoHookean QUAD9 create=abort
GeneratedStableNeoHookean TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedStableNeoHookean TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedStableNeoHookean HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedStableNeoHookean HEX27 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused BSR_SYM=abort
GeneratedStableNeoHookean SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedStableNeoHookean SSTET4 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedStableNeoHookean MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedStableNeoHookean TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedStableNeoHookean SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused BSR_SYM=abort
GeneratedSaintVenantKirchhoff TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff SSTET4 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedSaintVenantKirchhoff MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedSaintVenantKirchhoff SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused BSR_SYM=abort
GeneratedModifiedMooneyRivlin TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin SSTET4 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=abort block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedModifiedMooneyRivlin MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedModifiedMooneyRivlin SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny TRI6 create=abort
GeneratedMooneyRivlinProny QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny QUAD9 create=abort
GeneratedMooneyRivlinProny TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny SSTET4 create=abort
GeneratedMooneyRivlinProny MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinProny SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny TRI6 create=abort
GeneratedContinuedMooneyRivlinProny QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny QUAD9 create=abort
GeneratedContinuedMooneyRivlinProny TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny SSTET4 create=abort
GeneratedContinuedMooneyRivlinProny MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedContinuedMooneyRivlinProny SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt TRI6 create=abort
GeneratedNeoHookeanKelvinVoigt QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt QUAD9 create=abort
GeneratedNeoHookeanKelvinVoigt TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt HEX27 create=abort
GeneratedNeoHookeanKelvinVoigt SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt SSTET4 create=abort
GeneratedNeoHookeanKelvinVoigt MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok BSR_SYM=abort
GeneratedNeoHookeanKelvinVoigt SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt TRI3 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt TRI6 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt QUAD4 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt QUAD9 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt TET4 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt TET10 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt HEX8 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt HEX27 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt SSHEX8 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt SSTET4 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused derefine_to_2=refused derefine_to_1=refused BSR=refused BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt MIXED apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt TWOBLOCK apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok BSR_SYM=abort
GeneratedMooneyRivlinKelvinVoigt SSTWOBLOCK apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok BSR_SYM=abort
)table";

#endif  // SFEM_OPERATOR_CONSISTENCY_TABLE_HPP
