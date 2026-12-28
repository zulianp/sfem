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
Laplacian TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Laplacian QUAD9 create=abort
Laplacian TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian HEX27 create=abort
Laplacian SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Laplacian MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplacian SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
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
PackedLaplacian SSQUAD4 create=abort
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
SpectralElementLaplacian SSQUAD4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=abort derefine_to_2=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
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
em:Laplacian SSQUAD4 create=abort
em:Laplacian MIXED create=refused
em:Laplacian TWOBLOCK create=refused
em:Laplacian SSTWOBLOCK apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
VectorLaplacian TRI3 create=abort
VectorLaplacian TRI6 create=abort
VectorLaplacian QUAD4 create=abort
VectorLaplacian QUAD9 create=abort
VectorLaplacian TET4 create=abort
VectorLaplacian TET10 create=abort
VectorLaplacian HEX8 apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort BSR=abort
VectorLaplacian HEX27 create=abort
VectorLaplacian SSHEX8 apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort
VectorLaplacian SSTET4 create=abort
VectorLaplacian SSQUAD4 create=abort
VectorLaplacian MIXED create=abort
VectorLaplacian TWOBLOCK apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort BSR=abort
VectorLaplacian SSTWOBLOCK apply=abort adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort
Mass TRI3 apply=ok adds=ok symmetry=ok value=refused steps=abort diag=abort packed_apply=ok packed_gradient=ok packed_value=refused CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Mass TRI6 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass QUAD4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass QUAD9 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass TET4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass TET10 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass HEX8 apply=ok adds=ok symmetry=ok value=refused steps=abort diag=abort packed_apply=ok packed_gradient=ok packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass HEX27 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass SSHEX8 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused derefine_to_2=refused derefine_to_1=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass SSTET4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused derefine_to_2=refused derefine_to_1=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass SSQUAD4 apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused derefine_to_2=refused derefine_to_1=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass MIXED apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass TWOBLOCK apply=ok adds=ok symmetry=ok value=refused steps=abort diag=abort packed_apply=ok packed_gradient=ok packed_value=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
Mass SSTWOBLOCK apply=abort adds=abort symmetry=abort value=abort steps=abort diag=abort packed_apply=abort packed_gradient=abort packed_value=refused derefine_to_2=refused derefine_to_1=refused derefine_block=refused CRS=abort SELL=abort CRS_SYM=abort COO_SYM=abort SPLITCRS=abort
LumpedMass TRI3 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass TRI6 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass QUAD4 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass TET4 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass TET10 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass HEX8 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass HEX27 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass SSHEX8 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=abort
LumpedMass SSTET4 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=abort
LumpedMass SSQUAD4 apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused BSR=abort
LumpedMass MIXED apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass TWOBLOCK apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=abort
LumpedMass SSTWOBLOCK apply=refused adds=refused symmetry=refused value=refused steps=abort diag=refused packed_apply=refused packed_gradient=refused packed_value=refused derefine_to_2=refused derefine_to_1=refused derefine_block=refused BSR=abort
InertiaPotential TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential QUAD4 create=refused
InertiaPotential QUAD9 create=refused
InertiaPotential TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
InertiaPotential SSTET4 create=refused
InertiaPotential SSQUAD4 create=refused
InertiaPotential MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
InertiaPotential SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
LinearElasticity TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=abort
LinearElasticity TRI6 create=abort
LinearElasticity QUAD4 create=abort
LinearElasticity QUAD9 create=abort
LinearElasticity TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort BSR=abort
LinearElasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity HEX27 create=abort
LinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearElasticity SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort
LinearElasticity SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=abort packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort
LinearElasticity MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
LinearElasticityHyTeG TRI3 create=refused
LinearElasticityHyTeG TRI6 create=refused
LinearElasticityHyTeG QUAD4 create=refused
LinearElasticityHyTeG QUAD9 create=refused
LinearElasticityHyTeG TET4 create=refused
LinearElasticityHyTeG TET10 create=refused
LinearElasticityHyTeG HEX8 create=refused
LinearElasticityHyTeG HEX27 create=refused
LinearElasticityHyTeG SSHEX8 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort
LinearElasticityHyTeG SSTET4 create=abort
LinearElasticityHyTeG SSQUAD4 create=abort
LinearElasticityHyTeG MIXED create=refused
LinearElasticityHyTeG TWOBLOCK create=refused
LinearElasticityHyTeG SSTWOBLOCK apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort
em:LinearElasticity TRI3 create=refused
em:LinearElasticity TRI6 create=refused
em:LinearElasticity QUAD4 create=refused
em:LinearElasticity QUAD9 create=refused
em:LinearElasticity TET4 create=refused
em:LinearElasticity TET10 create=refused
em:LinearElasticity HEX8 create=refused
em:LinearElasticity HEX27 create=refused
em:LinearElasticity SSHEX8 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort
em:LinearElasticity SSTET4 apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok BSR=abort
em:LinearElasticity SSQUAD4 create=abort
em:LinearElasticity MIXED create=refused
em:LinearElasticity TWOBLOCK create=refused
em:LinearElasticity SSTWOBLOCK apply=abort reference=ok reference_gradient=abort adds=ok symmetry=ok value=abort steps=abort diag=ok block_diag=ok packed_apply=ok packed_gradient=abort packed_value=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort
NeoHookeanOgden TRI3 create=abort
NeoHookeanOgden TRI6 create=abort
NeoHookeanOgden QUAD4 create=abort
NeoHookeanOgden QUAD9 create=abort
NeoHookeanOgden TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden HEX27 create=abort
NeoHookeanOgden SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=abort
NeoHookeanOgden SSTET4 create=abort
NeoHookeanOgden SSQUAD4 create=abort
NeoHookeanOgden MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort
NeoHookeanOgdenPacked TRI3 create=abort
NeoHookeanOgdenPacked TRI6 create=abort
NeoHookeanOgdenPacked QUAD4 create=abort
NeoHookeanOgdenPacked QUAD9 create=abort
NeoHookeanOgdenPacked TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgdenPacked TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgdenPacked HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgdenPacked HEX27 create=abort
NeoHookeanOgdenPacked SSHEX8 create=abort
NeoHookeanOgdenPacked SSTET4 create=abort
NeoHookeanOgdenPacked SSQUAD4 create=abort
NeoHookeanOgdenPacked MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgdenPacked TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgdenPacked SSTWOBLOCK create=abort
NeoHookeanOgdenActiveStrainPacked TRI3 create=abort
NeoHookeanOgdenActiveStrainPacked TRI6 create=abort
NeoHookeanOgdenActiveStrainPacked QUAD4 create=abort
NeoHookeanOgdenActiveStrainPacked QUAD9 create=abort
NeoHookeanOgdenActiveStrainPacked TET4 create=abort
NeoHookeanOgdenActiveStrainPacked TET10 create=abort
NeoHookeanOgdenActiveStrainPacked HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgdenActiveStrainPacked HEX27 create=abort
NeoHookeanOgdenActiveStrainPacked SSHEX8 create=abort
NeoHookeanOgdenActiveStrainPacked SSTET4 create=abort
NeoHookeanOgdenActiveStrainPacked SSQUAD4 create=abort
NeoHookeanOgdenActiveStrainPacked MIXED create=abort
NeoHookeanOgdenActiveStrainPacked TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgdenActiveStrainPacked SSTWOBLOCK create=abort
MooneyRivlinActiveStrainPacked TRI3 create=abort
MooneyRivlinActiveStrainPacked TRI6 create=abort
MooneyRivlinActiveStrainPacked QUAD4 create=abort
MooneyRivlinActiveStrainPacked QUAD9 create=abort
MooneyRivlinActiveStrainPacked TET4 create=abort
MooneyRivlinActiveStrainPacked TET10 create=abort
MooneyRivlinActiveStrainPacked HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinActiveStrainPacked HEX27 create=abort
MooneyRivlinActiveStrainPacked SSHEX8 create=abort
MooneyRivlinActiveStrainPacked SSTET4 create=abort
MooneyRivlinActiveStrainPacked SSQUAD4 create=abort
MooneyRivlinActiveStrainPacked MIXED create=abort
MooneyRivlinActiveStrainPacked TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinActiveStrainPacked SSTWOBLOCK create=abort
Hyperelasticity TRI3 create=abort
Hyperelasticity TRI6 create=abort
Hyperelasticity QUAD4 create=abort
Hyperelasticity QUAD9 create=abort
Hyperelasticity TET4 create=abort
Hyperelasticity TET10 create=abort
Hyperelasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=abort
Hyperelasticity HEX27 create=abort
Hyperelasticity SSHEX8 create=abort
Hyperelasticity SSTET4 create=abort
Hyperelasticity SSQUAD4 create=abort
Hyperelasticity MIXED create=abort
Hyperelasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=abort
Hyperelasticity SSTWOBLOCK create=abort
GeneratedLaplace TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace QUAD9 apply=refused reference=abort reference_gradient=abort adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace HEX27 apply=refused reference=abort reference_gradient=abort adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedLaplace SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
GeneratedVectorMass TRI3 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass TRI6 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
GeneratedVectorMass QUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass QUAD9 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
GeneratedVectorMass TET4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass TET10 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass HEX8 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass HEX27 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass SSHEX8 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedVectorMass SSTET4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedVectorMass SSQUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedVectorMass MIXED apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass TWOBLOCK apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedVectorMass SSTWOBLOCK apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedLinearElasticity TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity TRI6 apply=ok reference=abort reference_gradient=abort adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity QUAD4 apply=ok reference=abort reference_gradient=abort adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity QUAD9 apply=refused reference=abort reference_gradient=abort adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
GeneratedLinearElasticity TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity HEX27 apply=ok reference=abort reference_gradient=abort adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearElasticity SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearElasticity SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearElasticity MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedLinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedLinearKelvinVoigt TRI3 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt TRI6 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
GeneratedLinearKelvinVoigt QUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt QUAD9 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
GeneratedLinearKelvinVoigt TET4 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt TET10 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt HEX8 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt HEX27 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt SSHEX8 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearKelvinVoigt SSTET4 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearKelvinVoigt SSQUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearKelvinVoigt MIXED apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt TWOBLOCK apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedLinearKelvinVoigt SSTWOBLOCK apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedNeoHookeanOgden TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
GeneratedNeoHookeanOgden TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanOgden SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanOgden SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanOgden MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanOgden SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedStableNeoHookean TRI3 create=abort
GeneratedStableNeoHookean TRI6 create=abort
GeneratedStableNeoHookean QUAD4 create=abort
GeneratedStableNeoHookean QUAD9 create=abort
GeneratedStableNeoHookean TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedStableNeoHookean TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedStableNeoHookean HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedStableNeoHookean HEX27 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
GeneratedStableNeoHookean SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedStableNeoHookean SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedStableNeoHookean SSQUAD4 create=abort
GeneratedStableNeoHookean MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedStableNeoHookean TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedStableNeoHookean SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedSaintVenantKirchhoff TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
GeneratedSaintVenantKirchhoff TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedSaintVenantKirchhoff SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedSaintVenantKirchhoff SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedSaintVenantKirchhoff MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedSaintVenantKirchhoff SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedModifiedMooneyRivlin TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
GeneratedModifiedMooneyRivlin TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedModifiedMooneyRivlin SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedModifiedMooneyRivlin SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedModifiedMooneyRivlin MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedModifiedMooneyRivlin SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedMooneyRivlinProny TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny TRI6 create=abort
GeneratedMooneyRivlinProny QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny QUAD9 create=abort
GeneratedMooneyRivlinProny TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinProny SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinProny SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinProny MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedMooneyRivlinProny SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TRI6 create=abort
GeneratedContinuedMooneyRivlinProny QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny QUAD9 create=abort
GeneratedContinuedMooneyRivlinProny TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedContinuedMooneyRivlinProny MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TRI6 create=abort
GeneratedNeoHookeanKelvinVoigt QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt QUAD9 create=abort
GeneratedNeoHookeanKelvinVoigt TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt HEX27 create=abort
GeneratedNeoHookeanKelvinVoigt SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt TRI3 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt TRI6 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
GeneratedMooneyRivlinKelvinVoigt QUAD4 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt QUAD9 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
GeneratedMooneyRivlinKelvinVoigt TET4 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt TET10 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt HEX8 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt HEX27 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
GeneratedMooneyRivlinKelvinVoigt SSHEX8 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt SSTET4 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt SSQUAD4 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt MIXED apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt TWOBLOCK apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt SSTWOBLOCK apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
)table";

#endif  // SFEM_OPERATOR_CONSISTENCY_TABLE_HPP
