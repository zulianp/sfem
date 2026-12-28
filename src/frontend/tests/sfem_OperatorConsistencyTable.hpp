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
Laplace TRI3 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace TRI6 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace QUAD4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace QUAD9 apply=refused linear_field=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace TET4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace TET10 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace HEX8 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace HEX27 apply=refused linear_field=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace SSHEX8 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace SSTET4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace SSQUAD4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace MIXED apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace TWOBLOCK apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
Laplace SSTWOBLOCK apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=ok SELL=ok CRS_SYM=ok COO_SYM=ok SPLITCRS=ok
VectorMass TRI3 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass TRI6 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
VectorMass QUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass QUAD9 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
VectorMass TET4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass TET10 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass HEX8 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass HEX27 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass SSHEX8 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
VectorMass SSTET4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
VectorMass SSQUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
VectorMass MIXED apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass TWOBLOCK apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
VectorMass SSTWOBLOCK apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
LinearElasticity TRI3 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity TRI6 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity QUAD4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity QUAD9 apply=refused linear_field=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
LinearElasticity TET4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity TET10 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity HEX8 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity HEX27 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity SSHEX8 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearElasticity SSTET4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearElasticity SSQUAD4 apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearElasticity MIXED apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity TWOBLOCK apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
LinearElasticity SSTWOBLOCK apply=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
LinearKelvinVoigt TRI3 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt TRI6 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
LinearKelvinVoigt QUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt QUAD9 apply=refused adds=refused symmetry=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
LinearKelvinVoigt TET4 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt TET10 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt HEX8 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt HEX27 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt SSHEX8 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearKelvinVoigt SSTET4 apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearKelvinVoigt SSQUAD4 apply=ok adds=ok symmetry=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearKelvinVoigt MIXED apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt TWOBLOCK apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
LinearKelvinVoigt SSTWOBLOCK apply=ok adds=ok symmetry=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
NeoHookeanOgden TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
NeoHookeanOgden TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanOgden SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanOgden SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanOgden MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanOgden SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
StableNeoHookean TRI3 create=abort
StableNeoHookean TRI6 create=abort
StableNeoHookean QUAD4 create=abort
StableNeoHookean QUAD9 create=abort
StableNeoHookean TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
StableNeoHookean TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
StableNeoHookean HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
StableNeoHookean HEX27 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused block_diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
StableNeoHookean SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
StableNeoHookean SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
StableNeoHookean SSQUAD4 create=abort
StableNeoHookean MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
StableNeoHookean TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
StableNeoHookean SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
SaintVenantKirchhoff TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
SaintVenantKirchhoff TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
SaintVenantKirchhoff SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
SaintVenantKirchhoff SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
SaintVenantKirchhoff MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
SaintVenantKirchhoff SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
ModifiedMooneyRivlin TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin TRI6 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin QUAD9 apply=refused adds=refused symmetry=refused value=refused steps=refused diag=refused packed_apply=refused packed_gradient=refused packed_value=refused BSR=refused
ModifiedMooneyRivlin TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ModifiedMooneyRivlin SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ModifiedMooneyRivlin SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ModifiedMooneyRivlin MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ModifiedMooneyRivlin SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
MooneyRivlinProny TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny TRI6 create=abort
MooneyRivlinProny QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny QUAD9 create=abort
MooneyRivlinProny TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinProny SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinProny SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinProny MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
MooneyRivlinProny SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
ContinuedMooneyRivlinProny TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny TRI6 create=abort
ContinuedMooneyRivlinProny QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny QUAD9 create=abort
ContinuedMooneyRivlinProny TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny HEX27 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ContinuedMooneyRivlinProny SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ContinuedMooneyRivlinProny SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ContinuedMooneyRivlinProny MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
ContinuedMooneyRivlinProny SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
NeoHookeanKelvinVoigt TRI3 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanKelvinVoigt TRI6 create=abort
NeoHookeanKelvinVoigt QUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanKelvinVoigt QUAD9 create=abort
NeoHookeanKelvinVoigt TET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanKelvinVoigt TET10 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanKelvinVoigt HEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanKelvinVoigt HEX27 create=abort
NeoHookeanKelvinVoigt SSHEX8 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanKelvinVoigt SSTET4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanKelvinVoigt SSQUAD4 apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanKelvinVoigt MIXED apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanKelvinVoigt TWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok BSR=ok
NeoHookeanKelvinVoigt SSTWOBLOCK apply=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok packed_apply=ok packed_gradient=ok packed_value=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
MooneyRivlinKelvinVoigt TRI3 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
MooneyRivlinKelvinVoigt TRI6 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
MooneyRivlinKelvinVoigt QUAD4 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok BSR=ok
MooneyRivlinKelvinVoigt QUAD9 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
MooneyRivlinKelvinVoigt TET4 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
MooneyRivlinKelvinVoigt TET10 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
MooneyRivlinKelvinVoigt HEX8 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
MooneyRivlinKelvinVoigt HEX27 apply=refused adds=refused diag=abort packed_apply=refused packed_gradient=refused BSR=refused
MooneyRivlinKelvinVoigt SSHEX8 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinKelvinVoigt SSTET4 apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinKelvinVoigt SSQUAD4 apply=ok adds=ok diag=abort packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinKelvinVoigt MIXED apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
MooneyRivlinKelvinVoigt TWOBLOCK apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok BSR=ok
MooneyRivlinKelvinVoigt SSTWOBLOCK apply=ok adds=ok diag=abort inexact=ok packed_apply=ok packed_gradient=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
)table";

#endif  // SFEM_OPERATOR_CONSISTENCY_TABLE_HPP
