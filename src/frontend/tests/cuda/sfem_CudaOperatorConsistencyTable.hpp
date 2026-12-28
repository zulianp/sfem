#ifndef SFEM_CUDA_OPERATOR_CONSISTENCY_TABLE_HPP
#define SFEM_CUDA_OPERATOR_CONSISTENCY_TABLE_HPP

// The outcomes of sfem_CudaOperatorConsistencyTest: see sfem_OperatorConsistencyTable.hpp.
static const char *const device_operator_consistency_table = R"table(
Laplace TRI3 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace TRI6 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace QUAD4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace QUAD9 apply=refused reference=refused reference_gradient=refused linear_field=refused adds=refused symmetry=refused value=refused steps=refused diag=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace TET4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace TET10 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace HEX8 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace HEX27 apply=refused reference=refused reference_gradient=refused linear_field=refused adds=refused symmetry=refused value=refused steps=refused diag=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace SSHEX8 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace SSTET4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace SSQUAD4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace MIXED apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace TWOBLOCK apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplace SSTWOBLOCK apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
VectorMass TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass TRI6 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
VectorMass QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
VectorMass TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
VectorMass SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
VectorMass SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
VectorMass MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
VectorMass SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
LinearElasticity TRI3 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
LinearElasticity TRI6 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
LinearElasticity QUAD4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
LinearElasticity QUAD9 apply=refused reference=refused reference_gradient=refused linear_field=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
LinearElasticity TET4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
LinearElasticity TET10 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
LinearElasticity HEX8 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
LinearElasticity HEX27 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
LinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearElasticity SSTET4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearElasticity SSQUAD4 apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearElasticity MIXED apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
LinearElasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
LinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok linear_field=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
LinearKelvinVoigt TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
LinearKelvinVoigt TRI6 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
LinearKelvinVoigt QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
LinearKelvinVoigt QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
LinearKelvinVoigt TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
LinearKelvinVoigt TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
LinearKelvinVoigt HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
LinearKelvinVoigt HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
LinearKelvinVoigt SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearKelvinVoigt SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearKelvinVoigt SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
LinearKelvinVoigt MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
LinearKelvinVoigt TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
LinearKelvinVoigt SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
NeoHookeanOgden TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
NeoHookeanOgden TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
NeoHookeanOgden QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
NeoHookeanOgden QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
NeoHookeanOgden TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
NeoHookeanOgden TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
NeoHookeanOgden HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
NeoHookeanOgden HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
NeoHookeanOgden SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanOgden SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanOgden SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanOgden MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
NeoHookeanOgden TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
NeoHookeanOgden SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
StableNeoHookean TRI3 create=abort
StableNeoHookean TRI6 create=abort
StableNeoHookean QUAD4 create=abort
StableNeoHookean QUAD9 create=abort
StableNeoHookean TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
StableNeoHookean TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
StableNeoHookean HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
StableNeoHookean HEX27 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused block_diag=refused BSR=refused
StableNeoHookean SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
StableNeoHookean SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
StableNeoHookean SSQUAD4 create=abort
StableNeoHookean MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
StableNeoHookean TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
StableNeoHookean SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
SaintVenantKirchhoff TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
SaintVenantKirchhoff TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
SaintVenantKirchhoff QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
SaintVenantKirchhoff QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
SaintVenantKirchhoff TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
SaintVenantKirchhoff TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
SaintVenantKirchhoff HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
SaintVenantKirchhoff HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
SaintVenantKirchhoff SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
SaintVenantKirchhoff SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
SaintVenantKirchhoff SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
SaintVenantKirchhoff MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
SaintVenantKirchhoff TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
SaintVenantKirchhoff SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
ModifiedMooneyRivlin TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
ModifiedMooneyRivlin TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
ModifiedMooneyRivlin QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
ModifiedMooneyRivlin QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
ModifiedMooneyRivlin TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
ModifiedMooneyRivlin TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
ModifiedMooneyRivlin HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
ModifiedMooneyRivlin HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
ModifiedMooneyRivlin SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ModifiedMooneyRivlin SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ModifiedMooneyRivlin SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ModifiedMooneyRivlin MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
ModifiedMooneyRivlin TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
ModifiedMooneyRivlin SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
MooneyRivlinProny TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
MooneyRivlinProny TRI6 create=abort
MooneyRivlinProny QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
MooneyRivlinProny QUAD9 create=abort
MooneyRivlinProny TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
MooneyRivlinProny TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
MooneyRivlinProny HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
MooneyRivlinProny HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
MooneyRivlinProny SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinProny SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinProny SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinProny MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
MooneyRivlinProny TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
MooneyRivlinProny SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
ContinuedMooneyRivlinProny TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
ContinuedMooneyRivlinProny TRI6 create=abort
ContinuedMooneyRivlinProny QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
ContinuedMooneyRivlinProny QUAD9 create=abort
ContinuedMooneyRivlinProny TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
ContinuedMooneyRivlinProny TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
ContinuedMooneyRivlinProny HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
ContinuedMooneyRivlinProny HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
ContinuedMooneyRivlinProny SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ContinuedMooneyRivlinProny SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ContinuedMooneyRivlinProny SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
ContinuedMooneyRivlinProny MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
ContinuedMooneyRivlinProny TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
ContinuedMooneyRivlinProny SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
NeoHookeanKelvinVoigt TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
NeoHookeanKelvinVoigt TRI6 create=abort
NeoHookeanKelvinVoigt QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
NeoHookeanKelvinVoigt QUAD9 create=abort
NeoHookeanKelvinVoigt TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
NeoHookeanKelvinVoigt TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
NeoHookeanKelvinVoigt HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
NeoHookeanKelvinVoigt HEX27 create=abort
NeoHookeanKelvinVoigt SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanKelvinVoigt SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanKelvinVoigt SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
NeoHookeanKelvinVoigt MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
NeoHookeanKelvinVoigt TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
NeoHookeanKelvinVoigt SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
MooneyRivlinKelvinVoigt TRI3 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort BSR=ok
MooneyRivlinKelvinVoigt TRI6 apply=refused reference=refused reference_gradient=refused adds=refused diag=abort BSR=refused
MooneyRivlinKelvinVoigt QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort BSR=ok
MooneyRivlinKelvinVoigt QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused diag=abort BSR=refused
MooneyRivlinKelvinVoigt TET4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
MooneyRivlinKelvinVoigt TET10 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
MooneyRivlinKelvinVoigt HEX8 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
MooneyRivlinKelvinVoigt HEX27 apply=refused reference=refused reference_gradient=refused adds=refused diag=abort BSR=refused
MooneyRivlinKelvinVoigt SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinKelvinVoigt SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinKelvinVoigt SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
MooneyRivlinKelvinVoigt MIXED apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
MooneyRivlinKelvinVoigt TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
MooneyRivlinKelvinVoigt SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
)table";

#endif  // SFEM_CUDA_OPERATOR_CONSISTENCY_TABLE_HPP
