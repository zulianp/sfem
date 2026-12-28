#ifndef SFEM_CUDA_OPERATOR_CONSISTENCY_TABLE_HPP
#define SFEM_CUDA_OPERATOR_CONSISTENCY_TABLE_HPP

// The outcomes of sfem_CudaOperatorConsistencyTest: see sfem_OperatorConsistencyTable.hpp.
static const char *const device_operator_consistency_table = R"table(
Laplacian TRI3 create=abort
Laplacian TRI6 create=abort
Laplacian QUAD4 create=abort
Laplacian QUAD9 create=abort
Laplacian TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplacian TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplacian HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplacian HEX27 create=abort
Laplacian SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplacian SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplacian SSQUAD4 create=abort
Laplacian MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplacian TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
Laplacian SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
em:Laplacian TRI3 create=abort
em:Laplacian TRI6 create=abort
em:Laplacian QUAD4 create=abort
em:Laplacian QUAD9 create=abort
em:Laplacian TET4 create=abort
em:Laplacian TET10 create=abort
em:Laplacian HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
em:Laplacian HEX27 create=abort
em:Laplacian SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort derefine_to_2=abort derefine_to_1=abort CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
em:Laplacian SSTET4 create=abort
em:Laplacian SSQUAD4 create=abort
em:Laplacian MIXED create=abort
em:Laplacian TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
em:Laplacian SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort derefine_to_2=abort derefine_to_1=abort derefine_block=abort CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
EMWarpOp TRI3 create=abort
EMWarpOp TRI6 create=abort
EMWarpOp QUAD4 create=abort
EMWarpOp QUAD9 create=abort
EMWarpOp TET4 create=abort
EMWarpOp TET10 create=abort
EMWarpOp HEX8 create=abort
EMWarpOp HEX27 create=abort
EMWarpOp SSHEX8 apply=abort reference=abort reference_gradient=abort adds=abort symmetry=abort value=abort steps=abort diag=abort derefine_to_2=abort derefine_to_1=abort CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
EMWarpOp SSTET4 create=abort
EMWarpOp SSQUAD4 create=abort
EMWarpOp MIXED create=abort
EMWarpOp TWOBLOCK create=abort
EMWarpOp SSTWOBLOCK apply=abort reference=abort reference_gradient=abort adds=abort symmetry=abort value=abort steps=abort diag=abort derefine_to_2=abort derefine_to_1=abort derefine_block=abort CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
LinearElasticity TRI3 create=abort
LinearElasticity TRI6 create=abort
LinearElasticity QUAD4 create=abort
LinearElasticity QUAD9 create=abort
LinearElasticity TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok BSR=abort
LinearElasticity TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=abort
LinearElasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
LinearElasticity HEX27 create=abort
LinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=abort
LinearElasticity SSTET4 create=abort
LinearElasticity SSQUAD4 create=abort
LinearElasticity MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=abort block_diag=ok BSR=abort
LinearElasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
LinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort
em:LinearElasticity TRI3 create=abort
em:LinearElasticity TRI6 create=abort
em:LinearElasticity QUAD4 create=abort
em:LinearElasticity QUAD9 create=abort
em:LinearElasticity TET4 create=abort
em:LinearElasticity TET10 create=abort
em:LinearElasticity HEX8 create=abort
em:LinearElasticity HEX27 create=abort
em:LinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=abort
em:LinearElasticity SSTET4 create=abort
em:LinearElasticity SSQUAD4 create=abort
em:LinearElasticity MIXED create=abort
em:LinearElasticity TWOBLOCK create=abort
em:LinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=abort
EMMultiVectorWarpOp TRI3 create=abort
EMMultiVectorWarpOp TRI6 create=abort
EMMultiVectorWarpOp QUAD4 create=abort
EMMultiVectorWarpOp QUAD9 create=abort
EMMultiVectorWarpOp TET4 create=abort
EMMultiVectorWarpOp TET10 create=abort
EMMultiVectorWarpOp HEX8 create=abort
EMMultiVectorWarpOp HEX27 create=abort
EMMultiVectorWarpOp SSHEX8 apply=abort reference=abort reference_gradient=abort adds=abort symmetry=abort value=abort steps=abort diag=abort derefine_to_2=abort derefine_to_1=abort BSR=abort
EMMultiVectorWarpOp SSTET4 create=abort
EMMultiVectorWarpOp SSQUAD4 create=abort
EMMultiVectorWarpOp MIXED create=abort
EMMultiVectorWarpOp TWOBLOCK create=abort
EMMultiVectorWarpOp SSTWOBLOCK apply=abort reference=abort reference_gradient=abort adds=abort symmetry=abort value=abort steps=abort diag=abort derefine_to_2=abort derefine_to_1=abort derefine_block=abort BSR=abort
GeneratedLaplace TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace HEX27 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedLaplace SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok CRS=refused SELL=refused CRS_SYM=refused COO_SYM=refused SPLITCRS=refused
GeneratedVectorMass TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass TRI6 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
GeneratedVectorMass QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
GeneratedVectorMass TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedVectorMass SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedVectorMass SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedVectorMass MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedVectorMass SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedLinearElasticity TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedLinearElasticity TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedLinearElasticity QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedLinearElasticity QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
GeneratedLinearElasticity TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedLinearElasticity TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedLinearElasticity HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedLinearElasticity HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedLinearElasticity SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearElasticity SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearElasticity SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearElasticity MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedLinearElasticity TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedLinearElasticity SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedLinearKelvinVoigt TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedLinearKelvinVoigt TRI6 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
GeneratedLinearKelvinVoigt QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort BSR=ok
GeneratedLinearKelvinVoigt QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused diag=abort BSR=refused
GeneratedLinearKelvinVoigt TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
GeneratedLinearKelvinVoigt TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
GeneratedLinearKelvinVoigt HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
GeneratedLinearKelvinVoigt HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
GeneratedLinearKelvinVoigt SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearKelvinVoigt SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearKelvinVoigt SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedLinearKelvinVoigt MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
GeneratedLinearKelvinVoigt TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok BSR=ok
GeneratedLinearKelvinVoigt SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedNeoHookeanOgden TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedNeoHookeanOgden TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedNeoHookeanOgden QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedNeoHookeanOgden QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
GeneratedNeoHookeanOgden TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedNeoHookeanOgden TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedNeoHookeanOgden HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedNeoHookeanOgden HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedNeoHookeanOgden SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanOgden SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanOgden SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanOgden MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedNeoHookeanOgden TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedNeoHookeanOgden SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedStableNeoHookean TRI3 create=abort
GeneratedStableNeoHookean TRI6 create=abort
GeneratedStableNeoHookean QUAD4 create=abort
GeneratedStableNeoHookean QUAD9 create=abort
GeneratedStableNeoHookean TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedStableNeoHookean TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedStableNeoHookean HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedStableNeoHookean HEX27 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused block_diag=refused BSR=refused
GeneratedStableNeoHookean SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedStableNeoHookean SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedStableNeoHookean SSQUAD4 create=abort
GeneratedStableNeoHookean MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedStableNeoHookean TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedStableNeoHookean SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedSaintVenantKirchhoff TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedSaintVenantKirchhoff TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedSaintVenantKirchhoff QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedSaintVenantKirchhoff QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
GeneratedSaintVenantKirchhoff TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedSaintVenantKirchhoff TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedSaintVenantKirchhoff HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedSaintVenantKirchhoff HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedSaintVenantKirchhoff SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedSaintVenantKirchhoff SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedSaintVenantKirchhoff SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedSaintVenantKirchhoff MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedSaintVenantKirchhoff TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedSaintVenantKirchhoff SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedModifiedMooneyRivlin TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedModifiedMooneyRivlin TRI6 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedModifiedMooneyRivlin QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedModifiedMooneyRivlin QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused symmetry=refused value=refused steps=refused diag=refused BSR=refused
GeneratedModifiedMooneyRivlin TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedModifiedMooneyRivlin TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedModifiedMooneyRivlin HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedModifiedMooneyRivlin HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedModifiedMooneyRivlin SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedModifiedMooneyRivlin SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedModifiedMooneyRivlin SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedModifiedMooneyRivlin MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedModifiedMooneyRivlin TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedModifiedMooneyRivlin SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedMooneyRivlinProny TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedMooneyRivlinProny TRI6 create=abort
GeneratedMooneyRivlinProny QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedMooneyRivlinProny QUAD9 create=abort
GeneratedMooneyRivlinProny TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedMooneyRivlinProny TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedMooneyRivlinProny HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedMooneyRivlinProny HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedMooneyRivlinProny SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinProny SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinProny SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinProny MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedMooneyRivlinProny TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedMooneyRivlinProny SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TRI6 create=abort
GeneratedContinuedMooneyRivlinProny QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedContinuedMooneyRivlinProny QUAD9 create=abort
GeneratedContinuedMooneyRivlinProny TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedContinuedMooneyRivlinProny HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedContinuedMooneyRivlinProny HEX27 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedContinuedMooneyRivlinProny MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedContinuedMooneyRivlinProny TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok BSR=ok
GeneratedContinuedMooneyRivlinProny SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TRI3 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TRI6 create=abort
GeneratedNeoHookeanKelvinVoigt QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt QUAD9 create=abort
GeneratedNeoHookeanKelvinVoigt TET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TET10 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt HEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt HEX27 create=abort
GeneratedNeoHookeanKelvinVoigt SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt MIXED apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok BSR=ok
GeneratedNeoHookeanKelvinVoigt SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok symmetry=ok value=ok steps=ok diag=ok block_diag=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt TRI3 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort BSR=ok
GeneratedMooneyRivlinKelvinVoigt TRI6 apply=refused reference=refused reference_gradient=refused adds=refused diag=abort BSR=refused
GeneratedMooneyRivlinKelvinVoigt QUAD4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort BSR=ok
GeneratedMooneyRivlinKelvinVoigt QUAD9 apply=refused reference=refused reference_gradient=refused adds=refused diag=abort BSR=refused
GeneratedMooneyRivlinKelvinVoigt TET4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt TET10 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt HEX8 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt HEX27 apply=refused reference=refused reference_gradient=refused adds=refused diag=abort BSR=refused
GeneratedMooneyRivlinKelvinVoigt SSHEX8 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt SSTET4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt SSQUAD4 apply=ok reference=ok reference_gradient=ok adds=ok diag=abort derefine_to_2=ok derefine_to_1=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt MIXED apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt TWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok BSR=ok
GeneratedMooneyRivlinKelvinVoigt SSTWOBLOCK apply=ok reference=ok reference_gradient=ok adds=ok diag=abort inexact=ok derefine_to_2=ok derefine_to_1=ok derefine_block=ok BSR=ok
)table";

#endif  // SFEM_CUDA_OPERATOR_CONSISTENCY_TABLE_HPP
