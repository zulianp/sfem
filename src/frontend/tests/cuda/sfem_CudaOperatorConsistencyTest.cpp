// Every output of every device operator on every element: see sfem_OperatorConsistency.hpp.
#include "../sfem_OperatorConsistency.hpp"
#include "sfem_CudaOperatorConsistencyTable.hpp"

int main(int argc, char *argv[]) {
    return operator_consistency(argc,
                                argv,
                                {sfem::EXECUTION_SPACE_DEVICE,
                                 {{"Laplacian", "GeneratedLaplace", 1},
                                  {"em:Laplacian", "GeneratedLaplace", 1},
                                  {"EMWarpOp", "GeneratedLaplace", 1},
                                  {"LinearElasticity", "GeneratedLinearElasticity", 0},
                                  {"em:LinearElasticity", "GeneratedLinearElasticity", 0},
                                  {"EMMultiVectorWarpOp", "VectorLaplacian", 0},
                                  {"GeneratedLaplace", "GeneratedLaplace", 1},
                                  {"GeneratedVectorMass", "GeneratedVectorMass", 0},
                                  {"GeneratedLinearElasticity", "GeneratedLinearElasticity", 0},
                                  {"GeneratedLinearKelvinVoigt", "GeneratedLinearKelvinVoigt", 0},
                                  {"GeneratedNeoHookeanOgden", "GeneratedNeoHookeanOgden", 0},
                                  {"GeneratedStableNeoHookean", "GeneratedStableNeoHookean", 0},
                                  {"GeneratedSaintVenantKirchhoff", "GeneratedSaintVenantKirchhoff", 0},
                                  {"GeneratedModifiedMooneyRivlin", "GeneratedModifiedMooneyRivlin", 0},
                                  {"GeneratedMooneyRivlinProny", "GeneratedMooneyRivlinProny", 0},
                                  {"GeneratedContinuedMooneyRivlinProny", "GeneratedContinuedMooneyRivlinProny", 0},
                                  {"GeneratedNeoHookeanKelvinVoigt", "GeneratedNeoHookeanKelvinVoigt", 0},
                                  {"GeneratedMooneyRivlinKelvinVoigt", "GeneratedMooneyRivlinKelvinVoigt", 0}},
                                 device_operator_consistency_table});
}
