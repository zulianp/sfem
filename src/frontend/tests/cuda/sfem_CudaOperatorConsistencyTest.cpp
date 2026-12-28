// Every output of every device operator on every element: see sfem_OperatorConsistency.hpp.
#include "../sfem_OperatorConsistency.hpp"
#include "sfem_CudaOperatorConsistencyTable.hpp"

int main(int argc, char *argv[]) {
    return operator_consistency(argc,
                                argv,
                                {sfem::EXECUTION_SPACE_DEVICE,
                                 {{"Laplace", "Laplace", 1},
                                  {"VectorMass", "VectorMass", 0},
                                  {"LinearElasticity", "LinearElasticity", 0},
                                  {"LinearKelvinVoigt", "LinearKelvinVoigt", 0},
                                  {"NeoHookeanOgden", "NeoHookeanOgden", 0},
                                  {"StableNeoHookean", "StableNeoHookean", 0},
                                  {"SaintVenantKirchhoff", "SaintVenantKirchhoff", 0},
                                  {"ModifiedMooneyRivlin", "ModifiedMooneyRivlin", 0},
                                  {"MooneyRivlinProny", "MooneyRivlinProny", 0},
                                  {"ContinuedMooneyRivlinProny", "ContinuedMooneyRivlinProny", 0},
                                  {"NeoHookeanKelvinVoigt", "NeoHookeanKelvinVoigt", 0},
                                  {"MooneyRivlinKelvinVoigt", "MooneyRivlinKelvinVoigt", 0}},
                                 device_operator_consistency_table});
}
