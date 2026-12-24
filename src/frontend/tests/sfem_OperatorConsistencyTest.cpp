// Every output of every host operator on every element: see sfem_OperatorConsistency.hpp.
#include "sfem_OperatorConsistency.hpp"
#include "sfem_OperatorConsistencyTable.hpp"

int main(int argc, char *argv[]) {
    return operator_consistency(argc,
                                argv,
                                {sfem::EXECUTION_SPACE_HOST,
                                 {{"Laplacian", "GeneratedLaplace", 1},
                                  {"PackedLaplacian", "GeneratedLaplace", 1},
                                  {"SpectralElementLaplacian", nullptr, 1},
                                  {"em:Laplacian", "GeneratedLaplace", 1},
                                  {"VectorLaplacian", nullptr, 0},
                                  {"Mass", nullptr, 1},
                                  {"LumpedMass", nullptr, 0},
                                  {"InertiaPotential", nullptr, 0},
                                  {"LinearElasticity", "GeneratedLinearElasticity", 0},
                                  {"LinearElasticityHyTeG", "GeneratedLinearElasticity", 0},
                                  {"em:LinearElasticity", "GeneratedLinearElasticity", 0},
                                  {"NeoHookeanOgden", "GeneratedNeoHookeanOgden", 0},
                                  {"NeoHookeanOgdenPacked", "GeneratedNeoHookeanOgden", 0},
                                  {"NeoHookeanOgdenActiveStrainPacked", "GeneratedNeoHookeanOgden", 0},
                                  {"MooneyRivlinActiveStrainPacked", nullptr, 0},
                                  {"Hyperelasticity", "GeneratedNeoHookeanOgden", 0},
                                  {"GeneratedLaplace", "Laplacian", 1},
                                  {"GeneratedVectorMass", nullptr, 0},
                                  {"GeneratedLinearElasticity", "LinearElasticity", 0},
                                  {"GeneratedLinearKelvinVoigt", nullptr, 0},
                                  {"GeneratedNeoHookeanOgden", nullptr, 0},
                                  {"GeneratedStableNeoHookean", nullptr, 0},
                                  {"GeneratedSaintVenantKirchhoff", nullptr, 0},
                                  {"GeneratedModifiedMooneyRivlin", nullptr, 0},
                                  {"GeneratedMooneyRivlinProny", nullptr, 0},
                                  {"GeneratedContinuedMooneyRivlinProny", nullptr, 0},
                                  {"GeneratedNeoHookeanKelvinVoigt", nullptr, 0},
                                  {"GeneratedMooneyRivlinKelvinVoigt", nullptr, 0}},
                                 operator_consistency_table});
}
