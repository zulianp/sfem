// Every output of every host operator on every element: see sfem_OperatorConsistency.hpp.
#include "sfem_OperatorConsistency.hpp"
#include "sfem_OperatorConsistencyTable.hpp"

int main(int argc, char *argv[]) {
    return operator_consistency(argc,
                                argv,
                                {sfem::EXECUTION_SPACE_HOST,
                                 {{"SpectralElementLaplacian", nullptr, 1, true},
                                  {"VectorLaplacian", nullptr, 0, true},
                                  {"Mass", nullptr, 1, true},
                                  {"LumpedMass", nullptr, 0, true},
                                  {"InertiaPotential", nullptr, 0, true},
                                  {"NeoHookeanOgdenActiveStrainPacked", "NeoHookeanOgden", 0, true},
                                  {"MooneyRivlinActiveStrainPacked", nullptr, 0, true},
                                  {"Laplace", nullptr, 1},
                                  {"VectorMass", nullptr, 0},
                                  {"LinearElasticity", nullptr, 0},
                                  {"LinearKelvinVoigt", nullptr, 0},
                                  {"NeoHookeanOgden", nullptr, 0},
                                  {"StableNeoHookean", nullptr, 0},
                                  {"SaintVenantKirchhoff", nullptr, 0},
                                  {"ModifiedMooneyRivlin", nullptr, 0},
                                  {"MooneyRivlinProny", nullptr, 0},
                                  {"ContinuedMooneyRivlinProny", nullptr, 0},
                                  {"NeoHookeanKelvinVoigt", nullptr, 0},
                                  {"MooneyRivlinKelvinVoigt", nullptr, 0}},
                                 operator_consistency_table});
}
