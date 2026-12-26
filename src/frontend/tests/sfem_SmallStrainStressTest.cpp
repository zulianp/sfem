// The generated hyperelastic operators keep their digits at small strain (sfem_SmallStrainStress.hpp).

#include "sfem_SmallStrainStress.hpp"

int test_small_strain_stress() { return sfem::small_strain::test(sfem::EXECUTION_SPACE_HOST); }

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_small_strain_stress);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
