#include "sfem_generated_ops_registration.hpp"

namespace sfem {
    void register_GeneratedBodyForce_generated_op();
    void register_GeneratedLaplace_generated_op();
    void register_GeneratedLinearElasticity_generated_op();
    void register_GeneratedNeoHookeanOgden_generated_op();
    void register_GeneratedNeoHookeanKelvinVoigt_generated_op();
    void register_GeneratedModifiedMooneyRivlin_generated_op();
    void register_GeneratedSaintVenantKirchhoff_generated_op();
    void register_GeneratedMooneyRivlinKelvinVoigt_generated_op();
    void register_GeneratedLinearKelvinVoigt_generated_op();
    void register_GeneratedVectorMass_generated_op();
    void register_GeneratedNeumann_generated_op();
    void register_GeneratedNeumannGeneral_generated_op();
    void register_GeneratedTwoPhaseFlow_generated_op();
    void register_GeneratedMooneyRivlinProny_generated_op();
    void register_GeneratedContinuedMooneyRivlinProny_generated_op();
    void register_GeneratedStableNeoHookean_generated_op();

    void register_generated_ops() {
        register_GeneratedBodyForce_generated_op();
        register_GeneratedLaplace_generated_op();
        register_GeneratedLinearElasticity_generated_op();
        register_GeneratedNeoHookeanOgden_generated_op();
        register_GeneratedNeoHookeanKelvinVoigt_generated_op();
        register_GeneratedModifiedMooneyRivlin_generated_op();
        register_GeneratedSaintVenantKirchhoff_generated_op();
        register_GeneratedMooneyRivlinKelvinVoigt_generated_op();
        register_GeneratedLinearKelvinVoigt_generated_op();
        register_GeneratedVectorMass_generated_op();
        register_GeneratedNeumann_generated_op();
        register_GeneratedNeumannGeneral_generated_op();
        register_GeneratedTwoPhaseFlow_generated_op();
        register_GeneratedMooneyRivlinProny_generated_op();
        register_GeneratedContinuedMooneyRivlinProny_generated_op();
        register_GeneratedStableNeoHookean_generated_op();
    }
}  // namespace sfem
