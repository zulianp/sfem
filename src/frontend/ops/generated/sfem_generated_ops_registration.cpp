#include "sfem_generated_ops_registration.hpp"

namespace sfem {
  void register_BodyForce_generated_op();
  void register_ContinuedMooneyRivlinProny_generated_op();
  void register_Laplace_generated_op();
  void register_LinearElasticity_generated_op();
  void register_LinearKelvinVoigt_generated_op();
  void register_ModifiedMooneyRivlin_generated_op();
  void register_MooneyRivlinKelvinVoigt_generated_op();
  void register_MooneyRivlinProny_generated_op();
  void register_NeoHookeanKelvinVoigt_generated_op();
  void register_NeoHookeanOgden_generated_op();
  void register_Neumann_generated_op();
  void register_NeumannGeneral_generated_op();
  void register_SaintVenantKirchhoff_generated_op();
  void register_StableNeoHookean_generated_op();
  void register_TwoPhaseFlow_generated_op();
  void register_VectorMass_generated_op();

  void register_generated_ops() {
    register_BodyForce_generated_op();
    register_ContinuedMooneyRivlinProny_generated_op();
    register_Laplace_generated_op();
    register_LinearElasticity_generated_op();
    register_LinearKelvinVoigt_generated_op();
    register_ModifiedMooneyRivlin_generated_op();
    register_MooneyRivlinKelvinVoigt_generated_op();
    register_MooneyRivlinProny_generated_op();
    register_NeoHookeanKelvinVoigt_generated_op();
    register_NeoHookeanOgden_generated_op();
    register_Neumann_generated_op();
    register_NeumannGeneral_generated_op();
    register_SaintVenantKirchhoff_generated_op();
    register_StableNeoHookean_generated_op();
    register_TwoPhaseFlow_generated_op();
    register_VectorMass_generated_op();
  }
}  // namespace sfem
