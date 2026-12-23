#include "sfem_generated_device_ops_registration.hpp"

namespace sfem {
  void register_GeneratedBodyForce_cuda_generated_op();
  void register_GeneratedContinuedMooneyRivlinProny_cuda_generated_op();
  void register_GeneratedLaplace_cuda_generated_op();
  void register_GeneratedLinearElasticity_cuda_generated_op();
  void register_GeneratedLinearKelvinVoigt_cuda_generated_op();
  void register_GeneratedModifiedMooneyRivlin_cuda_generated_op();
  void register_GeneratedMooneyRivlinKelvinVoigt_cuda_generated_op();
  void register_GeneratedMooneyRivlinProny_cuda_generated_op();
  void register_GeneratedNavierStokes_cuda_generated_op();
  void register_GeneratedNeoHookeanKelvinVoigt_cuda_generated_op();
  void register_GeneratedNeoHookeanOgden_cuda_generated_op();
  void register_GeneratedNeumann_cuda_generated_op();
  void register_GeneratedNeumannGeneral_cuda_generated_op();
  void register_GeneratedSaintVenantKirchhoff_cuda_generated_op();
  void register_GeneratedStableNeoHookean_cuda_generated_op();
  void register_GeneratedTwoPhaseFlow_cuda_generated_op();
  void register_GeneratedVectorMass_cuda_generated_op();

  void register_generated_device_ops() {
    register_GeneratedBodyForce_cuda_generated_op();
    register_GeneratedContinuedMooneyRivlinProny_cuda_generated_op();
    register_GeneratedLaplace_cuda_generated_op();
    register_GeneratedLinearElasticity_cuda_generated_op();
    register_GeneratedLinearKelvinVoigt_cuda_generated_op();
    register_GeneratedModifiedMooneyRivlin_cuda_generated_op();
    register_GeneratedMooneyRivlinKelvinVoigt_cuda_generated_op();
    register_GeneratedMooneyRivlinProny_cuda_generated_op();
    register_GeneratedNavierStokes_cuda_generated_op();
    register_GeneratedNeoHookeanKelvinVoigt_cuda_generated_op();
    register_GeneratedNeoHookeanOgden_cuda_generated_op();
    register_GeneratedNeumann_cuda_generated_op();
    register_GeneratedNeumannGeneral_cuda_generated_op();
    register_GeneratedSaintVenantKirchhoff_cuda_generated_op();
    register_GeneratedStableNeoHookean_cuda_generated_op();
    register_GeneratedTwoPhaseFlow_cuda_generated_op();
    register_GeneratedVectorMass_cuda_generated_op();
  }
}  // namespace sfem
