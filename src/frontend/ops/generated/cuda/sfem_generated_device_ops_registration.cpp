#include "sfem_generated_device_ops_registration.hpp"

namespace sfem {
  void register_BodyForce_cuda_generated_op();
  void register_ContinuedMooneyRivlinProny_cuda_generated_op();
  void register_Laplace_cuda_generated_op();
  void register_LinearElasticity_cuda_generated_op();
  void register_LinearKelvinVoigt_cuda_generated_op();
  void register_ModifiedMooneyRivlin_cuda_generated_op();
  void register_MooneyRivlinKelvinVoigt_cuda_generated_op();
  void register_MooneyRivlinProny_cuda_generated_op();
  void register_NavierStokes_cuda_generated_op();
  void register_NeoHookeanKelvinVoigt_cuda_generated_op();
  void register_NeoHookeanOgden_cuda_generated_op();
  void register_Neumann_cuda_generated_op();
  void register_NeumannGeneral_cuda_generated_op();
  void register_SaintVenantKirchhoff_cuda_generated_op();
  void register_StableNeoHookean_cuda_generated_op();
  void register_TwoPhaseFlow_cuda_generated_op();
  void register_VectorMass_cuda_generated_op();

  void register_generated_device_ops() {
    register_BodyForce_cuda_generated_op();
    register_ContinuedMooneyRivlinProny_cuda_generated_op();
    register_Laplace_cuda_generated_op();
    register_LinearElasticity_cuda_generated_op();
    register_LinearKelvinVoigt_cuda_generated_op();
    register_ModifiedMooneyRivlin_cuda_generated_op();
    register_MooneyRivlinKelvinVoigt_cuda_generated_op();
    register_MooneyRivlinProny_cuda_generated_op();
    register_NavierStokes_cuda_generated_op();
    register_NeoHookeanKelvinVoigt_cuda_generated_op();
    register_NeoHookeanOgden_cuda_generated_op();
    register_Neumann_cuda_generated_op();
    register_NeumannGeneral_cuda_generated_op();
    register_SaintVenantKirchhoff_cuda_generated_op();
    register_StableNeoHookean_cuda_generated_op();
    register_TwoPhaseFlow_cuda_generated_op();
    register_VectorMass_cuda_generated_op();
  }
}  // namespace sfem
