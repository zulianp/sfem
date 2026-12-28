#include "sfem_NavierStokes_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NavierStokes_cuda_generated_op() {
    OpFactory::register_op("gpu:NavierStokes", GPUNavierStokes::create);
    OpFactory::register_op("gpu:ss:NavierStokes", GPUNavierStokes::create);
  }
}  // namespace sfem
