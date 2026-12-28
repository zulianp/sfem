#include "sfem_BodyForce_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_BodyForce_cuda_generated_op() {
    OpFactory::register_op("gpu:BodyForce", GPUBodyForce::create);
    OpFactory::register_op("gpu:ss:BodyForce", GPUBodyForce::create);
  }
}  // namespace sfem
