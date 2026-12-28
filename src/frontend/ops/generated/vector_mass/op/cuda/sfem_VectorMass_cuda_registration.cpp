#include "sfem_VectorMass_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_VectorMass_cuda_generated_op() {
    OpFactory::register_op("gpu:VectorMass", GPUVectorMass::create);
    OpFactory::register_op("gpu:ss:VectorMass", GPUVectorMass::create);
  }
}  // namespace sfem
