#include "sfem_Laplace_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_Laplace_cuda_generated_op() {
    OpFactory::register_op("gpu:Laplace", GPULaplace::create);
    OpFactory::register_op("gpu:ss:Laplace", GPULaplace::create);
  }
}  // namespace sfem
