#include "sfem_LinearElasticity_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_LinearElasticity_cuda_generated_op() {
    OpFactory::register_op("gpu:LinearElasticity", GPULinearElasticity::create);
    OpFactory::register_op("gpu:ss:LinearElasticity", GPULinearElasticity::create);
  }
}  // namespace sfem
