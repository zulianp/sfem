#include "sfem_Neumann_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_Neumann_cuda_generated_op() {
    OpFactory::register_op("gpu:Neumann", GPUNeumann::create);
    OpFactory::register_op("gpu:ss:Neumann", GPUNeumann::create);
  }
}  // namespace sfem
