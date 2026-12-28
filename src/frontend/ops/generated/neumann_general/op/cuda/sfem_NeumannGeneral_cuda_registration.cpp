#include "sfem_NeumannGeneral_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NeumannGeneral_cuda_generated_op() {
    OpFactory::register_op("gpu:NeumannGeneral", GPUNeumannGeneral::create);
    OpFactory::register_op("gpu:ss:NeumannGeneral", GPUNeumannGeneral::create);
  }
}  // namespace sfem
