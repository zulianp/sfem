#include "sfem_TwoPhaseFlow_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_TwoPhaseFlow_cuda_generated_op() {
    OpFactory::register_op("gpu:TwoPhaseFlow", GPUTwoPhaseFlow::create);
    OpFactory::register_op("gpu:ss:TwoPhaseFlow", GPUTwoPhaseFlow::create);
  }
}  // namespace sfem
