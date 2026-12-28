#include "sfem_ModifiedMooneyRivlin_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_ModifiedMooneyRivlin_cuda_generated_op() {
    OpFactory::register_op("gpu:ModifiedMooneyRivlin", GPUModifiedMooneyRivlin::create);
    OpFactory::register_op("gpu:ss:ModifiedMooneyRivlin", GPUModifiedMooneyRivlin::create);
  }
}  // namespace sfem
