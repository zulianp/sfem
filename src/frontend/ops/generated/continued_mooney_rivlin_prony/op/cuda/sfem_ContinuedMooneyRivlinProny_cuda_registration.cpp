#include "sfem_ContinuedMooneyRivlinProny_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_ContinuedMooneyRivlinProny_cuda_generated_op() {
    OpFactory::register_op("gpu:ContinuedMooneyRivlinProny", GPUContinuedMooneyRivlinProny::create);
    OpFactory::register_op("gpu:ss:ContinuedMooneyRivlinProny", GPUContinuedMooneyRivlinProny::create);
  }
}  // namespace sfem
