#include "sfem_MooneyRivlinProny_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_MooneyRivlinProny_cuda_generated_op() {
    OpFactory::register_op("gpu:MooneyRivlinProny", GPUMooneyRivlinProny::create);
    OpFactory::register_op("gpu:ss:MooneyRivlinProny", GPUMooneyRivlinProny::create);
  }
}  // namespace sfem
