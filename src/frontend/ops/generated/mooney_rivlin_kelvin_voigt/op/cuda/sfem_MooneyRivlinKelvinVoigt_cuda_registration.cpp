#include "sfem_MooneyRivlinKelvinVoigt_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_MooneyRivlinKelvinVoigt_cuda_generated_op() {
    OpFactory::register_op("gpu:MooneyRivlinKelvinVoigt", GPUMooneyRivlinKelvinVoigt::create);
    OpFactory::register_op("gpu:ss:MooneyRivlinKelvinVoigt", GPUMooneyRivlinKelvinVoigt::create);
  }
}  // namespace sfem
