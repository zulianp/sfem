#include "sfem_GeneratedNeoHookeanKelvinVoigt_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_GeneratedNeoHookeanKelvinVoigt_cuda_generated_op() {
    OpFactory::register_op("gpu:GeneratedNeoHookeanKelvinVoigt", GPUGeneratedNeoHookeanKelvinVoigt::create);
    OpFactory::register_op("gpu:ss:GeneratedNeoHookeanKelvinVoigt", GPUGeneratedNeoHookeanKelvinVoigt::create);
  }
}  // namespace sfem
