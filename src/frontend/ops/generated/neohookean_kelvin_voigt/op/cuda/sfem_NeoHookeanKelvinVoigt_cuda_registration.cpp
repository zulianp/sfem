#include "sfem_NeoHookeanKelvinVoigt_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NeoHookeanKelvinVoigt_cuda_generated_op() {
    OpFactory::register_op("gpu:NeoHookeanKelvinVoigt", GPUNeoHookeanKelvinVoigt::create);
    OpFactory::register_op("gpu:ss:NeoHookeanKelvinVoigt", GPUNeoHookeanKelvinVoigt::create);
  }
}  // namespace sfem
