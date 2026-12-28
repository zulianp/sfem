#include "sfem_LinearKelvinVoigt_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_LinearKelvinVoigt_cuda_generated_op() {
    OpFactory::register_op("gpu:LinearKelvinVoigt", GPULinearKelvinVoigt::create);
    OpFactory::register_op("gpu:ss:LinearKelvinVoigt", GPULinearKelvinVoigt::create);
  }
}  // namespace sfem
