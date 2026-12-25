#include "sfem_GeneratedStableNeoHookean_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_GeneratedStableNeoHookean_cuda_generated_op() {
    OpFactory::register_op("gpu:GeneratedStableNeoHookean", GPUGeneratedStableNeoHookean::create);
    OpFactory::register_op("gpu:ss:GeneratedStableNeoHookean", GPUGeneratedStableNeoHookean::create);
  }
}  // namespace sfem
