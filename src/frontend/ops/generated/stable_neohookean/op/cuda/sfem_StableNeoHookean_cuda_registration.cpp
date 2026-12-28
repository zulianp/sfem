#include "sfem_StableNeoHookean_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_StableNeoHookean_cuda_generated_op() {
    OpFactory::register_op("gpu:StableNeoHookean", GPUStableNeoHookean::create);
    OpFactory::register_op("gpu:ss:StableNeoHookean", GPUStableNeoHookean::create);
  }
}  // namespace sfem
