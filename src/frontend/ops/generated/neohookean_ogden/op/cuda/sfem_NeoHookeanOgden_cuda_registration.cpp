#include "sfem_NeoHookeanOgden_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NeoHookeanOgden_cuda_generated_op() {
    OpFactory::register_op("gpu:NeoHookeanOgden", GPUNeoHookeanOgden::create);
    OpFactory::register_op("gpu:ss:NeoHookeanOgden", GPUNeoHookeanOgden::create);
  }
}  // namespace sfem
