#include "sfem_GeneratedStableNeoHookean.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_GeneratedStableNeoHookean_generated_op() {
    OpFactory::register_op("GeneratedStableNeoHookean", GeneratedStableNeoHookean::create);
    OpFactory::register_op("ss:GeneratedStableNeoHookean", GeneratedStableNeoHookean::create);
  }
}  // namespace sfem
