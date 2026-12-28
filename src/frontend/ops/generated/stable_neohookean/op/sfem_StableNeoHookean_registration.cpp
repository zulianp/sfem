#include "sfem_StableNeoHookean.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_StableNeoHookean_generated_op() {
    OpFactory::register_op("StableNeoHookean", StableNeoHookean::create);
    OpFactory::register_op("ss:StableNeoHookean", StableNeoHookean::create);
  }
}  // namespace sfem
