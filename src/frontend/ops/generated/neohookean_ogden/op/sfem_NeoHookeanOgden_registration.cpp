#include "sfem_NeoHookeanOgden.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NeoHookeanOgden_generated_op() {
    OpFactory::register_op("NeoHookeanOgden", NeoHookeanOgden::create);
    OpFactory::register_op("ss:NeoHookeanOgden", NeoHookeanOgden::create);
  }
}  // namespace sfem
