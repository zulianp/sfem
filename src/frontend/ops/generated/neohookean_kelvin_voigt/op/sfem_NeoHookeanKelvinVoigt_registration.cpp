#include "sfem_NeoHookeanKelvinVoigt.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NeoHookeanKelvinVoigt_generated_op() {
    OpFactory::register_op("NeoHookeanKelvinVoigt", NeoHookeanKelvinVoigt::create);
    OpFactory::register_op("ss:NeoHookeanKelvinVoigt", NeoHookeanKelvinVoigt::create);
  }
}  // namespace sfem
