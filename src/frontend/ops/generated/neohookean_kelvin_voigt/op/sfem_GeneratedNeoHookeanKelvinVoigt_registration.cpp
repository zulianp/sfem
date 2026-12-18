#include "sfem_GeneratedNeoHookeanKelvinVoigt.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_GeneratedNeoHookeanKelvinVoigt_generated_op() {
    OpFactory::register_op("GeneratedNeoHookeanKelvinVoigt", GeneratedNeoHookeanKelvinVoigt::create);
    OpFactory::register_op("ss:GeneratedNeoHookeanKelvinVoigt", GeneratedNeoHookeanKelvinVoigt::create);
  }
}  // namespace sfem
