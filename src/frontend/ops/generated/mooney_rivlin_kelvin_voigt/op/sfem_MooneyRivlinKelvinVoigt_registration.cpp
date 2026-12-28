#include "sfem_MooneyRivlinKelvinVoigt.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_MooneyRivlinKelvinVoigt_generated_op() {
    OpFactory::register_op("MooneyRivlinKelvinVoigt", MooneyRivlinKelvinVoigt::create);
    OpFactory::register_op("ss:MooneyRivlinKelvinVoigt", MooneyRivlinKelvinVoigt::create);
  }
}  // namespace sfem
