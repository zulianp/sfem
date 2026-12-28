#include "sfem_LinearKelvinVoigt.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_LinearKelvinVoigt_generated_op() {
    OpFactory::register_op("LinearKelvinVoigt", LinearKelvinVoigt::create);
    OpFactory::register_op("ss:LinearKelvinVoigt", LinearKelvinVoigt::create);
  }
}  // namespace sfem
