#include "sfem_MooneyRivlinProny.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_MooneyRivlinProny_generated_op() {
    OpFactory::register_op("MooneyRivlinProny", MooneyRivlinProny::create);
    OpFactory::register_op("ss:MooneyRivlinProny", MooneyRivlinProny::create);
  }
}  // namespace sfem
