#include "sfem_ContinuedMooneyRivlinProny.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_ContinuedMooneyRivlinProny_generated_op() {
    OpFactory::register_op("ContinuedMooneyRivlinProny", ContinuedMooneyRivlinProny::create);
    OpFactory::register_op("ss:ContinuedMooneyRivlinProny", ContinuedMooneyRivlinProny::create);
  }
}  // namespace sfem
