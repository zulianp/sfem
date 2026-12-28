#include "sfem_BodyForce.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_BodyForce_generated_op() {
    OpFactory::register_op("BodyForce", BodyForce::create);
    OpFactory::register_op("ss:BodyForce", BodyForce::create);
  }
}  // namespace sfem
