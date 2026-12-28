#include "sfem_VectorMass.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_VectorMass_generated_op() {
    OpFactory::register_op("VectorMass", VectorMass::create);
    OpFactory::register_op("ss:VectorMass", VectorMass::create);
  }
}  // namespace sfem
