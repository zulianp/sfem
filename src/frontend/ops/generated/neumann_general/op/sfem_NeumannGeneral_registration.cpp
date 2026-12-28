#include "sfem_NeumannGeneral.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NeumannGeneral_generated_op() {
    OpFactory::register_op("NeumannGeneral", NeumannGeneral::create);
    OpFactory::register_op("ss:NeumannGeneral", NeumannGeneral::create);
  }
}  // namespace sfem
