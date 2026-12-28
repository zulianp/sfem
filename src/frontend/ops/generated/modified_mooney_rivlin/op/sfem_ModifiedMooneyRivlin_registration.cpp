#include "sfem_ModifiedMooneyRivlin.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_ModifiedMooneyRivlin_generated_op() {
    OpFactory::register_op("ModifiedMooneyRivlin", ModifiedMooneyRivlin::create);
    OpFactory::register_op("ss:ModifiedMooneyRivlin", ModifiedMooneyRivlin::create);
  }
}  // namespace sfem
