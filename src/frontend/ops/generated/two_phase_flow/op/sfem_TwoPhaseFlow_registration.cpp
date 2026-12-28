#include "sfem_TwoPhaseFlow.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_TwoPhaseFlow_generated_op() {
    OpFactory::register_op("TwoPhaseFlow", TwoPhaseFlow::create);
    OpFactory::register_op("ss:TwoPhaseFlow", TwoPhaseFlow::create);
  }
}  // namespace sfem
