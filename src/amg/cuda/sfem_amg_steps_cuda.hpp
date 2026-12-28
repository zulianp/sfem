#ifndef SFEM_AMG_STEPS_CUDA_HPP
#define SFEM_AMG_STEPS_CUDA_HPP

#include <memory>

#include "sfem_amg_steps.hpp"

namespace sfem {

    /// The steps on the device, for matrices in its memory. Their work memory is given back with them and
    /// the last graph and aggregates they made.
    std::unique_ptr<AMGSteps> create_device_steps();

}  // namespace sfem

#endif  // SFEM_AMG_STEPS_CUDA_HPP
