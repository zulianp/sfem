#ifndef SFEM_ML_STEP_START_HPP
#define SFEM_ML_STEP_START_HPP

#include <string>
#include <vector>

#include "ml_Problem.hpp"

#include "sfem_Playground.hpp"

namespace sfem {
    namespace ml {

        /// What NeDO's time stepping does around the solve, on SFEM's implicit Euler (dynamics:
        /// {scheme: bdf2, max_order: 1}).
        struct StepStartOptions {
            /// Where each step's solve starts, from u_n + dt v_n (`inertial`, SFEM's own):
            ///   `gravity`:  g dt^2 further, a free fall;
            ///   `adaptive`: further along g by what the last step's acceleration gives, between 0 and
            ///               |g| dt^2: a free fall in the air, no more than the last step's when held.
            std::string mode{"inertial"};
            /// Velocities enter the inertia scaled by exp(-damping_rate dt).
            double damping_rate{0};
            /// Gravity, for `gravity` and `adaptive`.
            std::vector<double> g{0, 0, 0};
        };

        /// Installs them in the playground's Stepper; throws for another time scheme or mode.
        void set_step_start(Playground &playground, const StepStartOptions &options);

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_STEP_START_HPP
