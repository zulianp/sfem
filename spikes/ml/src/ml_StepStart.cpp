#include "ml_StepStart.hpp"

#include <cmath>
#include <stdexcept>

#include "sfem_BDF2Scheme.hpp"
#include "sfem_Stepper.hpp"

namespace sfem {
    namespace ml {

        namespace {
            class StepStart final : public StepObserver {
            public:
                StepStart(const std::shared_ptr<BDF2Scheme> &scheme, const StepStartOptions &options, const torch::Device &device)
                    : scheme_(scheme), options_(options), device_(device) {
                    velocity_ = view(scheme_->velocity()->data()).clone();
                    previous_ = velocity_.clone();
                    const auto g = torch::tensor(options.g, torch::TensorOptions(torch::kFloat64));
                    length_      = g.norm().item<double>();
                    down_        = (length_ > 0 ? g / length_ : g).to(velocity_);
                }

                int initial(const StepRecord &) override {
                    velocity_.copy_(view(scheme_->velocity()->data()));
                    previous_.copy_(velocity_);
                    return SFEM_SUCCESS;
                }

                /// The scheme now holds the step's velocity; the next step reads it.
                int committed(const StepRecord &record) override {
                    auto v = view(scheme_->velocity()->data());
                    std::swap(previous_, velocity_);
                    velocity_.copy_(v);
                    v *= std::exp(-options_.damping_rate * record.dt);
                    return SFEM_SUCCESS;
                }

                int predict(const StepContext &context, real_t *const x) const {
                    scheme_->start(x);
                    if (options_.mode == "inertial") return SFEM_SUCCESS;
                    if (!(length_ > 0)) return SFEM_SUCCESS;
                    const double most  = length_ * context.dt * context.dt;
                    auto         start = view(x);
                    if (options_.mode == "gravity") {
                        start.add_(down_, most);
                    } else {
                        start.addr_(torch::mv(velocity_ - previous_, down_).clamp_(0, most / context.dt), down_, 1, context.dt);
                    }
                    return SFEM_SUCCESS;
                }

            private:
                torch::Tensor view(real_t *const x) const {
                    return torch::from_blob(x,
                                            {(int64_t)scheme_->velocity()->size() / 3, 3},
                                            torch::TensorOptions(torch::CppTypeToScalarType<real_t>::value).device(device_));
                }

                std::shared_ptr<BDF2Scheme> scheme_;
                StepStartOptions            options_;
                torch::Device               device_;
                torch::Tensor               velocity_, previous_;  // the last two steps' velocities, undamped
                torch::Tensor               down_;                 // g's direction
                double                      length_{0};
            };
        }  // namespace

        void set_step_start(Playground &playground, const StepStartOptions &options) {
            if (options.mode != "inertial" && options.mode != "gravity" && options.mode != "adaptive") {
                throw std::invalid_argument("the start is inertial, gravity or adaptive, not " + options.mode);
            }
            auto scheme = std::dynamic_pointer_cast<BDF2Scheme>(playground.scheme());
            if (!scheme || options.g.size() != 3) throw std::invalid_argument("the start needs dynamics.scheme bdf2 and 3 components of g");
            const bool on_device = playground.function()->execution_space() == EXECUTION_SPACE_DEVICE;
            auto       start = std::make_shared<StepStart>(scheme, options, torch::Device(on_device ? torch::kCUDA : torch::kCPU));
            playground.stepper().add_observer(start);
            playground.stepper().set_predictor(
                    [start](const StepContext &context, const real_t *const, real_t *const x) { return start->predict(context, x); });
        }

    }  // namespace ml
}  // namespace sfem
