#include "ml_Trainer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

#include "sfem_API.hpp"
#include "sfem_BDF2Scheme.hpp"
#include "sfem_CaseRead.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"

namespace sfem {
    namespace ml {

        // ------------------------------------------------------------------ options

        TrainOptions TrainOptions::read(const std::string &path) {
            using namespace case_read;
            std::ifstream is(path);
            if (!is.good()) throw std::runtime_error("cannot read " + path);
            std::stringstream contents;
            contents << is.rdbuf();
            const auto tree = ryml::parse_in_arena(ryml::to_csubstr(contents.str()));
            const auto root = tree.crootref();

            const auto check = [&](const ryml::ConstNodeRef &node, const std::set<std::string> &known) {
                if (!node.readable()) return;
                for (auto c : node.children()) {
                    const std::string key(c.key().str, c.key().len);
                    if (!known.count(key)) throw std::runtime_error(path + ": unknown key " + key);
                }
            };
            check(root, {"cases", "case_overrides", "seed", "sample", "train"});
            check(child(root, "sample"), {"young_modulus", "poisson_ratio", "dt", "speed", "strain"});
            check(child(root, "train"),
                  {"steps", "pool", "batch", "iterations", "horizons", "horizon_unlock_steps", "horizon_max_active", "long_horizon",
                   "long_horizon_cap", "learning_rate", "final_learning_rate", "weight_decay", "divergence_factor", "log_every",
                   "save_every"});

            TrainOptions      o;
            const auto        slash = path.find_last_of('/');
            const std::string dir   = slash == std::string::npos ? "" : path.substr(0, slash + 1);
            for (const auto &c : read_list<std::string>(root, "cases", {})) o.cases.push_back(c[0] == '/' ? c : dir + c);
            if (o.cases.empty()) throw std::runtime_error(path + ": cases is empty");
            o.case_overrides = read_list<std::string>(root, "case_overrides", {});
            o.seed           = case_read::read<uint64_t>(root, "seed", o.seed);

            const auto sample = child(root, "sample");
            const auto range  = [&](const char *key, Range &r) {
                const auto v = read_list<double>(sample, key, {r.lo, r.hi});
                if (v.size() != 2 || v[0] > v[1]) throw std::runtime_error(path + ": sample." + key + " is [low, high]");
                r = {v[0], v[1]};
            };
            range("young_modulus", o.young_modulus);
            range("poisson_ratio", o.poisson_ratio);
            range("dt", o.dt);
            range("speed", o.speed);
            range("strain", o.strain);

            const auto train       = child(root, "train");
            const auto number      = [&](const char *key, auto &v) { v = case_read::read(train, key, v); };
            o.iterations           = read_list<int>(train, "iterations", o.iterations);
            o.horizons             = read_list<int>(train, "horizons", o.horizons);
            number("steps", o.steps);
            number("pool", o.pool);
            number("batch", o.batch);
            number("horizon_unlock_steps", o.horizon_unlock_steps);
            number("horizon_max_active", o.horizon_max_active);
            number("long_horizon", o.long_horizon);
            number("long_horizon_cap", o.long_horizon_cap);
            number("learning_rate", o.learning_rate);
            number("final_learning_rate", o.final_learning_rate);
            number("weight_decay", o.weight_decay);
            number("divergence_factor", o.divergence_factor);
            number("log_every", o.log_every);
            number("save_every", o.save_every);
            if (o.batch < 1 || o.batch > o.pool) throw std::runtime_error(path + ": train.batch is in [1, train.pool]");
            if (o.iterations.empty() || o.horizons.empty() || o.horizon_unlock_steps < 1) {
                throw std::runtime_error(path + ": train needs iterations, horizons and horizon_unlock_steps >= 1");
            }
            return o;
        }

        // ------------------------------------------------------------------ the loss's gradient

        OutputGradients output_gradients(const PackedMeshes  &meshes,
                                         const Proposal      &proposal,
                                         const torch::Tensor &gradient,
                                         const bool           normalize) {
            torch::NoGradGuard no_grad;
            const auto        &ids = meshes.mesh_of_node;
            // Normalised twice when asked: the first keeps the squares below in float32's range.
            const auto g = normalize ? gradient / meshes.rms(gradient).index_select(0, ids) : gradient;

            OutputGradients out;
            out.direction        = proposal.log_scale.detach().exp().index_select(0, ids) * g * meshes.free;
            const auto unclamped = proposal.log_scale > -20;
            out.log_scale_step   = meshes.sum(g * proposal.update.detach()) * unclamped;
            if (normalize) {
                const auto unit = [](const torch::Tensor &square_norm) {
                    const auto norm = square_norm.sqrt();
                    return torch::where(norm > 0, norm.reciprocal(), torch::zeros_like(norm));
                };
                out.direction      = out.direction * unit(meshes.sum(out.direction.square().sum(1, true))).index_select(0, ids);
                out.log_scale_step = out.log_scale_step * unit(out.log_scale_step.square().sum(1, true));
            }
            return out;
        }

        // ------------------------------------------------------------------ the pool

        struct Trainer::Case {
            std::unique_ptr<Playground> playground;
            std::shared_ptr<BDF2Scheme> scheme;
            std::shared_ptr<Problem>    problem;
            SharedBuffer<real_t>        x;
            bool                        constrained{false};
        };

        struct Trainer::Episode {
            std::vector<Case> cases;  ///< its own copy of every case: two episodes never share a state
            Case             *active{nullptr};
            History           history;
            torch::Tensor     gradient;  ///< at x, on the network's device
            double            dt{0}, t{0};
            int               horizon{1}, time_step{0}, budget{1}, iteration{0};
            double            reference{0};
        };

        namespace {
            double uniform(std::mt19937_64 &rng, const Range &r) {
                return r.lo + (r.hi - r.lo) * std::uniform_real_distribution<double>(0, 1)(rng);
            }
            double log_uniform(std::mt19937_64 &rng, const Range &r) {
                return std::exp(uniform(rng, {std::log(r.lo), std::log(r.hi)}));
            }
            template <typename T>
            T pick(std::mt19937_64 &rng, const std::vector<T> &from) {
                return from[std::uniform_int_distribution<size_t>(0, from.size() - 1)(rng)];
            }
        }  // namespace

        Trainer::Trainer(const TrainOptions &options, const Network &network, const torch::Device &device)
            : options_(options), network_(network), device_(device), optimizer_(network_, options.weight_decay), rng_(options.seed) {
            auto comm = Communicator::world();
            for (int i = 0; i < options.pool; ++i) {
                auto e = std::make_unique<Episode>();
                for (const auto &path : options.cases) {
                    Case c;
                    auto config  = ElasticityCase::read(path, options.case_overrides);
                    c.playground = config ? Playground::create(comm, *config) : nullptr;
                    if (!c.playground) throw std::runtime_error("cannot assemble " + path);
                    if (const char *const reason = unsupported(*config)) throw std::runtime_error(path + ": " + reason);
                    c.scheme = std::dynamic_pointer_cast<BDF2Scheme>(c.playground->scheme());
                    if (!c.scheme || !c.playground->function()->has_energy_merit()) {
                        throw std::runtime_error(path + ": training needs dynamics.scheme bdf2 and a potential");
                    }
                    c.problem = Problem::create(c.playground->function(), device);
                    if (!c.problem) throw std::runtime_error(path + ": not a problem the network can serve");
                    c.x           = c.playground->solution();
                    c.constrained = c.problem->meshes().free.min().item<float>() == 0;
                    e->cases.push_back(std::move(c));
                }
                start_episode(*e, 0);
                pool_.push_back(std::move(e));
            }
        }

        Trainer::~Trainer() = default;

        double Trainer::learning_rate(const int step) const {
            const double fraction = std::min(1.0, (double)step / options_.steps);
            return options_.learning_rate + 0.5 * (1 - std::cos(M_PI * fraction)) * (options_.final_learning_rate - options_.learning_rate);
        }

        /// A smooth random velocity (a translation, a spin and two waves) and, on a free body, a smooth
        /// displacement, by their amplitudes: `speed`, and the largest `strain` of the waves.
        void Trainer::random_state(Episode &e) {
            auto         &c      = *e.active;
            auto          f      = c.playground->function();
            const auto    points = f->space()->points();
            const int64_t n      = c.problem->n_nodes();

            std::vector<torch::Tensor> columns;
            for (int d = 0; d < 3; ++d) {
                columns.push_back(torch::from_blob(points->data()[d], {n}, torch::CppTypeToScalarType<geom_t>::value).to(torch::kFloat64));
            }
            const auto   X      = torch::stack(columns, 1);
            const auto   lo     = std::get<0>(X.min(0));
            const auto   size   = std::get<0>(X.max(0)) - lo;
            const double length = size.max().item<double>();

            std::normal_distribution<double> normal;
            const auto random_vector = [&]() {
                double v[3] = {normal(rng_), normal(rng_), normal(rng_)};
                auto   t    = torch::tensor({v[0], v[1], v[2]}, torch::kFloat64);
                return t / t.norm().clamp_min(1e-12);
            };
            // sum_k a_k sin(k . X + phase), |k| at most two half waves over the body, unit amplitude; the
            // largest strain of it is about |k|.
            double     wave_number = 0;
            const auto waves       = [&]() {
                auto field  = torch::zeros_like(X);
                wave_number = 0;
                for (int i = 0; i < 2; ++i) {
                    const double k     = M_PI / length * uniform(rng_, {0.5, 2});
                    const double phase = uniform(rng_, {0, 2 * M_PI});
                    field += 0.5 * torch::outer(torch::sin(X.mv(random_vector()) * k + phase), random_vector());
                    wave_number += 0.5 * k;
                }
                return field;
            };

            const double speed  = uniform(rng_, options_.speed);
            const auto   center = lo + 0.5 * size;
            const auto   spin   = torch::linalg_cross(random_vector().expand_as(X), (X - center) / (0.5 * length));
            const auto   v      = (speed / 3) * (random_vector().expand_as(X) + spin + waves());
            auto         u      = torch::zeros_like(X);
            if (!c.constrained) {
                const double strain = uniform(rng_, options_.strain);
                u                   = waves();
                u *= strain / wave_number;
            }

            auto       v_buffer = create_buffer<real_t>(3 * n, f->execution_space());
            const auto x        = c.problem->view(c.x->data());
            x.copy_(u);
            c.problem->view(v_buffer->data()).copy_(v);
            f->apply_constraints(c.x->data());
            f->apply_zero_constraints(v_buffer->data());
            c.scheme->set_carried_state(c.x->data(), v_buffer->data(), nullptr);
        }

        void Trainer::start_episode(Episode &e, const int step) {
            // The unlocked horizons: a window that slides towards the longer ones.
            const int        unlocked = std::min(1 + step / options_.horizon_unlock_steps, (int)options_.horizons.size());
            std::vector<int> available;
            for (int i = std::max(0, unlocked - options_.horizon_max_active); i < unlocked; ++i) {
                const int h     = options_.horizons[i];
                int       count = 0;
                for (const auto &other : pool_) count += other.get() != &e && other->horizon == h;
                if (h < options_.long_horizon || count < options_.long_horizon_cap) available.push_back(h);
            }
            if (available.empty()) available.push_back(options_.horizons[unlocked - 1]);

            // An episode that cannot even be evaluated at its start is drawn again.
            for (int attempt = 0; attempt < 100; ++attempt) {
                e.active    = &e.cases[std::uniform_int_distribution<size_t>(0, e.cases.size() - 1)(rng_)];
                e.horizon   = pick(rng_, available);
                e.budget    = pick(rng_, options_.iterations);
                e.dt        = log_uniform(rng_, options_.dt);
                e.t         = 0;
                e.time_step = 0;

                const double E = log_uniform(rng_, options_.young_modulus), nu = uniform(rng_, options_.poisson_ratio);
                auto         material = e.active->playground->material();
                const double mu = E / (2 * (1 + nu)), lambda = E * nu / ((1 + nu) * (1 - 2 * nu));
                // Its lmbda is lambda + mu (stable_neohookean.py, small_strain_lame).
                const bool stable = !strcmp(material->name(), "GeneratedStableNeoHookean");
                for (const auto &block : e.active->playground->function()->space()->mesh()->blocks()) {
                    material->set_value_in_block(block->name(), "mu", (real_t)mu);
                    material->set_value_in_block(block->name(), "lmbda", (real_t)(stable ? lambda + mu : lambda));
                }
                random_state(e);
                e.history = network_->initial_history(e.active->problem->meshes());
                if (open_time_step(e)) return;
            }
            throw std::runtime_error("no sampled episode can be evaluated at its start: reduce sample.strain or sample.speed");
        }

        bool Trainer::open_time_step(Episode &e) {
            auto &c = *e.active;
            c.scheme->begin_step((real_t)e.t, (real_t)e.dt);
            c.scheme->start(c.x->data());
            c.playground->function()->apply_constraints(c.x->data());
            torch::Tensor g;
            if (c.problem->gradient(c.x->data(), g) != SFEM_SUCCESS) return false;
            e.reference = g.norm().item<double>();
            e.gradient  = to_network(g, device_);
            e.iteration = 0;
            return std::isfinite(e.reference) && e.reference > 0;
        }

        void Trainer::step(const int step) {
            SFEM_TRACE_SCOPE("ml::Trainer::step");

            std::vector<int> order(pool_.size());
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng_);
            order.resize((size_t)options_.batch);

            std::vector<PackedMeshes>  meshes;
            std::vector<torch::Tensor> gradients, last_gradients, last_updates, log_scales;
            std::vector<int64_t>       sizes;
            for (const int i : order) {
                auto &e = *pool_[i];
                meshes.push_back(e.active->problem->meshes());
                gradients.push_back(e.gradient);
                last_gradients.push_back(e.history.last_gradient);
                last_updates.push_back(e.history.last_update);
                log_scales.push_back(e.history.log_scale);
                sizes.push_back(e.active->problem->n_nodes());
            }
            const auto    batch    = PackedMeshes::concatenate(meshes);
            const auto    gradient = torch::cat(gradients);
            const History history{torch::cat(last_gradients), torch::cat(last_updates), torch::cat(log_scales)};
            const auto    proposal = network_->forward(batch, gradient, history);

            // The states move, and SFEM evaluates the gradient of each potential there: the loss's
            // derivative now, and the network's input at the next iteration.
            const auto                 sfem_device = pool_[order[0]]->active->problem->sfem_device();
            const auto                 updates     = to_sfem(proposal.update.detach(), sfem_device).split_with_sizes(sizes);
            std::vector<torch::Tensor> next, norms;
            for (size_t k = 0; k < order.size(); ++k) {
                auto         &c = *pool_[order[k]]->active;
                torch::Tensor g;
                c.problem->view(c.x->data()).add_(updates[k]);
                if (c.problem->gradient(c.x->data(), g) != SFEM_SUCCESS) g.fill_(NAN);
                norms.push_back(g.norm());
                next.push_back(g.to(torch::kFloat32));  // the views stay as they are until the next gradient
            }
            const auto host_norms = torch::stack(norms).to(torch::kCPU).to(torch::kFloat64);

            // An episode that broke contributes nothing to the step and starts again.
            std::vector<bool>  good(order.size());
            std::vector<float> weight(order.size());
            int                accepted = 0;
            for (size_t k = 0; k < order.size(); ++k) {
                const double norm = host_norms[(int64_t)k].item<double>();
                good[k]           = std::isfinite(norm) && norm <= options_.divergence_factor * pool_[order[k]]->reference;
                weight[k]         = good[k] ? 1.0f / (float)order.size() : 0.0f;
                if (!good[k]) next[k] = torch::zeros_like(next[k]);
                accepted += good[k];
            }
            const auto next_gradient = to_network(torch::cat(next), device_);

            if (accepted) {
                const auto w   = torch::tensor(weight).to(device_).unsqueeze(1);
                const auto out = output_gradients(batch, proposal, next_gradient, /*normalize=*/true);
                optimizer_.zero_grad();
                torch::autograd::backward({proposal.direction, proposal.log_scale_step},
                                          {out.direction * w.index_select(0, batch.mesh_of_node), out.log_scale_step * w});
                optimizer_.step(learning_rate(step));
            }

            const auto next_parts   = next_gradient.split_with_sizes(sizes);
            const auto input_parts  = gradient.split_with_sizes(sizes);
            const auto update_parts = proposal.update.detach().split_with_sizes(sizes);
            for (size_t k = 0; k < order.size(); ++k) {
                auto &e = *pool_[order[k]];
                auto &c = *e.active;
                if (!good[k]) {
                    report_.resets++;
                    start_episode(e, step);
                    continue;
                }
                report_.accepted++;
                e.history  = {input_parts[k], update_parts[k], proposal.log_scale.detach().narrow(0, (int64_t)k, 1)};
                e.gradient = next_parts[k];
                if (++e.iteration < e.budget) continue;

                report_.finished++;
                report_.reduction += std::log10(std::max(host_norms[(int64_t)k].item<double>(), 1e-300) / e.reference);
                c.scheme->advance(c.x->data());
                e.t += e.dt;
                if (++e.time_step == e.horizon) {
                    start_episode(e, step);
                } else if (!open_time_step(e)) {
                    report_.resets++;
                    start_episode(e, step);
                }
            }
        }

        Trainer::StepReport Trainer::take_report() {
            StepReport r = report_;
            if (r.finished) r.reduction /= r.finished;
            report_ = StepReport();
            return r;
        }

    }  // namespace ml
}  // namespace sfem
