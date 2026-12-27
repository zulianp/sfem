// The two merits, named rather than inferred.
//
// The merit used to be chosen for the caller: one operator declaring NODE_WISE
// promoted the whole `Function`, and `Function::value` returned whichever merit
// that produced.  Worse, the stepped form re-assembled every operator at every
// trial step, so a traction whose `gradient` never reads the state was
// integrated once per alpha.
//
// These tests hold the replacement to the answer the old path gave -- the
// residual merit at each step must still be `1/2 * ||R(x + alpha*h)||^2` over
// the residual the *Function* assembles -- and to the properties the new shape
// is supposed to have: that the accumulator is really in the sum, that
// insertion order does not matter, and that a system with no potential says so
// instead of inventing an energy.

#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "generated/neumann/op/sfem_GeneratedNeumann.hpp"
#include "sfem_NeumannConditions.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_elasticity_test_problem.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

    struct Fixture {
        std::shared_ptr<sfem::Mesh>          mesh;
        std::shared_ptr<sfem::FunctionSpace> space;
        ptrdiff_t                            ndofs{0};
    };

    /// `mesh` lets a test choose the block structure; the default is the
    /// single-block cube every other test here wants.
    Fixture make_fixture(const std::shared_ptr<sfem::Mesh> &mesh = nullptr) {
        Fixture fixture;
        fixture.mesh  = mesh ? mesh : sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2);
        fixture.space = sfem::FunctionSpace::create(fixture.mesh, 3);
        fixture.ndofs = fixture.space->n_dofs();
        return fixture;
    }

    void seed(const ptrdiff_t n, const int salt, real_t *const values) {
        for (ptrdiff_t i = 0; i < n; ++i) {
            values[i] = real_t(1e-3) * std::sin(real_t(0.5 * (i + 1) + salt));
        }
    }

    /// A material with no potential, so it mandates the residual merit, plus a
    /// traction, which has one and does not move with the state.
    std::shared_ptr<sfem::Function> make_residual_system(const Fixture &fixture,
                                                         const bool     material_first) {
        auto material = sfem::OpFactory::create(fixture.space, "GeneratedMooneyRivlinKelvinVoigt", sfem::EXECUTION_SPACE_HOST);
        if (!material) { fprintf(stderr, "no MooneyRivlinKelvinVoigt op\n"); std::abort(); }
        for (const auto &block : fixture.mesh->blocks()) {
            material->set_value_in_block(block->name(), "mu", real_t(3));
            material->set_value_in_block(block->name(), "lmbda", real_t(1));
            material->set_value_in_block(block->name(), "eta_s", real_t(0.05));
            material->set_value_in_block(block->name(), "eta_b", real_t(0.01));
        }

        auto previous = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 9, previous->data());
        material->set_field("previous", previous, 0);

        auto forcing = std::dynamic_pointer_cast<sfem::GeneratedNeumann>(
                sfem::OpFactory::create(fixture.space, "GeneratedNeumann", sfem::EXECUTION_SPACE_HOST));
        if (!forcing) { fprintf(stderr, "no GeneratedNeumann op\n"); std::abort(); }
        auto sidesets = sfem::Sideset::create_from_selector(
                fixture.mesh, [](const geom_t x, const geom_t, const geom_t) { return x < 1e-8; });
        if (sidesets.empty()) { fprintf(stderr, "no sideset selected\n"); std::abort(); }
        sfem::NeumannConditions::Condition condition;
        condition.sidesets          = sidesets;
        condition.values            = sfem::create_host_buffer<real_t>(3);
        condition.values->data()[0] = real_t(0.5);
        condition.values->data()[1] = real_t(0.25);
        condition.values->data()[2] = real_t(-0.125);
        forcing->add_condition(condition);

        auto f = sfem::Function::create(fixture.space);
        if (material_first) {
            f->add_operator(material);
            f->add_operator(forcing);
        } else {
            f->add_operator(forcing);
            f->add_operator(material);
        }
        return f;
    }

    /// `1/2 * ||Function::gradient(x + alpha*h)||^2`, the long way.
    real_t merit_the_long_way(const std::shared_ptr<sfem::Function> &f,
                              const ptrdiff_t                        ndofs,
                              const real_t *const                    x,
                              const real_t *const                    h,
                              const real_t                           alpha) {
        auto stepped  = sfem::create_host_buffer<real_t>(ndofs);
        auto residual = sfem::create_host_buffer<real_t>(ndofs);
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            stepped->data()[i] = x[i] + alpha * h[i];
        }
        SFEM_TEST_ASSERT(f->gradient(stepped->data(), residual->data()) == SFEM_SUCCESS);
        real_t acc = 0;
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            acc += residual->data()[i] * residual->data()[i];
        }
        return real_t(0.5) * acc;
    }

    const real_t kSteps[4] = {real_t(0), real_t(-0.5), real_t(0.25), real_t(1)};

    /// The property the old path had, kept: the merit at each trial step is the
    /// norm of the residual the *Function* assembles there -- the traction
    /// included, which is the whole reason an operator cannot compute it alone.
    int test_the_residual_merit_is_the_functions_own_residual() {
        auto fixture = make_fixture();
        auto f       = make_residual_system(fixture, /*material_first=*/true);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto h = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 1, x->data());
        seed(fixture.ndofs, 2, h->data());

        std::vector<real_t> merits(4, 0);
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), h->data(), 4, kSteps, merits.data()) == SFEM_SUCCESS);

        for (int step = 0; step < 4; ++step) {
            const real_t reference = merit_the_long_way(f, fixture.ndofs, x->data(), h->data(), kSteps[step]);
            SFEM_TEST_ASSERT(reference > 0);
            SFEM_TEST_ASSERT(std::abs(merits[step] - reference) <= sfem::test::tol(1e-10, 4e-7) * reference);
        }
        return SFEM_TEST_SUCCESS;
    }

    /// The accumulator is genuinely in the sum.
    ///
    /// Without it the merit would be the material's own residual norm, which
    /// omits the traction and is not zero at the solution of the combined
    /// system.  Comparing against a Function with no traction at all shows the
    /// two are different numbers, so the test above cannot be passing by
    /// accident.
    int test_the_forcing_is_inside_the_norm() {
        auto fixture = make_fixture();
        auto with    = make_residual_system(fixture, true);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto h = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 1, x->data());
        seed(fixture.ndofs, 2, h->data());

        std::vector<real_t> merits(4, 0);
        SFEM_TEST_ASSERT(with->residual_merit(x->data(), h->data(), 4, kSteps, merits.data()) == SFEM_SUCCESS);

        auto material = sfem::OpFactory::create(fixture.space, "GeneratedMooneyRivlinKelvinVoigt", sfem::EXECUTION_SPACE_HOST);
        auto previous = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 9, previous->data());
        material->set_field("previous", previous, 0);
        auto bare = sfem::Function::create(fixture.space);
        bare->add_operator(material);

        std::vector<real_t> bare_merits(4, 0);
        SFEM_TEST_ASSERT(bare->residual_merit(x->data(), h->data(), 4, kSteps, bare_merits.data()) ==
                         SFEM_SUCCESS);

        bool any_differs = false;
        for (int step = 0; step < 4; ++step) {
            any_differs = any_differs || std::abs(merits[step] - bare_merits[step]) > real_t(1e-12);
        }
        SFEM_TEST_ASSERT(any_differs);
        return SFEM_TEST_SUCCESS;
    }

    /// The operator that reduces is kept last whatever order the caller adds in,
    /// so a driver does not have to know the rule.
    int test_insertion_order_does_not_matter() {
        auto fixture = make_fixture();

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto h = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 1, x->data());
        seed(fixture.ndofs, 2, h->data());

        std::vector<real_t> material_first(4, 0);
        std::vector<real_t> forcing_first(4, 0);
        SFEM_TEST_ASSERT(make_residual_system(fixture, true)->residual_merit(
                                 x->data(), h->data(), 4, kSteps, material_first.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(make_residual_system(fixture, false)->residual_merit(
                                 x->data(), h->data(), 4, kSteps, forcing_first.data()) == SFEM_SUCCESS);

        for (int step = 0; step < 4; ++step) {
            SFEM_TEST_ASSERT(material_first[step] > 0);
            SFEM_TEST_ASSERT(std::abs(material_first[step] - forcing_first[step]) <=
                             real_t(1e-12) * material_first[step]);
        }
        return SFEM_TEST_SUCCESS;
    }

    /// A caller's buffer and the `Function`'s own must give the same answer, and
    /// the buffer must be zeroed rather than assumed zero: it is reused.
    int test_the_caller_may_own_the_accumulator() {
        auto fixture = make_fixture();
        auto f       = make_residual_system(fixture, true);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto h = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 1, x->data());
        seed(fixture.ndofs, 2, h->data());

        auto accumulator = sfem::create_host_buffer<real_t>(fixture.ndofs);
        // Dirtied on purpose: a reused buffer is not zero, and the entry point
        // is what has to say so.
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            accumulator->data()[i] = real_t(7);
        }

        std::vector<real_t> owned(4, 0);
        std::vector<real_t> supplied(4, 0);
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), h->data(), 4, kSteps, owned.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), h->data(), 4, kSteps, accumulator->data(),
                                           supplied.data()) == SFEM_SUCCESS);

        for (int step = 0; step < 4; ++step) {
            SFEM_TEST_ASSERT(owned[step] > 0);
            SFEM_TEST_ASSERT(std::abs(owned[step] - supplied[step]) <= real_t(1e-12) * owned[step]);
        }
        return SFEM_TEST_SUCCESS;
    }

    /// A system with no potential says so rather than inventing an energy, and
    /// refuses recoverably: the caller can fall back to the merit every system
    /// has.
    int test_a_system_without_a_potential_refuses_the_energy() {
        auto fixture = make_fixture();
        auto f       = make_residual_system(fixture, true);

        SFEM_TEST_ASSERT(!f->has_energy_merit());

        auto   x     = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 1, x->data());
        real_t value = 0;
        SFEM_TEST_ASSERT(f->energy_merit(x->data(), &value) == SFEM_FAILURE);

        // And the other one works on the same Function.
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), &value) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(value > 0);
        return SFEM_TEST_SUCCESS;
    }

    /// An energy system offers both: the potential it owns, and the merit every
    /// system has.
    int test_an_energy_system_offers_both_merits() {
        auto fixture = make_fixture();
        auto op      = sfem::OpFactory::create(fixture.space, "GeneratedNeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        for (const auto &block : fixture.mesh->blocks()) {
            op->set_value_in_block(block->name(), "mu", real_t(3));
            op->set_value_in_block(block->name(), "lmbda", real_t(1));
        }
        auto f = sfem::Function::create(fixture.space);
        f->add_operator(op);

        SFEM_TEST_ASSERT(f->has_energy_merit());

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 3, x->data());

        real_t energy = 0;
        real_t merit  = 0;
        SFEM_TEST_ASSERT(f->energy_merit(x->data(), &energy) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), &merit) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(energy != 0);
        SFEM_TEST_ASSERT(merit > 0);

        // They are different quantities, which is why the caller names one.
        SFEM_TEST_ASSERT(std::abs(energy - merit) > real_t(1e-14));
        return SFEM_TEST_SUCCESS;
    }

    /// The energy at one point sums the operators' `value`, the cheaper kernel; it must be the
    /// stepped energy at a step of length zero, for an elastic and a viscous material.
    int test_the_energy_at_a_point_is_the_step_of_length_zero() {
        for (const char *material : {"GeneratedNeoHookeanOgden", "GeneratedNeoHookeanKelvinVoigt"}) {
            auto fixture = make_fixture();
            auto op      = sfem::OpFactory::create(fixture.space, material, sfem::EXECUTION_SPACE_HOST);
            SFEM_TEST_ASSERT(op != nullptr);
            for (const auto &block : fixture.mesh->blocks()) {
                op->set_value_in_block(block->name(), "mu", real_t(3));
                op->set_value_in_block(block->name(), "lmbda", real_t(1));
            }
            auto f = sfem::Function::create(fixture.space);
            f->add_operator(op);

            auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
            auto h = sfem::create_host_buffer<real_t>(fixture.ndofs);
            seed(fixture.ndofs, 3, x->data());
            seed(fixture.ndofs, 7, h->data());

            real_t       at_point = 0;
            real_t       stepped  = 0;
            const real_t zero     = 0;
            SFEM_TEST_ASSERT(f->energy_merit(x->data(), &at_point) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(f->energy_merit(x->data(), h->data(), 1, &zero, &stepped) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(at_point != 0);
            SFEM_TEST_ASSERT(std::abs(at_point - stepped) <= real_t(1e-12) * std::abs(stepped));
        }
        return SFEM_TEST_SUCCESS;
    }

    /// A gravity line search used to abort.
    ///
    /// `energy_merit` asks every operator for its stepped 0-form, and the volume
    /// forcing declared only `value`, so it reached `Op::value_steps` and its
    /// `SFEM_ERROR`.  The work is linear in the state, so one assembly and two
    /// dots serve every step -- the same identity the traction uses -- and the
    /// test holds both that it runs and that the identity is exact.
    int test_a_body_force_can_be_line_searched() {
        auto fixture = make_fixture();
        auto op      = sfem::OpFactory::create(fixture.space, "GeneratedBodyForce", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        for (auto &block : fixture.mesh->blocks()) {
            op->set_value_in_block(block->name(), "density", real_t(1300));
            op->set_value_in_block(block->name(), "g0", real_t(0));
            op->set_value_in_block(block->name(), "g1", real_t(0));
            op->set_value_in_block(block->name(), "g2", real_t(-9.81));
        }

        auto f = sfem::Function::create(fixture.space);
        f->add_operator(op);
        SFEM_TEST_ASSERT(f->has_energy_merit());

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto h = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 4, x->data());
        seed(fixture.ndofs, 5, h->data());

        std::vector<real_t> stepped(4, 0);
        SFEM_TEST_ASSERT(f->energy_merit(x->data(), h->data(), 4, kSteps, stepped.data()) == SFEM_SUCCESS);

        // Against the value at each point formed explicitly: the split is exact,
        // not an approximation that happens to be close.
        for (int step = 0; step < 4; ++step) {
            auto point = sfem::create_host_buffer<real_t>(fixture.ndofs);
            for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
                point->data()[i] = x->data()[i] + kSteps[step] * h->data()[i];
            }
            real_t direct = 0;
            SFEM_TEST_ASSERT(f->energy_merit(point->data(), &direct) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(std::abs(stepped[step] - direct) <= sfem::test::tol(1e-12, 4e-7) * (1 + std::abs(direct)));
        }
        return SFEM_TEST_SUCCESS;
    }

    struct BodyForce {
        real_t density[2];
        real_t g[3];
        bool   affine;
    };

    void set_body_force(const Fixture &fixture, const BodyForce &load, const BodyForce *const last, sfem::Op &op) {
        static const char *const names[3] = {"g0", "g1", "g2"};
        if (!last || last->affine != load.affine) op.set_option("ASSUME_AFFINE_GRADIENT", load.affine);
        int b = 0;
        for (auto &block : fixture.mesh->blocks()) {
            // Only what changed: each call alone must reach the load.
            if (!last || last->density[b] != load.density[b]) op.set_value_in_block(block->name(), "density", load.density[b]);
            for (int d = 0; d < 3; ++d) {
                if (!last || last->g[d] != load.g[d]) op.set_value_in_block(block->name(), names[d], load.g[d]);
            }
            ++b;
        }
    }

    /// The operator keeps its load between calls. One operator taken through changes of a
    /// block's density, of gravity, of the geometry option and through `initialize` answers
    /// each time what an operator built for those values does, and a repeated call adds the
    /// same load to whatever `out` holds.
    int check_body_force_load(const sfem::ExecutionSpace es) {
        auto mesh = sfem::Mesh::create_hex8_checkerboard_cube(sfem::Communicator::self(), 2, 2, 2);
        // Skewed, so that the geometry option changes the load.
        geom_t *const *const points = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) points[0][i] += geom_t(0.2) * points[0][i] * points[1][i] * points[2][i];

        auto            fixture = make_fixture(mesh);
        const ptrdiff_t ndofs   = fixture.ndofs;
        const bool      device  = es == sfem::EXECUTION_SPACE_DEVICE;
        auto            to_es   = [&](const sfem::SharedBuffer<real_t> &v) { return device ? smesh::to_device(v) : v; };
        auto            on_host = [&](const sfem::SharedBuffer<real_t> &v) { return device ? smesh::to_host(v) : v; };

        auto x = sfem::create_host_buffer<real_t>(ndofs);
        auto h = sfem::create_host_buffer<real_t>(ndofs);
        seed(ndofs, 4, x->data());
        seed(ndofs, 5, h->data());
        auto x_es = to_es(x);
        auto h_es = to_es(h);

        const BodyForce loads[] = {
                {{1300, 1300}, {0, 0, real_t(-9.81)}, false},
                {{1300, 10}, {0, 0, real_t(-9.81)}, false},
                {{1300, 10}, {2, 0, real_t(-9.81)}, false},
                {{1300, 10}, {2, 0, real_t(-9.81)}, true},
                {{7, 10}, {2, 1, 0}, true},
        };
        const int n_loads = sizeof(loads) / sizeof(loads[0]);

        auto kept = sfem::OpFactory::create(fixture.space, "GeneratedBodyForce", es);
        SFEM_TEST_ASSERT(kept != nullptr);

        // The last round is `initialize`, which puts the parameters back to their defaults and
        // leaves the options.
        for (int k = 0; k <= n_loads; ++k) {
            auto fresh = sfem::OpFactory::create(fixture.space, "GeneratedBodyForce", es);
            if (k < n_loads) {
                set_body_force(fixture, loads[k], k ? &loads[k - 1] : nullptr, *kept);
                set_body_force(fixture, loads[k], nullptr, *fresh);
            } else {
                set_body_force(fixture, {{1, 1}, {1, 1, 1}, loads[n_loads - 1].affine}, nullptr, *kept);
                SFEM_TEST_ASSERT(kept->gradient(nullptr, sfem::create_buffer<real_t>(ndofs, es)->data()) == SFEM_SUCCESS);
                SFEM_TEST_ASSERT(kept->initialize() == SFEM_SUCCESS);
                fresh->set_option("ASSUME_AFFINE_GRADIENT", loads[n_loads - 1].affine);
            }

            auto reference = sfem::create_buffer<real_t>(ndofs, es);
            auto once      = sfem::create_buffer<real_t>(ndofs, es);
            auto thrice    = sfem::create_buffer<real_t>(ndofs, es);
            sfem::blas<real_t>(es)->zeros(ndofs, reference->data());
            sfem::blas<real_t>(es)->zeros(ndofs, once->data());
            sfem::blas<real_t>(es)->zeros(ndofs, thrice->data());
            SFEM_TEST_ASSERT(fresh->gradient(x_es->data(), reference->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(kept->gradient(x_es->data(), once->data()) == SFEM_SUCCESS);
            // The state is not read.
            SFEM_TEST_ASSERT(kept->gradient(x_es->data(), thrice->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(kept->gradient(h_es->data(), thrice->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(kept->gradient(nullptr, thrice->data()) == SFEM_SUCCESS);

            auto   ref = on_host(reference), a = on_host(once), b = on_host(thrice);
            real_t largest = 0, gx = 0, gh = 0;
            for (ptrdiff_t i = 0; i < ndofs; ++i) {
                largest = std::max(largest, std::abs(ref->data()[i]));
                gx += ref->data()[i] * x->data()[i];
                gh += ref->data()[i] * h->data()[i];
            }
            SFEM_TEST_ASSERT(k == n_loads || largest > 0);
            for (ptrdiff_t i = 0; i < ndofs; ++i) {
                SFEM_TEST_ASSERT(std::abs(a->data()[i] - ref->data()[i]) <= real_t(1e-13) * largest);
                SFEM_TEST_ASSERT(std::abs(b->data()[i] - 3 * ref->data()[i]) <= sfem::test::tol(1e-12, 5e-7) * largest);
            }

            const real_t scale = largest * ndofs * real_t(1e-3);
            real_t       value = 0;
            real_t       stepped[4] = {0, 0, 0, 0};
            SFEM_TEST_ASSERT(kept->value(x_es->data(), &value) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(kept->value_steps(x_es->data(), h_es->data(), 4, kSteps, stepped) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(std::abs(value - gx) <= sfem::test::tol(1e-12, 1e-8) * scale);
            for (int step = 0; step < 4; ++step) {
                SFEM_TEST_ASSERT(std::abs(stepped[step] - (gx + kSteps[step] * gh)) <= sfem::test::tol(1e-12, 1e-8) * scale);
            }
        }
        return SFEM_TEST_SUCCESS;
    }

    int test_a_body_force_keeps_its_load() { return check_body_force_load(sfem::EXECUTION_SPACE_HOST); }

#ifdef SFEM_ENABLE_CUDA
    int test_a_device_body_force_keeps_its_load() { return check_body_force_load(sfem::EXECUTION_SPACE_DEVICE); }
#endif

    /// The hand-written traction's stepped 0-form, which had no test at all.
    ///
    /// It swept the whole vector once per step for a quantity that is affine in
    /// the step -- `g . (x + s h)` is `g.x + s * g.h`, the identity the
    /// generated traction already used.  Two dots now serve every step, and the
    /// property that makes that legitimate is held here: the stepped form is
    /// the 0-form at the stepped point, at steps that include zero, a negative
    /// and a magnitude past one.
    int test_a_traction_steps_match_the_stepped_value() {
        auto fixture = make_fixture();

        auto left = sfem::Sideset::create_from_selector(
                fixture.mesh, [](const geom_t x, const geom_t, const geom_t) { return x < 1e-8; });
        SFEM_TEST_ASSERT(!left.empty());

        sfem::NeumannConditions::Condition traction{.sidesets = left, .value = real_t(0.5), .component = 0};
        auto conditions = sfem::create_neumann_conditions(fixture.space, {traction},
                                                          sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(conditions != nullptr);

        auto x     = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto h     = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto point = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 6, x->data());
        seed(fixture.ndofs, 7, h->data());

        const real_t        steps[] = {real_t(0), real_t(-0.5), real_t(0.25), real_t(-2), real_t(3)};
        const int           nsteps  = 5;
        std::vector<real_t> stepped(nsteps, 0);
        SFEM_TEST_ASSERT(conditions->value_steps(x->data(), h->data(), nsteps, steps, stepped.data()) ==
                         SFEM_SUCCESS);

        bool any_nonzero = false;
        for (int step = 0; step < nsteps; ++step) {
            for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
                point->data()[i] = x->data()[i] + steps[step] * h->data()[i];
            }
            real_t direct = 0;
            SFEM_TEST_ASSERT(conditions->value(point->data(), &direct) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(std::abs(stepped[step] - direct) <= sfem::test::tol(1e-12, 8e-11) * (1 + std::abs(direct)));
            any_nonzero = any_nonzero || std::abs(direct) > real_t(1e-14);
        }
        // Otherwise the agreement above is agreement about zero.
        SFEM_TEST_ASSERT(any_nonzero);
        return SFEM_TEST_SUCCESS;
    }

    /// A multi-block mesh must keep getting its merit while inter-block
    /// patches are missing.
    ///
    /// `Function::residual_merit` aborts on a multi-block space when the
    /// contractor samples the merit patch-wise, because a patch is built within
    /// one block and a node on a block boundary would be squared before its sum
    /// is complete.  That guard is asked of the *contractor*, not of the space,
    /// so an operator that assembles the whole residual at each trial step --
    /// which spans blocks like any other assembly -- is untouched.  This pins
    /// the scoping: on a two-block mesh the merit is still the norm of the
    /// residual the `Function` assembles.
    ///
    /// The abort itself is not exercised here.  It ends the process, the
    /// harness has no death test, and no operator answers
    /// `contracts_residual_merit()` true yet, so the branch is unreachable from
    /// a unit test.  It becomes testable when the sampling kernel lands.
    int test_a_multi_block_mesh_still_gets_its_merit() {
        auto fixture = make_fixture(
                sfem::Mesh::create_hex8_checkerboard_cube(sfem::Communicator::self(), 2, 2, 2));
        SFEM_TEST_ASSERT(fixture.space->n_blocks() == (size_t)2);
        SFEM_TEST_ASSERT(fixture.space->is_multi_block());

        auto f = make_residual_system(fixture, /*material_first=*/true);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto h = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed(fixture.ndofs, 1, x->data());
        seed(fixture.ndofs, 2, h->data());

        std::vector<real_t> merits(4, 0);
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), h->data(), 4, kSteps, merits.data()) ==
                         SFEM_SUCCESS);

        for (int step = 0; step < 4; ++step) {
            const real_t reference =
                    merit_the_long_way(f, fixture.ndofs, x->data(), h->data(), kSteps[step]);
            SFEM_TEST_ASSERT(reference > 0);
            SFEM_TEST_ASSERT(std::abs(merits[step] - reference) <= sfem::test::tol(1e-10, 4e-7) * reference);
        }
        return SFEM_TEST_SUCCESS;
    }

    /// With Dirichlet conditions the merit is still the norm of what `Function::gradient`
    /// assembles, where a constrained row is x - value and not the material's reaction there.
    int test_constrained_rows_are_the_constraints() {
        auto            p     = sfem::test::make_cube_problem("GeneratedNeoHookeanOgden", 2, real_t(0.1));
        const ptrdiff_t ndofs = p.fs->n_dofs();
        auto            h     = sfem::create_host_buffer<real_t>(ndofs);
        seed(ndofs, 1, p.x->data());
        for (ptrdiff_t i = 0; i < ndofs; ++i) p.x->data()[i] *= real_t(0.01);
        p.f->apply_constraints(p.x->data());
        seed(ndofs, 2, h->data());
        p.f->apply_zero_constraints(h->data());

        std::vector<real_t> merits(4, 0);
        SFEM_TEST_ASSERT(p.f->residual_merit(p.x->data(), h->data(), 4, kSteps, merits.data()) == SFEM_SUCCESS);
        for (int step = 0; step < 4; ++step) {
            const real_t reference = merit_the_long_way(p.f, ndofs, p.x->data(), h->data(), kSteps[step]);
            SFEM_TEST_ASSERT(reference > 0);
            SFEM_TEST_ASSERT(std::abs(merits[step] - reference) <= sfem::test::tol(1e-10, 5e-7) * reference);
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_the_residual_merit_is_the_functions_own_residual);
    SFEM_RUN_TEST(test_the_forcing_is_inside_the_norm);
    SFEM_RUN_TEST(test_insertion_order_does_not_matter);
    SFEM_RUN_TEST(test_the_caller_may_own_the_accumulator);
    SFEM_RUN_TEST(test_a_system_without_a_potential_refuses_the_energy);
    SFEM_RUN_TEST(test_an_energy_system_offers_both_merits);
    SFEM_RUN_TEST(test_the_energy_at_a_point_is_the_step_of_length_zero);
    SFEM_RUN_TEST(test_a_body_force_can_be_line_searched);
    SFEM_RUN_TEST(test_a_body_force_keeps_its_load);
#ifdef SFEM_ENABLE_CUDA
    SFEM_RUN_TEST(test_a_device_body_force_keeps_its_load);
#endif
    SFEM_RUN_TEST(test_a_traction_steps_match_the_stepped_value);
    SFEM_RUN_TEST(test_a_multi_block_mesh_still_gets_its_merit);
    SFEM_RUN_TEST(test_constrained_rows_are_the_constraints);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
