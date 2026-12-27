// One material, several schemes, no regeneration.
//
// `mooney_rivlin_kelvin_voigt` used to name Newmark in its own form: it
// declared a material parameter called `newmark_velocity_alpha` and multiplied
// the displacement gradient by it.  It now writes `gen.dt(u)` and names no
// scheme at all, which lowers to `u_dot = u_dt_shift * u + u_old`.  What fills
// those two in is a `TimeScheme` the operator holds.
//
// The tests below are the three properties that buys, in the order they
// matter: the scheme reaches the kernels, a different scheme reaches them
// differently without anything being recompiled, and the residual-based merit
// reads the same shift and history the residual does.

#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_BDF2Scheme.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_BackwardEulerScheme.hpp"
#include "sfem_ContactStabilisedNewmarkScheme.hpp"
#include "sfem_NewmarkScheme.hpp"
#include "sfem_TimeScheme.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <chrono>
#include <filesystem>
#include <vector>

namespace {

    void set_material_parameter(const std::shared_ptr<sfem::Op>   &op,
                                const std::shared_ptr<sfem::Mesh> &mesh,
                                const char *const                  name,
                                const real_t                       value) {
        for (const auto &block : mesh->blocks()) {
            op->set_value_in_block(block->name(), name, value);
        }
    }

    struct Fixture {
        std::shared_ptr<sfem::Mesh>          mesh;
        std::shared_ptr<sfem::FunctionSpace> space;
        std::shared_ptr<sfem::Op>            op;
        ptrdiff_t                            ndofs{0};
    };

    Fixture make_fixture() {
        Fixture fixture;
        fixture.mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2);
        fixture.space = sfem::FunctionSpace::create(fixture.mesh, 3);
        fixture.op    = sfem::OpFactory::create(fixture.space, "GeneratedMooneyRivlinKelvinVoigt", sfem::EXECUTION_SPACE_HOST);
        fixture.ndofs = fixture.space->n_dofs();

        set_material_parameter(fixture.op, fixture.mesh, "mu", real_t(3));
        set_material_parameter(fixture.op, fixture.mesh, "lmbda", real_t(1));
        set_material_parameter(fixture.op, fixture.mesh, "eta_s", real_t(0.05));
        set_material_parameter(fixture.op, fixture.mesh, "eta_b", real_t(0.01));
        return fixture;
    }

    /// A state, a velocity and an acceleration that are not multiples of one
    /// another, so a kernel reading the wrong one of them is visible.
    void seed_state(const ptrdiff_t n, const int salt, real_t *const values) {
        for (ptrdiff_t i = 0; i < n; ++i) {
            values[i] = real_t(1e-3) * std::sin(real_t(0.5 * (i + 1) + salt));
        }
    }

    int make_scheme(const Fixture                        &fixture,
                    const real_t                          beta,
                    const real_t                          gamma,
                    const real_t                          dt,
                    std::shared_ptr<sfem::NewmarkScheme> &out) {
        auto scheme = std::make_shared<sfem::NewmarkScheme>(fixture.space);
        scheme->set_beta(beta);
        scheme->set_gamma(gamma);
        scheme->set_density(real_t(2));
        SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);

        seed_state(fixture.ndofs, 0, scheme->state()->data());
        seed_state(fixture.ndofs, 1, scheme->velocity()->data());
        seed_state(fixture.ndofs, 2, scheme->acceleration()->data());
        scheme->begin_step(0, dt);
        out = scheme;
        return SFEM_TEST_SUCCESS;
    }

    /// The residual of the one operator that holds the scheme, and the same
    /// thing assembled the long way: the material with the shift and the
    /// history set by hand, plus the scheme's own separable term added
    /// separately.  They have to agree, which is the statement that holding
    /// the scheme loses nothing and adds nothing.
    int gradients_held_and_pushed(const Fixture                              &fixture,
                                   const std::shared_ptr<sfem::NewmarkScheme> &scheme,
                                   const real_t *const                         x,
                                   real_t *const                               held,
                                   real_t *const                               pushed) {
        auto steppable = std::dynamic_pointer_cast<sfem::TimeSteppable>(fixture.op);
        SFEM_TEST_ASSERT(steppable != nullptr);

        std::fill(held, held + fixture.ndofs, real_t(0));
        steppable->set_time_scheme(scheme);
        SFEM_TEST_ASSERT(fixture.op->gradient(x, held) == SFEM_SUCCESS);

        // The same numbers, reached the old way.  The history has to be copied
        // out first: detaching the scheme is what makes the buffer the
        // operator's own again.
        auto history = sfem::create_host_buffer<real_t>(fixture.ndofs);
        std::copy(scheme->history(), scheme->history() + fixture.ndofs, history->data());

        steppable->set_time_scheme(nullptr);
        set_material_parameter(fixture.op, fixture.mesh, "u_dt_shift", scheme->shift());
        fixture.op->set_field("previous", history, 0);

        std::fill(pushed, pushed + fixture.ndofs, real_t(0));
        SFEM_TEST_ASSERT(fixture.op->gradient(x, pushed) == SFEM_SUCCESS);
        // The separable half, which the held form gets through the operator.
        SFEM_TEST_ASSERT(scheme->inertia_op()->gradient(x, pushed) == SFEM_SUCCESS);
        return SFEM_TEST_SUCCESS;
    }

    bool has_nonzero(const ptrdiff_t n, const real_t *const values) {
        for (ptrdiff_t i = 0; i < n; ++i) {
            if (values[i] != real_t(0)) return true;
        }
        return false;
    }

    int test_the_material_reads_the_scheme_it_was_handed() {
        auto fixture = make_fixture();
        SFEM_TEST_ASSERT(fixture.op != nullptr);
        SFEM_TEST_ASSERT(fixture.op->initialize() == SFEM_SUCCESS);

        std::shared_ptr<sfem::NewmarkScheme> scheme;
        SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.25), real_t(0.5), real_t(0.01), scheme) ==
                         SFEM_TEST_SUCCESS);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed_state(fixture.ndofs, 3, x->data());

        auto held   = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto pushed = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(gradients_held_and_pushed(
                                 fixture, scheme, x->data(), held->data(), pushed->data()) ==
                         SFEM_TEST_SUCCESS);

        SFEM_TEST_ASSERT(has_nonzero(fixture.ndofs, held->data()));
        // To rounding, not bit for bit: the two assemblies add the material's
        // contribution and the scheme's in the opposite order.
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            SFEM_TEST_ASSERT(std::fabs(held->data()[i] - pushed->data()[i]) <=
                             sfem::test::tol(1e-12, 1e-6) * std::fabs(pushed->data()[i]) + sfem::test::tol(1e-15, 5e-8));
        }
        return SFEM_TEST_SUCCESS;
    }

    int test_a_second_scheme_needs_no_regeneration() {
        auto fixture = make_fixture();
        SFEM_TEST_ASSERT(fixture.op->initialize() == SFEM_SUCCESS);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed_state(fixture.ndofs, 3, x->data());

        // Two Newmark parameterisations: the trapezoidal rule, and the
        // first-order-accurate one.  Different beta, gamma and dt, so
        // different shift and different history -- out of the same kernels.
        std::shared_ptr<sfem::NewmarkScheme> trapezoidal;
        std::shared_ptr<sfem::NewmarkScheme> damped;
        SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.25), real_t(0.5), real_t(0.01), trapezoidal) ==
                         SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.5), real_t(1.0), real_t(0.02), damped) ==
                         SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(trapezoidal->shift() != damped->shift());

        auto first_held   = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto first_pushed = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(gradients_held_and_pushed(fixture,
                                                   trapezoidal,
                                                   x->data(),
                                                   first_held->data(),
                                                   first_pushed->data()) == SFEM_TEST_SUCCESS);

        auto second_held   = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto second_pushed = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(gradients_held_and_pushed(fixture,
                                                   damped,
                                                   x->data(),
                                                   second_held->data(),
                                                   second_pushed->data()) == SFEM_TEST_SUCCESS);

        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            SFEM_TEST_ASSERT(std::fabs(second_held->data()[i] - second_pushed->data()[i]) <=
                             sfem::test::tol(1e-12, 1e-6) * std::fabs(second_pushed->data()[i]) + sfem::test::tol(1e-15, 5e-8));
        }

        // And the two schemes really do give different answers, or the test
        // above would pass with the scheme ignored entirely.
        bool differs = false;
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            differs = differs || first_held->data()[i] != second_held->data()[i];
        }
        SFEM_TEST_ASSERT(differs);
        return SFEM_TEST_SUCCESS;
    }

    int test_the_merit_reads_what_the_residual_reads() {
        auto fixture = make_fixture();
        SFEM_TEST_ASSERT(fixture.op->initialize() == SFEM_SUCCESS);

        std::shared_ptr<sfem::NewmarkScheme> scheme;
        SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.25), real_t(0.5), real_t(0.01), scheme) ==
                         SFEM_TEST_SUCCESS);
        auto steppable = std::dynamic_pointer_cast<sfem::TimeSteppable>(fixture.op);
        SFEM_TEST_ASSERT(steppable != nullptr);
        steppable->set_time_scheme(scheme);

        // One operator.  The scheme's own term rides in the material's
        // residual, because the material is what holds the scheme.
        auto f = sfem::Function::create(fixture.space);
        f->add_operator(fixture.op);
        SFEM_TEST_ASSERT(!f->has_energy_merit());

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed_state(fixture.ndofs, 3, x->data());

        real_t merit = 0;
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), &merit) == SFEM_SUCCESS);

        auto residual = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(f->gradient(x->data(), residual->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(has_nonzero(fixture.ndofs, residual->data()));

        real_t expected = 0;
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            expected += residual->data()[i] * residual->data()[i];
        }
        expected *= real_t(0.5);
        SFEM_TEST_ASSERT(std::fabs(merit - expected) <= sfem::test::tol(1e-10, 1e-6) * std::fabs(expected) + sfem::test::tol(1e-14, 5e-8));

        // The shift and the history belong to the step, not to the iterate, so
        // a line search must not move them: `value_steps` re-assembles the
        // residual at each trial step length, and each answer has to be the
        // merit at that state and nothing else.  This is the property that a
        // scheme recomputing itself from `x` would break.
        auto                h      = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed_state(fixture.ndofs, 4, h->data());
        const real_t        steps[] = {real_t(0), real_t(-0.5), real_t(0.25), real_t(1)};
        const int           nsteps  = 4;
        std::vector<real_t> stepped(nsteps, real_t(0));
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), h->data(), nsteps, steps, stepped.data()) == SFEM_SUCCESS);

        auto trial = sfem::create_host_buffer<real_t>(fixture.ndofs);
        for (int step = 0; step < nsteps; ++step) {
            for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
                trial->data()[i] = x->data()[i] + steps[step] * h->data()[i];
            }
            real_t at_trial = 0;
            SFEM_TEST_ASSERT(f->residual_merit(trial->data(), &at_trial) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(std::fabs(stepped[step] - at_trial) <=
                             1e-10 * std::fabs(at_trial) + 1e-14);
        }

        // And the merit at the original state is unchanged by having visited
        // the others, which is the same freezing property read backwards.
        real_t again = 0;
        SFEM_TEST_ASSERT(f->residual_merit(x->data(), &again) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(again == merit);

        // The inertia really is inside that residual, and not merely absent
        // without anyone noticing.  Detaching the scheme has to remove exactly
        // the separable term the scheme publishes -- which is the assertion
        // that would fail if the operator stopped forwarding to it.
        auto inertia = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(scheme->inertia_op()->gradient(x->data(), inertia->data()) ==
                         SFEM_SUCCESS);
        SFEM_TEST_ASSERT(has_nonzero(fixture.ndofs, inertia->data()));

        steppable->set_time_scheme(nullptr);
        set_material_parameter(fixture.op, fixture.mesh, "u_dt_shift", scheme->shift());
        auto history = sfem::create_host_buffer<real_t>(fixture.ndofs);
        std::copy(scheme->history(), scheme->history() + fixture.ndofs, history->data());
        fixture.op->set_field("previous", history, 0);

        auto without = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(f->gradient(x->data(), without->data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            const real_t expected = without->data()[i] + inertia->data()[i];
            SFEM_TEST_ASSERT(std::fabs(residual->data()[i] - expected) <=
                             sfem::test::tol(1e-10, 1e-6) * std::fabs(expected) + sfem::test::tol(1e-14, 5e-8));
        }
        return SFEM_TEST_SUCCESS;
    }

    /// `advance` is the other half of the step boundary, and the only part of
    /// the scheme the tests above do not reach: they stop at the residual.
    /// Newmark's reconstruction is checked here against the same two numbers
    /// the scheme publishes, so a sign or a factor that drifts is visible
    /// without a time loop and without a mesh on disk.
    int test_advance_reconstructs_the_state() {
        auto fixture = make_fixture();

        const real_t dt    = real_t(0.01);
        const real_t beta  = real_t(0.25);
        const real_t gamma = real_t(0.5);

        std::shared_ptr<sfem::NewmarkScheme> scheme;
        SFEM_TEST_ASSERT(make_scheme(fixture, beta, gamma, dt, scheme) == SFEM_TEST_SUCCESS);

        // What the scheme carried into the step, kept before `advance`
        // overwrites it.
        auto u_before = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto v_before = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto a_before = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto history  = sfem::create_host_buffer<real_t>(fixture.ndofs);
        std::copy(scheme->state()->data(), scheme->state()->data() + fixture.ndofs, u_before->data());
        std::copy(scheme->velocity()->data(), scheme->velocity()->data() + fixture.ndofs, v_before->data());
        std::copy(scheme->acceleration()->data(),
                  scheme->acceleration()->data() + fixture.ndofs,
                  a_before->data());
        std::copy(scheme->history(), scheme->history() + fixture.ndofs, history->data());

        const real_t shift   = scheme->shift();
        const real_t alpha_a = scheme->weight("alpha_a");
        SFEM_TEST_ASSERT(std::fabs(shift - gamma / (beta * dt)) <= 1e-12 * shift);
        SFEM_TEST_ASSERT(std::fabs(alpha_a - 1 / (beta * dt * dt)) <= 1e-12 * alpha_a);
        SFEM_TEST_ASSERT(scheme->weight("dt") == dt);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed_state(fixture.ndofs, 5, x->data());
        scheme->advance(x->data());

        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            // The predictor, rebuilt here from what went in.
            const real_t u_hat = u_before->data()[i] + dt * v_before->data()[i] +
                                 dt * dt * (real_t(0.5) - beta) * a_before->data()[i];
            const real_t a = alpha_a * (x->data()[i] - u_hat);
            const real_t v = shift * x->data()[i] + history->data()[i];

            SFEM_TEST_ASSERT(scheme->state()->data()[i] == x->data()[i]);
            SFEM_TEST_ASSERT(std::fabs(scheme->velocity()->data()[i] - v) <= sfem::test::tol(1e-10, 1e-6) * std::fabs(v) + sfem::test::tol(1e-14, 1e-8));
            SFEM_TEST_ASSERT(std::fabs(scheme->acceleration()->data()[i] - a) <=
                             sfem::test::tol(1e-10, 8e-6) * std::fabs(a) + sfem::test::tol(1e-14, 1e-6));
        }

        // And the history it publishes really is the bracket of Newmark's
        // velocity update, not the previous displacement.
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            const real_t u_hat = u_before->data()[i] + dt * v_before->data()[i] +
                                 dt * dt * (real_t(0.5) - beta) * a_before->data()[i];
            const real_t expected =
                    v_before->data()[i] + dt * (1 - gamma) * a_before->data()[i] - shift * u_hat;
            SFEM_TEST_ASSERT(std::fabs(history->data()[i] - expected) <=
                             sfem::test::tol(1e-10, 1e-6) * std::fabs(expected) + sfem::test::tol(1e-14, 5e-8));
        }
        return SFEM_TEST_SUCCESS;
    }

    /// The claim the whole arrangement exists to buy, stated across schemes of
    /// two different families rather than two parameterisations of one.
    ///
    /// `BackwardEulerScheme` is first order and publishes no separable term;
    /// `NewmarkScheme` is second order and publishes an inertia.  The material
    /// is the same object in both cases, compiled once, and neither scheme is
    /// named anywhere in its form.
    int test_a_first_order_scheme_runs_the_same_material() {
        auto fixture = make_fixture();
        SFEM_TEST_ASSERT(fixture.op->initialize() == SFEM_SUCCESS);

        auto steppable = std::dynamic_pointer_cast<sfem::TimeSteppable>(fixture.op);
        SFEM_TEST_ASSERT(steppable != nullptr);

        const real_t dt     = real_t(0.01);
        auto         scheme = std::make_shared<sfem::BackwardEulerScheme>(fixture.space);
        SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);
        seed_state(fixture.ndofs, 0, scheme->state()->data());
        scheme->begin_step(0, dt);

        // Backward Euler is `shift = 1/dt`, `z = -u_n/dt`, and nothing else.
        SFEM_TEST_ASSERT(std::fabs(scheme->shift() - 1 / dt) <= 1e-12 / dt);
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            const real_t expected = -scheme->state()->data()[i] / dt;
            SFEM_TEST_ASSERT(std::fabs(scheme->history()[i] - expected) <=
                             sfem::test::tol(1e-12, 1e-6) * std::fabs(expected) + sfem::test::tol(1e-15, 1e-8));
        }
        // No separable term, so nothing is added to the material's residual.
        SFEM_TEST_ASSERT(scheme->inertia_op() == nullptr);

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        seed_state(fixture.ndofs, 3, x->data());

        // The same equality the Newmark cases assert: held equals the long-hand
        // assembly.  With no separable term the two are bit for bit.
        auto held = sfem::create_host_buffer<real_t>(fixture.ndofs);
        steppable->set_time_scheme(scheme);
        SFEM_TEST_ASSERT(fixture.op->gradient(x->data(), held->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(has_nonzero(fixture.ndofs, held->data()));

        auto history = sfem::create_host_buffer<real_t>(fixture.ndofs);
        std::copy(scheme->history(), scheme->history() + fixture.ndofs, history->data());
        steppable->set_time_scheme(nullptr);
        set_material_parameter(fixture.op, fixture.mesh, "u_dt_shift", scheme->shift());
        fixture.op->set_field("previous", history, 0);

        auto pushed = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(fixture.op->gradient(x->data(), pushed->data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            SFEM_TEST_ASSERT(held->data()[i] == pushed->data()[i]);
        }

        // And it carries the step: `advance` is the whole of its memory.
        scheme->advance(x->data());
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            SFEM_TEST_ASSERT(scheme->state()->data()[i] == x->data()[i]);
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

/// BDF2 reproduces the algebra `hyperelasticity_bdf2` folded into its own step
/// loop as literal constants.
///
/// The driver predicted with `4/3 u_n - 1/3 u_nm1 + 8/9 dt v_n - 2/9 dt v_nm1`,
/// set the inertia's alpha to `9/(4 dt^2)`, and reconstructed the velocity as
/// `(3u - 4u_n + u_nm1)/(2dt)`, with a backward-Euler first step because BDF2
/// is not self-starting.  Every one of those is checked here against a value
/// written out by hand, because the point of moving them into a scheme is that
/// the driver stops restating them -- and a move is only safe if what arrives
/// is the same arithmetic.
int test_bdf2_matches_the_hand_written_algebra() {
    auto         fixture = make_fixture();
    const real_t dt      = real_t(0.05);

    auto scheme = std::make_shared<sfem::BDF2Scheme>(fixture.space);
    scheme->set_density(real_t(2));
    SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);

    auto u0 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    auto v0 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    seed_state(fixture.ndofs, 0, u0->data());
    seed_state(fixture.ndofs, 1, v0->data());
    std::copy(u0->data(), u0->data() + fixture.ndofs, scheme->state()->data());
    std::copy(v0->data(), v0->data() + fixture.ndofs, scheme->velocity()->data());

    // Step one is backward Euler: v = (u - u_n)/dt, a = (v - v_n)/dt.
    scheme->begin_step(dt, dt);
    SFEM_TEST_ASSERT(std::abs(scheme->shift() - 1 / dt) <= 1e-12);
    SFEM_TEST_ASSERT(std::abs(scheme->weight("alpha_a") - 1 / (dt * dt)) <= 1e-12);
    SFEM_TEST_ASSERT(scheme->weight("order") == real_t(1));
    for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
        SFEM_TEST_ASSERT(std::abs(scheme->history()[i] - (-u0->data()[i] / dt)) <= sfem::test::tol(1e-12, 1e-8));
    }

    auto x1 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    seed_state(fixture.ndofs, 3, x1->data());

    auto v1 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    auto a1 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    scheme->reconstruct(x1->data(), v1->data(), a1->data());
    for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
        const real_t v_be = (x1->data()[i] - u0->data()[i]) / dt;
        const real_t u_hat = u0->data()[i] + dt * v0->data()[i];
        SFEM_TEST_ASSERT(std::abs(v1->data()[i] - v_be) <= sfem::test::tol(1e-12, 2e-8));
        SFEM_TEST_ASSERT(std::abs(a1->data()[i] - (x1->data()[i] - u_hat) / (dt * dt)) <= sfem::test::tol(1e-12, 3e-7));
    }

    scheme->advance(x1->data());

    // Step two, and every step after it, is BDF2 proper.
    scheme->begin_step(2 * dt, dt);
    SFEM_TEST_ASSERT(std::abs(scheme->shift() - real_t(1.5) / dt) <= 1e-12);
    SFEM_TEST_ASSERT(std::abs(scheme->weight("alpha_a") - real_t(2.25) / (dt * dt)) <= sfem::test::tol(1e-12, 4e-4));
    SFEM_TEST_ASSERT(scheme->weight("order") == real_t(2));

    auto x2 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    seed_state(fixture.ndofs, 4, x2->data());

    auto v2 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    auto a2 = sfem::create_host_buffer<real_t>(fixture.ndofs);
    scheme->reconstruct(x2->data(), v2->data(), a2->data());
    for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
        // The driver's `bdf2_predictor` and `update_velocity_bdf2`, written out.
        const real_t u_n = x1->data()[i], u_nm1 = u0->data()[i];
        const real_t v_n = v1->data()[i], v_nm1 = v0->data()[i];
        const real_t u_hat = real_t(4.0 / 3.0) * u_n - real_t(1.0 / 3.0) * u_nm1 +
                             real_t(8.0 / 9.0) * dt * v_n - real_t(2.0 / 9.0) * dt * v_nm1;
        const real_t v_bdf2 = (3 * x2->data()[i] - 4 * u_n + u_nm1) / (2 * dt);
        const real_t a_bdf2 = real_t(2.25) / (dt * dt) * (x2->data()[i] - u_hat);

        SFEM_TEST_ASSERT(std::abs(scheme->history()[i] - (-2 * u_n + real_t(0.5) * u_nm1) / dt) <= sfem::test::tol(1e-12, 2e-8));
        SFEM_TEST_ASSERT(std::abs(v2->data()[i] - v_bdf2) <= sfem::test::tol(1e-12, 2e-8));
        SFEM_TEST_ASSERT(std::abs(a2->data()[i] - a_bdf2) <= sfem::test::tol(1e-12, 3e-6));
    }

    return SFEM_TEST_SUCCESS;
}

/// A step of another length: the variable-step BDF2, w = dt / dt_n the ratio to the last step,
/// against its coefficients written out, and still of second order when every step alternates
/// between two lengths, twice and half the last.
int test_bdf2_takes_steps_of_varying_length() {
    auto         fixture = make_fixture();
    const real_t dt      = real_t(0.05);

    auto scheme = std::make_shared<sfem::BDF2Scheme>(fixture.space);
    scheme->set_density(real_t(2));
    SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);

    const ptrdiff_t n  = fixture.ndofs;
    auto            u0 = sfem::create_host_buffer<real_t>(n);
    auto            v0 = sfem::create_host_buffer<real_t>(n);
    seed_state(n, 0, u0->data());
    seed_state(n, 1, v0->data());
    std::copy(u0->data(), u0->data() + n, scheme->state()->data());
    std::copy(v0->data(), v0->data() + n, scheme->velocity()->data());

    auto x1 = sfem::create_host_buffer<real_t>(n);
    seed_state(n, 3, x1->data());
    scheme->begin_step(dt, dt);
    auto v1 = sfem::create_host_buffer<real_t>(n);
    auto a1 = sfem::create_host_buffer<real_t>(n);
    scheme->reconstruct(x1->data(), v1->data(), a1->data());
    scheme->advance(x1->data());

    // The second step half as long as the first.
    const real_t h = dt / 2, w = h / dt;
    const real_t c0 = (1 + 2 * w) / ((1 + w) * h), c1 = -(1 + w) / h, c2 = w * w / ((1 + w) * h);
    scheme->begin_step(dt + h, h);
    SFEM_TEST_ASSERT(std::abs(scheme->shift() - c0) <= 1e-12 * c0);
    SFEM_TEST_ASSERT(std::abs(scheme->weight("alpha_a") - c0 * c0) <= 1e-12 * c0 * c0);

    auto x2 = sfem::create_host_buffer<real_t>(n);
    seed_state(n, 4, x2->data());
    auto v2 = sfem::create_host_buffer<real_t>(n);
    auto a2 = sfem::create_host_buffer<real_t>(n);
    scheme->reconstruct(x2->data(), v2->data(), a2->data());
    for (ptrdiff_t i = 0; i < n; ++i) {
        const real_t u_n = x1->data()[i], u_nm1 = u0->data()[i];
        const real_t v_n = v1->data()[i], v_nm1 = v0->data()[i];
        const real_t v   = c0 * x2->data()[i] + c1 * u_n + c2 * u_nm1;
        const real_t a   = c0 * v + c1 * v_n + c2 * v_nm1;
        SFEM_TEST_ASSERT(std::abs(v2->data()[i] - v) <= sfem::test::tol(1e-10, 3e-8) * (1 + std::abs(v)));
        SFEM_TEST_ASSERT(std::abs(a2->data()[i] - a) <= sfem::test::tol(1e-10, 2e-6) * (1 + std::abs(a)));
    }

    // Newton starts the step at the last velocity: u_n + dt v_n, the step's length dt.
    auto start = sfem::create_host_buffer<real_t>(n);
    scheme->start(start->data());
    for (ptrdiff_t i = 0; i < n; ++i) {
        SFEM_TEST_ASSERT(std::abs(start->data()[i] - (x1->data()[i] + h * v1->data()[i])) <= sfem::test::tol(1e-14, 2e-9) * (1 + std::abs(start->data()[i])));
    }

    // u' = -u to t = 1 in steps alternating between 2/3 and 4/3 of H = 1 / (2 n_pairs).
    auto error_at_one = [&](const int n_pairs) -> real_t {
        auto s = std::make_shared<sfem::BDF2Scheme>(fixture.space);
        s->set_density(real_t(1));
        if (s->initialize() != SFEM_SUCCESS) return real_t(-1);
        std::fill(s->state()->data(), s->state()->data() + n, real_t(1));
        auto         x = sfem::create_host_buffer<real_t>(n);
        const real_t H = real_t(1) / (2 * n_pairs);
        real_t       t = 0;
        for (int k = 0; k < 2 * n_pairs; ++k) {
            const real_t step = (k % 2 ? real_t(4) : real_t(2)) / 3 * H;
            t += step;
            s->begin_step(t, step);
            for (ptrdiff_t i = 0; i < n; ++i) x->data()[i] = -s->history()[i] / (s->shift() + 1);
            s->advance(x->data());
        }
        return std::abs(x->data()[0] - std::exp(-t));
    };
    const real_t coarse = error_at_one(40), fine = error_at_one(80);
    const real_t rate   = std::log2(coarse / fine);
    printf("  alternating steps: error %g, %g; rate %g\n", (double)coarse, (double)fine, (double)rate);
    SFEM_TEST_ASSERT(coarse > 0 && fine > 0);
    SFEM_TEST_ASSERT(std::abs(rate - 2) < real_t(0.15));
    return SFEM_TEST_SUCCESS;
}

/// The two schemes are of different order, and the published interface is
/// enough to show it.
///
/// `shift` and `history` are all a material is given, so integrating a problem
/// with them is exactly what a kernel does.  On `u' = -u` the discrete equation
/// `shift*u + z = -u` closes in one line, and the error at t=1 under halving dt
/// has to fall by 2 for backward Euler and by 4 for BDF2.  That is the claim
/// that makes having two schemes worth anything: they are not two spellings of
/// the same method.
int test_the_schemes_have_the_order_they_claim() {
    auto fixture = make_fixture();

    auto error_at_one = [&](const bool second_order, const int n_steps) -> real_t {
        const real_t dt = real_t(1) / n_steps;

        std::shared_ptr<sfem::TimeScheme> scheme;
        std::shared_ptr<sfem::Buffer<real_t>> state;
        if (second_order) {
            auto s = std::make_shared<sfem::BDF2Scheme>(fixture.space);
            s->set_density(real_t(1));
            if (s->initialize() != SFEM_SUCCESS) return real_t(-1);
            state  = s->state();
            scheme = s;
        } else {
            auto s = std::make_shared<sfem::BackwardEulerScheme>(fixture.space);
            if (s->initialize() != SFEM_SUCCESS) return real_t(-1);
            state  = s->state();
            scheme = s;
        }

        std::fill(state->data(), state->data() + fixture.ndofs, real_t(1));

        auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
        for (int step = 1; step <= n_steps; ++step) {
            scheme->begin_step(step * dt, dt);
            // u' = -u  =>  shift*u + z = -u  =>  u = -z/(shift + 1).
            const real_t s = scheme->shift();
            for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
                x->data()[i] = -scheme->history()[i] / (s + 1);
            }
            scheme->advance(x->data());
        }
        return std::abs(x->data()[0] - std::exp(real_t(-1)));
    };

    for (int second = 0; second < 2; ++second) {
        const real_t coarse = error_at_one(second != 0, 40);
        const real_t fine   = error_at_one(second != 0, 80);
        SFEM_TEST_ASSERT(coarse > 0 && fine > 0);
        const real_t rate   = std::log2(coarse / fine);
        const real_t want   = second ? real_t(2) : real_t(1);
        SFEM_TEST_ASSERT(std::abs(rate - want) < real_t(0.15));
    }

    return SFEM_TEST_SUCCESS;
}

/// Whatever a driver exports has to be what the scheme is solving with.
///
/// This is the property `hyperelasticity_bdf2` broke: it wrote
/// `(v - v_n)/dt` as "acceleration" while the inertia in its own residual used
/// `9/(4 dt^2) * (u - u_hat)`.  Nothing fed the field back, so the trajectory
/// was right and the output was a different quantity from the one being solved.
///
/// Both halves are checked against the thing itself rather than against a
/// restatement of the method:
///
///   - the velocity must equal `shift * x + history`, which is what the
///     material's kernels read, element for element;
///   - the acceleration must be the one `inertia_op` assembles.  That is
///     checked by assembling it: the inertia's gradient is `M * a`, and its
///     Hessian action on `a / alpha` is `alpha * M * (a / alpha)`, the same
///     vector.  If the reported acceleration were a different discretisation
///     the two would part company.
///
/// Run over every scheme, so a scheme added later is covered by construction.
int test_the_diagnostic_matches_the_scheme() {
    auto         fixture = make_fixture();
    const real_t dt      = real_t(0.05);

    std::vector<std::shared_ptr<sfem::TimeScheme>> schemes;
    {
        auto newmark = std::make_shared<sfem::NewmarkScheme>(fixture.space);
        newmark->set_density(real_t(2));
        SFEM_TEST_ASSERT(newmark->initialize() == SFEM_SUCCESS);
        seed_state(fixture.ndofs, 0, newmark->state()->data());
        seed_state(fixture.ndofs, 1, newmark->velocity()->data());
        seed_state(fixture.ndofs, 2, newmark->acceleration()->data());
        schemes.push_back(newmark);

        auto bdf2 = std::make_shared<sfem::BDF2Scheme>(fixture.space);
        bdf2->set_density(real_t(2));
        SFEM_TEST_ASSERT(bdf2->initialize() == SFEM_SUCCESS);
        seed_state(fixture.ndofs, 0, bdf2->state()->data());
        seed_state(fixture.ndofs, 1, bdf2->velocity()->data());
        schemes.push_back(bdf2);

        auto be = std::make_shared<sfem::BackwardEulerScheme>(fixture.space);
        SFEM_TEST_ASSERT(be->initialize() == SFEM_SUCCESS);
        seed_state(fixture.ndofs, 0, be->state()->data());
        schemes.push_back(be);
    }

    auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
    seed_state(fixture.ndofs, 5, x->data());

    for (const auto &scheme : schemes) {
        scheme->begin_step(dt, dt);

        auto v = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto a = sfem::create_host_buffer<real_t>(fixture.ndofs);
        scheme->reconstruct(x->data(), v->data(), scheme->has_acceleration() ? a->data() : nullptr);

        // The velocity is the derivative the kernels read.
        const real_t shift = scheme->shift();
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            const real_t want = shift * x->data()[i] + scheme->history()[i];
            SFEM_TEST_ASSERT(std::abs(v->data()[i] - want) <= sfem::test::tol(1e-14, 2e-8) * (1 + std::abs(want)));
        }

        // A scheme with no second derivative must say so rather than invent one.
        SFEM_TEST_ASSERT(scheme->has_acceleration() == (scheme->inertia_op() != nullptr));
        if (!scheme->has_acceleration()) continue;

        // The acceleration is the one the inertia assembles.
        auto inertia = scheme->inertia_op();
        auto from_gradient = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(inertia->gradient(x->data(), from_gradient->data()) == SFEM_SUCCESS);

        const real_t alpha = scheme->weight("alpha_a");
        SFEM_TEST_ASSERT(alpha != real_t(0));
        auto scaled = sfem::create_host_buffer<real_t>(fixture.ndofs);
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            scaled->data()[i] = a->data()[i] / alpha;
        }

        auto from_apply = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(inertia->apply(nullptr, scaled->data(), from_apply->data()) == SFEM_SUCCESS);

        real_t scale = 0;
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) scale = std::max(scale, std::abs(from_gradient->data()[i]));
        SFEM_TEST_ASSERT(scale > 0);
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            SFEM_TEST_ASSERT(std::abs(from_gradient->data()[i] - from_apply->data()[i]) <= sfem::test::tol(1e-12, 4e-7) * scale);
        }
    }

    return SFEM_TEST_SUCCESS;
}

/// A scheme's term is a *potential* when the system has an energy, and it has
/// to be the potential of the very residual the scheme contributes.
///
/// The two merits in this library are not interchangeable.  An energy system
/// reduces element-wise and `Function::value` sums each operator's potential;
/// a residual system reduces node-wise and `Function::value` is
/// `0.5*||gradient||^2`, which already contains every operator's contribution
/// and to which a potential must never be added.  A scheme's separable term
/// therefore has to behave correctly under *both*: it must declare
/// ELEMENT_WISE so an energy system can add it, and its potential must
/// differentiate to the gradient it contributes, or the two merits describe
/// different problems and a line search on the energy walks away from the
/// residual's root.
///
/// Checked as a derivative rather than against a formula: the directional
/// derivative of the potential must equal the gradient contracted with the
/// same direction.
int test_the_schemes_potential_differentiates_to_its_residual() {
    auto         fixture = make_fixture();
    const real_t dt      = real_t(0.05);

    auto newmark = std::make_shared<sfem::NewmarkScheme>(fixture.space);
    newmark->set_density(real_t(2));
    SFEM_TEST_ASSERT(newmark->initialize() == SFEM_SUCCESS);
    seed_state(fixture.ndofs, 0, newmark->state()->data());
    seed_state(fixture.ndofs, 1, newmark->velocity()->data());
    seed_state(fixture.ndofs, 2, newmark->acceleration()->data());

    auto bdf2 = std::make_shared<sfem::BDF2Scheme>(fixture.space);
    bdf2->set_density(real_t(2));
    SFEM_TEST_ASSERT(bdf2->initialize() == SFEM_SUCCESS);
    seed_state(fixture.ndofs, 0, bdf2->state()->data());
    seed_state(fixture.ndofs, 1, bdf2->velocity()->data());

    std::vector<std::shared_ptr<sfem::TimeScheme>> schemes{newmark, bdf2};

    auto x = sfem::create_host_buffer<real_t>(fixture.ndofs);
    auto d = sfem::create_host_buffer<real_t>(fixture.ndofs);
    seed_state(fixture.ndofs, 5, x->data());
    seed_state(fixture.ndofs, 6, d->data());

    for (const auto &scheme : schemes) {
        scheme->begin_step(dt, dt);
        auto inertia = scheme->inertia_op();
        SFEM_TEST_ASSERT(inertia != nullptr);

        // It must be addable to an energy, which is what ELEMENT_WISE means.
        // NODE_WISE here would silently promote every Function holding this
        // scheme to the residual merit.
        SFEM_TEST_ASSERT(inertia->energy_or_potential_based());

        auto g = sfem::create_host_buffer<real_t>(fixture.ndofs);
        SFEM_TEST_ASSERT(inertia->gradient(x->data(), g->data()) == SFEM_SUCCESS);

        real_t slope = 0;
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) slope += g->data()[i] * d->data()[i];

        // The potential is quadratic, so a central difference is exact up to
        // round-off and no step-size study is needed.
        const real_t eps = sfem::by_precision<real_t>(1e-4, 0.5);
        auto         xp  = sfem::create_host_buffer<real_t>(fixture.ndofs);
        auto         xm  = sfem::create_host_buffer<real_t>(fixture.ndofs);
        for (ptrdiff_t i = 0; i < fixture.ndofs; ++i) {
            xp->data()[i] = x->data()[i] + eps * d->data()[i];
            xm->data()[i] = x->data()[i] - eps * d->data()[i];
        }

        real_t vp = 0, vm = 0;
        SFEM_TEST_ASSERT(inertia->value(xp->data(), &vp) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(inertia->value(xm->data(), &vm) == SFEM_SUCCESS);

        const real_t fd = (vp - vm) / (2 * eps);
        SFEM_TEST_ASSERT(std::abs(slope) > 0);
        SFEM_TEST_ASSERT(std::abs(fd - slope) <= sfem::test::tol(1e-8, 5e-6) * std::abs(slope));

        // And the line search's entry point has to agree with the scalar one:
        // `value_steps` is what an energy system evaluates at each trial step.
        real_t direct = 0, stepped = 0;
        SFEM_TEST_ASSERT(inertia->value(xp->data(), &direct) == SFEM_SUCCESS);
        const real_t step = eps;
        SFEM_TEST_ASSERT(inertia->value_steps(x->data(), d->data(), 1, &step, &stepped) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(std::abs(direct - stepped) <= sfem::test::tol(1e-12, 5e-9) * (1 + std::abs(direct)));
    }

    return SFEM_TEST_SUCCESS;
}

/// An energy material carries the scheme's potential, not just its residual.
///
/// `hyperelasticity_bdf2` adds the elastic energy and the inertia to the
/// `Function` as two operators, and that works only because the driver
/// remembers to.  A material that holds the scheme contributes the term
/// itself, and for an energy system the term is a *potential*: it has to
/// appear in `value` and in `value_steps`, or the merit a line search
/// minimises is not the functional whose stationary point the Newton step is
/// looking for.
///
/// Checked three ways against the same operator with no scheme attached: the
/// energy grows by exactly the inertia's potential, the residual grows by
/// exactly its gradient, and the two stay each other's derivative.
int test_an_energy_material_carries_the_schemes_potential() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2);
    auto space = sfem::FunctionSpace::create(mesh, 3);
    auto op    = sfem::OpFactory::create(space, "GeneratedNeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(op != nullptr);
    for (const auto &block : mesh->blocks()) {
        op->set_value_in_block(block->name(), "mu", real_t(3));
        op->set_value_in_block(block->name(), "lmbda", real_t(1));
    }

    const ptrdiff_t ndofs = space->n_dofs();
    const real_t    dt    = real_t(0.05);

    auto steppable = std::dynamic_pointer_cast<sfem::TimeSteppable>(op);
    SFEM_TEST_ASSERT(steppable != nullptr);

    auto scheme = std::make_shared<sfem::NewmarkScheme>(space);
    scheme->set_density(real_t(2));
    SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);
    seed_state(ndofs, 0, scheme->state()->data());
    seed_state(ndofs, 1, scheme->velocity()->data());
    seed_state(ndofs, 2, scheme->acceleration()->data());
    scheme->begin_step(dt, dt);

    auto x = sfem::create_host_buffer<real_t>(ndofs);
    auto d = sfem::create_host_buffer<real_t>(ndofs);
    seed_state(ndofs, 5, x->data());
    seed_state(ndofs, 6, d->data());

    // Without the scheme: the material alone.
    real_t bare_value = 0;
    auto   bare_grad  = sfem::create_host_buffer<real_t>(ndofs);
    SFEM_TEST_ASSERT(op->value(x->data(), &bare_value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op->gradient(x->data(), bare_grad->data()) == SFEM_SUCCESS);

    // The term on its own.
    auto   inertia    = scheme->inertia_op();
    real_t term_value = 0;
    auto   term_grad  = sfem::create_host_buffer<real_t>(ndofs);
    SFEM_TEST_ASSERT(inertia->value(x->data(), &term_value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(inertia->gradient(x->data(), term_grad->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(term_value != real_t(0));

    // With the scheme held: both halves must have arrived.
    steppable->set_time_scheme(scheme);

    real_t held_value = 0;
    auto   held_grad  = sfem::create_host_buffer<real_t>(ndofs);
    SFEM_TEST_ASSERT(op->value(x->data(), &held_value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op->gradient(x->data(), held_grad->data()) == SFEM_SUCCESS);

    SFEM_TEST_ASSERT(std::abs(held_value - (bare_value + term_value)) <=
                     real_t(1e-12) * (1 + std::abs(held_value)));
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        const real_t want = bare_grad->data()[i] + term_grad->data()[i];
        SFEM_TEST_ASSERT(std::abs(held_grad->data()[i] - want) <= sfem::test::tol(1e-12, 2e-7) * (1 + std::abs(want)));
    }

    // `value` is `value_steps` at one step of length zero, and a line search
    // uses the latter, so the potential has to be in both.
    real_t       stepped = 0;
    const real_t step    = real_t(1e-3);
    SFEM_TEST_ASSERT(op->value_steps(x->data(), d->data(), 1, &step, &stepped) == SFEM_SUCCESS);

    auto xs = sfem::create_host_buffer<real_t>(ndofs);
    for (ptrdiff_t i = 0; i < ndofs; ++i) xs->data()[i] = x->data()[i] + step * d->data()[i];
    real_t direct = 0;
    SFEM_TEST_ASSERT(op->value(xs->data(), &direct) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(std::abs(direct - stepped) <= sfem::test::tol(1e-10, 1e-7) * (1 + std::abs(direct)));

    // And the merit is still the potential of the residual the Newton step uses.
    real_t slope = 0;
    for (ptrdiff_t i = 0; i < ndofs; ++i) slope += held_grad->data()[i] * d->data()[i];

    const real_t eps = sfem::by_precision<real_t>(1e-6, 1e-2);
    real_t       vp = 0, vm = 0;
    auto         xp = sfem::create_host_buffer<real_t>(ndofs);
    auto         xm = sfem::create_host_buffer<real_t>(ndofs);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        xp->data()[i] = x->data()[i] + eps * d->data()[i];
        xm->data()[i] = x->data()[i] - eps * d->data()[i];
    }
    SFEM_TEST_ASSERT(op->value(xp->data(), &vp) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op->value(xm->data(), &vm) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(std::abs(slope) > 0);
    SFEM_TEST_ASSERT(std::abs((vp - vm) / (2 * eps) - slope) <= sfem::test::tol(1e-5, 5e-4) * std::abs(slope));

    steppable->set_time_scheme(nullptr);
    return SFEM_TEST_SUCCESS;
}

/// Holding the scheme and adding its term as a second operator are the same
/// problem, which is why a driver should do only the first.
///
/// `hyperelasticity_bdf2` used to build the inertia and call
/// `f->add_operator(scheme->inertia_op())` beside the material, because the
/// energy wrapper had no way to hold a scheme.  Now it has, and the hand-added
/// operator is a second path to the same term -- the kind that drifts.  This
/// pins the two together so removing the hand-added one is a refactor rather
/// than a hope: a `Function` holding the material alone must assemble exactly
/// what a `Function` holding the material and the inertia does, in the energy
/// as well as in the residual and the tangent action.
int test_holding_the_scheme_equals_adding_its_operator() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2);
    auto space = sfem::FunctionSpace::create(mesh, 3);

    const ptrdiff_t ndofs = space->n_dofs();
    const real_t    dt    = real_t(0.05);

    auto make_material = [&]() {
        auto op = sfem::OpFactory::create(space, "GeneratedNeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
        for (const auto &block : mesh->blocks()) {
            op->set_value_in_block(block->name(), "mu", real_t(3));
            op->set_value_in_block(block->name(), "lmbda", real_t(1));
        }
        return op;
    };

    auto make_scheme = [&]() -> std::shared_ptr<sfem::BDF2Scheme> {
        auto scheme = std::make_shared<sfem::BDF2Scheme>(space);
        scheme->set_density(real_t(2));
        if (scheme->initialize() != SFEM_SUCCESS) return nullptr;
        seed_state(ndofs, 0, scheme->state()->data());
        seed_state(ndofs, 1, scheme->velocity()->data());
        scheme->begin_step(dt, dt);
        return scheme;
    };

    // One Function holds the scheme through the material.
    auto held_scheme = make_scheme();
    SFEM_TEST_ASSERT(held_scheme != nullptr);
    auto held_op     = make_material();
    std::dynamic_pointer_cast<sfem::TimeSteppable>(held_op)->set_time_scheme(held_scheme);
    auto held = sfem::Function::create(space);
    held->add_operator(held_op);

    // The other adds the term itself, the way the driver used to.
    auto pushed_scheme = make_scheme();
    SFEM_TEST_ASSERT(pushed_scheme != nullptr);
    auto pushed        = sfem::Function::create(space);
    pushed->add_operator(make_material());
    pushed->add_operator(pushed_scheme->inertia_op());

    auto x = sfem::create_host_buffer<real_t>(ndofs);
    auto d = sfem::create_host_buffer<real_t>(ndofs);
    seed_state(ndofs, 5, x->data());
    seed_state(ndofs, 6, d->data());

    real_t held_value = 0, pushed_value = 0;
    SFEM_TEST_ASSERT(held->energy_merit(x->data(), &held_value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(pushed->energy_merit(x->data(), &pushed_value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(pushed_value != real_t(0));
    SFEM_TEST_ASSERT(std::abs(held_value - pushed_value) <= real_t(1e-12) * (1 + std::abs(pushed_value)));

    auto held_grad   = sfem::create_host_buffer<real_t>(ndofs);
    auto pushed_grad = sfem::create_host_buffer<real_t>(ndofs);
    SFEM_TEST_ASSERT(held->gradient(x->data(), held_grad->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(pushed->gradient(x->data(), pushed_grad->data()) == SFEM_SUCCESS);

    auto held_apply   = sfem::create_host_buffer<real_t>(ndofs);
    auto pushed_apply = sfem::create_host_buffer<real_t>(ndofs);
    SFEM_TEST_ASSERT(held->apply(x->data(), d->data(), held_apply->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(pushed->apply(x->data(), d->data(), pushed_apply->data()) == SFEM_SUCCESS);

    real_t scale = 0;
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        scale = std::max(scale, std::abs(pushed_grad->data()[i]));
    }
    SFEM_TEST_ASSERT(scale > 0);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        SFEM_TEST_ASSERT(std::abs(held_grad->data()[i] - pushed_grad->data()[i]) <= sfem::test::tol(1e-12, 4e-7) * scale);
        SFEM_TEST_ASSERT(std::abs(held_apply->data()[i] - pushed_apply->data()[i]) <= sfem::test::tol(1e-10, 7e-8) * (1 + std::abs(pushed_apply->data()[i])));
    }

    // The assembled tangent too.  The material forwards every matrix format to
    // the term, and a format that skipped it would build a tangent that does
    // not match the residual beside it.
    {
        auto graph   = space->node_to_node_graph();
        const int bs = space->block_size();
        const ptrdiff_t nnz = graph->nnz();

        auto held_bsr   = sfem::create_host_buffer<real_t>(nnz * bs * bs);
        auto pushed_bsr = sfem::create_host_buffer<real_t>(nnz * bs * bs);
        SFEM_TEST_ASSERT(held->hessian_bsr(x->data(),
                                           graph->rowptr()->data(),
                                           graph->colidx()->data(),
                                           held_bsr->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(pushed->hessian_bsr(x->data(),
                                             graph->rowptr()->data(),
                                             graph->colidx()->data(),
                                             pushed_bsr->data()) == SFEM_SUCCESS);

        real_t bsr_scale = 0;
        for (ptrdiff_t k = 0; k < nnz * bs * bs; ++k) {
            bsr_scale = std::max(bsr_scale, std::abs(pushed_bsr->data()[k]));
        }
        SFEM_TEST_ASSERT(bsr_scale > 0);
        for (ptrdiff_t k = 0; k < nnz * bs * bs; ++k) {
            SFEM_TEST_ASSERT(std::abs(held_bsr->data()[k] - pushed_bsr->data()[k]) <= sfem::test::tol(1e-12, 4e-7) * bsr_scale);
        }

        // The block-diagonal format goes through `linear_elasticity`, the energy
        // material that emits it -- `neohookean_ogden` declares only BSR, so
        // asking it for this format aborts whether or not a scheme is held.
        const int       packed  = bs * (bs + 1) / 2;
        const ptrdiff_t n_nodes = ndofs / bs;

        auto sym_scheme = make_scheme();
        SFEM_TEST_ASSERT(sym_scheme != nullptr);
        auto sym_held_op = sfem::OpFactory::create(space, "GeneratedLinearElasticity", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(sym_held_op != nullptr);
        std::dynamic_pointer_cast<sfem::TimeSteppable>(sym_held_op)->set_time_scheme(sym_scheme);
        auto sym_held = sfem::Function::create(space);
        sym_held->add_operator(sym_held_op);

        auto sym_pushed_scheme = make_scheme();
        SFEM_TEST_ASSERT(sym_pushed_scheme != nullptr);
        auto sym_pushed = sfem::Function::create(space);
        sym_pushed->add_operator(sfem::OpFactory::create(space, "GeneratedLinearElasticity", sfem::EXECUTION_SPACE_HOST));
        sym_pushed->add_operator(sym_pushed_scheme->inertia_op());

        auto held_sym   = sfem::create_host_buffer<real_t>(n_nodes * packed);
        auto pushed_sym = sfem::create_host_buffer<real_t>(n_nodes * packed);
        SFEM_TEST_ASSERT(sym_held->hessian_block_diag_sym(x->data(), held_sym->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(sym_pushed->hessian_block_diag_sym(x->data(), pushed_sym->data()) == SFEM_SUCCESS);

        real_t sym_scale = 0;
        for (ptrdiff_t k = 0; k < n_nodes * packed; ++k) {
            sym_scale = std::max(sym_scale, std::abs(pushed_sym->data()[k]));
        }
        SFEM_TEST_ASSERT(sym_scale > 0);
        for (ptrdiff_t k = 0; k < n_nodes * packed; ++k) {
            SFEM_TEST_ASSERT(std::abs(held_sym->data()[k] - pushed_sym->data()[k]) <= sfem::test::tol(1e-12, 4e-7) * sym_scale);
        }
    }

    // And at a trial step, which is where a line search reads the energy.
    const real_t step = real_t(1e-3);
    real_t       held_step = 0, pushed_step = 0;
    SFEM_TEST_ASSERT(held->energy_merit(x->data(), d->data(), 1, &step, &held_step) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(pushed->energy_merit(x->data(), d->data(), 1, &step, &pushed_step) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(std::abs(held_step - pushed_step) <= real_t(1e-12) * (1 + std::abs(pushed_step)));

    return SFEM_TEST_SUCCESS;
}

/// The residual-based material's assembled tangent carries the scheme's term as its action does.
/// It used to assemble only the material's part: with the inertia dominant (small dt) Newton on
/// the BSR tangent stalled in the line search, while the matrix-free one converged.
int test_a_residual_material_assembles_the_schemes_term() {
    // HEX8, and TET4, whose affine assembly read the determinant at every quadrature point from a
    // buffer staged at the first only.
    for (const bool tet4 : {false, true}) {
    Fixture fixture = make_fixture();
    if (tet4) {
        fixture.mesh  = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 2, 2, 2);
        fixture.space = sfem::FunctionSpace::create(fixture.mesh, 3);
        fixture.op    = sfem::OpFactory::create(fixture.space, "GeneratedMooneyRivlinKelvinVoigt", sfem::EXECUTION_SPACE_HOST);
        fixture.ndofs = fixture.space->n_dofs();
    }
    const ptrdiff_t ndofs = fixture.ndofs;

    auto scheme = std::make_shared<sfem::NewmarkScheme>(fixture.space);
    scheme->set_density(real_t(2));
    SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);
    seed_state(ndofs, 0, scheme->state()->data());
    seed_state(ndofs, 1, scheme->velocity()->data());
    std::dynamic_pointer_cast<sfem::TimeSteppable>(fixture.op)->set_time_scheme(scheme);
    SFEM_TEST_ASSERT(fixture.op->initialize() == SFEM_SUCCESS);
    scheme->begin_step(real_t(0), real_t(1e-3));

    auto x = sfem::create_host_buffer<real_t>(ndofs);
    auto d = sfem::create_host_buffer<real_t>(ndofs);
    seed_state(ndofs, 5, x->data());
    seed_state(ndofs, 6, d->data());

    auto graph = fixture.space->node_to_node_graph();
    const int       bs     = fixture.space->block_size();
    const count_t  *rowptr = graph->rowptr()->data();
    const idx_t    *colidx = graph->colidx()->data();
    auto            values = sfem::create_host_buffer<real_t>(graph->nnz() * bs * bs);
    SFEM_TEST_ASSERT(fixture.op->hessian_bsr(x->data(), rowptr, colidx, values->data()) == SFEM_SUCCESS);

    auto action = sfem::create_host_buffer<real_t>(ndofs);
    SFEM_TEST_ASSERT(fixture.op->apply(x->data(), d->data(), action->data()) == SFEM_SUCCESS);

    real_t worst = 0, scale = 0;
    for (ptrdiff_t i = 0; i < ndofs / bs; ++i) {
        for (int r = 0; r < bs; ++r) {
            real_t product = 0;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                for (int c = 0; c < bs; ++c) {
                    product += values->data()[(k * bs + r) * bs + c] * d->data()[colidx[k] * bs + c];
                }
            }
            worst = std::max(worst, std::abs(product - action->data()[i * bs + r]));
            scale = std::max(scale, std::abs(action->data()[i * bs + r]));
        }
    }
    printf("  %s: max |J d| %g, worst |K d - J d| %g\n", tet4 ? "TET4" : "HEX8", (double)scale, (double)worst);
    SFEM_TEST_ASSERT(scale > 0);
    SFEM_TEST_ASSERT(worst <= sfem::test::tol(1e-10, 3e-6) * scale);
    }
    return SFEM_TEST_SUCCESS;
}

namespace {

    /// A contact that never touches: no reaction, nothing to project.
    class NoContact final : public sfem::ContactStabilisedNewmarkScheme::Contact {
    public:
        explicit NoContact(const ptrdiff_t ndofs) : ndofs_(ndofs) {}
        void reaction(real_t *const out) const override { std::fill(out, out + ndofs_, real_t(0)); }
        void project_velocity(const real_t *const, real_t *const, const real_t) override {}

    private:
        ptrdiff_t ndofs_;
    };

    /// Every node's third displacement component kept above `floor`, with a given reaction.
    class FloorContact final : public sfem::ContactStabilisedNewmarkScheme::Contact {
    public:
        FloorContact(const std::vector<real_t> &reaction, const real_t floor) : reaction_(reaction), floor_(floor) {}
        void reaction(real_t *const out) const override { std::copy(reaction_.begin(), reaction_.end(), out); }
        void project_velocity(const real_t *const x, real_t *const v, const real_t dt) override {
            for (size_t i = 2; i < reaction_.size(); i += 3) {
                if (x[i] + dt * v[i] < floor_) v[i] = (floor_ - x[i]) / dt;
            }
        }

    private:
        std::vector<real_t> reaction_;
        real_t              floor_;
    };

}  // namespace

// Without contact the stabilised scheme is Newmark, bit for bit: within a step it is the Newmark
// it composes, and an advance with no reaction and nothing to project changes nothing.
int test_contact_stabilisation_without_contact_is_newmark() {
    const real_t dt      = real_t(0.05);
    auto         fixture = make_fixture();

    std::shared_ptr<sfem::NewmarkScheme> plain, inner;
    SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.25), real_t(0.5), dt, plain) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.25), real_t(0.5), dt, inner) == SFEM_TEST_SUCCESS);
    auto stabilised =
            std::make_shared<sfem::ContactStabilisedNewmarkScheme>(inner, std::make_shared<NoContact>(fixture.ndofs));

    const ptrdiff_t     n = fixture.ndofs;
    std::vector<real_t> x(n);
    for (int step = 0; step < 3; ++step) {
        plain->begin_step(step * dt, dt);
        stabilised->begin_step(step * dt, dt);
        SFEM_TEST_ASSERT(stabilised->shift() == plain->shift());
        SFEM_TEST_ASSERT(stabilised->weight("alpha_a") == plain->weight("alpha_a"));
        for (ptrdiff_t i = 0; i < n; ++i) {
            SFEM_TEST_ASSERT(stabilised->history()[i] == plain->history()[i]);
            SFEM_TEST_ASSERT(inner->predictor()->data()[i] == plain->predictor()->data()[i]);
        }

        seed_state(n, 10 + step, x.data());
        plain->advance(x.data());
        stabilised->advance(x.data());
        for (ptrdiff_t i = 0; i < n; ++i) {
            SFEM_TEST_ASSERT(inner->state()->data()[i] == plain->state()->data()[i]);
            SFEM_TEST_ASSERT(inner->velocity()->data()[i] == plain->velocity()->data()[i]);
            SFEM_TEST_ASSERT(inner->acceleration()->data()[i] == plain->acceleration()->data()[i]);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// With contact the step carries the material's acceleration, a - M^{-1} reaction, and a velocity
// whose next predicted position is admissible; Newton starts from u_n + dt v_n.
int test_contact_stabilisation_carries_the_material_acceleration() {
    const real_t dt      = real_t(0.05);
    auto         fixture = make_fixture();
    const ptrdiff_t n    = fixture.ndofs;

    std::shared_ptr<sfem::NewmarkScheme> plain, inner;
    SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.25), real_t(0.5), dt, plain) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(make_scheme(fixture, real_t(0.25), real_t(0.5), dt, inner) == SFEM_TEST_SUCCESS);

    std::vector<real_t> x(n), reaction(n);
    seed_state(n, 20, x.data());
    seed_state(n, 21, reaction.data());

    // Plain Newmark's answer, and a floor that half of its next positions are below.
    plain->advance(x.data());
    std::vector<real_t> ahead;
    for (ptrdiff_t i = 2; i < n; i += 3) ahead.push_back(x[i] + dt * plain->velocity()->data()[i]);
    std::nth_element(ahead.begin(), ahead.begin() + ahead.size() / 2, ahead.end());
    const real_t floor = ahead[ahead.size() / 2];

    auto stabilised = std::make_shared<sfem::ContactStabilisedNewmarkScheme>(inner, std::make_shared<FloorContact>(reaction, floor));
    stabilised->advance(x.data());

    const real_t *const m        = inner->mass()->data();
    const real_t *const a        = inner->acceleration()->data();
    const real_t *const v        = inner->velocity()->data();
    const real_t *const a_plain  = plain->acceleration()->data();
    const real_t *const v_plain  = plain->velocity()->data();
    int                 projected = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        const real_t want = a_plain[i] - reaction[i] / m[i];
        SFEM_TEST_ASSERT(std::abs(a[i] - want) <= real_t(1e-14) * (1 + std::abs(want)));
        if (i % 3 != 2 || x[i] + dt * v_plain[i] >= floor) {
            SFEM_TEST_ASSERT(v[i] == v_plain[i]);
        } else {
            SFEM_TEST_ASSERT(std::abs(x[i] + dt * v[i] - floor) <= sfem::test::tol(1e-14, 3e-10));
            projected++;
        }
    }
    SFEM_TEST_ASSERT(projected > 0);

    stabilised->begin_step(dt, dt);
    std::vector<real_t> start(n);
    stabilised->start(start.data());
    for (ptrdiff_t i = 0; i < n; ++i) {
        SFEM_TEST_ASSERT(std::abs(start[i] - (x[i] + dt * v[i])) <= sfem::test::tol(1e-15, 2e-9));
    }
    return SFEM_TEST_SUCCESS;
}

// The state a scheme writes into a checkpoint restores a scheme that takes the next step as the one
// it was written from, to the bit: the same shift, history and start, after a step of a new length.
// A damaged checkpoint (its file cut short) is refused.
template <class Make>
int state_round_trips(const char *const name, Make &&make) {
    auto            fixture = make_fixture();
    const ptrdiff_t n       = fixture.ndofs;
    const real_t    dt      = real_t(0.05);
    const auto      dir     = smesh::Path((std::filesystem::temp_directory_path() /
                                     ("sfem_ckpt_" + std::string(name) + "_" +
                                      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                                            .string());

    auto first = make(fixture);
    SFEM_TEST_ASSERT(first != nullptr);
    auto x     = sfem::create_host_buffer<real_t>(n);
    for (int k = 0; k < 3; ++k) {
        first->begin_step((k + 1) * dt, dt);
        seed_state(n, 3 + k, x->data());
        first->advance(x->data());
    }

    sfem::CheckpointOptions o;
    o.path  = dir;
    o.async = false;
    auto w  = sfem::Checkpoint::create(sfem::Communicator::self(), o, 3, 3 * dt);
    SFEM_TEST_ASSERT(w && first->write_state(*w) == SFEM_SUCCESS && w->write() == SFEM_SUCCESS && w->finish() == SFEM_SUCCESS);

    auto r      = sfem::Checkpoint::open(sfem::Communicator::self(), dir);
    auto second = make(fixture);
    SFEM_TEST_ASSERT(second != nullptr);
    SFEM_TEST_ASSERT(r && r->step() == 3 && r->t() == 3 * dt);
    SFEM_TEST_ASSERT(second->read_state(*r) == SFEM_SUCCESS);

    const real_t h = dt / 2;
    first->begin_step(3 * dt + h, h);
    second->begin_step(3 * dt + h, h);
    SFEM_TEST_ASSERT(first->shift() == second->shift());
    auto s1 = sfem::create_host_buffer<real_t>(n);
    auto s2 = sfem::create_host_buffer<real_t>(n);
    first->start(s1->data());
    second->start(s2->data());
    for (ptrdiff_t i = 0; i < n; ++i) {
        SFEM_TEST_ASSERT(first->history()[i] == second->history()[i]);
        SFEM_TEST_ASSERT(s1->data()[i] == s2->data()[i]);
    }

    // Cut short: the scheme's sections are past the end, or the file is no checkpoint.
    const smesh::Path file = r->file();
    r.reset();
    std::filesystem::resize_file(file.to_string(), std::filesystem::file_size(file.to_string()) / 2);
    auto cut   = sfem::Checkpoint::open(sfem::Communicator::self(), file);
    auto third = make(fixture);
    SFEM_TEST_ASSERT(!cut || third->read_state(*cut) != SFEM_SUCCESS);
    cut.reset();
    std::filesystem::remove_all(dir.to_string());
    return SFEM_TEST_SUCCESS;
}

int test_scheme_state_round_trips_through_a_checkpoint() {
    SFEM_TEST_ASSERT(state_round_trips("bdf2", [](Fixture &fixture) {
                         auto s = std::make_shared<sfem::BDF2Scheme>(fixture.space);
                         if (s->initialize() != SFEM_SUCCESS) s.reset();
                         if (s) seed_state(fixture.ndofs, 0, s->state()->data());
                         if (s) seed_state(fixture.ndofs, 1, s->velocity()->data());
                         return s;
                     }) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(state_round_trips("newmark", [](Fixture &fixture) {
                         auto s = std::make_shared<sfem::NewmarkScheme>(fixture.space);
                         s->set_density(real_t(2));
                         if (s->initialize() != SFEM_SUCCESS) s.reset();
                         if (s) seed_state(fixture.ndofs, 0, s->state()->data());
                         return s;
                     }) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(state_round_trips("backward_euler", [](Fixture &fixture) {
                         auto s = std::make_shared<sfem::BackwardEulerScheme>(fixture.space);
                         if (s->initialize() != SFEM_SUCCESS) s.reset();
                         return s;
                     }) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_the_material_reads_the_scheme_it_was_handed);
    SFEM_RUN_TEST(test_a_second_scheme_needs_no_regeneration);
    SFEM_RUN_TEST(test_the_merit_reads_what_the_residual_reads);
    SFEM_RUN_TEST(test_advance_reconstructs_the_state);
    SFEM_RUN_TEST(test_a_first_order_scheme_runs_the_same_material);
    SFEM_RUN_TEST(test_bdf2_matches_the_hand_written_algebra);
    SFEM_RUN_TEST(test_bdf2_takes_steps_of_varying_length);
    SFEM_RUN_TEST(test_scheme_state_round_trips_through_a_checkpoint);
    SFEM_RUN_TEST(test_the_schemes_have_the_order_they_claim);
    SFEM_RUN_TEST(test_the_diagnostic_matches_the_scheme);
    SFEM_RUN_TEST(test_the_schemes_potential_differentiates_to_its_residual);
    SFEM_RUN_TEST(test_an_energy_material_carries_the_schemes_potential);
    SFEM_RUN_TEST(test_holding_the_scheme_equals_adding_its_operator);
    SFEM_RUN_TEST(test_a_residual_material_assembles_the_schemes_term);
    SFEM_RUN_TEST(test_contact_stabilisation_without_contact_is_newmark);
    SFEM_RUN_TEST(test_contact_stabilisation_carries_the_material_acceleration);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
