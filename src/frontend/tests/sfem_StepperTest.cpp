// The Stepper's sequence, recorded by stand-ins for the scheme, the history and the solver; and
// the carried states of the library's schemes.

#include <algorithm>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "sfem_BDF2Scheme.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_NewmarkScheme.hpp"
#include "sfem_Stepper.hpp"
#include "sfem_elasticity_test_problem.hpp"
#include "sfem_test.hpp"

namespace {
    using Log = std::vector<std::string>;

    std::string fmt(const char *what, const real_t a, const real_t b) {
        char buf[128];
        snprintf(buf, sizeof(buf), "%s(%g,%g)", what, (double)a, (double)b);
        return buf;
    }

    class RecordingScheme final : public sfem::TimeScheme {
    public:
        explicit RecordingScheme(Log &log) : log_(log) {}
        real_t        shift() const override { return 0; }
        const real_t *history() const override { return nullptr; }
        real_t        weight(const char *) const override { return 0; }
        void          begin_step(real_t t, real_t dt) override { log_.push_back(fmt("scheme.begin", t, dt)); }
        void          advance(const real_t *const) override { log_.push_back("scheme.advance"); }
        void          reconstruct(const real_t *const, real_t *const, real_t *const) const override {}
        void          start(real_t *const) const override { log_.push_back("scheme.start"); }
        void          carried_state(real_t *const, real_t *const) const override {}

    private:
        Log &log_;
    };

    class RecordingHistory final : public sfem::HistoryDependent {
    public:
        explicit RecordingHistory(Log &log) : log_(log) {}
        void begin_step(const real_t t, const real_t dt, const real_t *const) override { log_.push_back(fmt("history.begin", t, dt)); }
        void advance(const real_t *const, const real_t *const) override { log_.push_back("history.advance"); }
        void reset_history(const real_t *const) override {}

    private:
        Log &log_;
    };

    /// Fails the attempts listed in `failures` (counted from 1), converges otherwise.
    class RecordingSolver final : public sfem::NonlinearSolver {
    public:
        RecordingSolver(Log &log, std::vector<int> failures) : log_(log), failures_(std::move(failures)) {}

        sfem::NonlinearReport solve(const sfem::StepContext &context, real_t *const) override {
            log_.push_back(fmt("solve", context.t, context.dt));
            sfem::NonlinearReport report;
            attempt_++;
            report.status = sfem::NonlinearReport::Status::CONVERGED;
            for (int f : failures_) {
                if (f == attempt_) report.status = sfem::NonlinearReport::Status::LINE_SEARCH_FAILED;
            }
            report.iterations = 1;
            return report;
        }

        int commit(const real_t *const) override {
            log_.push_back("commit");
            return SFEM_SUCCESS;
        }

    private:
        Log             &log_;
        std::vector<int> failures_;
        int              attempt_{0};
    };

    class RecordingObserver final : public sfem::StepObserver {
    public:
        explicit RecordingObserver(Log &log) : log_(log) {}
        int initial(const sfem::StepRecord &r) override { return push("initial", r); }
        int converged(const sfem::StepRecord &r) override { return push("converged", r); }
        int committed(const sfem::StepRecord &r) override { return push("committed", r); }
        int failed(const sfem::StepRecord &r) override { return push("failed", r); }

    private:
        int push(const char *what, const sfem::StepRecord &r) {
            log_.push_back(fmt(what, r.t, r.step));
            return SFEM_SUCCESS;
        }
        Log &log_;
    };

    bool same(const Log &actual, const Log &expected) {
        bool ok = actual.size() == expected.size();
        for (size_t i = 0; ok && i < actual.size(); ++i) ok = actual[i] == expected[i];
        if (!ok) {
            printf("expected:\n");
            for (auto &e : expected) printf("  %s\n", e.c_str());
            printf("actual:\n");
            for (auto &a : actual) printf("  %s\n", a.c_str());
        }
        return ok;
    }
}  // namespace

// Conditions, scheme, history, start, solve, observers, commit, history, scheme: in that order.
int test_sequence() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    Log  log;

    sfem::StepperOptions options;
    options.dt    = real_t(0.5);
    options.steps = 2;
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, std::vector<int>{}), options);
    stepper.set_time_scheme(std::make_shared<RecordingScheme>(log));
    stepper.add_history(std::make_shared<RecordingHistory>(log));
    stepper.add_time_dependent([&log](const real_t t) {
        log.push_back(fmt("set_time", t, 0));
        return SFEM_SUCCESS;
    });
    stepper.add_observer(std::make_shared<RecordingObserver>(log));

    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(same(log,
                          {"set_time(0,0)",
                           "history.begin(0,0.5)",
                           "initial(0,0)",
                           "set_time(0.5,0)",
                           "scheme.begin(0,0.5)",
                           "history.begin(0.5,0.5)",
                           "scheme.start",
                           "solve(0,0.5)",
                           "converged(0.5,1)",
                           "commit",
                           "history.advance",
                           "scheme.advance",
                           "committed(0.5,1)",
                           "set_time(1,0)",
                           "scheme.begin(0.5,0.5)",
                           "history.begin(1,0.5)",
                           "scheme.start",
                           "solve(0.5,0.5)",
                           "converged(1,2)",
                           "commit",
                           "history.advance",
                           "scheme.advance",
                           "committed(1,2)"}));
    return SFEM_TEST_SUCCESS;
}

// A solver set in place of the first takes all the steps, and the first none.
int test_set_solver() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    Log  first, second;

    sfem::StepperOptions options;
    options.dt    = real_t(0.5);
    options.steps = 2;
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(first, std::vector<int>{}), options);
    stepper.set_solver(std::make_shared<RecordingSolver>(second, std::vector<int>{}));
    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(first.empty());
    SFEM_TEST_ASSERT(same(second, {"solve(0,0.5)", "commit", "solve(0.5,0.5)", "commit"}));
    return SFEM_TEST_SUCCESS;
}

// A failed attempt is retried with half the step, which opens the step again; the rest of the
// interval follows, so the run is back at t = 1, and the next step is again of full length.
int test_cutback() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    Log  log;

    sfem::StepperOptions options;
    options.dt           = 1;
    options.steps        = 2;
    options.max_cutbacks = 1;
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, std::vector<int>{1}), options);
    stepper.add_history(std::make_shared<RecordingHistory>(log));
    stepper.add_observer(std::make_shared<RecordingObserver>(log));

    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(same(log,
                          {"history.begin(0,1)",
                           "initial(0,0)",
                           "history.begin(1,1)",
                           "solve(0,1)",
                           "failed(1,1)",
                           "history.begin(0.5,0.5)",
                           "solve(0,0.5)",
                           "converged(0.5,1)",
                           "commit",
                           "history.advance",
                           "committed(0.5,1)",
                           "history.begin(1,0.5)",
                           "solve(0.5,0.5)",
                           "converged(1,2)",
                           "commit",
                           "history.advance",
                           "committed(1,2)",
                           "history.begin(2,1)",
                           "solve(1,1)",
                           "converged(2,3)",
                           "commit",
                           "history.advance",
                           "committed(2,3)"}));

    // Without cut-backs the failure ends the run.
    Log                  log2;
    sfem::StepperOptions strict = options;
    strict.max_cutbacks         = 0;
    sfem::Stepper failing(p.f, std::make_shared<RecordingSolver>(log2, std::vector<int>{1}), strict);
    SFEM_TEST_ASSERT(failing.run(p.x->data()) == SFEM_FAILURE);
    return SFEM_TEST_SUCCESS;
}

// Two cuts under a growth bound (BDF2's 2): the rest of each interval in equal steps of at most twice
// the last, ending on the grid: t = 0.25, then 0.625, 1 (two of 0.375), then 1.5, 2 (two of 0.5).
int test_cutback_returns_to_the_grid() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    Log  log;

    sfem::StepperOptions options;
    options.dt           = 1;
    options.steps        = 2;
    options.max_cutbacks = 2;
    options.max_growth   = 2;
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, std::vector<int>{1, 2}), options);
    stepper.add_observer(std::make_shared<RecordingObserver>(log));

    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    Log converged;
    for (auto &entry : log) {
        if (entry.rfind("converged", 0) == 0) converged.push_back(entry);
    }
    SFEM_TEST_ASSERT(same(converged, {"converged(0.25,1)", "converged(0.625,2)", "converged(1,3)", "converged(1.5,4)", "converged(2,5)"}));
    return SFEM_TEST_SUCCESS;
}

// LDP24T's solid (2026-11-20): repeated cut-backs under BDF2's growth bound, the failed attempts as
// that run had them. The old rule took the rest of an interval as min(rest, 2 * last): a growth step
// and a remainder, again and again, each cycle doubling the rounding in the step lengths, until at
// step 140 a step fell 7.2e-13 short of t = 0.0072 and the next was that sliver (Newton failed at
// every halving of it). Now the rest is split into equal steps: no step is shorter than the cut-backs
// make one (dt / 2^max_cutbacks), every interval ends on t0 + k dt, and the run completes.
int test_cutbacks_leave_no_sliver() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    Log  log;

    sfem::StepperOptions options;
    options.dt           = 1e-4;
    options.steps        = 100;
    options.max_cutbacks = 8;
    options.max_growth   = 2;
    const std::vector<int> failures = {34,  50,  52,  58,  62,  64,  66,  68,  81,  82,  84,  85,  87,  88,  90,
                                       92,  93,  94,  96,  98,  100, 101, 107, 108, 110, 112, 113, 115, 117, 118,
                                       120, 129, 130, 132, 133, 134, 136, 138, 139, 141, 143, 144, 146};
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, failures), options);

    class Steps final : public sfem::StepObserver {
    public:
        std::vector<real_t> t, dt;
        int                 converged(const sfem::StepRecord &r) override {
            t.push_back(r.t);
            dt.push_back(r.dt);
            return SFEM_SUCCESS;
        }
    };
    auto steps = std::make_shared<Steps>();
    stepper.add_observer(steps);

    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(!steps->t.empty() && steps->t.back() == options.t0 + options.steps * options.dt);
    real_t shortest = options.dt;
    int    on_grid  = 0;
    for (size_t i = 0; i < steps->t.size(); ++i) {
        shortest        = std::min(shortest, steps->dt[i]);
        const real_t k  = std::round((steps->t[i] - options.t0) / options.dt);
        const real_t tk = options.t0 + k * options.dt;
        if (std::fabs(steps->t[i] - tk) < real_t(1e-6) * options.dt) {
            // A step ending at an interval's end ends on it exactly.
            SFEM_TEST_ASSERT(steps->t[i] == tk);
            on_grid++;
        }
    }
    SFEM_TEST_ASSERT(shortest >= options.dt / 256 * (1 - 1e-9));
    SFEM_TEST_ASSERT(on_grid == options.steps);
    return SFEM_TEST_SUCCESS;
}

// LDP24A's strokes (2026-12-10): on the grid every step is dt to the bit, before a cut and after the
// run is back on the grid. As t0 + (k + 1) dt - t, the step's length differed from dt in its last bits
// on most steps (85,591 changes in 132,414 steps), and NodeObstacleStep assembled the tangent again
// for its scale at each change: about 20% of the run.
int test_steps_on_the_grid_are_dt() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    Log  log;

    sfem::StepperOptions options;
    options.t0           = real_t(0.0123);
    options.dt           = real_t(6.25e-7);
    options.steps        = 4000;
    options.max_cutbacks = 2;
    options.max_growth   = 2;
    // One cut at step 1000: the rest of its interval in two steps of dt / 2, then full steps again.
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, std::vector<int>{1000}), options);

    class Steps final : public sfem::StepObserver {
    public:
        std::vector<real_t> t, dt;
        int                 converged(const sfem::StepRecord &r) override {
            t.push_back(r.t);
            dt.push_back(r.dt);
            return SFEM_SUCCESS;
        }
    };
    auto steps = std::make_shared<Steps>();
    stepper.add_observer(steps);

    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(steps->t.size() == size_t(options.steps + 1));
    int full = 0;
    for (size_t i = 0; i < steps->t.size(); ++i) {
        if (i == 999 || i == 1000) {
            // The cut step, then the rest of its interval (a difference of times: in float32 they are 1.5e-3 dt apart).
            SFEM_TEST_ASSERT(std::fabs(steps->dt[i] - options.dt / 2) < sfem::test::tol(1e-9, 2e-3) * options.dt);
            continue;
        }
        SFEM_TEST_ASSERT(steps->dt[i] == options.dt);
        full++;
    }
    SFEM_TEST_ASSERT(full == options.steps - 1);
    SFEM_TEST_ASSERT(steps->t.back() == options.t0 + options.steps * options.dt);
    return SFEM_TEST_SUCCESS;
}

// After a cut the run is back on steps of dt to the bit, whichever way the rest of the cut interval
// (a difference of times) rounds: max_growth times it may fall an ulp short of dt.
int test_steps_after_a_cut_are_dt() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    int  off_bit = 0;
    for (int k = 0; k < 64; ++k) {
        Log                  log;
        sfem::StepperOptions options;
        options.t0           = real_t(0.0123) * (k + 1) + real_t(1e-3) * k * k;
        options.dt           = real_t(6.25e-7) * (1 + real_t(0.37) * k);
        options.steps        = 6;
        options.max_cutbacks = 2;
        options.max_growth   = 2;
        // The third step is cut: dt / 2 twice, then full steps.
        sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, std::vector<int>{3}), options);
        class Steps final : public sfem::StepObserver {
        public:
            std::vector<real_t> dt;
            int                 converged(const sfem::StepRecord &r) override {
                dt.push_back(r.dt);
                return SFEM_SUCCESS;
            }
        };
        auto steps = std::make_shared<Steps>();
        stepper.add_observer(steps);
        SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(steps->dt.size() == size_t(options.steps + 1));
        for (size_t i = 0; i < steps->dt.size(); ++i) {
            if (i == 2 || i == 3) continue;
            off_bit += steps->dt[i] != options.dt;
        }
    }
    if (off_bit) printf("  %d steps after a cut differ from dt\n", off_bit);
    SFEM_TEST_ASSERT(off_bit == 0);
    return SFEM_TEST_SUCCESS;
}

// A run restarted from a checkpoint written within an interval (after a cut step) takes the rest of
// that interval, not a whole dt: being on the grid is read from where the run is, not assumed at
// the start of run().
int test_restart_within_an_interval_takes_its_rest() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);

    sfem::StepperOptions options;
    options.t0           = real_t(0.0123);
    options.dt           = real_t(0.1);
    options.steps        = 3;
    options.max_cutbacks = 2;
    options.max_growth   = 2;

    // Stops the run after its first accepted step.
    class StopAfterFirst final : public sfem::StepObserver {
    public:
        int committed(const sfem::StepRecord &) override { return SFEM_FAILURE; }
    };
    Log           log1;
    sfem::Stepper first(p.f, std::make_shared<RecordingSolver>(log1, std::vector<int>{1}), options);
    first.add_observer(std::make_shared<StopAfterFirst>());
    SFEM_TEST_ASSERT(first.run(p.x->data()) != SFEM_SUCCESS);
    SFEM_TEST_ASSERT(std::fabs(first.t() - (options.t0 + options.dt / 2)) < real_t(1e-9) * options.dt);

    const auto dir = smesh::Path((std::filesystem::temp_directory_path() /
                                  ("sfem_stepper_restart_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                                         .string());
    sfem::CheckpointOptions o;
    o.path  = dir;
    o.async = false;
    auto w  = sfem::Checkpoint::create(sfem::Communicator::self(), o, 1, first.t());
    SFEM_TEST_ASSERT(w && first.write_state(*w) == SFEM_SUCCESS && w->write() == SFEM_SUCCESS && w->finish() == SFEM_SUCCESS);
    auto r = sfem::Checkpoint::open(sfem::Communicator::self(), dir);
    SFEM_TEST_ASSERT(r != nullptr);

    Log           log2;
    auto          solver = std::make_shared<RecordingSolver>(log2, std::vector<int>{});
    sfem::Stepper second(p.f, solver, options);
    class Steps final : public sfem::StepObserver {
    public:
        std::vector<real_t> dt;
        int                 converged(const sfem::StepRecord &rec) override {
            dt.push_back(rec.dt);
            return SFEM_SUCCESS;
        }
    };
    auto steps = std::make_shared<Steps>();
    second.add_observer(steps);
    SFEM_TEST_ASSERT(second.read_state(*r) == SFEM_SUCCESS);
    r.reset();
    std::filesystem::remove_all(dir.to_string());
    SFEM_TEST_ASSERT(second.run(p.x->data()) == SFEM_SUCCESS);

    // The rest of interval 1 (a difference of times), then whole steps of dt to the bit.
    SFEM_TEST_ASSERT(steps->dt.size() == 3);
    SFEM_TEST_ASSERT(std::fabs(steps->dt[0] - options.dt / 2) < real_t(1e-9) * options.dt);
    SFEM_TEST_ASSERT(steps->dt[1] == options.dt && steps->dt[2] == options.dt);
    SFEM_TEST_ASSERT(second.t() == options.t0 + options.steps * options.dt);
    return SFEM_TEST_SUCCESS;
}

// A released constraint leaves the function at the first step ending at or after its time: the
// pulled face is constrained in steps 1 (t = 1) and not in steps 2 and 3.
// grow_after 2: two failures take the level to 2 (steps of 0.25), kept over the next steps; two
// accepted steps lower it to 1 (0.5), two more to 0, whose first step ends on the grid (t = 2, 0.5
// long), and the last is whole: t = 0.25, 0.5, 1, 1.5, 2, 3. More failures than max_cutbacks end
// the run.
int test_grow_after() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);
    Log  log;

    sfem::StepperOptions options;
    options.dt           = 1;
    options.steps        = 3;
    options.max_cutbacks = 3;
    options.grow_after   = 2;
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, std::vector<int>{1, 2}), options);
    stepper.add_observer(std::make_shared<RecordingObserver>(log));

    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    Log converged;
    for (auto &entry : log) {
        if (entry.rfind("converged", 0) == 0 || entry.rfind("solve", 0) == 0) converged.push_back(entry);
    }
    SFEM_TEST_ASSERT(same(converged,
                          {"solve(0,1)",
                           "solve(0,0.5)",
                           "solve(0,0.25)",
                           "converged(0.25,1)",
                           "solve(0.25,0.25)",
                           "converged(0.5,2)",
                           "solve(0.5,0.5)",
                           "converged(1,3)",
                           "solve(1,0.5)",
                           "converged(1.5,4)",
                           "solve(1.5,0.5)",
                           "converged(2,5)",
                           "solve(2,1)",
                           "converged(3,6)"}));

    Log                  log2;
    sfem::StepperOptions strict = options;
    strict.max_cutbacks         = 1;
    sfem::Stepper failing(p.f, std::make_shared<RecordingSolver>(log2, std::vector<int>{1, 2}), strict);
    SFEM_TEST_ASSERT(failing.run(p.x->data()) == SFEM_FAILURE);
    return SFEM_TEST_SUCCESS;
}

// grow_after's step lengths, from a solver failing the attempts given: off the grid t0 + k dt
// (dt = 0.1, t0 = 0.0123), so a length taken from a remainder would show in the last bits.
//   failures 1, 2: dt/4, dt/4, dt/2, dt, dt (the level drops where a longer step ends, so after the
//   remainder there is no jump from dt/4 to dt);
//   failures 1, 3: dt/2, then the second dt/2 fails and is retried at dt/4 (not again at dt/2).
// Every accepted step is dt / 2^j to the bit and at most twice the last; every retry is at most half
// the failed attempt, from the same start; the run ends on t0 + steps dt.
int test_grow_after_bounds() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 1, 0);

    struct Solve {
        real_t t, dt;
        bool   ok;
    };
    class ScriptedSolver final : public sfem::NonlinearSolver {
    public:
        explicit ScriptedSolver(std::vector<int> failures) : failures_(std::move(failures)) {}
        sfem::NonlinearReport solve(const sfem::StepContext &context, real_t *const) override {
            const bool ok = std::find(failures_.begin(), failures_.end(), ++attempt_) == failures_.end();
            solves.push_back({context.t, context.dt, ok});
            sfem::NonlinearReport report;
            report.status     = ok ? sfem::NonlinearReport::Status::CONVERGED : sfem::NonlinearReport::Status::LINE_SEARCH_FAILED;
            report.iterations = 1;
            return report;
        }
        int                commit(const real_t *const) override { return SFEM_SUCCESS; }
        std::vector<Solve> solves;

    private:
        std::vector<int> failures_;
        int              attempt_{0};
    };

    sfem::StepperOptions options;
    options.t0           = real_t(0.0123);
    options.dt           = real_t(0.1);
    options.steps        = 3;
    options.max_cutbacks = 3;
    options.max_growth   = 2;
    options.grow_after   = 1;
    const std::vector<std::vector<int>> scripts = {{1, 2}, {1, 3}};
    const std::vector<std::vector<real_t>> expected = {{0.25, 0.25, 0.5, 1, 1}, {0.5, 0.25, 0.25, 0.5, 0.5, 1}};
    for (size_t s = 0; s < scripts.size(); ++s) {
        auto          solver = std::make_shared<ScriptedSolver>(scripts[s]);
        sfem::Stepper stepper(p.f, solver, options);
        SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(stepper.t() == options.t0 + options.steps * options.dt);

        std::vector<real_t> accepted;
        const auto         &solves = solver->solves;
        for (size_t i = 0; i < solves.size(); ++i) {
            if (solves[i].ok) {
                accepted.push_back(solves[i].dt);
                continue;
            }
            SFEM_TEST_ASSERT(i + 1 < solves.size());
            SFEM_TEST_ASSERT(solves[i + 1].t == solves[i].t);
            SFEM_TEST_ASSERT(solves[i + 1].dt <= solves[i].dt / 2);
        }
        for (size_t i = 1; i < accepted.size(); ++i) SFEM_TEST_ASSERT(accepted[i] <= options.max_growth * accepted[i - 1]);
        SFEM_TEST_ASSERT(accepted.size() == expected[s].size());
        for (size_t i = 0; i < accepted.size(); ++i) SFEM_TEST_ASSERT(accepted[i] == expected[s][i] * options.dt);
    }
    return SFEM_TEST_SUCCESS;
}

int test_release() {
    auto p = sfem::test::make_cube_problem("GeneratedLinearElasticity", 2, real_t(0.1));

    // A shear of the pulled face, as its own constraint so it can be released (the pull along x
    // is the problem's own).
    auto right = sfem::Sideset::create_from_selector(p.mesh, [](const geom_t x, const geom_t, const geom_t) -> bool {
        return std::abs(x - 1) < 1e-8;
    });
    std::vector<sfem::DirichletConditions::Condition> conditions = {{.sidesets = {right}, .value = real_t(0.1), .component = 1}};
    auto pull = sfem::DirichletConditions::create(p.fs, conditions);

    Log                  log;
    sfem::StepperOptions options;
    options.steps = 3;
    sfem::Stepper stepper(p.f, std::make_shared<RecordingSolver>(log, std::vector<int>{}), options);
    stepper.add_release(pull, 2);
    p.f->add_constraint(pull);

    int constraints_at_step[4] = {0, 0, 0, 0};
    class Count final : public sfem::StepObserver {
    public:
        Count(sfem::Function &f, int *out) : f_(f), out_(out) {}
        int converged(const sfem::StepRecord &r) override {
            std::vector<mask_t> mask(mask_count(f_.space()->n_dofs()), 0);
            f_.constraints_mask(mask.data());
            int n = 0;
            for (ptrdiff_t i = 0; i < f_.space()->n_dofs(); ++i) n += mask_get(i, mask.data());
            out_[r.step] = n;
            return SFEM_SUCCESS;
        }

    private:
        sfem::Function &f_;
        int            *out_;
    };
    stepper.add_observer(std::make_shared<Count>(*p.f, constraints_at_step));

    SFEM_TEST_ASSERT(stepper.run(p.x->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(constraints_at_step[1] > constraints_at_step[2]);
    SFEM_TEST_ASSERT(constraints_at_step[2] == constraints_at_step[3]);
    return SFEM_TEST_SUCCESS;
}

// What a scheme carries out of a step is what `reconstruct` gives at its solution, for the
// schemes that carry it unmodified; `reconstruct` without an acceleration (null, as the interface
// allows) gives the same velocity.
template <class Scheme>
int carried_matches_reconstruct() {
    auto            p     = sfem::test::make_cube_problem("GeneratedLinearElasticity", 2, 0);
    const ptrdiff_t n     = p.fs->n_dofs();
    auto            sch   = std::make_shared<Scheme>(p.fs);
    sch->set_density(2);
    SFEM_TEST_ASSERT(sch->initialize() == SFEM_SUCCESS);

    std::vector<real_t> x(n), v(n), a(n), cv(n), ca(n), v_only(n);
    for (int step = 0; step < 3; ++step) {
        sch->begin_step(step * real_t(0.1), real_t(0.1));
        for (ptrdiff_t i = 0; i < n; ++i) x[i] = std::sin(real_t(0.3) * (i + 1) + step);
        sch->reconstruct(x.data(), v.data(), a.data());
        sch->reconstruct(x.data(), v_only.data(), nullptr);
        for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT(v_only[i] == v[i]);
        sch->advance(x.data());
        sch->carried_state(cv.data(), ca.data());
        for (ptrdiff_t i = 0; i < n; ++i) {
            SFEM_TEST_ASSERT(std::abs(cv[i] - v[i]) <= 1e-12 * (1 + std::abs(v[i])));
            SFEM_TEST_ASSERT(std::abs(ca[i] - a[i]) <= 1e-12 * (1 + std::abs(a[i])));
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_newmark_carried_state() { return carried_matches_reconstruct<sfem::NewmarkScheme>(); }
int test_bdf2_carried_state() { return carried_matches_reconstruct<sfem::BDF2Scheme>(); }

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_sequence);
    SFEM_RUN_TEST(test_set_solver);
    SFEM_RUN_TEST(test_cutback);
    SFEM_RUN_TEST(test_cutback_returns_to_the_grid);
    SFEM_RUN_TEST(test_cutbacks_leave_no_sliver);
    SFEM_RUN_TEST(test_grow_after);
    SFEM_RUN_TEST(test_grow_after_bounds);
    SFEM_RUN_TEST(test_steps_on_the_grid_are_dt);
    SFEM_RUN_TEST(test_steps_after_a_cut_are_dt);
    SFEM_RUN_TEST(test_restart_within_an_interval_takes_its_rest);
    SFEM_RUN_TEST(test_release);
    SFEM_RUN_TEST(test_newmark_carried_state);
    SFEM_RUN_TEST(test_bdf2_carried_state);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
