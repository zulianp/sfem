// Decisions every rank must take alike, on two or four ranks against the same case solved by each
// rank alone. A linear box held at its top and loaded on a disc of its bottom, which only some ranks
// hold: Newton converges where the residual's measure says so, and a rank measuring only its own
// rows would stop alone while the others go on to the next solve's sums. A bar twisted by the torque
// a rotation applies (TorqueControl), the torque summed over the ranks: each rank's share would set
// a different angle on each. Both are compared with the serial solve, node by node, and the Newton
// iterations are counted on every rank. Then an observer that fails a step on one rank: every rank
// stops there. Last a case file the ranks see differently: it is read on rank 0 and sent, so
// every rank has the case or none does, and none waits in the set-up's collectives alone.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Function.hpp"
#include "sfem_Playground.hpp"
#include "sfem_Stepper.hpp"
#include "sfem_test.hpp"

#include "../sfem_playground_test_history.hpp"

namespace {
    const char *const LOADED_DISC = R"(
mesh:
  box: {n: [8, 8, 8]}
  sidesets:
    - {name: top, plane: {axis: z, at: max}}
    - {name: disc, plane: {axis: z, at: min, center: [0.1, 0.1, 0], radius: 0.25}}
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, 0]}
loads:
  neumann:
    - {type: sideset, format: name, name: disc, component: 2, value: -1}
regime: steady
solver: {newton: {verbose: false, rtol: 1e-10}}
)";

    const char *const TWISTED_BAR = R"(
mesh:
  box: {n: [12, 4, 4], min: [0, 0, 0], max: [3, 1, 1]}
  packed: false
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
constraints:
  - type: rotation
    sideset: right
    axis: x
    center: [0, 0.5, 0.5]
    control: {torque: 5e-3}
    profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}
regime: quasi_static
time: {dt: 0.5, t_end: 1}
solver: {newton: {verbose: false, rtol: 1e-11}}
output:
  probes: [{type: torque, constraint: 0}]
)";

    std::unique_ptr<sfem::Playground> assemble(const char *const                          yaml,
                                               const std::shared_ptr<sfem::Communicator> &comm,
                                               const std::vector<std::string>            &overrides) {
        auto config = sfem::ElasticityCase::parse(yaml, "", overrides);
        if (!config) return nullptr;
        return sfem::Playground::create(comm, *config);
    }

    using Key = std::tuple<long, long, long>;
    Key key(const geom_t x, const geom_t y, const geom_t z) {
        return {std::lround(x * 1e6), std::lround(y * 1e6), std::lround(z * 1e6)};
    }

    struct Comparison {
        real_t relative{1};   // max over the owned nodes of all ranks of |u - u_serial|, against max |u_serial|
        int    newton[2]{};   // this rank's Newton iterations: serial, distributed
        int    newton_min{0}, newton_max{0};  // the distributed ones over the ranks
    };

    // The case solved by this rank alone and by all ranks; `serial_only` and `distributed_only`
    // apply to one of the two.
    int compare(const char *const               yaml,
                Comparison                     &out,
                const std::vector<std::string> &serial_only      = {},
                const std::vector<std::string> &distributed_only = {}) {
        auto world  = sfem::Communicator::world();
        auto serial = assemble(yaml, sfem::Communicator::self(), serial_only);
        auto dist   = assemble(yaml, world, distributed_only);
        if (!serial || !dist) return SFEM_FAILURE;
        serial->newton().add_monitor([&](const sfem::NewtonIteration &it) { out.newton[0] += it.iteration > 0; });
        dist->newton().add_monitor([&](const sfem::NewtonIteration &it) { out.newton[1] += it.iteration > 0; });

        // Every rank reaches every collective below: a failure on one rank is reported by all.
        const char *failed = nullptr;
        if (serial->run() != SFEM_SUCCESS) failed = "the serial run";
        if (dist->run() != SFEM_SUCCESS) failed = "the distributed run";

        auto                     sm = serial->function()->space()->mesh();
        const geom_t *const     *sp = sm->points()->data();
        std::map<Key, ptrdiff_t> at;
        for (ptrdiff_t i = 0; i < sm->n_nodes(); ++i) at[key(sp[0][i], sp[1][i], sp[2][i])] = i;

        auto                 dm    = dist->function()->space()->mesh();
        const geom_t *const *dp    = dm->points()->data();
        const ptrdiff_t      owned = dist->function()->space()->n_dofs_owned() / 3;
        const real_t        *us    = serial->solution()->data();
        const real_t        *ud    = dist->solution()->data();
        real_t               worst = 0, scale = 0;
        for (ptrdiff_t i = 0; i < owned && !failed; ++i) {
            auto found = at.find(key(dp[0][i], dp[1][i], dp[2][i]));
            if (found == at.end()) {
                failed = "an owned node absent from the serial mesh";
                break;
            }
            for (int d = 0; d < 3; ++d) {
                worst = std::max(worst, std::abs(ud[i * 3 + d] - us[found->second * 3 + d]));
                scale = std::max(scale, std::abs(us[found->second * 3 + d]));
            }
        }
        if (failed) printf("  rank %d: %s failed\n", world->rank(), failed);
        if (world->max(failed ? 1 : 0) > 0) return SFEM_FAILURE;
        out.relative   = world->max(worst) / world->max(scale);
        out.newton_max = world->max(out.newton[1]);
        out.newton_min = -world->max(-out.newton[1]);
        return SFEM_SUCCESS;
    }
}  // namespace

// Newton on the loaded box: the residual's measure is over every rank's owned rows (a rank away
// from the disc holds none of the load), so every rank converges at the same iteration, the serial
// solve's.
int test_linear_newton_matches_serial() {
    auto       world = sfem::Communicator::world();
    Comparison c;
    SFEM_TEST_ASSERT(compare(LOADED_DISC, c) == SFEM_SUCCESS);
    if (world->rank() == 0) {
        printf("  loaded disc: %d ranks against one, %.3g relative, Newton %d to %d over the ranks, %d serial\n",
               world->size(),
               (double)c.relative,
               c.newton_min,
               c.newton_max,
               c.newton[0]);
    }
    SFEM_TEST_ASSERT(c.relative < sfem::test::tol(1e-8, 5e-6));
    SFEM_TEST_ASSERT(c.newton_min == c.newton_max);
    SFEM_TEST_ASSERT(c.newton[1] == c.newton[0] && c.newton[0] > 0);
    return SFEM_TEST_SUCCESS;
}

// The same disc under a pressure that turns with it, on a nonlinear material: the faces other ranks hold are in every
// rank's rows and product, each face once in the energy the line search compares.
int test_follower_pressure_matches_serial() {
    auto        world = sfem::Communicator::world();
    std::string yaml  = LOADED_DISC;
    const auto  swap  = [&](const std::string &from, const std::string &to) { yaml.replace(yaml.find(from), from.size(), to); };
    swap("GeneratedLinearElasticity", "GeneratedNeoHookeanOgden");
    swap("{type: sideset, format: name, name: disc, component: 2, value: -1}",
         "{type: pressure, format: name, name: disc, value: 0.1}");
    Comparison c;
    SFEM_TEST_ASSERT(compare(yaml.c_str(), c) == SFEM_SUCCESS);
    if (world->rank() == 0) {
        printf("  pressure on the disc: %d ranks against one, %.3g relative, Newton %d to %d over the ranks, %d serial\n",
               world->size(),
               (double)c.relative,
               c.newton_min,
               c.newton_max,
               c.newton[0]);
    }
    SFEM_TEST_ASSERT(c.relative < sfem::test::tol(1e-8, 5e-6));
    SFEM_TEST_ASSERT(c.newton_min == c.newton_max);
    SFEM_TEST_ASSERT(c.newton[1] == c.newton[0] && c.newton[0] > 1);
    return SFEM_TEST_SUCCESS;
}

// The bar twisted to a torque over two steps: the torque is the sum over the ranks, the serial
// one, and each rank sets the angle that gives it, the serial angle; every rank takes the same
// inner solves. Rank 0 writes the distributed history, each rank its serial one.
int test_torque_control_matches_serial() {
    auto              world  = sfem::Communicator::world();
    // Named by the number of ranks too: the runs on two and four ranks may share the folder.
    const std::string base   = "sfem_parallel_collectives_torque_np" + std::to_string(world->size());
    const std::string serial = base + "_serial_" + std::to_string(world->rank()) + ".csv";
    const std::string dist   = base + "_mpi.csv";
    const std::string tolerance = sizeof(real_t) == 4 ? "constraints.0.control.tol=1e-5" : "constraints.0.control.tol=1e-7";
    Comparison        c;
    SFEM_TEST_ASSERT(compare(TWISTED_BAR, c, {tolerance, "output.history_csv=" + serial}, {tolerance, "output.history_csv=" + dist}) == SFEM_SUCCESS);

    int ok = 1;
    if (world->rank() == 0) {
        const auto a = sfem::test::read_history(serial), b = sfem::test::read_history(dist);
        ok           = a.size() == 3 && b.size() == 3;
        double angle = 0, torque = 0, target = 5e-3;
        for (size_t k = 1; ok && k < a.size(); ++k) {
            printf("  t = %g: angle %.9g (serial %.9g), torque %.9g (serial %.9g)\n",
                   b[k].at("t"),
                   b[k].at("angle"),
                   a[k].at("angle"),
                   b[k].at("torque"),
                   a[k].at("torque"));
            angle  = std::max(angle, std::abs(b[k].at("angle") - a[k].at("angle")) / std::abs(a[k].at("angle")));
            torque = std::max(torque, std::abs(b[k].at("torque") - a[k].at("torque")) / target);
            ok     = ok && a[k].at("angle") != 0;
        }
        printf("  twisted bar: %d ranks against one, %.3g relative, angle %.3g, torque %.3g of the target, Newton %d to %d over "
               "the ranks, %d serial\n",
               world->size(),
               (double)c.relative,
               angle,
               torque,
               c.newton_min,
               c.newton_max,
               c.newton[0]);
        ok = ok && angle < sfem::test::tol(1e-5, 1e-4) && torque < sfem::test::tol(1e-5, 1e-4);
    }
    world->broadcast(&ok, 1, 0);
    std::remove(serial.c_str());
    world->barrier();
    if (world->rank() == 0) std::remove(dist.c_str());
    SFEM_TEST_ASSERT(ok);
    SFEM_TEST_ASSERT(c.relative < 1e-5);
    SFEM_TEST_ASSERT(c.newton_min == c.newton_max && c.newton[1] > 0);
    return SFEM_TEST_SUCCESS;
}

namespace {
    // Fails a step's `converged` on one rank only, and counts the steps committed.
    class FailOnOneRank final : public sfem::StepObserver {
    public:
        FailOnOneRank(const int rank, const int step) : rank_(rank), step_(step) {}
        int converged(const sfem::StepRecord &record) override {
            return sfem::Communicator::world()->rank() == rank_ && record.step == step_ ? SFEM_FAILURE : SFEM_SUCCESS;
        }
        int committed(const sfem::StepRecord &) override {
            committed_++;
            return SFEM_SUCCESS;
        }
        int count() const { return committed_; }

    private:
        int rank_, step_, committed_{0};
    };
}  // namespace

// An observer that fails on the last rank alone, at the second of three steps: the observers'
// outcome is every rank's (Stepper), so every rank stops there, with the first step committed. A
// rank stopping alone would leave the others in the third step's sums.
int test_observer_failure_on_one_rank() {
    auto world = sfem::Communicator::world();
    auto pg    = assemble(LOADED_DISC, world, {"regime=quasi_static", "time={dt: 1, t_end: 3}"});
    SFEM_TEST_ASSERT(pg != nullptr);
    auto observer = std::make_shared<FailOnOneRank>(world->size() - 1, 2);
    pg->stepper().add_observer(observer);
    const int failed    = pg->run() != SFEM_SUCCESS;
    const int all       = -world->max(-failed);
    const int committed = observer->count();
    const int least = -world->max(-committed), most = world->max(committed);
    if (world->rank() == 0) {
        printf("  failing observer on rank %d: run failed on %s rank, %d to %d steps committed\n",
               world->size() - 1,
               all ? "every" : "not every",
               least,
               most);
    }
    SFEM_TEST_ASSERT(all == 1);
    SFEM_TEST_ASSERT(least == 1 && most == 1);
    return SFEM_TEST_SUCCESS;
}

// The case file where only rank 0 can read it, then where only rank 0 cannot (each rank names its
// own path): every rank gets the case, then no rank does.
int test_case_file_read_on_rank_zero() {
    auto              world   = sfem::Communicator::world();
    const std::string file    = "sfem_parallel_collectives_case_np" + std::to_string(world->size()) + ".yaml";
    const std::string missing = "sfem_parallel_collectives_missing_np" + std::to_string(world->size()) + ".yaml";
    int written = 0;
    if (world->rank() == 0) {
        FILE *f = fopen(file.c_str(), "w");
        written = f != nullptr && fputs(LOADED_DISC, f) >= 0;
        if (f) written = fclose(f) == 0 && written;
    }
    world->broadcast(&written, 1, 0);
    SFEM_TEST_ASSERT(written);

    auto      only_root = sfem::ElasticityCase::read(world, world->rank() == 0 ? file : missing);
    auto      not_root  = sfem::ElasticityCase::read(world, world->rank() == 0 ? missing : file);
    const int read = only_root != nullptr, unread = not_root == nullptr;
    const int all_read = -world->max(-read), all_unread = -world->max(-unread);
    int       set_up = 0;
    if (all_read) {
        auto pg = sfem::Playground::create(world, *only_root);
        set_up  = pg != nullptr;
    }
    const int all_set_up = -world->max(-set_up);
    if (world->rank() == 0) {
        printf("  case file on rank 0 only: read on %s rank, set up on %s rank; missing on rank 0: read on %s rank\n",
               all_read ? "every" : "not every",
               all_set_up ? "every" : "not every",
               all_unread ? "no" : "some");
    }
    world->barrier();
    if (world->rank() == 0) std::remove(file.c_str());
    SFEM_TEST_ASSERT(all_read && all_set_up && all_unread);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_linear_newton_matches_serial);
    SFEM_RUN_TEST(test_follower_pressure_matches_serial);
    SFEM_RUN_TEST(test_torque_control_matches_serial);
    SFEM_RUN_TEST(test_observer_failure_on_one_rank);
    SFEM_RUN_TEST(test_case_file_read_on_rank_zero);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
