// The device CG run (CGDeviceRun: the batched, graph-captured loop with its scalars on the device) with
// the curvature stop: on a diagonal operator, block Jacobi preconditioned, the run ends where the host's
// loop does -- the same iteration, the same negative-curvature flag, x as it was before the direction of
// non-positive curvature -- and on a positive definite one converges as the host's loop.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_cg.hpp"
#include "sfem_test.hpp"

namespace {

    struct Outcome {
        int                 status{0}, iterations{0};
        bool                negative{false};
        std::vector<real_t> x;
    };

    /// CG on A = diag(d), M the 3 x 3 block Jacobi of the blocks `blocks` (6 a node), rhs b
    Outcome solve(const sfem::ExecutionSpace es, const std::vector<real_t> &d, const std::vector<real_t> &blocks,
                  const std::vector<real_t> &b, const bool stop_on_negative_curvature, const int max_it = 400) {
        const ptrdiff_t n    = (ptrdiff_t)d.size();
        auto            to   = [&](const std::vector<real_t> &v) {
            auto h = sfem::create_host_buffer<real_t>(v.size());
            for (size_t i = 0; i < v.size(); ++i) h->data()[i] = v[i];
            return es == sfem::EXECUTION_SPACE_DEVICE ? smesh::to_device(h) : h;
        };
        auto dd   = to(d);
        auto bb   = to(b);
        auto diag = to(blocks);
        auto x    = sfem::create_buffer<real_t>(n, es);
        auto ctx  = sfem::ExecutionContext(es);
        auto blas = sfem::blas<real_t>(ctx);
        blas->zeros(n, x->data());

        auto A = sfem::make_op<real_t>(
                n, n, [blas, dd, n](const real_t *const in, real_t *const out) { blas->xypaz(n, dd->data(), in, 1, out); }, ctx);
        auto mask = sfem::create_buffer<mask_t>(mask_count(n), es);
        auto M    = sfem::ShiftableBlockSymJacobi<real_t>::create(3, diag, mask, ctx);
        M->set_relaxation_parameter(1);

        auto cg = sfem::create_cg<real_t>(A, es);
        cg->set_preconditioner_op(M);
        cg->set_max_it(max_it);
        cg->set_rtol(sfem::by_precision<real_t>(1e-12, 1e-6));
        cg->set_atol(1e-30);
        cg->set_stop_on_negative_curvature(stop_on_negative_curvature);
        cg->set_verbose(false);  // a verbose CG reads every iteration on the host: no device run

        Outcome o;
        o.status     = cg->apply(bb->data(), x->data());
        o.iterations = cg->iterations();
        o.negative   = cg->negative_curvature();
        auto xh      = es == sfem::EXECUTION_SPACE_DEVICE ? smesh::to_host(x) : x;
        o.x.assign(xh->data(), xh->data() + n);
        return o;
    }

    double rel_diff(const std::vector<real_t> &a, const std::vector<real_t> &b) {
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            num = std::max(num, (double)std::abs(a[i] - b[i]));
            den = std::max(den, (double)std::abs(b[i]));
        }
        return num / std::max(den, 1e-300);
    }

    /// n nodes: d spread over [1, 100], `negative` of its entries negated; M's blocks SPD, not the inverse
    void problem(const ptrdiff_t nodes, const int negative, std::vector<real_t> &d, std::vector<real_t> &blocks, std::vector<real_t> &b) {
        const ptrdiff_t n = 3 * nodes;
        d.resize(n);
        b.resize(n);
        blocks.resize(6 * nodes);
        for (ptrdiff_t i = 0; i < n; ++i) {
            d[i] = 1 + 99 * real_t((i * 7919) % n) / real_t(n);
            b[i] = std::sin(real_t(0.37) * real_t(i)) + real_t(0.1);
        }
        for (int k = 0; k < negative; ++k) d[(k * 104729 + 17) % n] *= -1;
        for (ptrdiff_t a = 0; a < nodes; ++a) {
            const real_t s = 2 + real_t(a % 5);
            real_t      *B = &blocks[6 * a];  // xx xy xz yy yz zz
            B[0] = s, B[1] = real_t(0.1), B[2] = 0, B[3] = s, B[4] = real_t(0.1), B[5] = s;
        }
    }

}  // namespace

int test_run_stops_on_negative_curvature_as_the_host() {
    std::vector<real_t> d, blocks, b;
    problem(20000, 3, d, blocks, b);
    const auto host   = solve(sfem::EXECUTION_SPACE_HOST, d, blocks, b, true);
    const auto device = solve(sfem::EXECUTION_SPACE_DEVICE, d, blocks, b, true);
    printf("  indefinite: host %d iterations (negative %d), device %d (negative %d), |dx|/|x| %.2e\n", host.iterations, (int)host.negative,
           device.iterations, (int)device.negative, rel_diff(device.x, host.x));
    SFEM_TEST_ASSERT(host.negative && device.negative);
    SFEM_TEST_ASSERT(host.status == SFEM_SUCCESS && device.status == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(host.iterations == device.iterations);
    SFEM_TEST_ASSERT(rel_diff(device.x, host.x) < sfem::test::tol(1e-8, 2e-5));
    return SFEM_TEST_SUCCESS;
}

int test_run_converges_with_the_stop_on() {
    std::vector<real_t> d, blocks, b;
    problem(20000, 0, d, blocks, b);
    const auto host   = solve(sfem::EXECUTION_SPACE_HOST, d, blocks, b, true);
    const auto device = solve(sfem::EXECUTION_SPACE_DEVICE, d, blocks, b, true);
    printf("  definite: host %d iterations, device %d, |dx|/|x| %.2e\n", host.iterations, device.iterations, rel_diff(device.x, host.x));
    SFEM_TEST_ASSERT(!host.negative && !device.negative);
    SFEM_TEST_ASSERT(host.status == SFEM_SUCCESS && device.status == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(std::abs(host.iterations - device.iterations) <= 1);
    SFEM_TEST_ASSERT(rel_diff(device.x, host.x) < sfem::test::tol(1e-8, 2e-6));
    return SFEM_TEST_SUCCESS;
}

// Blocks of M that are negative at some nodes: r.z is no norm. The run hands over to the host's loop at the first
// r.z < 0, which goes on by the residual's norm: the host's outcome. With eigenvalues of both signs CG takes many more
// iterations (the 50: 4000), and rounding moves their number: in float32 a last digit of b takes the host alone from
// 440 to more than 10000 (the 4000), and those two are left out there.
int test_run_with_an_indefinite_preconditioner() {
    const int max_it = 10000;
    for (const int every : {1, 50, 4000}) {
        if (every != 1 && sizeof(real_t) == 4) continue;
        std::vector<real_t> d, blocks, b;
        problem(20000, 0, d, blocks, b);
        for (size_t node = 0; node < 20000; node += every) {
            for (int k = 0; k < 6; ++k) blocks[6 * node + k] *= -1;
        }
        const auto host   = solve(sfem::EXECUTION_SPACE_HOST, d, blocks, b, false, max_it);
        const auto device = solve(sfem::EXECUTION_SPACE_DEVICE, d, blocks, b, false, max_it);
        printf("  one block of %d negative: host %d iterations, device %d, |dx|/|x| %.2e\n",
               every,
               host.iterations,
               device.iterations,
               rel_diff(device.x, host.x));
        SFEM_TEST_ASSERT(host.status == SFEM_SUCCESS && device.status == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(std::abs(host.iterations - device.iterations) <= (every == 1 ? 2 : host.iterations / 5));
        SFEM_TEST_ASSERT(rel_diff(device.x, host.x) < sfem::test::tol(1e-8, 5e-6));
    }
    return SFEM_TEST_SUCCESS;
}

// M is zero at every second entry: the first step solves the others, and leaves r.z = 0 with the residual there. The
// run has not converged.
int test_run_without_a_direction() {
    const ptrdiff_t     n = 60000;
    auto                h = sfem::create_host_buffer<real_t>(n);
    for (ptrdiff_t i = 0; i < n; ++i) h->data()[i] = i % 2 ? std::numeric_limits<real_t>::infinity() : real_t(1);
    for (const auto es : {sfem::EXECUTION_SPACE_HOST, sfem::EXECUTION_SPACE_DEVICE}) {
        const bool device = es == sfem::EXECUTION_SPACE_DEVICE;
        auto       ctx    = sfem::ExecutionContext(es);
        auto       blas   = sfem::blas<real_t>(ctx);
        auto       rhs    = sfem::create_buffer<real_t>(n, es);
        auto       x      = sfem::create_buffer<real_t>(n, es);
        blas->values(n, 1, rhs->data());
        blas->zeros(n, x->data());
        auto A = sfem::make_op<real_t>(
                n, n, [blas, n](const real_t *const in, real_t *const out) { blas->axpy(n, 1, in, out); }, ctx);
        auto M = sfem::create_shiftable_jacobi(device ? smesh::to_device(h) : h, es);
        M->set_relaxation_parameter(1);
        auto cg = sfem::create_cg<real_t>(A, es);
        cg->set_preconditioner_op(M);
        cg->set_verbose(false);
        const int  status = cg->apply(rhs->data(), x->data());
        const auto result = device ? smesh::to_host(x) : x;
        printf("  no direction, %s: status %d after %d iterations, x %g and %g\n",
               device ? "device" : "host",
               status,
               cg->iterations(),
               double(result->data()[0]),
               double(result->data()[1]));
        SFEM_TEST_ASSERT(status != SFEM_SUCCESS);
        SFEM_TEST_ASSERT(cg->iterations() == 1);
        SFEM_TEST_ASSERT(result->data()[0] == 1 && result->data()[1] == 0);
    }
    return SFEM_TEST_SUCCESS;
}

namespace {
    /// Exits the process when the scope is not left within `seconds`: a device run that never stops hangs
    /// in its stream synchronisation.
    struct Watchdog {
        std::atomic<bool> done{false};
        std::thread       thread;
        explicit Watchdog(const int seconds) {
            thread = std::thread([this, seconds] {
                const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
                while (!done && std::chrono::steady_clock::now() < end)
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                if (!done) {
                    fflush(stdout);
                    fprintf(stderr, "device CG runs did not return within %d s\n", seconds);
                    std::_Exit(EXIT_FAILURE);
                }
            });
        }
        ~Watchdog() {
            done = true;
            thread.join();
        }
    };
}  // namespace

// Consecutive runs on one thread reuse its while graph, updated in place: each, with its own right-hand
// side, size or stop, returns where the host's loop does.
int test_consecutive_runs_end_as_the_host() {
    Watchdog watchdog(120);
    struct Case {
        ptrdiff_t nodes;
        int       negative;
        real_t    phase;
        bool      stop;
    };
    const Case cases[] = {{20000, 0, 0, true},
                          {20000, 0, 1.3, true},
                          {20000, 0, 2.9, false},
                          {7000, 0, 0.4, true},
                          {20000, 3, 0.7, true},
                          {7000, 2, 5.1, true},
                          {20000, 0, 4.2, false}};
    for (const Case &c : cases) {
        std::vector<real_t> d, blocks, b;
        problem(c.nodes, c.negative, d, blocks, b);
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = std::sin(real_t(0.37) * real_t(i) + c.phase) + real_t(0.1) * std::cos(c.phase);
        const auto host   = solve(sfem::EXECUTION_SPACE_HOST, d, blocks, b, c.stop);
        const auto device = solve(sfem::EXECUTION_SPACE_DEVICE, d, blocks, b, c.stop);
        printf("  %td nodes, %d negative, phase %.1f: host %d iterations (negative %d), device %d (negative %d), |dx|/|x| %.2e\n",
               c.nodes,
               c.negative,
               (double)c.phase,
               host.iterations,
               (int)host.negative,
               device.iterations,
               (int)device.negative,
               rel_diff(device.x, host.x));
        SFEM_TEST_ASSERT(host.status == SFEM_SUCCESS && device.status == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(host.negative == device.negative);
        SFEM_TEST_ASSERT(std::abs(host.iterations - device.iterations) <= (host.negative ? 0 : 1));
        SFEM_TEST_ASSERT(rel_diff(device.x, host.x) < sfem::test::tol(1e-8, 3e-6));
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_run_stops_on_negative_curvature_as_the_host);
    SFEM_RUN_TEST(test_run_converges_with_the_stop_on);
    SFEM_RUN_TEST(test_run_with_an_indefinite_preconditioner);
    SFEM_RUN_TEST(test_run_without_a_direction);
    SFEM_RUN_TEST(test_consecutive_runs_end_as_the_host);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
