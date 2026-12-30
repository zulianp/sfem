// What the device solvers report where a product overflows in the middle of the solve: failure, at the
// host's iteration, the solution left finite by CG. The right-hand side and the first residual are finite,
// so the loop's own test finds it: the host's between the device's passes, or the one inside a device run
// (CGDeviceRun, MPRGPKernels::cg_run). Without the overflow the solve ends as on the host.

#include <cmath>
#include <cstdio>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_cg.hpp"
#include "sfem_mprgp.hpp"
#include "sfem_test.hpp"

namespace {
    using V = std::vector<real_t>;

    constexpr ptrdiff_t nodes = 5000, n = 3 * nodes;

    struct Outcome {
        int  status{0}, iterations{0}, runs{0};
        bool flagged{false};  // negative curvature or divergence
        V    x;
    };

    // diag(d), d in [1, 100]; with `overflow` one entry whose product with a direction is infinite.
    V diagonal(const bool overflow) {
        V d(n);
        for (ptrdiff_t i = 0; i < n; ++i) d[i] = 1 + 99 * real_t((i * 7919) % n) / real_t(n);
        if (overflow) d[7] = 1e308;
        return d;
    }

    sfem::SharedBuffer<real_t> buffer(const V &v, const sfem::ExecutionSpace es) {
        auto h = sfem::create_host_buffer<real_t>(v.size());
        std::copy(v.begin(), v.end(), h->data());
        return es == sfem::EXECUTION_SPACE_DEVICE ? smesh::to_device(h) : h;
    }

    V host_copy(const sfem::SharedBuffer<real_t> &x, const sfem::ExecutionSpace es) {
        auto h = es == sfem::EXECUTION_SPACE_DEVICE ? smesh::to_host(x) : x;
        return V(h->data(), h->data() + n);
    }

    // y = diag(d) x
    std::shared_ptr<sfem::Operator<real_t>> product(const sfem::ExecutionContext &ctx, const V &d, const sfem::ExecutionSpace es) {
        auto blas = sfem::blas<real_t>(ctx);
        auto dd   = buffer(d, es);
        return sfem::make_op<real_t>(
                n, n, [blas, dd](const real_t *const x, real_t *const y) { blas->xypaz(n, dd->data(), x, 0, y); }, ctx);
    }

    Outcome cg(const sfem::ExecutionSpace es, const bool overflow, const bool preconditioned) {
        const auto ctx = sfem::ExecutionContext(es);
        auto       s   = sfem::create_cg<real_t>(product(ctx, diagonal(overflow), es), es);
        s->set_verbose(false);  // a verbose CG reads every iteration on the host: no device run
        s->set_max_it(400);
        s->set_rtol(sfem::by_precision<real_t>(1e-12, 1e-6));
        s->set_atol(1e-30);
        if (preconditioned) {
            V blocks(6 * nodes, 0);
            for (ptrdiff_t a = 0; a < nodes; ++a) blocks[6 * a] = blocks[6 * a + 3] = blocks[6 * a + 5] = 2 + real_t(a % 5);
            auto M = sfem::ShiftableBlockSymJacobi<real_t>::create(
                    3, buffer(blocks, es), sfem::create_buffer<mask_t>(mask_count(n), es), ctx);
            M->set_relaxation_parameter(1);
            s->set_preconditioner_op(M);
        }
        auto    b = buffer(V(n, 100), es), x = buffer(V(n, 0), es);
        Outcome o;
        o.status     = s->apply(b->data(), x->data());
        o.iterations = s->iterations();
        o.flagged    = s->negative_curvature();
        o.x          = host_copy(x, es);
        return o;
    }

    Outcome mprgp(const sfem::ExecutionSpace es, const bool overflow, const bool in_runs) {
        const auto ctx = sfem::ExecutionContext(es);
        auto       s   = sfem::create_mprgp<real_t>(product(ctx, diagonal(overflow), es), ctx);
        s->verbose     = false;
        s->set_op_overwrites(true);
        s->set_device_runs(in_runs);
        s->set_max_eig(100);
        s->set_max_it(4000);
        s->set_rtol(sfem::by_precision<real_t>(1e-10, 1e-6));
        s->set_atol(1e-14);
        V ub(n);
        for (ptrdiff_t i = 0; i < n; ++i) ub[i] = 10 + real_t(i % 7);
        s->set_upper_bound(buffer(ub, es));
        auto    b = buffer(V(n, 100), es), x = buffer(V(n, 0), es);
        Outcome o;
        o.status     = s->apply(b->data(), x->data());
        o.iterations = s->iterations();
        o.runs       = s->device_run_count();
        o.flagged    = s->met_negative_curvature() || s->met_divergence();
        o.x          = host_copy(x, es);
        return o;
    }

    bool finite(const V &x) {
        for (const real_t v : x) {
            if (!std::isfinite(v)) return false;
        }
        return true;
    }

    real_t max_difference(const V &a, const V &b) {
        real_t m = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const real_t d = std::abs(a[i] - b[i]);
            if (!(d <= m)) m = d;
        }
        return m;
    }

    void print(const char *const what, const Outcome &host, const Outcome &device) {
        printf("  %s: host status %d, %d iterations; device status %d, %d iterations, %d runs, |dx| %.1e\n",
               what,
               host.status,
               host.iterations,
               device.status,
               device.iterations,
               device.runs,
               (double)max_difference(device.x, host.x));
    }
}  // namespace

int test_cg() {
    for (const bool preconditioned : {false, true}) {
        const auto host = cg(sfem::EXECUTION_SPACE_HOST, false, preconditioned);
        const auto good = cg(sfem::EXECUTION_SPACE_DEVICE, false, preconditioned);
        print(preconditioned ? "block Jacobi CG" : "CG", host, good);
        SFEM_TEST_ASSERT(host.status == SFEM_SUCCESS && good.status == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(std::abs(host.iterations - good.iterations) <= 1);
        SFEM_TEST_ASSERT(max_difference(good.x, host.x) < sfem::test::tol(1e-7, 3e-4));

        const auto host_bad = cg(sfem::EXECUTION_SPACE_HOST, true, preconditioned);
        const auto bad      = cg(sfem::EXECUTION_SPACE_DEVICE, true, preconditioned);
        print("  with the overflow", host_bad, bad);
        SFEM_TEST_ASSERT(host_bad.status != SFEM_SUCCESS && bad.status != SFEM_SUCCESS);
        SFEM_TEST_ASSERT(host_bad.iterations == 0 && bad.iterations == 0);
        SFEM_TEST_ASSERT(!host_bad.flagged && !bad.flagged);
        SFEM_TEST_ASSERT(finite(host_bad.x) && finite(bad.x));
    }
    return SFEM_TEST_SUCCESS;
}

int test_mprgp() {
    for (const bool in_runs : {false, true}) {
        const auto host = mprgp(sfem::EXECUTION_SPACE_HOST, false, false);
        const auto good = mprgp(sfem::EXECUTION_SPACE_DEVICE, false, in_runs);
        print(in_runs ? "MPRGP in runs" : "MPRGP step by step", host, good);
        SFEM_TEST_ASSERT(host.status == SFEM_SUCCESS && good.status == SFEM_SUCCESS);
        SFEM_TEST_ASSERT((good.runs > 0) == in_runs);
        SFEM_TEST_ASSERT(max_difference(good.x, host.x) < sfem::test::tol(1e-6, 5e-6));

        const auto host_bad = mprgp(sfem::EXECUTION_SPACE_HOST, true, false);
        const auto bad      = mprgp(sfem::EXECUTION_SPACE_DEVICE, true, in_runs);
        print("  with the overflow", host_bad, bad);
        SFEM_TEST_ASSERT(host_bad.status != SFEM_SUCCESS && bad.status != SFEM_SUCCESS);
        // A run on the device counts the step that met the overflow.
        SFEM_TEST_ASSERT(host_bad.iterations <= 1 && bad.iterations <= 1);
        SFEM_TEST_ASSERT(!host_bad.flagged && !bad.flagged);
    }
    return SFEM_TEST_SUCCESS;
}

// Chebyshev with the preconditioner's blocks in its own pass over the nodes (Chebyshev3::block_step) is Chebyshev with the
// preconditioner applied by itself, and the host's; its direction is not read where it is not set yet.
int test_chebyshev() {
    V blocks(6 * nodes), b(n), start(n);
    for (ptrdiff_t a = 0; a < nodes; ++a) {
        const real_t of[6] = {80, 1, -2, 90 + real_t(a % 7), 3, 100};
        std::copy(of, of + 6, &blocks[6 * a]);
    }
    for (ptrdiff_t i = 0; i < n; ++i) {
        b[i]     = std::sin(real_t(i));
        start[i] = std::cos(real_t(3 * i)) / 50;
    }
    const auto solve = [&](const sfem::ExecutionSpace es, const bool in_step, const bool mixed, const bool zero) {
        const auto ctx  = sfem::ExecutionContext(es);
        const auto mask = sfem::create_buffer<mask_t>(mask_count(n), es);
        auto       s    = sfem::create_cheb3<real_t>(product(ctx, diagonal(false), es), es);
        if (mixed) {
            auto M = sfem::create_mixed_precision_shiftable_block_sym_jacobi<real_t, float>(3, buffer(blocks, es), mask, ctx);
            M->set_relaxation_parameter(1);
            s->set_preconditioner_op(M);
        } else {
            auto M = sfem::ShiftableBlockSymJacobi<real_t>::create(3, buffer(blocks, es), mask, ctx);
            M->set_relaxation_parameter(1);
            s->set_preconditioner_op(M);
        }
        if (!in_step) s->block_step = nullptr;
        s->set_verbose(false);
        s->set_max_it(4);
        s->set_initial_guess_zero(zero);
        if (s->init_with_max_eigen_value(1.3) != SFEM_SUCCESS) return V(n, NAN);
        s->p_  = buffer(V(n, NAN), es);
        auto x = buffer(zero ? V(n, 0) : start, es);
        if (s->apply(buffer(b, es)->data(), x->data()) != SFEM_SUCCESS) return V(n, NAN);
        return host_copy(x, es);
    };
    for (const bool mixed : {false, true}) {
        for (const bool zero : {false, true}) {
            const V      host  = solve(sfem::EXECUTION_SPACE_HOST, false, mixed, zero);
            const V      apart = solve(sfem::EXECUTION_SPACE_DEVICE, false, mixed, zero);
            const V      step  = solve(sfem::EXECUTION_SPACE_DEVICE, true, mixed, zero);
            const real_t size  = max_difference(host, V(n, 0));
            printf("  Chebyshev, blocks in %s, %s guess: %.1e from the host, %.1e from the preconditioner apart, of %.1e\n",
                   mixed ? "float" : "the vectors' type",
                   zero ? "zero" : "nonzero",
                   double(max_difference(step, host)),
                   double(max_difference(step, apart)),
                   double(size));
            SFEM_TEST_ASSERT(size > 1e-3);
            // The blocks are inverted in their type.
            SFEM_TEST_ASSERT(max_difference(step, host) < (mixed ? real_t(1e-5) : sfem::test::tol(1e-12, 1e-5)) * size);
            SFEM_TEST_ASSERT(max_difference(step, apart) < sfem::test::tol(1e-12, 1e-5) * size);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_cg);
    SFEM_RUN_TEST(test_chebyshev);
    SFEM_RUN_TEST(test_mprgp);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
