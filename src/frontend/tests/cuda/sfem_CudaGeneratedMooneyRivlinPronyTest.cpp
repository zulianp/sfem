// The generated Prony-series Mooney-Rivlin operator on the device, against the host.
//
// The device operator holds its relaxation state in device memory: the stored H_i, the frozen
// history the kernels read, the previous displacement, and the stress workspaces the
// quadrature_output kernel writes.  A device test that only exits 0 proves nothing about that,
// so both operators are driven through the same committed history and compared at every step:
// the objective, the gradient and the Hessian action.  The history feeds all three, so a step
// that went wrong on the device -- a wrong S_hist, a lost commit, a host pointer handed to a
// kernel -- shows up as a mismatch in the step after it.
//
// Run for full storage and for two reduced formats of H_i.  The device codecs write the same
// bits as the host ones -- one rounding to the stored type, as on the host -- so even the
// quantised stores agree up to the rare code that a different rounding of the same arithmetic
// puts on the other side of a tie.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_GeneratedMooneyRivlinProny.hpp"
#include "sfem_GeneratedMooneyRivlinProny_cuda.hpp"
#include "sfem_HistoryDependent.hpp"
#include "sfem_PronyRelaxation.hpp"
#include "sfem_prony_kernels_cuda.hpp"
#include "smesh_codec_bits.hpp"

#include <cuda_runtime.h>

using namespace sfem;

namespace {

    const real_t test_C10 = 0.3;
    const real_t test_C01 = 0.05;
    const real_t test_K   = 50.0;
    const real_t test_dt  = 0.1;

    void fill_pseudo_random(const ptrdiff_t n, const real_t scale, real_t *const x, uint64_t state) {
        for (ptrdiff_t i = 0; i < n; ++i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            x[i] = scale * (real_t)((double)(state >> 11) / (double)(1ull << 53) - 0.5);
        }
    }

    void distort_interior(const std::shared_ptr<Mesh> &mesh, const int n, const real_t amplitude) {
        const ptrdiff_t     nnodes = mesh->n_nodes();
        auto                points = mesh->points()->data();
        std::vector<real_t> offset(nnodes * 3);
        fill_pseudo_random((ptrdiff_t)offset.size(), amplitude / n, offset.data(), 0x9e3779b97f4a7c15ull);
        for (ptrdiff_t i = 0; i < nnodes; ++i) {
            bool interior = true;
            for (int d = 0; d < 3; ++d) {
                const geom_t c = points[d][i];
                if (c <= geom_t(1e-6) || c >= geom_t(1 - 1e-6)) interior = false;
            }
            if (interior) {
                for (int d = 0; d < 3; ++d) points[d][i] += (geom_t)offset[i * 3 + d];
            }
        }
    }

    real_t relative_difference(const std::shared_ptr<Buffer<real_t>> &host, const std::shared_ptr<Buffer<real_t>> &device) {
        auto   hd   = smesh::to_host(device);
        real_t diff = 0, norm = 0;
        for (ptrdiff_t i = 0; i < (ptrdiff_t)host->size(); i++) {
            if (!std::isfinite(hd->data()[i])) return 1e30;
            diff = std::max(diff, std::abs(host->data()[i] - hd->data()[i]));
            norm = std::max(norm, std::abs(host->data()[i]));
        }
        return norm > 0 ? diff / norm : diff;
    }

    template <class OpType>
    void configure(OpType                      &op,
                   const std::shared_ptr<Mesh> &mesh,
                   const HistoryStorage         storage,
                   const HistoryStorage         stress   = HistoryStorage::FULL,
                   const real_t                 horizon  = 0,
                   const HistoryRounding        rounding = HistoryRounding::NEAREST) {
        for (const auto &block : mesh->blocks()) {
            op.set_value_in_block(block->name(), "C10", test_C10);
            op.set_value_in_block(block->name(), "C01", test_C01);
            op.set_value_in_block(block->name(), "K", test_K);
        }
        PronyRelaxation::Options options;
        options.history_storage = storage;
        options.stress_storage    = stress;
        options.remainder_horizon = horizon;
        options.history_rounding  = rounding;
        op.relaxation_groups().set_series("", "iso", PronySeries({0.40, 0.30}, {1.0, 10.0}), options);
    }

    int host_vs_device(const HistoryStorage  storage,
                       const real_t          tolerance,
                       const smesh::ElemType element = smesh::HEX8,
                       const HistoryStorage  stress   = HistoryStorage::FULL,
                       const real_t          horizon  = 0,
                       const HistoryRounding rounding = HistoryRounding::NEAREST) {
        const int n = 6;
        std::shared_ptr<Mesh> mesh;
        if (element == smesh::HEX8) {
            mesh = Mesh::create_hex8_cube(Communicator::self(), n, n, n, 0, 0, 0, 1, 1, 1);
        } else {
            mesh = Mesh::create_tet4_cube(Communicator::self(), n, n, n, 0, 0, 0, 1, 1, 1);
        }
        // On the grid's vertices, so before TET10's midside nodes exist: promoted after, its
        // elements stay straight.
        distort_interior(mesh, n, real_t(0.15));
        if (element == smesh::TET10) mesh = smesh::promote_to(smesh::TET10, mesh);
        auto fs = FunctionSpace::create(mesh, 3);

        auto host_op   = std::dynamic_pointer_cast<GeneratedMooneyRivlinProny>(create_op(fs, "GeneratedMooneyRivlinProny", EXECUTION_SPACE_HOST));
        auto device_op = std::dynamic_pointer_cast<GPUGeneratedMooneyRivlinProny>(
                create_op(fs, "GeneratedMooneyRivlinProny", EXECUTION_SPACE_DEVICE));
        SFEM_TEST_ASSERT(host_op != nullptr);
        SFEM_TEST_ASSERT(device_op != nullptr);
        configure(*host_op, mesh, storage, stress, horizon, rounding);
        configure(*device_op, mesh, storage, stress, horizon, rounding);

        const ptrdiff_t ndofs = fs->n_dofs();
        auto            u_h   = create_host_buffer<real_t>(ndofs);
        auto            d_h   = create_host_buffer<real_t>(ndofs);
        auto            un_h  = create_host_buffer<real_t>(ndofs);
        // Random nodal noise grown by 1.15 a step: the six tetrahedra of each cube, and TET10's
        // midside nodes, invert where a hexahedron does not, so the simplices take a fifth of it.
        // TET10 a tenth: at a fifth one of its elements turns inside out at step 6 (host value NaN).
        const real_t noise = element == smesh::HEX8 ? real_t(0.05) : element == smesh::TET4 ? real_t(0.01) : real_t(0.005);
        fill_pseudo_random(ndofs, noise, u_h->data(), 12345);
        fill_pseudo_random(ndofs, real_t(1), d_h->data(), 777);
        auto d_d = smesh::to_device(d_h);

        auto g_h = create_host_buffer<real_t>(ndofs);
        auto g_d = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
        auto a_h = create_host_buffer<real_t>(ndofs);
        auto a_d = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);

        real_t worst = 0;
        real_t t     = 0;
        for (int step = 1; step <= 6; step++) {
            // The step starts from the last committed displacement.
            std::copy(u_h->data(), u_h->data() + ndofs, un_h->data());
            for (ptrdiff_t i = 0; i < ndofs; i++) u_h->data()[i] *= real_t(1.15);
            auto u_d  = smesh::to_device(u_h);
            auto un_d = smesh::to_device(un_h);
            t += test_dt;

            host_op->begin_step(t, test_dt, un_h->data());
            device_op->begin_step(t, test_dt, un_d->data());

            real_t v_h = 0, v_d = 0;
            SFEM_TEST_ASSERT(host_op->value(u_h->data(), &v_h) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(device_op->value(u_d->data(), &v_d) == SFEM_SUCCESS);

            std::fill(g_h->data(), g_h->data() + ndofs, real_t(0));
            d_memset(g_d->data(), 0, ndofs * sizeof(real_t));
            SFEM_TEST_ASSERT(host_op->gradient(u_h->data(), g_h->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(device_op->gradient(u_d->data(), g_d->data()) == SFEM_SUCCESS);

            std::fill(a_h->data(), a_h->data() + ndofs, real_t(0));
            d_memset(a_d->data(), 0, ndofs * sizeof(real_t));
            SFEM_TEST_ASSERT(host_op->apply(u_h->data(), d_h->data(), a_h->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(device_op->apply(u_d->data(), d_d->data(), a_d->data()) == SFEM_SUCCESS);

            const real_t value_error    = std::abs(v_h - v_d) / std::max(std::abs(v_h), real_t(1e-30));
            const real_t gradient_error = relative_difference(g_h, g_d);
            const real_t apply_error    = relative_difference(a_h, a_d);
            printf("  %-6s %-15s%s step %d ndof=%td: value %.3e (host %.6g) gradient %.3e apply %.3e\n",
                   smesh::type_to_string(element),
                   to_string(storage),
                   horizon > 0 ? " remainder" : "",
                   step,
                   ndofs,
                   (double)value_error,
                   (double)v_h,
                   (double)gradient_error,
                   (double)apply_error);
            worst = std::max({worst, value_error, gradient_error, apply_error});

            host_op->advance(un_h->data(), u_h->data());
            device_op->advance(un_d->data(), u_d->data());
        }

        SFEM_TEST_ASSERT(worst < tolerance);
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

// Full storage: the two sides differ only in the order of floating-point operations.
int test_device_matches_host_full_storage() { return host_vs_device(HistoryStorage::FULL, sfem::test::tol(1e-10, 2e-6)); }

// The simplices: TET4's one-point kernels and TET10's eleven-point ones.
int test_device_matches_host_tet4() { return host_vs_device(HistoryStorage::FULL, sfem::test::tol(1e-10, 2e-6), smesh::TET4); }
int test_device_matches_host_tet10() { return host_vs_device(HistoryStorage::FULL, sfem::test::tol(1e-10, 2e-6), smesh::TET10); }

// Quantised H_i: identical codes except where a rounding tie falls differently; one code of
// int16 is 1.5e-5 of an element's largest entry.
int test_device_matches_host_int16_storage() { return host_vs_device(HistoryStorage::INT16_SCALED, real_t(1e-6)); }

// float16 under a power-of-two scale: one code is 2^-11 of the entry.
int test_device_matches_host_float16_storage() {
    return host_vs_device(HistoryStorage::FLOAT16_SCALED, real_t(1e-5));
}

// Mean-deviation storage: the means are summed in the host's order, so the codes differ only
// where a rounding tie falls differently; one int8 code is 1/127 of an element's largest
// deviation, one float16 code 2^-11 of it. TET4 takes its mean over runs of elements.
int test_device_matches_host_int8_md_storage() {
    const smesh::ElemType elements[] = {smesh::HEX8, smesh::TET4, smesh::TET10};
    for (const auto element : elements) {
        if (host_vs_device(HistoryStorage::INT8_MD, real_t(5e-3), element) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
    }
    return SFEM_TEST_SUCCESS;
}

// float32 stress slots on both sides: the same rounding of the same stress.
int test_device_matches_host_float32_stress_slots() {
    return host_vs_device(HistoryStorage::FULL, sfem::test::tol(1e-10, 2e-6), smesh::HEX8, HistoryStorage::FLOAT32);
}

int test_device_matches_host_float16_md_storage() {
    const smesh::ElemType elements[] = {smesh::HEX8, smesh::TET4, smesh::TET10};
    for (const auto element : elements) {
        if (host_vs_device(HistoryStorage::FLOAT16_MD, real_t(1e-4), element) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
    }
    return SFEM_TEST_SUCCESS;
}

// The remainder form (tau = 10 beyond the horizon 5, tau = 1 within it), with real_t and float32
// stress slots and so R in each: the same arithmetic on both sides, within the codecs' ties.
int test_device_matches_host_remainder_form() {
    const smesh::ElemType elements[] = {smesh::HEX8, smesh::TET4, smesh::TET10};
    for (const auto element : elements) {
        if (host_vs_device(HistoryStorage::INT16_SCALED, real_t(1e-6), element, HistoryStorage::FULL, 5) != SFEM_TEST_SUCCESS ||
            host_vs_device(HistoryStorage::FLOAT16_MD, real_t(1e-4), element, HistoryStorage::FLOAT32, 5) != SFEM_TEST_SUCCESS) {
            return SFEM_TEST_FAILURE;
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Stochastic rounding draws the same numbers on both sides (prony::uniform of the write and the
// value's position), so the codes agree but where the arithmetic before the rounding differs in
// its last bit: within the format's own tolerance, for the scaled and the mean-deviation loops.
int test_device_matches_host_stochastic_rounding() {
    const smesh::ElemType elements[] = {smesh::HEX8, smesh::TET4, smesh::TET10};
    for (const auto element : elements) {
        if (host_vs_device(HistoryStorage::INT16_SCALED, real_t(1e-6), element, HistoryStorage::FULL, 5, HistoryRounding::STOCHASTIC) !=
                    SFEM_TEST_SUCCESS ||
            host_vs_device(HistoryStorage::INT8_MD, real_t(5e-3), element, HistoryStorage::FLOAT32, 5, HistoryRounding::STOCHASTIC) !=
                    SFEM_TEST_SUCCESS) {
            return SFEM_TEST_FAILURE;
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The packed store: the device plans and packs each write itself, the host sums the offsets.
// The codes agree but where the arithmetic before the rounding differs in its last bit, by one
// step, 1e-5 of the term's largest value (history_tolerance's default); nearest and stochastic.
int test_device_matches_host_packed() {
    const smesh::ElemType elements[] = {smesh::HEX8, smesh::TET4, smesh::TET10};
    for (const auto element : elements) {
        if (host_vs_device(HistoryStorage::QUANT_BLOCK, real_t(1e-5), element, HistoryStorage::FULL, 5) != SFEM_TEST_SUCCESS ||
            host_vs_device(HistoryStorage::QUANT_BLOCK, real_t(1e-5), element, HistoryStorage::FLOAT32, 5, HistoryRounding::STOCHASTIC) !=
                    SFEM_TEST_SUCCESS) {
            return SFEM_TEST_FAILURE;
        }
    }
    return SFEM_TEST_SUCCESS;
}

// x y rounded, never fused into a sum after it.
static real_t rounded_product(const real_t x, const real_t y) {
    volatile real_t p = x * y;
    return p;
}

// The old values of a tie test: 0 but at elements 0 and PACKED_BLOCK, where alpha H rounds by
// more than a quarter of its ulp below (0) and above (PACKED_BLOCK) the exact product.
static std::vector<real_t> tie_history(const ptrdiff_t n, const real_t alpha) {
    std::vector<real_t> old(n, real_t(0));
    for (int side = 0; side < 2; side++) {
        for (int j = 2458; j < 4014; j++) {  // H in [0.6, 0.98), on a grid of 2^-12
            const real_t h = real_t(j) / 4096, a = rounded_product(alpha, h), err = std::fma(alpha, h, -a);
            if ((side == 0 ? err : -err) > std::ldexp(real_t(1), std::ilogb(a) - std::numeric_limits<real_t>::digits - 1)) {
                old[side * prony::PACKED_BLOCK] = h;
                break;
            }
        }
    }
    return old;
}

// The S_new of H <- alpha H + (S_new - S_n), S_n = 0, on `step`, and its codes: alpha H rounded
// plus S_new is the tie (k + 1/2) step exactly, k even in block 0 and odd in block 1, and alpha H
// fused into the sum is the code on the tie's other side; the other values are k - 3.
static bool tie_increments(const std::vector<real_t> &old, const real_t alpha, const real_t step, std::vector<real_t> &d, std::vector<int64_t> &code) {
    const ptrdiff_t n = (ptrdiff_t)old.size();
    d.assign(n, real_t(0));
    code.assign(n, 0);
    for (int side = 0; side < 2; side++) {
        const ptrdiff_t p = side * prony::PACKED_BLOCK;
        const real_t    a = rounded_product(alpha, old[p]);
        int64_t         k = (int64_t)std::ceil(a / (2 * step));
        if ((k & 1) != side) k++;
        const real_t tie = (real_t(k) + real_t(0.5)) * step;  // in [a/2, a): tie - a is exact
        d[p]             = tie - a;
        code[p]          = (int64_t)std::nearbyint(std::fma(alpha, old[p], d[p]) / step);
        if (tie >= std::ldexp(real_t(1), std::ilogb(a)) || a + d[p] != tie || code[p] == (int64_t)std::nearbyint(tie / step)) return false;
        for (ptrdiff_t e = p + 1; e < std::min(n, p + prony::PACKED_BLOCK); e++) {
            d[e]    = real_t(k - 3) * step;
            code[e] = k - 3;
        }
    }
    return true;
}

// The plan and the pack of a device write compute each new value to the same bit
// (prony::packed_new_value), also within an ulp of a tie between two codes, where rounding alpha
// H first or fusing it into the sum gives different codes.  A pack one code above its plan is
// outside the block's planned range, below it a wrong code: either way a code differs here.
int test_device_plan_and_pack_agree_on_a_tie() {
    const ptrdiff_t n = 2 * prony::PACKED_BLOCK;
    const real_t    alpha = real_t(0.9), tol = real_t(1e-4);
    const auto      old   = tie_history(n, alpha);
    SFEM_TEST_ASSERT(old[0] != 0 && old[prony::PACKED_BLOCK] != 0);
    QuadratureState state(1, 1, 1, n, HistoryStorage::QUANT_BLOCK, EXECUTION_SPACE_DEVICE, 0, tol);
    auto            zero = create_host_buffer<real_t>(n), first = create_host_buffer<real_t>(n);
    std::fill(zero->data(), zero->data() + n, real_t(0));
    std::copy(old.begin(), old.end(), first->data());
    const auto S_n = smesh::to_device(zero), S_first = smesh::to_device(first);
    state.write_packed_device(0, 0, 1, 0, sizeof(real_t), S_n->data(), S_first->data(), nullptr, HistoryRounding::NEAREST, 0, 0, nullptr);
    SFEM_TEST_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    SFEM_TEST_ASSERT(std::fmod(old[0], real_t(state.scales()[0])) == 0 && std::fmod(old[prony::PACKED_BLOCK], real_t(state.scales()[0])) == 0);

    const real_t         step = prony::grid_step(static_cast<real_t>(state.scales()[1]), tol);
    std::vector<real_t>  d;
    std::vector<int64_t> code;
    SFEM_TEST_ASSERT(tie_increments(old, alpha, step, d, code));
    auto second = create_host_buffer<real_t>(n);
    std::copy(d.begin(), d.end(), second->data());
    const auto S_second = smesh::to_device(second);
    state.write_packed_device(0, alpha, 1, 0, sizeof(real_t), S_n->data(), S_second->data(), nullptr, HistoryRounding::NEAREST, 0, 0, nullptr);
    SFEM_TEST_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    SFEM_TEST_ASSERT(real_t(state.scales()[0]) == step);

    const prony::PackedTensor dev = state.packed(0);
    const ptrdiff_t           nb  = dev.n_blocks();
    std::vector<int32_t>      base(nb);
    std::vector<uint8_t>      width(nb);
    std::vector<uint32_t>     offset(nb);
    SFEM_TEST_ASSERT(cudaMemcpy(base.data(), dev.base, nb * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaMemcpy(width.data(), dev.width, nb, cudaMemcpyDeviceToHost) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaMemcpy(offset.data(), dev.offset, nb * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    const std::size_t bytes = std::size_t(offset[nb - 1]) * 8 + prony::packed_block_bytes(n - (nb - 1) * prony::PACKED_BLOCK, width[nb - 1]) +
                              smesh::compression::kSlack;
    std::vector<uint8_t> codes(bytes);
    SFEM_TEST_ASSERT(cudaMemcpy(codes.data(), dev.codes, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    prony::PackedTensor h = dev;
    h.codes               = codes.data();
    h.base                = base.data();
    h.width               = width.data();
    h.offset              = offset.data();
    int wrong             = 0;
    for (ptrdiff_t e = 0; e < n; e++) wrong += h.code(0, e) != code[e];
    printf("  ties: codes %lld and %lld (fused), %d of %td codes wrong, block widths %d %d\n",
           (long long)h.code(0, 0),
           (long long)h.code(0, prony::PACKED_BLOCK),
           wrong,
           n,
           (int)width[0],
           (int)width[1]);
    SFEM_TEST_ASSERT(wrong == 0);
    return SFEM_TEST_SUCCESS;
}

// Any generated energy material on HEX8 goes through the same HEX8 -> PROTEUS_HEX8 forwarding
// as this one, so the existing modified Mooney-Rivlin is checked on the device too: its gradient
// against the host's.  If this fails as well, a failure above is the forwarding's, not Prony's.
int test_existing_hex8_material_runs_on_the_device() {
    auto mesh = Mesh::create_hex8_cube(Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 1);
    auto fs   = FunctionSpace::create(mesh, 3);
    auto op_h = create_op(fs, "GeneratedModifiedMooneyRivlin", EXECUTION_SPACE_HOST);
    auto op_d = create_op(fs, "GeneratedModifiedMooneyRivlin", EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(op_h && op_d);

    const ptrdiff_t ndofs = fs->n_dofs();
    auto            u_h   = create_host_buffer<real_t>(ndofs);
    fill_pseudo_random(ndofs, real_t(0.05), u_h->data(), 4242);
    auto u_d = smesh::to_device(u_h);
    auto g_h = create_host_buffer<real_t>(ndofs);
    std::fill(g_h->data(), g_h->data() + ndofs, real_t(0));
    auto g_d = create_buffer<real_t>(ndofs, EXECUTION_SPACE_DEVICE);
    d_memset(g_d->data(), 0, ndofs * sizeof(real_t));

    SFEM_TEST_ASSERT(op_h->gradient(u_h->data(), g_h->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op_d->gradient(u_d->data(), g_d->data()) == SFEM_SUCCESS);
    const real_t error = relative_difference(g_h, g_d);
    printf("  modified Mooney-Rivlin HEX8 device vs host gradient: %.3e\n", (double)error);
    SFEM_TEST_ASSERT(error < sfem::test::tol(1e-10, 4e-7));
    return SFEM_TEST_SUCCESS;
}

// The Prony probe's per-term sums of |H_i|^2, reduced on the device, against the host's sums of
// the decoded tensors: every format, plain and remainder, a term held as a coefficient, real_t
// and float32 stress slots, one point per element (the means over packs) and four, over several
// thread blocks.
template <typename S_t>
int device_squared_norms_match(const int n_qp) {
    const PronySeries    fast({real_t(0.3), real_t(0.25), real_t(0.15)}, {real_t(1e-3), real_t(1), real_t(10)});
    const HistoryStorage formats[] = {HistoryStorage::FULL,
                                      HistoryStorage::FLOAT32,
                                      HistoryStorage::FLOAT16_SCALED,
                                      HistoryStorage::INT16_SCALED,
                                      HistoryStorage::INT8_SCALED,
                                      HistoryStorage::FLOAT16_MD,
                                      HistoryStorage::INT8_MD,
                                      HistoryStorage::QUANT_BLOCK};
    const int            n_components = 6, n_diagonal = 3;
    const ptrdiff_t      n_elements = 3001;
    const ptrdiff_t      n          = n_components * n_qp * n_elements;
    const real_t         prestress  = 2, t_ramp = 20;
    std::vector<real_t>  a(n);
    fill_pseudo_random(n, real_t(2), a.data(), 0x2545f4914f6cdd1dull);
    auto stress = [&](const real_t t) {
        auto S = create_host_buffer<S_t>(n);
        for (ptrdiff_t k = 0; k < n; k++) S->data()[k] = static_cast<S_t>(a[k] * (prestress + std::min(t / t_ramp, real_t(1))));
        return S;
    };

    for (const auto format : formats) {
        for (int r = 0; r < 2; r++) {
            PronyRelaxation::Options options;
            options.history_storage   = format;
            options.stress_storage    = sizeof(S_t) == sizeof(float) ? HistoryStorage::FLOAT32 : HistoryStorage::FULL;
            options.remainder_horizon = r ? real_t(5) : real_t(0);
            options.execution_space   = EXECUTION_SPACE_DEVICE;
            PronyRelaxation relaxation(fast, n_components, n_qp, n_elements, options);
            std::shared_ptr<Buffer<S_t>> S_prev, S_n;
            for (int step = 1; step <= 5; step++) {
                S_n      = smesh::to_device(stress(step - 1));
                auto S_d = smesh::to_device(stress(step));
                relaxation.begin_step(step, 1, S_n->data(), S_prev ? S_prev->data() : nullptr);
                relaxation.advance(S_n->data(), S_d->data());
                S_prev = S_n;
                S_n    = S_d;
            }
            SFEM_TEST_ASSERT(relaxation.n_stored_terms() == 2 && relaxation.remainder(2) == (r == 1 && format != HistoryStorage::FULL));

            real_t sums[3];
            relaxation.squared_norms(S_n->data(), S_prev->data(), n_diagonal, sums);
            const auto          Sn_h = smesh::to_host(S_n), Sp_h = smesh::to_host(S_prev);
            std::vector<real_t> Sn(Sn_h->data(), Sn_h->data() + n), Sp(Sp_h->data(), Sp_h->data() + n), H(n);
            for (int i = 0; i < fast.n_terms(); i++) {
                relaxation.decode_history(i, H.data(), Sn.data(), Sp.data());
                double expected = 0;
                for (ptrdiff_t k = 0; k < n; k++) expected += (k / (n_qp * n_elements) < n_diagonal ? 1 : 2) * double(H[k]) * double(H[k]);
                if (!(expected > 0 && std::abs(sums[i] - expected) <= sfem::test::tol(1e-12, 1e-6) * expected)) {
                    printf("  %s%s n_qp %d term %d: device %.17g, decoded %.17g\n",
                           to_string(format),
                           r ? " remainder" : "",
                           n_qp,
                           i,
                           (double)sums[i],
                           expected);
                    return SFEM_TEST_FAILURE;
                }
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_device_squared_norms_match_the_decoded_history() {
    for (const int n_qp : {1, 4}) {
        if (device_squared_norms_match<real_t>(n_qp) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
#if SFEM_REAL_T_IS_FLOAT64
        if (device_squared_norms_match<float>(n_qp) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
#endif
    }
    return SFEM_TEST_SUCCESS;
}

// A pack that meets a code outside its block's planned range (here: packing other values than
// the plan saw) does not write it, so its neighbours keep their codes, and the next plan reports
// it.  One row of 256 values (two blocks) written into an empty tensor: new = S_new - S_n, S_n = 0.
int test_device_pack_refuses_codes_outside_the_plan() {
    const ptrdiff_t     n = 256, nb = n / prony::PACKED_BLOCK;
    std::vector<real_t> planned(n), packed(n);
    for (ptrdiff_t e = 0; e < n; e++) planned[e] = packed[e] = real_t(0.25) * real_t(e % 100);
    const ptrdiff_t bad = 5;  // block 0, between neighbours that share its 32-bit words
    packed[bad] += 1000;

    auto device = [](const std::size_t bytes) {
        void *p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemset(p, 0, bytes) != cudaSuccess) return (void *)nullptr;
        return p;
    };
    real_t *const       S_n      = static_cast<real_t *>(device(n * sizeof(real_t)));
    real_t *const       S_plan   = static_cast<real_t *>(device(n * sizeof(real_t)));
    real_t *const       S_pack   = static_cast<real_t *>(device(n * sizeof(real_t)));
    uint8_t *const      empty    = static_cast<uint8_t *>(device(smesh::compression::kSlack));
    int32_t *const      old_base = static_cast<int32_t *>(device(nb * sizeof(int32_t)));
    uint8_t *const      old_w    = static_cast<uint8_t *>(device(nb));
    uint32_t *const     old_off  = static_cast<uint32_t *>(device(nb * sizeof(uint32_t)));
    int32_t *const      base     = static_cast<int32_t *>(device(nb * sizeof(int32_t)));
    uint8_t *const      width    = static_cast<uint8_t *>(device(nb));
    uint32_t *const     offset   = static_cast<uint32_t *>(device(nb * sizeof(uint32_t)));
    unsigned int *const counter  = static_cast<unsigned int *>(device(sizeof(unsigned int)));
    SFEM_TEST_ASSERT(S_n && S_plan && S_pack && empty && old_base && old_w && old_off && base && width && offset && counter);
    SFEM_TEST_ASSERT(cudaMemcpy(S_plan, planned.data(), n * sizeof(real_t), cudaMemcpyHostToDevice) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaMemcpy(S_pack, packed.data(), n * sizeof(real_t), cudaMemcpyHostToDevice) == cudaSuccess);

    prony::PackedTensor old;
    old.codes  = empty;
    old.base   = old_base;
    old.width  = old_w;
    old.offset = old_off;
    old.rows   = 1;
    old.n      = n;
    old.step   = 1;
    const PackedUpdate u{1, 1, 0};
    PackedPlan         plan;
    SFEM_TEST_ASSERT(cu_prony_packed_plan(old,
                                          u,
                                          sizeof(real_t),
                                          S_n,
                                          S_plan,
                                          nullptr,
                                          0,
                                          real_t(1e-3),
                                          0,
                                          0,
                                          0,
                                          0,
                                          base,
                                          width,
                                          offset,
                                          counter,
                                          &plan,
                                          nullptr) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(plan.out_of_range == 0);
    const std::size_t code_bytes = plan.units * 8 + smesh::compression::kSlack;
    uint8_t *const    codes      = static_cast<uint8_t *>(device(code_bytes));
    SFEM_TEST_ASSERT(codes != nullptr);
    SFEM_TEST_ASSERT(cu_prony_packed_pack(old,
                                          u,
                                          sizeof(real_t),
                                          S_n,
                                          S_pack,
                                          nullptr,
                                          plan.step,
                                          0,
                                          0,
                                          0,
                                          base,
                                          width,
                                          offset,
                                          codes,
                                          counter,
                                          nullptr) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

    // The next plan (of any tensor of the store) reports the one code the pack did not write.
    PackedPlan next;
    SFEM_TEST_ASSERT(cu_prony_packed_plan(old,
                                          u,
                                          sizeof(real_t),
                                          S_n,
                                          S_plan,
                                          nullptr,
                                          0,
                                          real_t(1e-3),
                                          0,
                                          0,
                                          0,
                                          0,
                                          base,
                                          width,
                                          offset,
                                          counter,
                                          &next,
                                          nullptr) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(next.out_of_range == 1);

    // Every other value decodes to its own code: nothing spilled into the neighbours.  (The
    // second plan rewrote the same headers from the same values.)
    std::vector<uint8_t>  h_codes(code_bytes), h_width(nb);
    std::vector<int32_t>  h_base(nb);
    std::vector<uint32_t> h_offset(nb);
    SFEM_TEST_ASSERT(cudaMemcpy(h_codes.data(), codes, code_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaMemcpy(h_base.data(), base, nb * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaMemcpy(h_width.data(), width, nb, cudaMemcpyDeviceToHost) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaMemcpy(h_offset.data(), offset, nb * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    prony::PackedTensor h;
    h.codes   = h_codes.data();
    h.base    = h_base.data();
    h.width   = h_width.data();
    h.offset  = h_offset.data();
    h.rows    = 1;
    h.n       = n;
    h.step    = plan.step;
    int wrong = 0;
    for (ptrdiff_t e = 0; e < n; e++) {
        const int64_t expected = e == bad ? h_base[0] : (int64_t)std::nearbyint(packed[e] / plan.step);
        if (h.code(0, e) != expected) wrong++;
    }
    printf("  pack outside the plan: %u code refused, %d values decoded wrong (step %g, block widths %d %d)\n",
           next.out_of_range,
           wrong,
           (double)plan.step,
           (int)h_width[0],
           (int)h_width[1]);
    SFEM_TEST_ASSERT(wrong == 0);
    for (void *p : {(void *)S_n,
                    (void *)S_plan,
                    (void *)S_pack,
                    (void *)empty,
                    (void *)old_base,
                    (void *)old_w,
                    (void *)old_off,
                    (void *)base,
                    (void *)width,
                    (void *)offset,
                    (void *)counter,
                    (void *)codes}) {
        cudaFree(p);
    }
    return SFEM_TEST_SUCCESS;
}

// An error budget on the device: the same stresses into a host and a device packed store with
// stochastic rounding, which draw the same numbers.  Their rounding variances, from which each
// write's steps are chosen, agree but for the order of their sums, so they choose the same steps,
// and the stores keep the same estimate of the stress error and agree within it.
int test_device_error_budget_matches_host() {
    const PronySeries   fast({real_t(0.3), real_t(0.25), real_t(0.15)}, {real_t(1e-3), real_t(1), real_t(10)});
    const int           n_components = 6, n_qp = 4, steps = 20;
    const ptrdiff_t     n_elements = 3001;
    const ptrdiff_t     n          = n_components * n_qp * n_elements;
    const real_t        E          = real_t(1e-3);
    std::vector<real_t> a(n);
    fill_pseudo_random(n, real_t(2), a.data(), 0x2545f4914f6cdd1dull);
    auto stress = [&](const real_t t) {
        auto S = create_host_buffer<real_t>(n);
        for (ptrdiff_t k = 0; k < n; k++) S->data()[k] = a[k] * (std::min(t / 5, real_t(1)) + real_t(0.3) * std::sin(real_t(2.1) * t));
        return S;
    };
    for (int r = 0; r < 2; r++) {
        PronyRelaxation::Options options;
        options.history_storage       = HistoryStorage::QUANT_BLOCK;
        options.history_rounding      = HistoryRounding::STOCHASTIC;
        options.history_error_budget  = E;
        options.history_error_horizon = steps;
        options.remainder_horizon     = r ? real_t(5) : real_t(0);
        PronyRelaxation host(fast, n_components, n_qp, n_elements, options);
        options.execution_space = EXECUTION_SPACE_DEVICE;
        PronyRelaxation device(fast, n_components, n_qp, n_elements, options);
        std::shared_ptr<Buffer<real_t>> Sp_h, Sn_h, Sp_d;
        for (int step = 1; step <= steps; step++) {
            Sn_h      = stress(step - 1);
            auto S_h  = stress(step);
            auto Sn_d = smesh::to_device(Sn_h);
            auto S_d  = smesh::to_device(S_h);
            host.begin_step(step, 1, Sn_h->data(), Sp_h ? Sp_h->data() : nullptr);
            host.advance(Sn_h->data(), S_h->data());
            device.begin_step(step, 1, Sn_d->data(), Sp_d ? Sp_d->data() : nullptr);
            device.advance(Sn_d->data(), S_d->data());
            Sp_h = Sn_h;
            Sp_d = Sn_d;
            Sn_h = S_h;
        }
        const real_t eh = host.stress_error_estimate(), ed = device.stress_error_estimate();
        std::vector<real_t> Hh(n), Hd(n);
        double              sq = 0;
        for (int i = 0; i < fast.n_terms(); i++) {
            const real_t vh = host.rounding_variance(i), vd = device.rounding_variance(i);
            if (!(std::abs(vd - vh) <= real_t(1e-9) * vh)) {
                printf("  budget%s term %d: rounding variance host %.17g, device %.17g\n", r ? " remainder" : "", i, (double)vh, (double)vd);
                return SFEM_TEST_FAILURE;
            }
            host.decode_history(i, Hh.data(), Sn_h->data(), Sp_h->data());
            device.decode_history(i, Hd.data(), Sn_h->data(), Sp_h->data());
            for (ptrdiff_t k = 0; k < n; k++) sq += double(Hd[k] - Hh[k]) * double(Hd[k] - Hh[k]);
        }
        const double rms = std::sqrt(sq / n);
        printf("  budget%s: estimate host %.6e, device %.6e; history difference %.3e (RMS)\n", r ? " remainder" : "", (double)eh, (double)ed, rms);
        SFEM_TEST_ASSERT(eh <= E && std::abs(ed - eh) <= real_t(1e-9) * eh);
        SFEM_TEST_ASSERT(rms <= E);
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_existing_hex8_material_runs_on_the_device);
    SFEM_RUN_TEST(test_device_matches_host_full_storage);
    SFEM_RUN_TEST(test_device_matches_host_int16_storage);
    SFEM_RUN_TEST(test_device_matches_host_float16_storage);
    SFEM_RUN_TEST(test_device_matches_host_int8_md_storage);
    SFEM_RUN_TEST(test_device_matches_host_float16_md_storage);
    SFEM_RUN_TEST(test_device_matches_host_float32_stress_slots);
    SFEM_RUN_TEST(test_device_matches_host_tet4);
    SFEM_RUN_TEST(test_device_matches_host_tet10);
    SFEM_RUN_TEST(test_device_matches_host_remainder_form);
    SFEM_RUN_TEST(test_device_matches_host_stochastic_rounding);
    SFEM_RUN_TEST(test_device_matches_host_packed);
    SFEM_RUN_TEST(test_device_plan_and_pack_agree_on_a_tie);
    SFEM_RUN_TEST(test_device_squared_norms_match_the_decoded_history);
    SFEM_RUN_TEST(test_device_pack_refuses_codes_outside_the_plan);
    SFEM_RUN_TEST(test_device_error_budget_matches_host);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
