// NodeObstacleContact against a plane, where every quantity is known in closed form.
//
// The obstacle is the half-space z < 0, its SDF -z (positive inside): at a node at height z the
// gap is z and the normal (0, 0, -1). The block's nodes start above it.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_NewtonSolver.hpp"
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_NodeObstacleStep.hpp"
#include "sfem_ObstacleMultigrid.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_elasticity_test_problem.hpp"
#include "sfem_mask.hpp"
#include "sfem_node_obstacle_kernels.hpp"
#include "sfem_test.hpp"
#include "smesh_grid.hpp"

namespace {

    struct Fixture {
        std::shared_ptr<sfem::Mesh>                mesh;
        std::shared_ptr<sfem::NodeObstacleContact> contact;
        ptrdiff_t                                  nnodes{0};
        ptrdiff_t                                  ndofs{0};
    };

    Fixture make_fixture() {
        Fixture f;
        auto    comm = sfem::Communicator::world();
        f.mesh       = sfem::Mesh::create_hex8_cube(comm, 2, 2, 2, 0, 0, real_t(0.1), 1, 1, real_t(1.1));
        f.nnodes     = f.mesh->n_nodes();
        f.ndofs      = 3 * f.nnodes;

        auto sdf = smesh::create_sdf(comm, 41, 41, 41, -1, -1, -1, 2, 2, 2, [](const geom_t, const geom_t, const geom_t z) -> geom_t {
            return -z;
        });

        auto nodes = sfem::create_host_buffer<idx_t>(f.nnodes);
        for (ptrdiff_t i = 0; i < f.nnodes; ++i) nodes->data()[i] = (idx_t)i;
        f.contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, nodes, f.mesh->points(), f.ndofs, f.ndofs, 2);
        return f;
    }

    template <typename T>
    sfem::SharedBuffer<T> on_host(const sfem::SharedBuffer<T> &buffer) {
#ifdef SFEM_ENABLE_CUDA
        if (buffer->mem_space() == smesh::MEMORY_SPACE_DEVICE) return smesh::to_host(buffer);
#endif
        return buffer;
    }

    real_t pseudo_random(const ptrdiff_t i, const int salt) { return std::sin(real_t(0.7 * (i + 1) + salt)); }

    // The grids hold float values, so the spline's gradient is good to about eps |phi| / h, near
    // 1e-6 here, and the gap -phi / |grad phi| to that relative error: rounding alone moves a gap of
    // 1.1 by 1.4e-6 on x86-64 without FMA. The gap, its normal and gap_field are held to 1e-5 of it.
    real_t gap_tol(const real_t gap) { return real_t(1e-5) * std::max(real_t(1), std::abs(gap)); }

}  // namespace

// The gap is the height, the frames are rotations whose first axis is the normal.
int test_gap_and_frames() {
    auto                f = make_fixture();
    std::vector<real_t> x(f.ndofs, 0);
    f.contact->update(x.data());

    const geom_t *const z   = f.mesh->points()->data()[2];
    const real_t *const gap = f.contact->gap()->data();
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
        SFEM_TEST_ASSERT(std::abs(gap[i] - z[i]) < gap_tol(z[i]));
    }

    std::vector<real_t> v(f.ndofs), w(f.ndofs);
    for (ptrdiff_t i = 0; i < f.ndofs; ++i) v[i] = w[i] = pseudo_random(i, 1);
    f.contact->to_frame(nullptr, w.data(), w.data());
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
        // The normal component, and the length kept.
        SFEM_TEST_ASSERT(std::abs(w[i * 3] + v[i * 3 + 2]) < gap_tol(1));
        const real_t lv = v[i * 3] * v[i * 3] + v[i * 3 + 1] * v[i * 3 + 1] + v[i * 3 + 2] * v[i * 3 + 2];
        const real_t lw = w[i * 3] * w[i * 3] + w[i * 3 + 1] * w[i * 3 + 1] + w[i * 3 + 2] * w[i * 3 + 2];
        SFEM_TEST_ASSERT(std::abs(lv - lw) < sfem::test::tol(1e-12, 2e-6));
    }
    f.contact->from_frame(nullptr, w.data(), w.data());
    for (ptrdiff_t i = 0; i < f.ndofs; ++i) {
        SFEM_TEST_ASSERT(std::abs(w[i] - v[i]) < sfem::test::tol(1e-12, 3e-7));
    }

    std::vector<real_t> to_surface(f.ndofs);
    f.contact->gap_field(to_surface.data());
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
        SFEM_TEST_ASSERT(std::abs(to_surface[i * 3] - 0) < gap_tol(z[i]));
        SFEM_TEST_ASSERT(std::abs(to_surface[i * 3 + 2] + z[i]) < gap_tol(z[i]));
    }
    return SFEM_TEST_SUCCESS;
}

// Two obstacles on grids of different resolution, their union (UnionObstacle): the half-space
// z < 0 on the fixture's grid and x > 1.27 on a coarser one. Each node's gap is the nearer one's,
// min(z, 1.27 - x), and its vector to the surface (gap_field) points to that obstacle.
namespace {
    std::vector<std::shared_ptr<smesh::Grid<geom_t>>> two_half_spaces(const std::shared_ptr<sfem::Communicator> &comm) {
        auto below = smesh::create_sdf(comm, 41, 41, 41, -1, -1, -1, 2, 2, 2, [](const geom_t, const geom_t, const geom_t z) -> geom_t {
            return -z;
        });
        auto beside = smesh::create_sdf(comm, 21, 21, 21, -1, -1, -1, 3, 3, 3, [](const geom_t x, const geom_t, const geom_t) -> geom_t {
            return x - geom_t(1.27);
        });
        return {below, beside};
    }
}  // namespace

int test_union_of_grids() {
    auto            comm   = sfem::Communicator::world();
    auto            mesh   = sfem::Mesh::create_hex8_cube(comm, 2, 2, 2, 0, 0, real_t(0.1), 1, 1, real_t(1.1));
    const ptrdiff_t nnodes = mesh->n_nodes(), ndofs = 3 * nnodes;
    auto            nodes  = sfem::create_host_buffer<idx_t>(nnodes);
    for (ptrdiff_t i = 0; i < nnodes; ++i) nodes->data()[i] = (idx_t)i;
    sfem::NodeObstacleContact contact(two_half_spaces(comm), comm, nodes, mesh->points(), ndofs, ndofs, 2);

    std::vector<real_t> x(ndofs, 0), to_surface(ndofs);
    contact.update(x.data());
    contact.gap_field(to_surface.data());

    const geom_t *const px = mesh->points()->data()[0];
    const geom_t *const pz = mesh->points()->data()[2];
    const real_t *const gap = contact.gap()->data();
    int                 beside = 0;
    for (ptrdiff_t i = 0; i < nnodes; ++i) {
        const real_t gz = pz[i], gx = real_t(1.27) - px[i];
        SFEM_TEST_ASSERT(std::abs(gap[i] - std::min(gz, gx)) < gap_tol(std::min(gz, gx)));
        if (gx < gz) {
            beside++;
            SFEM_TEST_ASSERT(std::abs(to_surface[i * 3] - gx) < gap_tol(gx) && std::abs(to_surface[i * 3 + 2]) < gap_tol(gx));
        } else {
            SFEM_TEST_ASSERT(std::abs(to_surface[i * 3]) < gap_tol(gz) && std::abs(to_surface[i * 3 + 2] + gz) < gap_tol(gz));
        }
    }
    // Both obstacles constrain some nodes.
    SFEM_TEST_ASSERT(beside > 0 && beside < nnodes);
    return SFEM_TEST_SUCCESS;
}

// With a scale, each sweep rounds as the frames and the scaling one after the other: s .* (Q^T v)
// and Q (s .* v), bitwise; nodes without contact are only scaled.
int test_scaled_frames() {
    auto f    = make_fixture();
    auto comm = sfem::Communicator::world();
    auto sdf  = smesh::create_sdf(comm, 41, 41, 41, -1, -1, -1, 2, 2, 2, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
        return -(z + geom_t(0.3) * x - geom_t(0.2) * y);
    });
    // Every other node in contact.
    auto nodes = sfem::create_host_buffer<idx_t>((f.nnodes + 1) / 2);
    for (ptrdiff_t i = 0; i < (ptrdiff_t)nodes->size(); ++i) nodes->data()[i] = (idx_t)(2 * i);
    sfem::NodeObstacleContact contact(sdf, comm, nodes, f.mesh->points(), f.ndofs, f.ndofs, 2);
    std::vector<real_t> x(f.ndofs, 0);
    contact.update(x.data());

    std::vector<real_t> v(f.ndofs), s(f.ndofs);
    for (ptrdiff_t i = 0; i < f.ndofs; ++i) {
        v[i] = pseudo_random(i, 1);
        s[i] = 1 + real_t(0.5) * pseudo_random(i, 2);
    }
    std::vector<real_t> turned(f.ndofs), out(f.ndofs), sv(f.ndofs), in_place = v;
    contact.to_frame(nullptr, v.data(), turned.data());
    contact.to_frame(s.data(), v.data(), out.data());
    contact.to_frame(s.data(), in_place.data(), in_place.data());
    for (ptrdiff_t i = 0; i < f.ndofs; ++i) {
        SFEM_TEST_ASSERT(out[i] == s[i] * turned[i]);
        SFEM_TEST_ASSERT(in_place[i] == out[i]);
        if ((i / 3) % 2) SFEM_TEST_ASSERT(turned[i] == v[i]);
    }
    for (ptrdiff_t i = 0; i < f.ndofs; ++i) sv[i] = s[i] * v[i];
    contact.from_frame(nullptr, sv.data(), turned.data());
    contact.from_frame(s.data(), v.data(), out.data());
    ptrdiff_t turned_dofs = 0;
    for (ptrdiff_t i = 0; i < f.ndofs; ++i) {
        SFEM_TEST_ASSERT(out[i] == turned[i]);
        if ((i / 3) % 2) {
            SFEM_TEST_ASSERT(out[i] == sv[i]);
        } else {
            turned_dofs += out[i] != sv[i];
        }
    }
    SFEM_TEST_ASSERT(turned_dofs > 0);
    return SFEM_TEST_SUCCESS;
}

// The reaction is the admissible part of the residual, -mu n with mu = max(0, -n . r): here
// max(0, r_z) along +z, nothing tangential.
// What the constraints see of the gap: the shift is a clearance, past the cutoff there is no
// obstacle, and a start inside it is released as the release goes from 0 to 1.
int test_shift_cutoff_release() {
    auto                f = make_fixture();
    const geom_t *const z = f.mesh->points()->data()[2];
    const real_t        shift = 0.05, cutoff = 0.5, sink = 0.2;

    f.contact->set_shift(shift);
    f.contact->set_cutoff(cutoff);
    std::vector<real_t> x(f.ndofs, 0);
    f.contact->update(x.data());
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
        const real_t g = f.contact->gap()->data()[i];
        if (z[i] - shift > cutoff) {
            SFEM_TEST_ASSERT(g >= real_t(sfem::obstacle_unreachable));
        } else {
            SFEM_TEST_ASSERT(std::abs(g - (z[i] - shift)) < 1e-6);
        }
    }

    // Sunk by `sink`, the bottom nodes start inside: released, nothing is; half released, half the
    // starting penetration is still admitted.
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) x[i * 3 + 2] = -sink;
    f.contact->capture_penetration(x.data());
    for (const real_t release : {real_t(0), real_t(0.5), real_t(1)}) {
        f.contact->set_release(release);
        f.contact->update(x.data());
        for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
            const real_t raw = z[i] - sink - shift;
            if (raw > cutoff) continue;
            const real_t p0 = std::max(real_t(0), -raw);
            SFEM_TEST_ASSERT(std::abs(f.contact->gap()->data()[i] - (raw + (1 - release) * p0)) < 1e-6);
        }
        if (release == 0) SFEM_TEST_ASSERT(f.contact->min_gap() > -1e-6);
        if (release == 1) SFEM_TEST_ASSERT(f.contact->min_gap() < -0.1);
    }
    return SFEM_TEST_SUCCESS;
}

int test_reaction() {
    auto                f = make_fixture();
    std::vector<real_t> x(f.ndofs, 0), r(f.ndofs), k(f.ndofs, 1), projected(f.ndofs), reaction(f.ndofs);
    for (ptrdiff_t i = 0; i < f.ndofs; ++i) r[i] = pseudo_random(i, 2);
    f.contact->update(x.data());

    real_t penetration = 0;
    f.contact->kkt_residual(r.data(), k.data(), projected.data(), &penetration);
    f.contact->reaction(reaction.data());

    int pushing = 0;
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
        const real_t mu = std::max(real_t(0), r[i * 3 + 2]);
        SFEM_TEST_ASSERT(std::abs(reaction[i * 3]) < sfem::test::tol(1e-6, 5e-6) * mu + 1e-15);
        SFEM_TEST_ASSERT(std::abs(reaction[i * 3 + 1]) < sfem::test::tol(1e-6, 5e-6) * mu + 1e-15);
        SFEM_TEST_ASSERT(std::abs(reaction[i * 3 + 2] - mu) < 1e-6 * (1 + mu));
        for (int d = 0; d < 3; ++d) {
            SFEM_TEST_ASSERT(std::abs(r[i * 3 + d] - projected[i * 3 + d] - reaction[i * 3 + d]) < sfem::test::tol(1e-12, 2e-7));
        }
        pushing += mu > 0;
    }
    SFEM_TEST_ASSERT(pushing > 0);
    return SFEM_TEST_SUCCESS;
}

// Nodes whose next position x + dt v would be below the plane land on it; the others, and every
// tangential velocity, are left alone.
int test_psd3_removes_the_negative_eigenvalues() {
    // Q diag(2, -1, 0.5) Q^T, Q a rotation: the projection keeps the eigenvectors and the positive
    // eigenvalues and sets the negative one to zero.
    const real_t a = real_t(0.3), b = real_t(-0.7), c = real_t(1.1);
    const real_t Rx[9] = {1, 0, 0, 0, std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a)};
    const real_t Ry[9] = {std::cos(b), 0, std::sin(b), 0, 1, 0, -std::sin(b), 0, std::cos(b)};
    const real_t Rz[9] = {std::cos(c), -std::sin(c), 0, std::sin(c), std::cos(c), 0, 0, 0, 1};
    const auto   mul   = [](const real_t *A, const real_t *B, real_t *C) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
    };
    real_t T[9], Q[9];
    mul(Rx, Ry, T);
    mul(T, Rz, Q);
    const auto build = [&](const real_t *lambda, real_t *A) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                A[i * 3 + j] = 0;
                for (int k = 0; k < 3; ++k) A[i * 3 + j] += Q[i * 3 + k] * lambda[k] * Q[j * 3 + k];
            }
    };
    const real_t full[3] = {2, -1, real_t(0.5)}, kept[3] = {2, 0, real_t(0.5)};
    real_t       A[9], expected[9];
    build(full, A);
    build(kept, expected);
    node_obstacle_psd3(A);
    real_t err = 0;
    for (int i = 0; i < 9; ++i) err = std::max(err, std::abs(A[i] - expected[i]));
    printf("  psd3 %.3g\n", (double)err);
    SFEM_TEST_ASSERT(err < sfem::test::tol(1e-12, 2e-6));
    // A positive semidefinite block is left as it is.
    build(kept, A);
    node_obstacle_psd3(A);
    err = 0;
    for (int i = 0; i < 9; ++i) err = std::max(err, std::abs(A[i] - expected[i]));
    SFEM_TEST_ASSERT(err < sfem::test::tol(1e-12, 5e-6));
    return SFEM_TEST_SUCCESS;
}

int test_project_velocity() {
    auto                f  = make_fixture();
    const real_t        dt = real_t(0.1);
    std::vector<real_t> x(f.ndofs, 0), v(f.ndofs), v0(f.ndofs);
    const geom_t *const z = f.mesh->points()->data()[2];
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
        v[i * 3]     = pseudo_random(i, 3);
        v[i * 3 + 1] = pseudo_random(i, 4);
        v[i * 3 + 2] = -(z[i] + real_t(0.05) * pseudo_random(i, 5)) / dt;
    }
    v0 = v;
    f.contact->project_velocity(x.data(), v.data(), dt);

    // The sampled normal is the plane's to the grid's float precision, so a landing node's
    // tangential velocity moves by that much of its correction.
    int landed = 0;
    for (ptrdiff_t i = 0; i < f.nnodes; ++i) {
        if (z[i] + dt * v0[i * 3 + 2] < 0) {
            SFEM_TEST_ASSERT(std::abs(z[i] + dt * v[i * 3 + 2]) < 1e-6);
            SFEM_TEST_ASSERT(std::abs(v[i * 3] - v0[i * 3]) < 1e-5);
            SFEM_TEST_ASSERT(std::abs(v[i * 3 + 1] - v0[i * 3 + 1]) < 1e-5);
            landed++;
        } else {
            for (int d = 0; d < 3; ++d) SFEM_TEST_ASSERT(v[i * 3 + d] == v0[i * 3 + d]);
        }
    }
    SFEM_TEST_ASSERT(landed > 0 && landed < f.nnodes);
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_CUDA
namespace {
    std::vector<real_t> host_copy(const real_t *const device, const ptrdiff_t n) {
        auto h = smesh::to_host(sfem::Buffer<real_t>::wrap(n, const_cast<real_t *>(device), sfem::MEMORY_SPACE_DEVICE));
        return std::vector<real_t>(h->data(), h->data() + n);
    }

    real_t worst(const std::vector<real_t> &a, const std::vector<real_t> &b) {
        real_t w = 0, scale = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            w     = std::max(w, std::abs(a[i] - b[i]));
            scale = std::max(scale, std::abs(a[i]));
        }
        return w / std::max(scale, real_t(1e-300));
    }
}  // namespace

// Every operation on the device against the host, on a sphere where normals and curvature vary
// from node to node and some nodes start inside; `held` with nodes constrained in one dof, two and all.
int test_device_matches_host_of(const bool held) {
    auto comm = sfem::Communicator::world();
    auto mesh = sfem::Mesh::create_hex8_cube(comm, 4, 4, 4, 0, 0, 0, 1, 1, 1);
    auto fs   = sfem::FunctionSpace::create(mesh, 3);
    const ptrdiff_t nnodes = mesh->n_nodes(), ndofs = 3 * nnodes;

    // A ball of radius 0.6 about (0.5, 0.5, -0.4), positive inside: its top cuts the block's base.
    auto sdf = smesh::create_sdf(comm, 61, 61, 61, -1, -1, -1.5, 2, 2, 1.5, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
        return geom_t(0.6) - std::sqrt((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5) + (z + 0.4) * (z + 0.4));
    });
    auto nodes = sfem::create_host_buffer<idx_t>(nnodes);
    for (ptrdiff_t i = 0; i < nnodes; ++i) nodes->data()[i] = (idx_t)i;
    sfem::NodeObstacleContact host(sdf, comm, nodes, mesh->points(), ndofs, ndofs, 2);
    sfem::NodeObstacleContact device(sdf, comm, nodes, mesh->points(), ndofs, ndofs, 2, sfem::EXECUTION_SPACE_DEVICE);
    if (held) {
        auto mask = sfem::create_host_buffer<mask_t>(sfem::mask_count(ndofs));
        for (ptrdiff_t i = 0; i < nnodes; ++i) {
            for (int d = 0; d < 3; ++d) {
                if (((i % 8) >> d) & 1) sfem::mask_set(3 * i + d, mask->data());
            }
        }
        host.set_constrained(mask->data());
        device.set_constrained(mask->data());
    }

    auto to_device = [](const std::vector<real_t> &h) {
        return smesh::to_device(sfem::Buffer<real_t>::wrap(h.size(), const_cast<real_t *>(h.data())));
    };

    std::vector<real_t> x(ndofs), r(ndofs), k(ndofs), v(ndofs);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        x[i] = real_t(0.05) * pseudo_random(i, 1);
        r[i] = pseudo_random(i, 2);
        k[i] = 1 + real_t(0.5) * pseudo_random(i, 3);
        v[i] = pseudo_random(i, 4);
    }
    auto dx = to_device(x), dr = to_device(r), dk = to_device(k), dv = to_device(v);

    host.update(x.data());
    device.update(dx->data());
    const real_t g = worst(std::vector<real_t>(host.gap()->data(), host.gap()->data() + nnodes), host_copy(device.gap()->data(), nnodes));
    // The gap in the free dofs is the obstacle's over the normal's free part, and so is its rounding.
    real_t magnified = 1;
    for (ptrdiff_t i = 0; i < nnodes; ++i) {
        const real_t of_obstacle = std::abs(host.sampled_gap()->data()[i]);
        if (of_obstacle > 0) magnified = std::max(magnified, std::abs(host.gap()->data()[i]) / of_obstacle);
    }
    printf("  gap %.3g, magnified by %.3g\n", (double)g, (double)magnified);
    SFEM_TEST_ASSERT(g < sfem::test::tol(1e-12, 9e-6 * magnified));

    std::vector<real_t> w = v;
    auto                dw = to_device(v);
    host.to_frame(k.data(), w.data(), w.data());
    device.to_frame(dk->data(), dw->data(), dw->data());
    SFEM_TEST_ASSERT(worst(w, host_copy(dw->data(), ndofs)) < sfem::test::tol(1e-12, 4e-6));
    host.from_frame(k.data(), w.data(), w.data());
    device.from_frame(dk->data(), dw->data(), dw->data());
    SFEM_TEST_ASSERT(worst(w, host_copy(dw->data(), ndofs)) < sfem::test::tol(1e-12, 4e-6));

    std::vector<real_t> projected(ndofs);
    auto                dprojected = to_device(projected);
    real_t              pen_h = 0, pen_d = 0;
    const real_t        kkt_h = host.kkt_residual(r.data(), k.data(), projected.data(), &pen_h);
    const real_t        kkt_d = device.kkt_residual(dr->data(), dk->data(), dprojected->data(), &pen_d);
    printf("  kkt %.12g / %.12g, penetration %.6g / %.6g\n", (double)kkt_h, (double)kkt_d, (double)pen_h, (double)pen_d);
    SFEM_TEST_ASSERT(pen_h > 0);
    SFEM_TEST_ASSERT(std::abs(kkt_h - kkt_d) <= sfem::test::tol(1e-12, 3e-6) * kkt_h && std::abs(pen_h - pen_d) <= sfem::test::tol(1e-12, 1e-5) * pen_h);
    SFEM_TEST_ASSERT(worst(projected, host_copy(dprojected->data(), ndofs)) < sfem::test::tol(1e-12, 6e-6));

    std::vector<real_t> reaction(ndofs);
    auto                dreaction = to_device(reaction);
    host.reaction(reaction.data());
    device.reaction(dreaction->data());
    SFEM_TEST_ASSERT(worst(reaction, host_copy(dreaction->data(), ndofs)) < sfem::test::tol(1e-12, 7e-6));

    std::vector<real_t> ub(ndofs);
    auto                dub = to_device(ub);
    host.upper_bound(real_t(1), x.data(), ub.data());
    device.upper_bound(real_t(1), dx->data(), dub->data());
    SFEM_TEST_ASSERT(worst(ub, host_copy(dub->data(), ndofs)) < sfem::test::tol(1e-12, 9e-6 * magnified));

    std::vector<real_t> scale(ndofs), inverse = k, scaled(ndofs);
    auto                dscale = to_device(scale), dinverse = to_device(k), dscaled = to_device(scaled);
    host.scaling(ub.data(), inverse.data(), scale.data(), scaled.data());
    device.scaling(dub->data(), dinverse->data(), dscale->data(), dscaled->data());
    SFEM_TEST_ASSERT(worst(scale, host_copy(dscale->data(), ndofs)) < sfem::test::tol(1e-12, 1e-6));
    SFEM_TEST_ASSERT(worst(inverse, host_copy(dinverse->data(), ndofs)) < sfem::test::tol(1e-12, 1e-6));
    SFEM_TEST_ASSERT(worst(scaled, host_copy(dscaled->data(), ndofs)) < sfem::test::tol(1e-12, 9e-6 * magnified));

    // The curvature into the diagonal blocks of the node graph's BSR values, whole and without its
    // negative eigenvalues.
    auto graph = fs->node_to_node_graph();
    auto dgraph_rowptr = smesh::to_device(graph->rowptr());
    auto dgraph_colidx = smesh::to_device(graph->colidx());
    real_t whole = 0;  // the largest entry before a projection
    for (const int mode : {NODE_OBSTACLE_CURVATURE_FULL, NODE_OBSTACLE_CURVATURE_PSD}) {
        std::vector<real_t> values(graph->nnz() * 9, 0);
        auto                dvalues = to_device(values);
        host.add_curvature(x.data(),
                           r.data(),
                           k.data(),
                           mode,
                           1,
                           graph->rowptr()->data(),
                           graph->colidx()->data(),
                           smesh::SMESH_DEFAULT,
                           values.data());
        device.add_curvature(dx->data(),
                             dr->data(),
                             dk->data(),
                             mode,
                             1,
                             dgraph_rowptr->data(),
                             dgraph_colidx->data(),
                             smesh::SMESH_DEFAULT,
                             dvalues->data());
        const real_t c = worst(values, host_copy(dvalues->data(), values.size()));
        real_t       largest = 0;
        for (const real_t v : values) largest = std::max(largest, std::abs(v));
        if (mode == NODE_OBSTACLE_CURVATURE_FULL) whole = largest;
        printf("  curvature (mode %d) %.3g, largest entry %.3g\n", mode, (double)c, (double)largest);
        // Projected, each block's zero eigenvalue (along the normal) lands on either side of zero
        // with the last bits of the eigensolve, and is clamped or kept.
        // Little is left of a block that the projection removes: its rounding is that of the whole.
        SFEM_TEST_ASSERT(c * largest < sfem::test::tol(mode == NODE_OBSTACLE_CURVATURE_PSD ? 5e-14 : 1e-12, 2e-4) * whole);
#if !SFEM_REAL_T_IS_FLOAT32
        // Into a tangent stored in single precision: the host's double values, rounded.
        auto hsingle = sfem::create_host_buffer<float>(values.size());
        std::fill(hsingle->data(), hsingle->data() + values.size(), 0.f);
        auto dsingle = smesh::to_device(hsingle);
        device.add_curvature(dx->data(),
                             dr->data(),
                             dk->data(),
                             mode,
                             1,
                             dgraph_rowptr->data(),
                             dgraph_colidx->data(),
                             smesh::SMESH_FLOAT32,
                             dsingle->data());
        auto   single = smesh::to_host(dsingle);
        real_t vmax = 0, verr = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            vmax = std::max(vmax, std::abs(values[i]));
            verr = std::max(verr, std::abs(real_t(single->data()[i]) - values[i]));
        }
        printf("  curvature into single precision %.3g\n", (double)(verr / vmax));
        SFEM_TEST_ASSERT(vmax > 0 && verr <= std::numeric_limits<float>::epsilon() * vmax);
#endif
    }

    std::vector<real_t> field(ndofs);
    auto                dfield = to_device(field);
    host.gap_field(field.data());
    device.gap_field(dfield->data());
    SFEM_TEST_ASSERT(worst(field, host_copy(dfield->data(), ndofs)) < sfem::test::tol(1e-12, 8e-6));

    std::vector<real_t> vh = v;
    host.project_velocity(x.data(), vh.data(), real_t(0.1));
    device.project_velocity(dx->data(), dv->data(), real_t(0.1));
    SFEM_TEST_ASSERT(worst(vh, host_copy(dv->data(), ndofs)) < sfem::test::tol(1e-12, 3e-6));

    // The gap with a clearance, a cutoff and half of the start's penetration released.
    for (auto *c : {&host, &device}) {
        c->set_shift(real_t(0.01));
        c->set_cutoff(real_t(0.2));
    }
    host.capture_penetration(x.data());
    device.capture_penetration(dx->data());
    host.set_release(real_t(0.5));
    device.set_release(real_t(0.5));
    host.update(x.data());
    device.update(dx->data());
    const real_t go = worst(std::vector<real_t>(host.gap()->data(), host.gap()->data() + nnodes), host_copy(device.gap()->data(), nnodes));
    printf("  offset gap %.3g\n", (double)go);
    SFEM_TEST_ASSERT(go < sfem::test::tol(1e-12, 2e-10 * magnified));
    return SFEM_TEST_SUCCESS;
}

int test_device_matches_host() {
    for (const bool held : {false, true}) SFEM_TEST_ASSERT(test_device_matches_host_of(held) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// The union of two grids on the device against the host: gaps and the vectors to the surface.
int test_union_device_matches_host() {
    auto            comm   = sfem::Communicator::world();
    auto            mesh   = sfem::Mesh::create_hex8_cube(comm, 4, 4, 4, 0, 0, real_t(0.1), 1, 1, real_t(1.1));
    const ptrdiff_t nnodes = mesh->n_nodes(), ndofs = 3 * nnodes;
    auto            nodes  = sfem::create_host_buffer<idx_t>(nnodes);
    for (ptrdiff_t i = 0; i < nnodes; ++i) nodes->data()[i] = (idx_t)i;
    sfem::NodeObstacleContact host(two_half_spaces(comm), comm, nodes, mesh->points(), ndofs, ndofs, 2);
    sfem::NodeObstacleContact device(two_half_spaces(comm), comm, nodes, mesh->points(), ndofs, ndofs, 2, sfem::EXECUTION_SPACE_DEVICE);

    std::vector<real_t> x(ndofs);
    for (ptrdiff_t i = 0; i < ndofs; ++i) x[i] = real_t(0.05) * pseudo_random(i, 5);
    auto dx = smesh::to_device(sfem::Buffer<real_t>::wrap(x.size(), x.data()));
    host.update(x.data());
    device.update(dx->data());
    const real_t g = worst(std::vector<real_t>(host.gap()->data(), host.gap()->data() + nnodes), host_copy(device.gap()->data(), nnodes));

    std::vector<real_t> field(ndofs);
    auto                dfield = smesh::to_device(sfem::Buffer<real_t>::wrap(field.size(), field.data()));
    host.gap_field(field.data());
    device.gap_field(dfield->data());
    const real_t f = worst(field, host_copy(dfield->data(), ndofs));
    printf("  union gap %.3g, gap field %.3g\n", (double)g, (double)f);
    SFEM_TEST_ASSERT(g < sfem::test::tol(1e-12, 1e-5) && f < sfem::test::tol(1e-12, 1e-5));
    return SFEM_TEST_SUCCESS;
}
#endif

// NodeObstacleStep with qp_capped_projects and Newton managing the projection (tangent_projection:
// on_failure): a QP that max_it stopped on the tangent itself reports negative curvature, for
// Newton to repeat the iteration projected, and returns without its fallbacks; one that carries
// the boundary's increment (set_carries_increment, dx nonzero on the constrained dofs), which Newton takes whole, falls
// back (the curvature projected) as without the option. With qp_accept_capped too, capped_projects
// comes first, and on the projected tangent the capped QP is the step. The cube of the Newton
// tests, stretched along x, above the half-space z < -0.1, its QP capped at one iteration.
int test_capped_qp_projects() {
    auto            p    = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
    auto            comm = sfem::Communicator::world();
    const ptrdiff_t n    = p.fs->n_dofs();
    auto            sdf  = smesh::create_sdf(comm, 41, 41, 41, -1, -1, -1, 2, 2, 2, [](const geom_t, const geom_t, const geom_t z) -> geom_t {
        return -z - geom_t(0.1);
    });
    auto nodes = sfem::create_host_buffer<idx_t>(p.mesh->n_nodes());
    for (ptrdiff_t i = 0; i < p.mesh->n_nodes(); ++i) nodes->data()[i] = (idx_t)i;
    auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, nodes, p.mesh->points(), n, n, 2);

    auto r  = sfem::create_host_buffer<real_t>(n);
    auto dx = sfem::create_host_buffer<real_t>(n);
    p.f->gradient(p.x->data(), r->data());
    p.f->set_value_to_constrained_dofs(0, r->data());

    sfem::StepContext context;
    context.dt = 1;
    // {capped_projects, accept_capped, increment carried, projected}: negative curvature, fallback.
    const bool cases[][6] = {{false, false, false, false, false, true},
                             {true, false, false, false, true, false},
                             {true, false, true, false, false, true},
                             {true, true, false, false, true, false},
                             {true, true, false, true, false, false}};
    for (const auto &c : cases) {
        sfem::NodeObstacleStepOptions options;
        options.qp_max_it          = 1;
        options.qp_capped_projects = c[0];
        options.qp_accept_capped   = c[1];
        auto step                  = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
        SFEM_TEST_ASSERT(step != nullptr);
        step->set_tangent_projection(c[3]);
        SFEM_TEST_ASSERT(step->begin_step(context) == SFEM_SUCCESS);
        step->measure(p.x->data(), r->data());
        SFEM_TEST_ASSERT(step->linearize(p.x->data(), r->data()) == SFEM_SUCCESS);
        std::fill(dx->data(), dx->data() + n, real_t(0));
        if (c[2]) p.f->set_value_to_constrained_dofs(real_t(0.01), dx->data());
        step->set_carries_increment(c[2]);
        const int status = step->solve(p.x->data(), r->data(), dx->data());
        step->set_carries_increment(false);
        printf("  capped_projects %d, accept_capped %d, increment %d, projected %d: negative curvature %d, curvature projected "
               "%d\n",
               c[0],
               c[1],
               c[2],
               c[3],
               step->met_negative_curvature(),
               step->projected_curvature());
        SFEM_TEST_ASSERT(status != SFEM_SUCCESS);
        SFEM_TEST_ASSERT(step->met_negative_curvature() == c[4]);
        SFEM_TEST_ASSERT(step->projected_curvature() == c[5]);
    }
    return SFEM_TEST_SUCCESS;
}

// NodeObstacleStep with Newton managing the projection (tangent_projection: on_failure): a QP that
// meets negative curvature on the tangent itself returns without its fallbacks, for Newton to
// repeat the iteration projected; one that carries the boundary's increment, which Newton takes
// whole, falls back (the curvature projected). The cube of the Newton tests above a ball of radius
// 1/4, every node pushed against it by a reaction of 10: the ball's curvature, -10 (I - n n^T) /
// |x - c| at each node, outweighs the material's tangent.
int test_negative_curvature_increment_falls_back() {
    auto            p    = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
    auto            comm = sfem::Communicator::world();
    const ptrdiff_t n    = p.fs->n_dofs();
    const geom_t    c[3] = {geom_t(0.5), geom_t(0.5), geom_t(-0.3)};
    auto sdf = smesh::create_sdf(comm, 41, 41, 41, -1, -1, -1, 2, 2, 2, [c](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
        return geom_t(0.25) - std::sqrt((x - c[0]) * (x - c[0]) + (y - c[1]) * (y - c[1]) + (z - c[2]) * (z - c[2]));
    });
    auto nodes = sfem::create_host_buffer<idx_t>(p.mesh->n_nodes());
    for (ptrdiff_t i = 0; i < p.mesh->n_nodes(); ++i) nodes->data()[i] = (idx_t)i;
    auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, nodes, p.mesh->points(), n, n, 2);

    // r = -mu n at every node, n the unit gradient of the SDF (towards the ball's centre).
    auto                 r      = sfem::create_host_buffer<real_t>(n);
    auto                 dx     = sfem::create_host_buffer<real_t>(n);
    const geom_t *const *points = p.mesh->points()->data();
    for (ptrdiff_t i = 0; i < p.mesh->n_nodes(); ++i) {
        real_t d[3], norm = 0;
        for (int k = 0; k < 3; ++k) {
            d[k] = points[k][i] + p.x->data()[i * 3 + k] - c[k];
            norm += d[k] * d[k];
        }
        for (int k = 0; k < 3; ++k) r->data()[i * 3 + k] = 10 * d[k] / std::sqrt(norm);
    }
    p.f->set_value_to_constrained_dofs(0, r->data());

    sfem::StepContext context;
    context.dt = 1;
    for (const int k : {0, 1, 2, 3}) {
        const bool                    increment = k % 2;
        sfem::NodeObstacleStepOptions options;
        options.qp_solver = k < 2 ? sfem::ObstacleQP::MPRGP : sfem::ObstacleQP::MULTIGRID;
        auto step         = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
        SFEM_TEST_ASSERT(step != nullptr);
        step->set_tangent_projection(false);
        SFEM_TEST_ASSERT(step->begin_step(context) == SFEM_SUCCESS);
        step->measure(p.x->data(), r->data());
        SFEM_TEST_ASSERT(step->linearize(p.x->data(), r->data()) == SFEM_SUCCESS);
        std::fill(dx->data(), dx->data() + n, real_t(0));
        if (increment) p.f->set_value_to_constrained_dofs(real_t(0.01), dx->data());
        step->set_carries_increment(increment);
        step->solve(p.x->data(), r->data(), dx->data());
        step->set_carries_increment(false);
        double largest = 0;
        for (ptrdiff_t i = 0; i < n; ++i) largest = std::max(largest, std::abs(double(dx->data()[i])));
        printf("  %s, increment %d: negative curvature %d, curvature projected %d, the step at most %g\n",
               k < 2 ? "MPRGP" : "multigrid",
               increment,
               step->met_negative_curvature(),
               step->projected_curvature(),
               largest);
        // Met before the step runs away along it.
        SFEM_TEST_ASSERT(largest < 100);
        SFEM_TEST_ASSERT(step->met_negative_curvature());
        SFEM_TEST_ASSERT(step->projected_curvature() == increment);
    }
    return SFEM_TEST_SUCCESS;
}

// The step's QP by multigrid. A cube clamped at x = 0 and held along x at x = 1, over a ball whose top is inside it, from
// a state out of equilibrium. Its solution is MPRGP's, with contact nodes that are clamped in one component or in all, too:
// it keeps the clamps and the bounds, and what the reactions leave of the gradient is within the tolerance.
int test_multigrid_qp() {
    auto comm = sfem::Communicator::world();
    // Closer to the clamped face where that is to be in contact: its nodes are held along x, the normal is not across it.
    const auto ball = [comm](const geom_t centre) {
        return smesh::create_sdf(
                comm, 81, 81, 81, -1, -1, -1.5, 2, 2, 1.5, [centre](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                    return geom_t(0.6) - std::sqrt((x - centre) * (x - centre) + (y - 0.5) * (y - 0.5) + (z + 0.53) * (z + 0.53));
                });
    };
    const decltype(ball(0))           sdfs[2] = {ball(0.7), ball(0.92)};
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        for (const bool clamped : {false, true}) {
            auto            p = sfem::test::make_cube_problem("LinearElasticity", 12, real_t(0.02), es);
            const ptrdiff_t n = p.fs->n_dofs(), n_nodes = p.mesh->n_nodes();
            const auto      points = p.mesh->points()->data();
            ptrdiff_t       size   = 0;
            auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                if (clamped || (points[0][i] > 0.01 && points[0][i] < 0.99)) nodes->data()[size++] = (idx_t)i;
            }
            auto on = sfem::create_host_buffer<idx_t>(size);
            std::copy(nodes->data(), nodes->data() + size, on->data());
            auto contact = std::make_shared<sfem::NodeObstacleContact>(sdfs[clamped], comm, on, p.mesh->points(), n, n, 2, es);
            auto blas    = sfem::blas<real_t>(es);
            auto r       = sfem::create_buffer<real_t>(n, es);
            p.f->gradient(p.x->data(), r->data());
            p.f->set_value_to_constrained_dofs(0, r->data());
            auto mask = sfem::create_buffer<mask_t>(sfem::mask_count(n), es);
            p.f->constraints_mask(mask->data());
            const auto held = on_host(mask);

            std::vector<real_t> of[2];
            for (const auto solver : {sfem::ObstacleQP::MPRGP, sfem::ObstacleQP::MULTIGRID}) {
                sfem::NodeObstacleStepOptions options;
                options.qp_solver = solver;
                options.curvature = false;
                options.atol      = 0;
                options.rtol      = sfem::by_precision<real_t>(1e-8, 1e-4);
                auto step         = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
                SFEM_TEST_ASSERT(step != nullptr);
                sfem::StepContext context;
                context.dt = 1;
                SFEM_TEST_ASSERT(step->begin_step(context) == SFEM_SUCCESS);
                const auto measure = step->measure(p.x->data(), r->data());
                SFEM_TEST_ASSERT(step->linearize(p.x->data(), r->data()) == SFEM_SUCCESS);
                auto dx = sfem::create_buffer<real_t>(n, es);
                if (clamped) p.f->set_value_to_constrained_dofs(real_t(0.01), dx->data());
                const auto          lift = on_host(dx);
                std::vector<real_t> start(lift->data(), lift->data() + n);
                SFEM_TEST_ASSERT(step->solve(p.x->data(), r->data(), dx->data()) == SFEM_SUCCESS);

                // g = K dx + r
                auto g = sfem::create_buffer<real_t>(n, es);
                p.op->apply(p.x->data(), dx->data(), g->data());
                blas->axpy(n, 1, r->data(), g->data());
                p.f->set_value_to_constrained_dofs(0, g->data());
                const auto          h_g = on_host(g), h_dx = on_host(dx), gap = on_host(contact->sampled_gap());
                std::vector<real_t> normal[3];
                for (int d = 0; d < 3; ++d) {
                    auto row = sfem::create_buffer<real_t>(size, es);
                    blas->copy(size, contact->sampled_normal(d), row->data());
                    const auto h = on_host(row);
                    normal[d].assign(h->data(), h->data() + size);
                }
                double    past = 0, left = 0;
                ptrdiff_t active = 0, active_held = 0;
                for (ptrdiff_t i = 0; i < n; ++i) {
                    if (sfem::mask_get(i, held->data())) SFEM_TEST_ASSERT(h_dx->data()[i] == start[i]);
                }
                for (ptrdiff_t k = 0; k < size; ++k) {
                    const ptrdiff_t i    = 3 * ptrdiff_t(on->data()[k]);
                    double          over = -gap->data()[k], push = 0, length = 0;
                    bool            in_part = false;
                    for (int d = 0; d < 3; ++d) {
                        const double m = normal[d][k];
                        over += m * h_dx->data()[i + d];
                        if (sfem::mask_get(i + d, held->data())) {
                            in_part = true;
                            continue;
                        }
                        push += m * h_g->data()[i + d];
                        length += m * m;
                    }
                    if (length < 1e-6) continue;
                    past = std::max(past, over);
                    if (over < -sfem::test::tol(1e-9, 1e-5) || push > 0) continue;
                    ++active;
                    active_held += in_part;
                    for (int d = 0; d < 3; ++d) {
                        if (!sfem::mask_get(i + d, held->data())) h_g->data()[i + d] -= real_t(push / length * normal[d][k]);
                    }
                }
                for (ptrdiff_t i = 0; i < n; ++i) left += double(h_g->data()[i]) * h_g->data()[i];
                left = std::sqrt(left) / measure.reference;
                printf("  %s, %s, %s: %d iterations, %td of %td nodes active, %td of them held in part, past the bounds by %.1e, "
                       "|g_P| %.1e of the "
                       "forces\n",
                       es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
                       clamped ? "clamped nodes in contact" : "none of them in contact",
                       solver == sfem::ObstacleQP::MPRGP ? "MPRGP" : "multigrid",
                       step->iterations(),
                       active,
                       size,
                       active_held,
                       past,
                       left);
                SFEM_TEST_ASSERT(active > 5 && (active_held > 0) == clamped);
                SFEM_TEST_ASSERT(past < sfem::test::tol(1e-12, 1e-6));
                SFEM_TEST_ASSERT(left < 2 * double(options.rtol));
                if (solver == sfem::ObstacleQP::MULTIGRID) SFEM_TEST_ASSERT(step->iterations() < 60);
                of[int(solver)].assign(h_dx->data(), h_dx->data() + n);
            }
            double most = 0, largest = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                most    = std::max(most, std::abs(double(of[0][i]) - of[1][i]));
                largest = std::max(largest, std::abs(double(of[0][i])));
            }
            printf("  the two differ by %.1e of the step\n", most / largest);
            SFEM_TEST_ASSERT(most < sfem::test::tol(1e-6, 1e-2) * largest);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A constraint released between two solves of the same step: the nodes it held come to have bounds and coarse functions, and
// the step is that of one that never had it.
int test_multigrid_released_constraint() {
    auto comm = sfem::Communicator::world();
    auto sdf  = smesh::create_sdf(
            comm, 81, 81, 81, -1, -1, -1.5, 2, 2, 1.5, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                return geom_t(0.6) - std::sqrt((x - 0.7) * (x - 0.7) + (y - 0.5) * (y - 0.5) + (z + 0.53) * (z + 0.53));
            });
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        auto            p = sfem::test::make_cube_problem("LinearElasticity", 10, real_t(0.02), es);
        const ptrdiff_t n = p.fs->n_dofs(), n_nodes = p.mesh->n_nodes();
        const auto      points = p.mesh->points()->data();
        auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
        ptrdiff_t       size   = 0;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            if (points[0][i] > 0.01 && points[0][i] < 0.99 && points[2][i] < 0.01) nodes->data()[size++] = (idx_t)i;
        }
        auto on = sfem::create_host_buffer<idx_t>(size);
        std::copy(nodes->data(), nodes->data() + size, on->data());
        auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, p.mesh->points(), n, n, 2, es);
        auto bottom  = sfem::Sideset::create_from_selector(
                p.mesh, [](const geom_t, const geom_t, const geom_t z) -> bool { return std::abs(z) < 1e-8; });
        auto grip = sfem::create_dirichlet_conditions(p.fs,
                                                      {{.sidesets = {bottom}, .value = 0, .component = 0},
                                                       {.sidesets = {bottom}, .value = 0, .component = 1},
                                                       {.sidesets = {bottom}, .value = 0, .component = 2}},
                                                      es);

        const auto                    blas = sfem::blas<real_t>(es);
        sfem::NodeObstacleStepOptions options;
        options.qp_solver = sfem::ObstacleQP::MULTIGRID;
        options.curvature = false;
        options.atol      = 0;
        options.rtol      = sfem::by_precision<real_t>(1e-8, 1e-4);
        auto       r      = sfem::create_buffer<real_t>(n, es);
        const auto solve  = [&](sfem::NodeObstacleStep &step) {
            auto dx = sfem::create_buffer<real_t>(n, es);
            blas->zeros(n, r->data());
            p.f->gradient(p.x->data(), r->data());
            p.f->set_value_to_constrained_dofs(0, r->data());
            step.measure(p.x->data(), r->data());
            const bool ok = step.linearize(p.x->data(), r->data()) == SFEM_SUCCESS &&
                            step.solve(p.x->data(), r->data(), dx->data()) == SFEM_SUCCESS;
            return ok ? on_host(dx) : nullptr;
        };
        sfem::StepContext context;
        context.dt = 1;
        p.f->add_constraint(grip);
        auto step = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
        SFEM_TEST_ASSERT(step != nullptr && step->begin_step(context) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(solve(*step) != nullptr);
        p.f->remove_constraint(grip);
        const auto released = solve(*step);
        auto       fresh    = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
        SFEM_TEST_ASSERT(fresh != nullptr && fresh->begin_step(context) == SFEM_SUCCESS);
        const auto never = solve(*fresh);
        SFEM_TEST_ASSERT(released != nullptr && never != nullptr);
        double most = 0, largest = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            most    = std::max(most, std::abs(double(released->data()[i]) - never->data()[i]));
            largest = std::max(largest, std::abs(double(never->data()[i])));
        }
        printf("  %s: %d iterations after the release, %d without the constraint, %.1e of the step apart\n",
               es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
               step->iterations(),
               fresh->iterations(),
               most / largest);
        SFEM_TEST_ASSERT(most < sfem::test::tol(1e-6, 1e-2) * largest);
    }
    return SFEM_TEST_SUCCESS;
}

// ObstacleQP::CYCLE on a rubber cube over a ball whose top is inside it, from a state out of equilibrium: one solve goes to
// the solution that Newton with MPRGP finds. A cycle that stops short, or at once, hands the step on to the QP, which gets
// there, too, and one with no tolerance ends where rounding leaves nothing to gain. A move of the boundary that would squash
// the elements next to it is the QP's, a small one the cycle's; the contact is left where the solve began. In HEX8 and
// in TET4.
int test_cycle_of(const bool tetrahedra) {
    auto comm = sfem::Communicator::world();
    auto sdf  = smesh::create_sdf(
            comm, 81, 81, 81, -1, -1, -1.5, 2, 2, 1.5, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                return geom_t(0.6) - std::sqrt((x - 0.7) * (x - 0.7) + (y - 0.5) * (y - 0.5) + (z + 0.53) * (z + 0.53));
            });
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        auto            p = sfem::test::make_cube_problem("NeoHookeanOgden", 10, real_t(0.02), es, tetrahedra);
        const ptrdiff_t n = p.fs->n_dofs(), n_nodes = p.mesh->n_nodes();
        const auto      points = p.mesh->points()->data();
        const auto      blas   = sfem::blas<real_t>(es);
        auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
        ptrdiff_t       size   = 0;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            if (points[0][i] > 0.01 && points[0][i] < 0.99) nodes->data()[size++] = (idx_t)i;
        }
        auto on = sfem::create_host_buffer<idx_t>(size);
        std::copy(nodes->data(), nodes->data() + size, on->data());
        auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, p.mesh->points(), n, n, 2, es);

        sfem::StepContext context;
        context.dt = 1;
        sfem::NodeObstacleStepOptions options;
        options.atol        = 0;
        options.rtol        = sfem::by_precision<real_t>(1e-8, 1e-4);
        options.gap_tol     = sfem::by_precision<real_t>(1e-9, 1e-5);
        auto       r        = sfem::create_buffer<real_t>(n, es);
        const auto residual = [&](const real_t *const x) {
            p.f->update(x);
            blas->zeros(n, r->data());
            p.f->gradient(x, r->data());
            p.f->set_value_to_constrained_dofs(0, r->data());
        };
        struct Run {
            sfem::SharedBuffer<real_t> x;
            int                        by_cycle{0}, by_qp{0}, failed{0}, iterations{0};
        };
        // Newton's iterations with whole steps; null where they do not get there.
        const auto newton = [&](const sfem::ObstacleQP solver, const int most) {
            Run ret;
            options.qp_solver    = solver;
            options.cycle.max_it = most;
            auto step            = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
            if (!step || step->begin_step(context) != SFEM_SUCCESS) return ret;
            auto x = sfem::create_buffer<real_t>(n, es), dx = sfem::create_buffer<real_t>(n, es);
            blas->copy(n, p.x->data(), x->data());
            real_t tol = 0;
            for (int it = 0; it < 30; ++it) {
                residual(x->data());
                const auto measure = step->measure(x->data(), r->data());
                if (it == 0) tol = options.rtol * measure.reference;
                if (measure.value <= tol && measure.admissible) {
                    ret.x = on_host(x);
                    return ret;
                }
                blas->zeros(n, dx->data());
                if (step->linearize(x->data(), r->data()) != SFEM_SUCCESS) return ret;
                ret.failed += step->solve(x->data(), r->data(), dx->data()) != SFEM_SUCCESS;
                (step->solved_nonlinear() ? ret.by_cycle : ret.by_qp)++;
                ret.iterations += step->iterations();
                blas->axpy(n, 1, dx->data(), x->data());
            }
            return ret;
        };
        const std::string about =
                std::string(es == sfem::EXECUTION_SPACE_HOST ? "host" : "device") + (tetrahedra ? ", TET4" : ", HEX8");
        const char *const name  = about.c_str();
        const int         most  = options.cycle.max_it;
        const Run         mprgp = newton(sfem::ObstacleQP::MPRGP, most);
        SFEM_TEST_ASSERT(mprgp.x != nullptr);
        for (const int stop : {most, 3, 0}) {
            const Run run = newton(sfem::ObstacleQP::CYCLE, stop);
            SFEM_TEST_ASSERT(run.x != nullptr);
            double apart = 0, largest = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                apart   = std::max(apart, std::abs(double(run.x->data()[i]) - mprgp.x->data()[i]));
                largest = std::max(largest, std::abs(double(mprgp.x->data()[i])));
            }
            printf("  %s, %s: %d solves by cycles, %d by the QP, %d iterations (MPRGP %d solves), %.1e apart\n",
                   name,
                   stop == most ? "to the end"
                   : stop > 0   ? "stopped after 3"
                                : "stopped at once",
                   run.by_cycle,
                   run.by_qp,
                   run.iterations,
                   mprgp.by_qp,
                   apart / largest);
            SFEM_TEST_ASSERT(mprgp.by_cycle == 0 && run.by_cycle == (stop > 0));
            SFEM_TEST_ASSERT((run.by_qp == 0) == (stop == most) && run.failed == (stop == 3));
            SFEM_TEST_ASSERT(apart < sfem::test::tol(1e-6, 1e-2) * largest);
        }

        // With no tolerance.
        {
            auto exact      = options;
            exact.rtol      = 0;
            exact.qp_solver = sfem::ObstacleQP::CYCLE;
            exact.cycle     = {};
            auto step       = sfem::NodeObstacleStep::create(p.f, contact, nullptr, exact);
            SFEM_TEST_ASSERT(step != nullptr && step->begin_step(context) == SFEM_SUCCESS);
            residual(p.x->data());
            step->measure(p.x->data(), r->data());
            auto dx = sfem::create_buffer<real_t>(n, es);
            SFEM_TEST_ASSERT(step->linearize(p.x->data(), r->data()) == SFEM_SUCCESS);
            const int status = step->solve(p.x->data(), r->data(), dx->data());
            printf("  %s, without a tolerance: %d iterations, status %d\n", name, step->iterations(), status);
            SFEM_TEST_ASSERT(status == SFEM_SUCCESS && step->solved_nonlinear() && step->iterations() < 100);
        }

        // The boundary's increment, a tenth of an element and three.
        options.qp_solver    = sfem::ObstacleQP::CYCLE;
        options.cycle.max_it = most;
        for (const real_t increment : {real_t(0.01), real_t(0.3)}) {
            auto step = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
            SFEM_TEST_ASSERT(step != nullptr && step->begin_step(context) == SFEM_SUCCESS);
            residual(p.x->data());
            step->measure(p.x->data(), r->data());
            const auto                before = on_host(contact->gap());
            const std::vector<real_t> gap(before->data(), before->data() + size);
            auto                      dx = sfem::create_buffer<real_t>(n, es);
            p.f->set_value_to_constrained_dofs(increment, dx->data());
            const auto                start = on_host(dx);
            const std::vector<real_t> lift(start->data(), start->data() + n);
            SFEM_TEST_ASSERT(step->linearize(p.x->data(), r->data()) == SFEM_SUCCESS);
            step->set_carries_increment(true);
            const int status = step->solve(p.x->data(), r->data(), dx->data());
            step->set_carries_increment(false);
            const auto end  = on_host(dx);
            bool       kept = true;
            for (ptrdiff_t i = 0; i < n; ++i) kept = kept && (lift[i] == 0 || end->data()[i] == lift[i]);
            printf("  %s, the boundary moves by %g: by %s, status %d\n",
                   name,
                   double(increment),
                   step->solved_nonlinear() ? "cycles" : "the QP",
                   status);
            SFEM_TEST_ASSERT(kept && step->solved_nonlinear() == (increment < real_t(0.1)));
            if (step->solved_nonlinear()) SFEM_TEST_ASSERT(status == SFEM_SUCCESS);
            const auto after = on_host(contact->gap());
            SFEM_TEST_ASSERT(std::equal(gap.begin(), gap.end(), after->data()));
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_cycle() {
    for (const bool tetrahedra : {false, true}) SFEM_TEST_ASSERT(test_cycle_of(tetrahedra) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// Nodes in contact that are held along x, as on a plane of symmetry: a rubber cube over a ball whose top is under the held
// face or beside it, where the obstacle's normal has a part in the held dofs. Newton gets there with either solver of the QP
// and with the cycles; the displacements are the same whatever the stiffness, which the identity rows of the held dofs have
// none of; and the reaction is the obstacle's whole force, along its normal, which balances the body's in the free dofs.
int test_held_nodes() {
    auto                              comm   = sfem::Communicator::world();
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const geom_t centre : {geom_t(1.025), geom_t(0.9)}) {
        auto sdf = smesh::create_sdf(
                comm, 81, 81, 81, -1, -1, -1.5, 2, 2, 1.5, [centre](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                    return geom_t(0.6) - std::sqrt((x - centre) * (x - centre) + (y - 0.5) * (y - 0.5) + (z + 0.53) * (z + 0.53));
                });
        const double               at[3] = {double(centre), 0.5, -0.53};
        sfem::SharedBuffer<real_t> reference;
        for (const auto es : spaces) {
            for (const real_t mu : {real_t(1), real_t(1e6)}) {
                auto            p = sfem::test::make_cube_problem("NeoHookeanOgden", 10, real_t(0.025), es, false, mu);
                const ptrdiff_t n = p.fs->n_dofs(), n_nodes = p.mesh->n_nodes();
                const auto      points = p.mesh->points()->data();
                const auto      blas   = sfem::blas<real_t>(es);
                auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
                ptrdiff_t       size   = 0;
                for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                    if (points[0][i] > 0.01) nodes->data()[size++] = (idx_t)i;
                }
                auto on = sfem::create_host_buffer<idx_t>(size);
                std::copy(nodes->data(), nodes->data() + size, on->data());
                for (const auto solver : {sfem::ObstacleQP::MPRGP, sfem::ObstacleQP::MULTIGRID, sfem::ObstacleQP::CYCLE}) {
                    auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, p.mesh->points(), n, n, 2, es);
                    sfem::StepContext context;
                    context.dt = 1;
                    sfem::NodeObstacleStepOptions options;
                    options.qp_solver = solver;
                    options.atol      = 0;
                    options.rtol      = sfem::by_precision<real_t>(1e-8, 1e-4);
                    options.gap_tol   = sfem::by_precision<real_t>(1e-9, 1e-5);
                    auto step         = sfem::NodeObstacleStep::create(p.f, contact, nullptr, options);
                    SFEM_TEST_ASSERT(step != nullptr && step->begin_step(context) == SFEM_SUCCESS);
                    auto x = sfem::create_buffer<real_t>(n, es), dx = sfem::create_buffer<real_t>(n, es);
                    auto r = sfem::create_buffer<real_t>(n, es), force = sfem::create_buffer<real_t>(n, es);
                    blas->copy(n, p.x->data(), x->data());
                    real_t tol = 0, value = 0;
                    int    newton    = 0;
                    bool   converged = false;
                    for (;; ++newton) {
                        p.f->update(x->data());
                        blas->zeros(n, r->data());
                        p.f->gradient(x->data(), r->data());
                        p.f->set_value_to_constrained_dofs(0, r->data());
                        const auto measure = step->measure(x->data(), r->data());
                        if (newton == 0) tol = options.rtol * measure.reference;
                        value     = measure.value;
                        converged = value <= tol && measure.admissible;
                        if (converged || newton == 10) break;
                        blas->zeros(n, dx->data());
                        if (step->linearize(x->data(), r->data()) != SFEM_SUCCESS ||
                            step->solve(x->data(), r->data(), dx->data()) != SFEM_SUCCESS)
                            break;
                        blas->axpy(n, 1, dx->data(), x->data());
                    }
                    contact->reaction(force->data());
                    const auto h_x = on_host(x), h_r = on_host(r), h_force = on_host(force);
                    if (!reference) reference = h_x;
                    double    apart = 0, largest = 0, left = 0, most = 0, askew = 0;
                    ptrdiff_t held = 0;
                    for (ptrdiff_t i = 0; i < n; ++i) {
                        apart   = std::max(apart, std::abs(double(h_x->data()[i]) - reference->data()[i]));
                        largest = std::max(largest, std::abs(double(reference->data()[i])));
                    }
                    for (ptrdiff_t k = 0; k < size; ++k) {
                        const ptrdiff_t node = on->data()[k];
                        const bool      face = points[0][node] > 0.99;
                        double          push = 0, along = 0, away = 0;
                        for (int d = 0; d < 3; ++d) {
                            const double f    = h_force->data()[3 * node + d];
                            const double from = double(points[d][node]) + h_x->data()[3 * node + d] - at[d];
                            push += f * f;
                            along += f * from;
                            away += from * from;
                            if (!face || d > 0) left = std::max(left, std::abs(f - h_r->data()[3 * node + d]));
                        }
                        most = std::max(most, std::sqrt(push));
                        if (!(std::sqrt(push) > tol)) continue;
                        askew = std::max(askew, 1 - std::abs(along) / std::sqrt(push * away));
                        held += face;
                    }
                    printf("  %s, ball at %g, mu %g, %s: %d Newton, |r| %.1e of the first, %td held nodes in contact, %.1e "
                           "apart, forces off balance by %.1e, askew by %.1e\n",
                           es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
                           double(centre),
                           double(mu),
                           solver == sfem::ObstacleQP::MPRGP       ? "MPRGP"
                           : solver == sfem::ObstacleQP::MULTIGRID ? "multigrid"
                                                                   : "cycles",
                           newton,
                           double(value / tol * options.rtol),
                           held,
                           apart / largest,
                           left / most,
                           askew);
                    SFEM_TEST_ASSERT(converged && held > 2);
                    SFEM_TEST_ASSERT(newton <= (solver == sfem::ObstacleQP::CYCLE ? 1 : 6));
                    SFEM_TEST_ASSERT(apart < sfem::test::tol(1e-6, 1e-2) * largest);
                    SFEM_TEST_ASSERT(left < sfem::test::tol(1e-6, 1e-2) * most && askew < 1e-3);
                }
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// What held dofs leave of a node's normal, curvature, bound and stiffness.
int test_held_kernels() {
    const real_t s[3] = {real_t(0.6), 0, real_t(0.8)}, lift[3] = {real_t(0.1), 0, 0}, far = 1e6;
    const real_t eps = 16 * std::numeric_limits<real_t>::epsilon();
    for (const int held : {0, 1, 3, 5, 7}) {
        real_t gap = 0, n[3];
        node_obstacle_hold(held, real_t(0.2), s[0], s[1], s[2], &gap, &n[0], &n[1], &n[2]);
        const bool prescribed = (held & 5) == 5;
        SFEM_TEST_ASSERT(node_obstacle_prescribed(held, n) == prescribed);
        SFEM_TEST_ASSERT(node_obstacle_prescribed(held, s) == ((held & 5) != 0));
        const bool   along_z = held == 1 || held == 3;
        const real_t share   = node_obstacle_share(n, s);
        SFEM_TEST_ASSERT(std::abs(share - (along_z ? real_t(0.8) : real_t(1))) < eps);
        SFEM_TEST_ASSERT(std::abs(gap - (along_z ? real_t(0.25) : real_t(0.2))) < eps);

        const real_t bound = node_obstacle_bound(held, gap, n, s, lift, far);
        SFEM_TEST_ASSERT(prescribed ? bound == far : std::abs(bound - (along_z ? real_t(0.175) : real_t(0.2))) < eps);

        real_t    C[6]     = {1, 1, 1, 1, 1, 1};
        const int of[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        node_obstacle_hold_curvature(held, share, C);
        for (int k = 0; k < 6; ++k) {
            const bool gone = ((held >> of[k][0]) | (held >> of[k][1])) & 1;
            SFEM_TEST_ASSERT(std::abs(C[k] - (gone ? real_t(0) : 1 / share)) < eps);
        }

        real_t d[3] = {10, 20, 60}, sum = 0;
        int    free = 0;
        for (int k = 0; k < 3; ++k) {
            if ((held >> k) & 1) {
                d[k] = 1;  // the identity's row
            } else {
                sum += d[k];
                ++free;
            }
        }
        SFEM_TEST_ASSERT(std::abs(node_obstacle_mean(held, d) - (free ? sum / free : real_t(1))) < 100 * eps);
    }
    return SFEM_TEST_SUCCESS;
}

// A cube whose left face the constraints hold, an edge of it inside the floor: nothing can move the edge out, and Newton
// closes the gaps of the other nodes.
int test_held_inside_the_obstacle() {
    auto comm = sfem::Communicator::world();
    auto sdf = smesh::create_sdf(comm, 41, 41, 41, -1, -1, -1, 2, 2, 2, [](const geom_t, const geom_t, const geom_t z) -> geom_t {
        return geom_t(0.01) - z;
    });
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        auto            p = sfem::test::make_cube_problem("NeoHookeanOgden", 6, 0, es);
        const ptrdiff_t n = p.fs->n_dofs(), n_nodes = p.mesh->n_nodes();
        const auto      points = p.mesh->points()->data();
        const auto      blas   = sfem::blas<real_t>(es);
        auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
        ptrdiff_t       size   = 0;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            if (points[2][i] < 0.01) nodes->data()[size++] = (idx_t)i;
        }
        auto on = sfem::create_host_buffer<idx_t>(size);
        std::copy(nodes->data(), nodes->data() + size, on->data());
        for (const auto solver : {sfem::ObstacleQP::MPRGP, sfem::ObstacleQP::MULTIGRID}) {
            auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, p.mesh->points(), n, n, 2, es);
            sfem::NodeObstacleStepOptions options;
            options.qp_solver = solver;
            options.atol      = 0;
            options.rtol      = sfem::by_precision<real_t>(1e-8, 1e-4);
            options.gap_tol   = sfem::by_precision<real_t>(1e-9, 1e-5);
            sfem::StepContext context;
            context.dt = 1;
            sfem::NewtonOptions newton_options;
            newton_options.atol   = 0;
            newton_options.rtol   = options.rtol;
            newton_options.max_it = 12;
            auto               x  = sfem::create_buffer<real_t>(n, es);
            sfem::NewtonSolver newton(p.f, sfem::NodeObstacleStep::create(p.f, contact, nullptr, options), newton_options);
            const auto         report = newton.solve(context, x->data());
            contact->update(x->data());
            const auto gap  = on_host(contact->gap());
            real_t     held = 0, others = 0;
            for (ptrdiff_t k = 0; k < size; ++k) {
                real_t &deepest = points[0][on->data()[k]] < 0.01 ? held : others;
                deepest         = std::max(deepest, -gap->data()[k]);
            }
            printf("  %s, %s: %s after %d iterations, held nodes %.3e inside, the others %.1e\n",
                   es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
                   solver == sfem::ObstacleQP::MPRGP ? "MPRGP" : "multigrid",
                   sfem::to_string(report.status),
                   report.iterations,
                   double(held),
                   double(others));
            SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED);
            SFEM_TEST_ASSERT(std::abs(held - real_t(0.01)) < 1e-5 && others <= options.gap_tol);
            SFEM_TEST_ASSERT(std::abs(contact->held_penetration() - held) < 1e-6);

            auto mask = sfem::create_host_buffer<mask_t>(mask_count(n));
            SFEM_TEST_ASSERT(contact->set_constrained(mask->data()));
            SFEM_TEST_ASSERT(!contact->set_constrained(mask->data()));
            SFEM_TEST_ASSERT(contact->held_penetration() == 0);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Contact nodes that a constraint holds in one step and lets go in the next: what scales their reactions is assembled again,
// as in a step made after the release. A row of the identity has no stiffness to scale with.
int test_stiffness_after_a_release() {
    auto comm = sfem::Communicator::world();
    auto sdf  = smesh::create_sdf(
            comm, 41, 41, 41, -1, -1, -1, 2, 2, 2, [](const geom_t, const geom_t, const geom_t z) -> geom_t { return -z; });
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        auto            p = sfem::test::make_cube_problem("NeoHookeanOgden", 4, real_t(0.01), es, false, 1e6);
        const ptrdiff_t n = p.fs->n_dofs(), n_nodes = p.mesh->n_nodes();
        const auto      points = p.mesh->points()->data();
        auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
        ptrdiff_t       size   = 0;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            if (points[0][i] > 0.01 && points[0][i] < 0.99 && points[2][i] < 0.01) nodes->data()[size++] = (idx_t)i;
        }
        auto on = sfem::create_host_buffer<idx_t>(size);
        std::copy(nodes->data(), nodes->data() + size, on->data());
        auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, p.mesh->points(), n, n, 2, es);
        contact->set_shift(-1e-3);
        auto bottom = sfem::Sideset::create_from_selector(
                p.mesh, [](const geom_t, const geom_t, const geom_t z) -> bool { return std::abs(z) < 1e-8; });
        std::vector<sfem::DirichletConditions::Condition> conditions;
        for (int d = 0; d < 3; ++d) conditions.push_back({.sidesets = {bottom}, .value = 0, .component = d});
        auto grip = sfem::create_dirichlet_conditions(p.fs, conditions, es);

        auto r = sfem::create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < size; ++i) r->data()[on->data()[i] * 3 + 2] = -1e5;
#ifdef SFEM_ENABLE_CUDA
        if (es == sfem::EXECUTION_SPACE_DEVICE) r = smesh::to_device(r);
#endif
        sfem::StepContext context;
        context.dt = 1;
        p.f->add_constraint(grip);
        auto step = sfem::NodeObstacleStep::create(p.f, contact, nullptr, sfem::NodeObstacleStepOptions());
        SFEM_TEST_ASSERT(step->begin_step(context) == SFEM_SUCCESS);
        p.f->remove_constraint(grip);
        SFEM_TEST_ASSERT(step->begin_step(context) == SFEM_SUCCESS);
        const real_t kept  = step->measure(p.x->data(), r->data()).value;
        auto         fresh = sfem::NodeObstacleStep::create(p.f, contact, nullptr, sfem::NodeObstacleStepOptions());
        SFEM_TEST_ASSERT(fresh->begin_step(context) == SFEM_SUCCESS);
        const real_t anew = fresh->measure(p.x->data(), r->data()).value;
        printf("  %s: |KKT| %.6e with the step of before, %.6e with a new one\n",
               es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
               double(kept),
               double(anew));
        SFEM_TEST_ASSERT(anew > 1 && std::abs(kept - anew) < sfem::test::tol(1e-10, 1e-4) * anew);
    }
    return SFEM_TEST_SUCCESS;
}

// The QP by multigrid with a tangent that one node inside the body makes indefinite, as a squashed element does: the solve
// stops at the node's direction of negative curvature and tells how much is missing, and goes past it to a stationary point
// within the bounds when that will do.
int test_locally_indefinite_qp() {
    auto comm = sfem::Communicator::world();
    auto sdf  = smesh::create_sdf(
            comm, 81, 81, 81, -1, -1, -1.5, 2, 2, 1.5, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                return geom_t(0.6) - std::sqrt((x - 0.7) * (x - 0.7) + (y - 0.5) * (y - 0.5) + (z + 0.53) * (z + 0.53));
            });
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        auto            p = sfem::test::make_cube_problem("LinearElasticity", 12, real_t(0.02), es);
        const ptrdiff_t n = p.fs->n_dofs(), n_nodes = p.mesh->n_nodes();
        const auto      points = p.mesh->points()->data();
        auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
        ptrdiff_t       size = 0, inside = 0;
        real_t          nearest = 10;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            if (points[0][i] > 0.01 && points[0][i] < 0.99 && points[2][i] < 0.01) nodes->data()[size++] = (idx_t)i;
            const real_t by = std::abs(points[0][i] - 0.5) + std::abs(points[1][i] - 0.5) + std::abs(points[2][i] - 0.5);
            if (by < nearest) {
                nearest = by;
                inside  = i;
            }
        }
        auto on = sfem::create_host_buffer<idx_t>(size);
        std::copy(nodes->data(), nodes->data() + size, on->data());
        auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, p.mesh->points(), n, n, 2, es);
        contact->update(p.x->data());
        const auto blas = sfem::blas<real_t>(es);
        auto       r    = sfem::create_buffer<real_t>(n, es);
        p.f->gradient(p.x->data(), r->data());
        p.f->set_value_to_constrained_dofs(0, r->data());

        auto K = sfem::BSRTangent::create(p.f, es);
        SFEM_TEST_ASSERT(K && K->assemble(p.x->data()) == SFEM_SUCCESS);
        auto diagonal = sfem::create_buffer<real_t>(n, es);
        SFEM_TEST_ASSERT(K->diagonal(diagonal->data()) == SFEM_SUCCESS);
        const auto h_diagonal = on_host(diagonal);
        auto       weaker     = sfem::create_host_buffer<real_t>(n);
        real_t     largest    = 0;
        for (ptrdiff_t i = 0; i < n; ++i) largest = std::max(largest, h_diagonal->data()[i]);
        for (int d = 0; d < 3; ++d) weaker->data()[3 * inside + d] = real_t(1.5) * h_diagonal->data()[3 * inside + d];
        auto scale = sfem::create_buffer<real_t>(n, es), inverse_scale = sfem::create_buffer<real_t>(n, es);
        blas->values(n, 1 / std::sqrt(largest), scale->data());
        blas->values(n, std::sqrt(largest), inverse_scale->data());
#ifdef SFEM_ENABLE_CUDA
        if (es == sfem::EXECUTION_SPACE_DEVICE) weaker = smesh::to_device(weaker);
#endif

        sfem::ObstacleMultigrid::Problem problem;
        problem.K             = K->op(0);
        problem.state         = p.x->data();
        problem.r             = r->data();
        problem.scale         = scale->data();
        problem.inverse_scale = inverse_scale->data();
        problem.max_eig       = K->max_abs_row_sum(scale->data());
        problem.atol          = sfem::by_precision<real_t>(1e-8, 1e-4) * blas->norm2(n, r->data());
        problem.add           = [weaker, contact](real_t *const blocks) {
            contact->add_to_node_blocks(nullptr, -1, weaker->data(), blocks);
            return SFEM_SUCCESS;
        };
        SFEM_TEST_ASSERT(K->shift_diagonal(-1, weaker->data()) == SFEM_SUCCESS);

        const auto solver = sfem::ObstacleMultigrid::create(p.f, contact, {});
        SFEM_TEST_ASSERT(solver != nullptr);
        auto zero = sfem::create_buffer<real_t>(n, es), s = sfem::create_buffer<real_t>(n, es);
        problem.start = zero->data();
        SFEM_TEST_ASSERT(solver->solve(problem, s->data()) != SFEM_SUCCESS);
        SFEM_TEST_ASSERT(solver->met_negative_curvature() && !solver->stalled() && !solver->capped());
        const real_t deficit = solver->deficit();
        SFEM_TEST_ASSERT(deficit > 0 && deficit < 1);
        problem.start      = s->data();
        problem.stationary = true;
        SFEM_TEST_ASSERT(solver->solve(problem, s->data()) == SFEM_SUCCESS);

        // g = K s + r, less what the nodes at their bounds push against them.
        auto g = sfem::create_buffer<real_t>(n, es);
        problem.K->apply(s->data(), g->data());
        blas->axpy(n, 1, r->data(), g->data());
        p.f->set_value_to_constrained_dofs(0, g->data());
        const auto          h_g = on_host(g), h_s = on_host(s), gap = on_host(contact->gap());
        std::vector<real_t> normal[3];
        for (int d = 0; d < 3; ++d) {
            auto row = sfem::create_buffer<real_t>(size, es);
            blas->copy(size, contact->normal(d), row->data());
            const auto h = on_host(row);
            normal[d].assign(h->data(), h->data() + size);
        }
        double    past = 0, left = 0;
        ptrdiff_t active = 0;
        for (ptrdiff_t k = 0; k < size; ++k) {
            const ptrdiff_t i    = 3 * ptrdiff_t(on->data()[k]);
            double          over = -gap->data()[k], push = 0;
            for (int d = 0; d < 3; ++d) {
                over += double(normal[d][k]) * h_s->data()[i + d];
                push += double(normal[d][k]) * h_g->data()[i + d];
            }
            past = std::max(past, over);
            if (over < -sfem::test::tol(1e-9, 1e-5) || push > 0) continue;
            ++active;
            for (int d = 0; d < 3; ++d) h_g->data()[i + d] -= real_t(push * normal[d][k]);
        }
        for (ptrdiff_t i = 0; i < n; ++i) left += double(h_g->data()[i]) * h_g->data()[i];
        left = std::sqrt(left);
        printf("  %s: short of positive by %.1e of the diagonal; past it %d iterations, %td nodes active, past the bounds by "
               "%.1e, |g_P| %.1e, to %.1e\n",
               es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
               double(deficit),
               solver->iterations(),
               active,
               past,
               left,
               double(problem.atol));
        SFEM_TEST_ASSERT(active > 5);
        SFEM_TEST_ASSERT(past < sfem::test::tol(1e-12, 1e-6));
        SFEM_TEST_ASSERT(left < 2 * double(problem.atol));
    }
    return SFEM_TEST_SUCCESS;
}

// A cube that nothing holds, clear of the obstacle, with a thousandth of its diagonal against its rigid motions and a load
// whose solution is a turn. One by half a radian is not a step to take: the solve reports negative curvature, and gives no
// step. One by a tenth of that is, and so is the first where the options allow for as little curvature, and a translation by
// half of the cube's size.
int test_turned_body() {
    auto comm = sfem::Communicator::world();
    auto sdf  = smesh::create_sdf(
            comm, 41, 41, 41, -1, -1, -1.5, 2, 2, 1.5, [](const geom_t, const geom_t, const geom_t z) -> geom_t {
                return -z - geom_t(0.9);
            });
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        const auto mesh = sfem::Mesh::create_hex8_cube(comm, 10, 10, 10, 0, 0, 0, 1, 1, 1);
        const auto fs   = sfem::FunctionSpace::create(mesh, 3);
        auto       f    = sfem::Function::create(fs);
        auto       op   = sfem::create_op(fs, "LinearElasticity", es);
        op->initialize();
        f->add_operator(op);
        const ptrdiff_t n = fs->n_dofs(), n_nodes = mesh->n_nodes();
        const auto      points = mesh->points()->data();
        ptrdiff_t       size   = 0;
        auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            if (points[2][i] < 0.01) nodes->data()[size++] = (idx_t)i;
        }
        auto on = sfem::create_host_buffer<idx_t>(size);
        std::copy(nodes->data(), nodes->data() + size, on->data());
        auto       contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, mesh->points(), n, n, 2, es);
        const auto blas    = sfem::blas<real_t>(es);
        auto       x       = sfem::create_buffer<real_t>(n, es);
        contact->update(x->data());

        auto K = sfem::BSRTangent::create(f, es);
        SFEM_TEST_ASSERT(K && K->assemble(x->data()) == SFEM_SUCCESS);
        auto diagonal = sfem::create_buffer<real_t>(n, es);
        SFEM_TEST_ASSERT(K->diagonal(diagonal->data()) == SFEM_SUCCESS);
        const auto h_diagonal = on_host(diagonal);
        real_t     largest    = 0;
        for (ptrdiff_t i = 0; i < n; ++i) largest = std::max(largest, h_diagonal->data()[i]);
        const real_t stiffness = real_t(1e-3) * largest;
        auto         little    = sfem::create_buffer<real_t>(n, es);
        blas->values(n, stiffness, little->data());
        SFEM_TEST_ASSERT(K->shift_diagonal(1, little->data()) == SFEM_SUCCESS);
        auto scale = sfem::create_buffer<real_t>(n, es), inverse_scale = sfem::create_buffer<real_t>(n, es);
        blas->values(n, 1 / std::sqrt(largest), scale->data());
        blas->values(n, std::sqrt(largest), inverse_scale->data());

        for (const int k : {0, 1, 2, 3}) {
            const real_t angle = k == 1 ? real_t(0.05) : real_t(0.5);
            auto         load  = sfem::create_host_buffer<real_t>(n);
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                load->data()[3 * i]     = stiffness * angle * (k == 3 ? 1 : real_t(points[1][i] - 0.5));
                load->data()[3 * i + 1] = -stiffness * angle * (k == 3 ? 1 : real_t(points[0][i] - 0.5));
            }
            auto r = load;
#ifdef SFEM_ENABLE_CUDA
            if (es == sfem::EXECUTION_SPACE_DEVICE) r = smesh::to_device(load);
#endif
            sfem::ObstacleMultigrid::Problem problem;
            problem.K             = K->op(0);
            problem.state         = x->data();
            problem.r             = r->data();
            problem.scale         = scale->data();
            problem.inverse_scale = inverse_scale->data();
            problem.max_eig       = K->max_abs_row_sum(scale->data());
            problem.atol          = sfem::by_precision<real_t>(1e-8, 1e-4) * blas->norm2(n, r->data());
            problem.add           = [little, contact](real_t *const blocks) {
                contact->add_to_node_blocks(nullptr, 1, little->data(), blocks);
                return SFEM_SUCCESS;
            };
            sfem::ObstacleMultigrid::Options options;
            options.least_curvature = k == 2 ? real_t(1e-4) : real_t(1e-2);
            const auto solver       = sfem::ObstacleMultigrid::create(f, contact, options);
            SFEM_TEST_ASSERT(solver != nullptr);
            auto zero = sfem::create_buffer<real_t>(n, es), s = sfem::create_buffer<real_t>(n, es);
            problem.start = zero->data();

            const int  status = solver->solve(problem, s->data());
            const auto h_s    = on_host(s);
            double     most   = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                const double turn = k == 0 ? 0 : -double(load->data()[i]) / stiffness;
                most              = std::max(most, std::abs(h_s->data()[i] - turn));
            }
            printf("  %s, a %s by %g: %s after %d iterations, %.1e from the step to expect\n",
                   es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
                   k == 3 ? "translation" : "turn",
                   double(angle),
                   status == SFEM_SUCCESS ? "solved" : "refused",
                   solver->iterations(),
                   most);
            SFEM_TEST_ASSERT((status == SFEM_SUCCESS) == (k != 0));
            SFEM_TEST_ASSERT(solver->met_negative_curvature() == (k == 0) && solver->deficit() == 0);
            SFEM_TEST_ASSERT(most < sfem::test::tol(1e-6, 1e-2) * angle);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A cube that nothing but three planes hold, pushed into their corner from a distance: until its nodes are at the planes the
// tangent has no stiffness against its rigid motions, and by multigrid it is shifted by next to nothing. Newton's second
// iteration begins with that shift, the third has none and gives MPRGP's solution.
int test_free_body() {
    auto comm = sfem::Communicator::world();
    auto sdf  = smesh::create_sdf(
            comm, 61, 61, 61, -1, -1, -1, 2, 2, 2, [](const geom_t x, const geom_t y, const geom_t z) -> geom_t {
                return std::max(-x, std::max(-y, -z)) - geom_t(0.02);
            });
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        const int  m    = 10;
        const auto mesh = sfem::Mesh::create_hex8_cube(comm, m, m, m, 0, 0, 0, 1, 1, 1);
        const auto fs   = sfem::FunctionSpace::create(mesh, 3);
        auto       f    = sfem::Function::create(fs);
        auto       op   = sfem::create_op(fs, "LinearElasticity", es);
        op->initialize();
        for (const auto &block : mesh->blocks()) {
            op->set_value_in_block(block->name(), "mu", 1);
            op->set_value_in_block(block->name(), "lmbda", 2);
        }
        f->add_operator(op);
        const ptrdiff_t n = fs->n_dofs(), n_nodes = mesh->n_nodes();
        const auto      points = mesh->points()->data();
        auto            nodes  = sfem::create_host_buffer<idx_t>(n_nodes);
        ptrdiff_t       size   = 0;
        // On each face away from its edges, where the grid of distances rounds the corner off.
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            geom_t c[3] = {points[0][i], points[1][i], points[2][i]};
            std::sort(c, c + 3);
            if (c[0] < 1e-6 && c[1] > 0.25) nodes->data()[size++] = (idx_t)i;
        }
        auto on = sfem::create_host_buffer<idx_t>(size);
        std::copy(nodes->data(), nodes->data() + size, on->data());
        auto contact = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, on, mesh->points(), n, n, 2, es);

        const auto blas = sfem::blas<real_t>(es);
        auto       load = sfem::create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) load->data()[i] = real_t(1e-4) * (1 + real_t(0.2) * real_t(i % 3));
        auto away = sfem::create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) away->data()[i] = real_t(1e-2) * real_t(std::sin(1.7 * double(i)));
        for (ptrdiff_t i = 0; i < size; ++i) std::fill_n(&away->data()[3 * on->data()[i]], 3, real_t(0));
#ifdef SFEM_ENABLE_CUDA
        if (es == sfem::EXECUTION_SPACE_DEVICE) {
            load = smesh::to_device(load);
            away = smesh::to_device(away);
        }
#endif

        sfem::SharedBuffer<real_t> of[2];
        for (const auto solver : {sfem::ObstacleQP::MPRGP, sfem::ObstacleQP::MULTIGRID}) {
            sfem::NodeObstacleStepOptions options;
            options.qp_solver = solver;
            options.curvature = false;
            options.atol      = 0;
            options.rtol      = sfem::by_precision<real_t>(1e-7, 1e-3);
            auto step         = sfem::NodeObstacleStep::create(f, contact, nullptr, options);
            SFEM_TEST_ASSERT(step != nullptr);
            sfem::StepContext context;
            context.dt = 1;
            SFEM_TEST_ASSERT(step->begin_step(context) == SFEM_SUCCESS);
            auto r = sfem::create_buffer<real_t>(n, es), x = sfem::create_buffer<real_t>(n, es),
                 dx = sfem::create_buffer<real_t>(n, es);
            for (const int iteration : {1, 2, 3}) {
                blas->zeros(n, r->data());
                f->gradient(x->data(), r->data());
                blas->axpy(n, 1, load->data(), r->data());
                step->measure(x->data(), r->data());
                SFEM_TEST_ASSERT(step->linearize(x->data(), r->data()) == SFEM_SUCCESS);
                blas->zeros(n, dx->data());
                const int status = step->solve(x->data(), r->data(), dx->data());
                blas->axpy(n, 1, dx->data(), x->data());
                printf("  %s, %s: %d iterations, the tangent shifted by %.1e of its diagonal\n",
                       es == sfem::EXECUTION_SPACE_HOST ? "host" : "device",
                       solver == sfem::ObstacleQP::MPRGP ? "MPRGP" : "multigrid",
                       step->iterations(),
                       double(step->diagonal_shift()));
                SFEM_TEST_ASSERT(status == SFEM_SUCCESS);
                SFEM_TEST_ASSERT(step->diagonal_shift() <= (iteration < 3 && solver == sfem::ObstacleQP::MULTIGRID ? 1e-4 : 0));
            }
            of[int(solver)] = on_host(x);

            // Deformed at the nodes without contact and back: the energy falls along half of the way, not along twice of it.
            blas->axpy(n, -1, away->data(), x->data());
            blas->zeros(n, r->data());
            f->gradient(x->data(), r->data());
            const auto merit = step->merit();
            merit->slope(x->data(), r->data(), away->data(), merit->at(x->data(), r->data()));
            for (const real_t length : {real_t(0.5), real_t(2)}) {
                real_t m = 0;
                SFEM_TEST_ASSERT(merit->evaluate(x->data(), away->data(), 1, &length, &m) == SFEM_SUCCESS);
                SFEM_TEST_ASSERT(std::isfinite(m) && merit->energy_falls(away->data()) == (length < 1));
            }
        }
        double most = 0, largest = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            most    = std::max(most, std::abs(double(of[0]->data()[i]) - of[1]->data()[i]));
            largest = std::max(largest, std::abs(double(of[0]->data()[i])));
        }
        printf("  the two differ by %.1e of the displacement\n", most / largest);
        SFEM_TEST_ASSERT(most < sfem::test::tol(1e-6, 1e-2) * largest);

        // Without the third plane the cube is free to slide along it, and its tangent needs the shift in every solve. Where
        // the merit falls by a tenth after a whole step the shift falls tenfold; it rises where the merit does, and after
        // a step taken by half.
        ptrdiff_t held = 0;
        for (ptrdiff_t k = 0; k < size; ++k) {
            const idx_t i = nodes->data()[k];
            if (points[2][i] > 1e-6) nodes->data()[held++] = i;
        }
        auto walls = sfem::create_host_buffer<idx_t>(held);
        std::copy(nodes->data(), nodes->data() + held, walls->data());
        auto sliding = std::make_shared<sfem::NodeObstacleContact>(sdf, comm, walls, mesh->points(), n, n, 2, es);
        auto push    = sfem::create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) push->data()[i] = i % 3 == 2 ? sfem::by_precision<real_t>(1e-9, 5e-7) : real_t(1e-4);
#ifdef SFEM_ENABLE_CUDA
        if (es == sfem::EXECUTION_SPACE_DEVICE) push = smesh::to_device(push);
#endif

        sfem::NodeObstacleStepOptions options;
        options.qp_solver = sfem::ObstacleQP::MULTIGRID;
        options.curvature = false;
        options.atol      = 0;
        options.rtol      = sfem::by_precision<real_t>(1e-7, 1e-3);
        auto step         = sfem::NodeObstacleStep::create(f, sliding, nullptr, options);
        SFEM_TEST_ASSERT(step != nullptr);
        sfem::StepContext context;
        context.dt = 1;
        SFEM_TEST_ASSERT(step->begin_step(context) == SFEM_SUCCESS);
        auto         r = sfem::create_buffer<real_t>(n, es), x = sfem::create_buffer<real_t>(n, es),
                     dx         = sfem::create_buffer<real_t>(n, es);
        const real_t residual[] = {1, real_t(0.9), real_t(0.8), real_t(0.7), real_t(0.9), real_t(0.2)};
        const real_t taken[]    = {1, 1, real_t(0.5), 1, 1, 1};
        const real_t expected[] = {real_t(1e-5), real_t(1e-6), real_t(1e-7), real_t(1e-6), real_t(1e-5), real_t(1e-5)};
        for (int k = 0; k < 6; ++k) {
            blas->zeros(n, r->data());
            blas->axpy(n, residual[k], push->data(), r->data());
            step->measure(x->data(), r->data());
            SFEM_TEST_ASSERT(step->linearize(x->data(), r->data()) == SFEM_SUCCESS);
            blas->zeros(n, dx->data());
            SFEM_TEST_ASSERT(step->solve(x->data(), r->data(), dx->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(!step->bound(dx->data(), taken[k], x->data()));
            const real_t shift = step->diagonal_shift();
            printf("  residual %g: the tangent shifted by %.1e of its diagonal\n", double(residual[k]), double(shift));
            SFEM_TEST_ASSERT(std::abs(shift - expected[k]) < real_t(1e-3) * expected[k]);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_capped_qp_projects);
    SFEM_RUN_TEST(test_negative_curvature_increment_falls_back);
    SFEM_RUN_TEST(test_multigrid_qp);
    SFEM_RUN_TEST(test_multigrid_released_constraint);
    SFEM_RUN_TEST(test_cycle);
    SFEM_RUN_TEST(test_held_kernels);
    SFEM_RUN_TEST(test_held_nodes);
    SFEM_RUN_TEST(test_held_inside_the_obstacle);
    SFEM_RUN_TEST(test_stiffness_after_a_release);
    SFEM_RUN_TEST(test_locally_indefinite_qp);
    SFEM_RUN_TEST(test_turned_body);
    SFEM_RUN_TEST(test_free_body);
    SFEM_RUN_TEST(test_gap_and_frames);
    SFEM_RUN_TEST(test_scaled_frames);
    SFEM_RUN_TEST(test_shift_cutoff_release);
    SFEM_RUN_TEST(test_reaction);
    SFEM_RUN_TEST(test_psd3_removes_the_negative_eigenvalues);
    SFEM_RUN_TEST(test_project_velocity);
    SFEM_RUN_TEST(test_union_of_grids);
#ifdef SFEM_ENABLE_CUDA
    SFEM_RUN_TEST(test_device_matches_host);
    SFEM_RUN_TEST(test_union_device_matches_host);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
