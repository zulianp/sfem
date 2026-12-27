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
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_NodeObstacleStep.hpp"
#include "sfem_elasticity_test_problem.hpp"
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
// from node to node and some nodes start inside.
int test_device_matches_host() {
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
    printf("  gap %.3g\n", (double)g);
    SFEM_TEST_ASSERT(g < sfem::test::tol(1e-12, 9e-6));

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
    host.upper_bound(real_t(1e30), ub.data());
    device.upper_bound(real_t(1e30), dub->data());
    SFEM_TEST_ASSERT(worst(ub, host_copy(dub->data(), ndofs)) < 1e-12);

    // The curvature into the diagonal blocks of the node graph's BSR values, whole, capped and
    // without its negative eigenvalues.
    auto graph = fs->node_to_node_graph();
    auto dgraph_rowptr = smesh::to_device(graph->rowptr());
    auto dgraph_colidx = smesh::to_device(graph->colidx());
    real_t whole = 0;  // the largest entry before a projection
    for (const int capped : {NODE_OBSTACLE_CURVATURE_FULL, NODE_OBSTACLE_CURVATURE_CAPPED, NODE_OBSTACLE_CURVATURE_PSD}) {
        std::vector<real_t> values(graph->nnz() * 9, 0);
        auto                dvalues = to_device(values);
        host.add_curvature(
                x.data(), r.data(), k.data(), capped, 1, graph->rowptr()->data(), graph->colidx()->data(), smesh::SMESH_DEFAULT, values.data());
        device.add_curvature(
                dx->data(), dr->data(), dk->data(), capped, 1, dgraph_rowptr->data(), dgraph_colidx->data(), smesh::SMESH_DEFAULT, dvalues->data());
        const real_t c = worst(values, host_copy(dvalues->data(), values.size()));
        real_t       largest = 0;
        for (const real_t v : values) largest = std::max(largest, std::abs(v));
        if (capped == NODE_OBSTACLE_CURVATURE_FULL) whole = largest;
        printf("  curvature (mode %d) %.3g, largest entry %.3g\n", capped, (double)c, (double)largest);
        // Projected, each block's zero eigenvalue (along the normal) lands on either side of zero
        // with the last bits of the eigensolve, and is clamped or kept.
        // Little is left of a block that the projection removes: in float32 its rounding is that of the whole.
        SFEM_TEST_ASSERT(sizeof(real_t) == 4 ? c * largest < 2e-4 * whole : c < (capped == NODE_OBSTACLE_CURVATURE_PSD ? 1e-10 : 1e-12));
#if !SFEM_REAL_T_IS_FLOAT32
        // Into a tangent stored in single precision: the host's double values, rounded.
        auto hsingle = sfem::create_host_buffer<float>(values.size());
        std::fill(hsingle->data(), hsingle->data() + values.size(), 0.f);
        auto dsingle = smesh::to_device(hsingle);
        device.add_curvature(
                dx->data(), dr->data(), dk->data(), capped, 1, dgraph_rowptr->data(), dgraph_colidx->data(), smesh::SMESH_FLOAT32, dsingle->data());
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
    SFEM_TEST_ASSERT(go < sfem::test::tol(1e-12, 2e-10));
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
// back (the curvature capped) as without the option. With qp_accept_capped too, capped_projects
// comes first, and on the projected tangent the capped QP is the step. The cube of the Newton
// tests, stretched along x, above the half-space z < -0.1, its QP capped at one iteration.
int test_capped_qp_projects() {
    auto            p    = sfem::test::make_cube_problem("GeneratedNeoHookeanOgden", 2, real_t(0.1));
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
        printf("  capped_projects %d, accept_capped %d, increment %d, projected %d: negative curvature %d, curvature capped %d\n",
               c[0], c[1], c[2], c[3], step->met_negative_curvature(), step->capped_curvature());
        SFEM_TEST_ASSERT(status != SFEM_SUCCESS);
        SFEM_TEST_ASSERT(step->met_negative_curvature() == c[4]);
        SFEM_TEST_ASSERT(step->capped_curvature() == c[5]);
    }
    return SFEM_TEST_SUCCESS;
}

// NodeObstacleStep with Newton managing the projection (tangent_projection: on_failure): a QP that
// meets negative curvature on the tangent itself returns without its fallbacks, for Newton to
// repeat the iteration projected; one that carries the boundary's increment, which Newton takes
// whole, falls back (the curvature capped). The cube of the Newton tests above a ball of radius
// 1/4, every node pushed against it by a reaction of 10: the ball's curvature, -10 (I - n n^T) /
// |x - c| at each node, outweighs the material's tangent.
int test_negative_curvature_increment_falls_back() {
    auto            p    = sfem::test::make_cube_problem("GeneratedNeoHookeanOgden", 2, real_t(0.1));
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
    for (const bool increment : {false, true}) {
        auto step = sfem::NodeObstacleStep::create(p.f, contact, nullptr, sfem::NodeObstacleStepOptions());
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
        printf("  increment %d: negative curvature %d, curvature capped %d\n",
               increment,
               step->met_negative_curvature(),
               step->capped_curvature());
        SFEM_TEST_ASSERT(step->met_negative_curvature());
        SFEM_TEST_ASSERT(step->capped_curvature() == increment);
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_capped_qp_projects);
    SFEM_RUN_TEST(test_negative_curvature_increment_falls_back);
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
