// Twisting sheet (Zheng, Luo, Li, arXiv 2512.12151, Fig. 24) with the augmented-Lagrangian self-contact
// solver (frontend/al_contact): a thin tet4 sheet in the y-z plane, its edges y = -L/2 and y = +L/2 clamped
// and turned about y in opposite senses at omega each, out for t_out and back for t_out, no gravity.
//
// usage: al_twist <mesh> <output> [t_out] [restart]
//   <mesh>:   sfem mesh folder (TET4) with fixed.int32.raw (clamped nodes) and side.int32.raw (per node: -1 or +1
//             on the clamped edges, 0 elsewhere)
//   <output>: frames.float64.raw (positions, AoS, one frame after another), frames_t.txt, log.txt, ckpt.bin
//             (after every step), surface_nodes.int32.raw, surface_faces.int32.raw (3 per face) and
//             surface_edges.int32.raw (2 per edge), the latter two in body nodes
//   restart:  1 continues from <output>/ckpt.bin
//
// Environment: AL_E (1e5), AL_NU (0.3), AL_RHO (20), AL_ETA (1), AL_OMEGA (pi / 3), AL_L (1), AL_TAU (0.01),
// AL_DT (1 / 60), AL_DELTA (2e-3), AL_MU (0, friction), AL_FRAME_DT (1 / 30: time between frames), AL_VERBOSE (0), AL_ANDERSON
// (0: Anderson depth on the multipliers), AL_EXACT_FIRST (1), AL_TOL (1e-6 E tau L), AL_MAX_HALVINGS (4), AL_GROW (8), AL_LEVEL
// (0: first substep AL_DT / 2^AL_LEVEL), AL_PCG (-1: by size, 0: CHOLMOD, 1: PCG with 3x3 block Jacobi), AL_PCG_MIN_DOFS
// (10000: PCG from this many dofs on, with AL_PCG=-1), AL_PCG_RTOL (1e-6), AL_PCG_ATOL (1e-10),
// AL_PCG_BSR (1: the PCG matrix as 3 x 3 BSR, 0: scalar CRS),
// AL_PCG_MAX_IT (1000), AL_MAX_STEPS (0: no limit; else stop after this many steps, e.g. to write the trace),
// AL_ENERGY (0; 1: energy balance per step in OUT/energy.txt)
//
// A step that does not terminate is retried with half the substep. The substep is kept for the next steps and
// doubled after AL_GROW accepted substeps in a row (AL_GROW <= 0: back to AL_DT at every step).

#include "sfem_ALBody.hpp"
#include "sfem_ALSelfContact.hpp"
#include "sfem_API.hpp"

#include "smesh_glob.hpp"

#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static sfem::SharedBuffer<idx_t> read_int32(const char* const path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        SFEM_ERROR("al_twist: cannot read %s\n", path);
    }

    fseek(f, 0, SEEK_END);
    const ptrdiff_t n = ftell(f) / sizeof(idx_t);
    fseek(f, 0, SEEK_SET);

    auto ret = sfem::create_host_buffer<idx_t>(std::max<ptrdiff_t>(n, 1));
    if ((ptrdiff_t)fread(ret->data(), sizeof(idx_t), n, f) != n) {
        SFEM_ERROR("al_twist: short read of %s\n", path);
    }

    fclose(f);
    return n ? ret : sfem::create_host_buffer<idx_t>(0);
}

/// Writes the skin of the solver (body nodes) for the post-processing (prototype2/al_twist_io.py)
static void write_surface(const sfem::ALSelfContact& solver, const char* const folder) {
    auto               surface = solver.surface();
    const idx_t* const map     = surface->node_mapping()->data();
    const ptrdiff_t    ns      = surface->n_nodes();
    const ptrdiff_t    nf      = surface->n_elements();
    auto               edges   = solver.surface_edges();
    const ptrdiff_t    ne      = edges->extent(1);

    char path[4096];
    snprintf(path, sizeof(path), "%s/surface_nodes.int32.raw", folder);
    FILE* f = fopen(path, "wb");
    fwrite(map, sizeof(idx_t), ns, f);
    fclose(f);

    snprintf(path, sizeof(path), "%s/surface_faces.int32.raw", folder);
    f                            = fopen(path, "wb");
    const idx_t* const* const fv = surface->elements(0)->data();
    for (ptrdiff_t i = 0; i < nf; ++i) {
        const idx_t v[3] = {map[fv[0][i]], map[fv[1][i]], map[fv[2][i]]};
        fwrite(v, sizeof(idx_t), 3, f);
    }
    fclose(f);

    snprintf(path, sizeof(path), "%s/surface_edges.int32.raw", folder);
    f                            = fopen(path, "wb");
    const idx_t* const* const ev = edges->data();
    for (ptrdiff_t i = 0; i < ne; ++i) {
        const idx_t v[2] = {map[ev[0][i]], map[ev[1][i]]};
        fwrite(v, sizeof(idx_t), 2, f);
    }
    fclose(f);
}

int main(int argc, char* argv[]) {
    auto ctx = sfem::initialize(argc, argv);

    if (argc < 3) {
        fprintf(stderr, "usage: %s <mesh> <output> [t_out] [restart]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char*  mesh_folder = argv[1];
    const char*  output      = argv[2];
    const real_t t_out       = argc > 3 ? atof(argv[3]) : 3;
    const bool   restart     = argc > 4 && atoi(argv[4]) == 1;

    real_t AL_E = 1e5;
    SFEM_READ_ENV(AL_E, atof);
    real_t AL_NU = 0.3;
    SFEM_READ_ENV(AL_NU, atof);
    real_t AL_RHO = 20;
    SFEM_READ_ENV(AL_RHO, atof);
    real_t AL_ETA = 1;
    SFEM_READ_ENV(AL_ETA, atof);
    real_t AL_OMEGA = M_PI / 3;
    SFEM_READ_ENV(AL_OMEGA, atof);
    real_t AL_L = 1;
    SFEM_READ_ENV(AL_L, atof);
    real_t AL_TAU = 0.01;
    SFEM_READ_ENV(AL_TAU, atof);
    real_t AL_DT = 1.0 / 60;
    SFEM_READ_ENV(AL_DT, atof);
    real_t AL_DELTA = 2e-3;
    SFEM_READ_ENV(AL_DELTA, atof);
    real_t AL_MU = 0;
    SFEM_READ_ENV(AL_MU, atof);
    real_t AL_FRAME_DT = 1.0 / 30;
    SFEM_READ_ENV(AL_FRAME_DT, atof);
    int AL_VERBOSE = 0;
    SFEM_READ_ENV(AL_VERBOSE, atoi);
    int AL_ANDERSON = 0;
    SFEM_READ_ENV(AL_ANDERSON, atoi);
    int AL_CLAMP = 0;
    SFEM_READ_ENV(AL_CLAMP, atoi);
    real_t AL_TRUST = 0;
    SFEM_READ_ENV(AL_TRUST, atof);
    int AL_PCG = -1;
    SFEM_READ_ENV(AL_PCG, atoi);
    long AL_PCG_MIN_DOFS = 10000;
    SFEM_READ_ENV(AL_PCG_MIN_DOFS, atol);
    real_t AL_PCG_RTOL = 1e-6;
    SFEM_READ_ENV(AL_PCG_RTOL, atof);
    real_t AL_PCG_ATOL = 1e-10;
    SFEM_READ_ENV(AL_PCG_ATOL, atof);
    int AL_PCG_BSR = 1;
    SFEM_READ_ENV(AL_PCG_BSR, atoi);
    int AL_PCG_MAX_IT = 1000;
    SFEM_READ_ENV(AL_PCG_MAX_IT, atoi);
    int AL_TRUST_ADAPTIVE = 1;
    SFEM_READ_ENV(AL_TRUST_ADAPTIVE, atoi);
    int AL_ALL_PAIRS = 0;
    SFEM_READ_ENV(AL_ALL_PAIRS, atoi);
    real_t AL_LOOKAHEAD = 1;
    SFEM_READ_ENV(AL_LOOKAHEAD, atof);
    int AL_MAX_STEPS = 0;
    SFEM_READ_ENV(AL_MAX_STEPS, atoi);
    int AL_ENERGY = 0;
    SFEM_READ_ENV(AL_ENERGY, atoi);
    int AL_EXACT_FIRST = 1;
    SFEM_READ_ENV(AL_EXACT_FIRST, atoi);
    real_t AL_TOL = 1e-6 * AL_E * AL_TAU * AL_L;
    SFEM_READ_ENV(AL_TOL, atof);
    int AL_MAX_HALVINGS = 4;
    SFEM_READ_ENV(AL_MAX_HALVINGS, atoi);
    int AL_GROW = 8;
    SFEM_READ_ENV(AL_GROW, atoi);
    int AL_LEVEL = 0;
    SFEM_READ_ENV(AL_LEVEL, atoi);

    // -------------------------------
    // Body and solver
    // -------------------------------

    auto mesh = sfem::Mesh::create_from_file(ctx->communicator(), smesh::Path(mesh_folder));

    char path[4096];
    snprintf(path, sizeof(path), "%s/fixed.int32.raw", mesh_folder);
    auto fixed = read_int32(path);
    snprintf(path, sizeof(path), "%s/side.int32.raw", mesh_folder);
    auto side = read_int32(path);

    // eta_b = 5/3 eta: as proto9.twist (bulk viscosity eta + 2/3 eta)
    auto body = sfem::ALBody::create(mesh, AL_E, AL_NU, AL_ETA, AL_ETA * 5 / 3, AL_RHO, 0);
    if (AL_CLAMP) body->set_projection(sfem::ALBody::CLAMP);

    sfem::ALSelfContactParameters params;
    params.delta          = AL_DELTA;
    params.friction       = AL_MU;
    params.exact_first    = AL_EXACT_FIRST != 0;
    params.verbose        = AL_VERBOSE;
    params.anderson       = AL_ANDERSON;
    params.trust_radius   = AL_TRUST;
    params.linear_solver  = AL_PCG;
    params.pcg_min_dofs   = AL_PCG_MIN_DOFS;
    params.linear_rtol    = AL_PCG_RTOL;
    params.linear_atol    = AL_PCG_ATOL;
    params.linear_bsr     = AL_PCG_BSR;
    params.linear_max_it  = AL_PCG_MAX_IT;
    params.trust_adaptive = AL_TRUST_ADAPTIVE != 0;
    params.pair_selection = AL_ALL_PAIRS;
    params.ccd_lookahead  = AL_LOOKAHEAD;
    params.tol            = AL_TOL;
    params.energy_diagnostics = AL_ENERGY != 0;

    auto solver = sfem::ALSelfContact::create(body, fixed, params);

    const ptrdiff_t     nn = body->n_nodes();
    const ptrdiff_t     n  = 3 * nn;
    const real_t* const X  = body->reference_positions()->data();
    const idx_t* const  fx = fixed->data();
    const idx_t* const  sd = side->data();
    const ptrdiff_t     nf = fixed->size();

    const auto angle  = [=](const real_t t) { return AL_OMEGA * (t <= t_out ? t : std::max(real_t(0), 2 * t_out - t)); };
    const auto rotate = [](const real_t* const p, const real_t th, real_t* const q) {
        const real_t c = std::cos(th), s = std::sin(th);
        q[0] = c * p[0] + s * p[2];
        q[1] = p[1];
        q[2] = -s * p[0] + c * p[2];
    };

    solver->set_drive([=](const real_t t, real_t* const x_fixed) {
        for (ptrdiff_t j = 0; j < nf; ++j) rotate(&X[3 * fx[j]], sd[fx[j]] * angle(t), &x_fixed[3 * j]);
    });

    // Every node turned by the clamp increment, linearly in y
    solver->set_guess([=](const real_t* const xn, const real_t t0, const real_t t1, real_t* const xh) {
        const real_t da = angle(t1) - angle(t0);
        for (ptrdiff_t a = 0; a < nn; ++a) {
            rotate(&xn[3 * a], da * std::clamp(2 * X[3 * a + 1] / AL_L, real_t(-1), real_t(1)), &xh[3 * a]);
        }
    });

    // -------------------------------
    // Output and state
    // -------------------------------

    smesh::create_directory(smesh::Path(output));
    write_surface(*solver, output);

    char ckpt_path[4096], frames_path[4096], times_path[4096], log_path[4096];
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/ckpt.bin", output);
    snprintf(frames_path, sizeof(frames_path), "%s/frames.float64.raw", output);
    snprintf(times_path, sizeof(times_path), "%s/frames_t.txt", output);
    snprintf(log_path, sizeof(log_path), "%s/log.txt", output);

    auto x  = sfem::create_host_buffer<real_t>(n);
    auto v  = sfem::create_host_buffer<real_t>(n);
    auto xs = sfem::create_host_buffer<real_t>(n);
    auto vs = sfem::create_host_buffer<real_t>(n);

    // Energy balance (AL_ENERGY): with r = m (v1 - v0) / h + g(x1; x0, h) the residual force of an accepted
    // substep (g the internal force, elastic plus viscous), sum_i r_i . (x1 - x0)_i is the work of the drive
    // over the fixed nodes and of everything else (contact, inexact solves, path lagging the solver
    // iterate) over the free nodes. Exactly:
    //   KE1 - KE0 + E1 - E0 = W_drive + W_other - D_visc - D_kin - D_el
    // D_visc = (g - g_el) . dx the Kelvin-Voigt dissipation, D_kin = m |v1 - v0|^2 / 2 and
    // D_el = g_el(x1) . dx - (E1 - E0) the numerical dissipation of backward Euler.
    auto gb = sfem::create_host_buffer<real_t>(n);
    auto ge = sfem::create_host_buffer<real_t>(n);
    std::vector<char> is_fixed(nn, 0);
    for (ptrdiff_t j = 0; j < nf; ++j) is_fixed[fx[j]] = 1;
    const real_t* const mass = body->lumped_mass()->data();

    const auto kinetic = [=](const real_t* const vv) {
        double s = 0;
#pragma omp parallel for reduction(+ : s)
        for (ptrdiff_t i = 0; i < n; ++i) s += 0.5 * mass[i / 3] * vv[i] * vv[i];
        return s;
    };

    struct Balance {
        double W_drive{0}, W_other{0}, D_visc{0}, D_kin{0}, D_el{0}, W_other_max{0};
        double W_contact{0}, W_comp{0}, W_offset{0}, W_curv{0};
        long   inside{0};
    };

    const auto balance = [&](const real_t* const x0, const real_t* const v0, const real_t* const x1, const real_t* const v1,
                             const real_t h, Balance& b) {
        real_t* const g  = gb->data();
        real_t* const g1 = ge->data();
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < n; ++i) g[i] = g1[i] = 0;
        body->gradient(x1, x0, h, g);   // elastic + viscous
        body->gradient(x1, x1, h, g1);  // elastic only (zero strain rate)

        const double E0 = body->value(x0, x0, h), E1 = body->value(x1, x1, h);
        double       wd = 0, wo = 0, dv = 0, dk = 0, de = 0;
#pragma omp parallel for reduction(+ : wd, wo, dv, dk, de)
        for (ptrdiff_t i = 0; i < n; ++i) {
            const double dx = x1[i] - x0[i], dvv = v1[i] - v0[i], m = mass[i / 3];
            const double r = m * dvv / h + g[i];
            if (is_fixed[i / 3])
                wd += r * dx;
            else
                wo += r * dx;
            dv += (g[i] - g1[i]) * dx;
            dk += 0.5 * m * dvv * dvv;
            de += g1[i] * dx;
        }
        b.W_drive += wd;
        b.W_other += wo;
        b.W_other_max = std::max(b.W_other_max, wo);
        b.D_visc += dv;
        b.D_kin += dk;
        b.D_el += de - (E1 - E0);
    };

    int    k0 = 0;
    real_t t  = 0;
    if (restart) {
        solver->read_checkpoint(ckpt_path, &k0, &t, x->data(), v->data());
        printf("restart from %s: t=%.4f, after step %d, %ld pairs\n", ckpt_path, t, k0, (long)solver->pairs()->size);

        // Keep the frames up to the checkpoint
        FILE*     ft       = fopen(times_path, "r");
        ptrdiff_t n_frames = 0;
        double    tt;
        char      kept[1 << 16];
        size_t    len = 0;
        while (ft && fscanf(ft, "%lf", &tt) == 1 && tt <= t + 1e-9) {
            len += snprintf(kept + len, sizeof(kept) - len, "%.17g\n", tt);
            n_frames++;
        }
        if (ft) fclose(ft);

        ft = fopen(times_path, "w");
        fwrite(kept, 1, len, ft);
        fclose(ft);

        // A restart into a new folder (a converted checkpoint) starts the frames at the checkpoint
        FILE* ff = fopen(frames_path, "ab");
        if (ff) fclose(ff);
        if (truncate(frames_path, (off_t)(n_frames * n * sizeof(real_t))) != 0) {
            SFEM_ERROR("al_twist: cannot truncate %s\n", frames_path);
        }
    } else {
        std::copy(X, X + n, x->data());

        FILE* f = fopen(frames_path, "wb");
        fwrite(x->data(), sizeof(real_t), n, f);
        fclose(f);

        f = fopen(times_path, "w");
        fprintf(f, "%.17g\n", t);
        fclose(f);

        f = fopen(log_path, "w");
        fclose(f);
    }

    printf("al_twist: nodes %ld, tets %ld, surface faces %ld, h %.3f, delta %.1e, t_out %g s, max angle per edge %.2f rad, "
           "tol %.1e, linear %s, threads %d\n",
           (long)nn,
           (long)body->n_elements(),
           (long)solver->surface()->n_elements(),
           solver->median_edge_length(),
           AL_DELTA,
           t_out,
           angle(t_out),
           solver->gradient_tolerance(),
           solver->linear_solver() == 1 ? "PCG" : "CHOLMOD",
#ifdef _OPENMP
           omp_get_max_threads()
#else
           1
#endif
    );
    fflush(stdout);

    // -------------------------------
    // Time loop
    // -------------------------------

    // Substep AL_DT / 2^level, kept across steps
    int level = std::clamp(AL_LEVEL, 0, AL_MAX_HALVINGS), streak = 0;

    const int n_steps = (int)std::lround((2 * t_out - t) / AL_DT);
    const int k_end = AL_MAX_STEPS > 0 ? std::min(k0 + n_steps, k0 + AL_MAX_STEPS) : k0 + n_steps;
    for (int k = k0; k < k_end; ++k) {
        const auto tick = std::chrono::steady_clock::now();

        if (AL_GROW <= 0) level = 0;

        int              failed = 0;
        real_t           done   = 0;
        auto             saved  = solver->pairs()->clone();
        sfem::ALStepInfo info;
        Balance          bal;
        while (done < AL_DT - 1e-12) {
            const real_t hh = std::min(AL_DT / (1 << level), AL_DT - done);
            info            = solver->step(x->data(), v->data(), hh, t + done, xs->data(), vs->data());
            if (info.converged) {
                if (AL_ENERGY) {
                    balance(x->data(), v->data(), xs->data(), vs->data(), hh, bal);
                    bal.W_contact += info.work_contact;
                    bal.W_comp += info.work_complementarity;
                    bal.W_offset += info.work_offset;
                    bal.W_curv += info.work_curvature;
                    bal.inside += info.n_start_inside;
                }
                std::swap(x, xs);
                std::swap(v, vs);
                done += hh;
                saved = solver->pairs()->clone();

                if (AL_GROW > 0 && ++streak >= AL_GROW && level > 0) {
                    level--;
                    streak = 0;
                }
            } else {
                solver->set_pairs(saved->clone());
                failed++;
                streak = 0;
                if (++level > AL_MAX_HALVINGS) {
                    fprintf(stderr, "step %d: no termination after %d halvings\n", k + 1, AL_MAX_HALVINGS);
                    return EXIT_FAILURE;
                }
            }
        }

        const int halvings = level;

        t += AL_DT;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tick).count();

        ptrdiff_t n_crossings = 0, n_inverted = 0;
        solver->intersections(x->data(), &n_crossings, &n_inverted);

        char line[512];
        snprintf(line,
                 sizeof(line),
                 "step %4d t=%.3f outer=%3d Newton=%3d pairs=%5ld active=%4ld halvings=%d failed=%d mu=%.2e %.1fs",
                 k + 1,
                 t,
                 info.outer,
                 info.newton,
                 (long)info.n_pairs,
                 (long)info.n_active,
                 halvings,
                 failed,
                 info.mu,
                 secs);
        printf("%s\n", line);
        fflush(stdout);

        FILE* lf = fopen(log_path, "a");
        fprintf(lf,
                "%s dmin=%g crossings=%ld inverted=%ld aa=%d tr=%d lin=%ld\n",
                line,
                info.min_distance,
                (long)n_crossings,
                (long)n_inverted,
                info.accelerated,
                info.trust_hits,
                info.linear_its);
        fclose(lf);

        if (AL_ENERGY) {
            char energy_path[4096 + 16];
            snprintf(energy_path, sizeof(energy_path), "%s/energy.txt", output);
            FILE* ef = fopen(energy_path, "a");
            fprintf(ef,
                    "%d %.6f KE %.6e E %.6e W_drive %.6e W_other %.6e W_other_max %.6e D_visc %.6e D_kin %.6e D_el %.6e "
                    "W_contact %.6e W_comp %.6e W_offset %.6e W_curv %.6e inside %ld halvings %d failed %d\n",
                    k + 1,
                    t,
                    kinetic(v->data()),
                    body->value(x->data(), x->data(), AL_DT),
                    bal.W_drive,
                    bal.W_other,
                    bal.W_other_max,
                    bal.D_visc,
                    bal.D_kin,
                    bal.D_el,
                    bal.W_contact,
                    bal.W_comp,
                    bal.W_offset,
                    bal.W_curv,
                    bal.inside,
                    halvings,
                    failed);
            fclose(ef);
        }

        if (n_crossings || n_inverted) {
            fprintf(stderr,
                    "step %d (t=%.4f): %ld edge-triangle crossings, %ld inverted tets\n",
                    k + 1,
                    t,
                    (long)n_crossings,
                    (long)n_inverted);
            return EXIT_FAILURE;
        }

        // A frame whenever t passes a multiple of AL_FRAME_DT (independent of the step length)
        if (std::floor(t / AL_FRAME_DT + 1e-6) > std::floor((t - AL_DT) / AL_FRAME_DT + 1e-6)) {
            FILE* f = fopen(frames_path, "ab");
            fwrite(x->data(), sizeof(real_t), n, f);
            fclose(f);

            f = fopen(times_path, "a");
            fprintf(f, "%.17g\n", t);
            fclose(f);
        }

        // Written aside and renamed: a job killed while writing keeps the previous checkpoint
        char tmp_path[4096 + 8];
        snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", ckpt_path);
        solver->write_checkpoint(tmp_path, k + 1, t, x->data(), v->data());
        if (rename(tmp_path, ckpt_path) != 0) {
            SFEM_ERROR("al_twist: cannot rename %s\n", tmp_path);
        }
    }

    return EXIT_SUCCESS;
}
