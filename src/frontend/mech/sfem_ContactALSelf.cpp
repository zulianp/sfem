// contact.backend: al_self. Self-contact of the body's skin, penetration free, with implicit Coulomb
// friction: the augmented Lagrangian over CCD-detected surface pairs (ALSelfContactSolver, the
// nonlinear solver of the step in place of Newton). Dynamic with BDF2 (dynamics.max_order 1: backward
// Euler) and the lumped mass; one rank, host, a single block of TET4 or HEX8.
//
//   contact.al_self:
//     delta, tol            the contact offset and the subproblems' gradient tolerance (required)
//     friction              Coulomb's coefficient (0)
//     C_mu, Gamma, ccd_fraction, eps, kmin, converge, tol_rel, tol_len_rel, max_outer, max_newton
//     mu_slow, mu_grow, mu_stall, mu_stall_factor, mu_stall_max, mu_balance, mu_balance_min, pair_growth
//     new_pairs             earliest (each vertex's earliest impact, default) or all
//     lookahead: {mode, factor}  pairs ahead of the path: relative (the impacts up to factor times the
//                           earliest) or absolute (CCD on x -> x + factor (xh - x)); factor 1: off (default)
//     trust_radius, trust_adaptive
//     ccd: {max_depth, tol}
//     check_intersections   every committed step: no surface crossing, no inverted element (true)
//     linear: {type: auto|cholmod|cg, cg_min_dofs, rtol, atol, max_it, storage: f64|f32|qbsr16|qbsr8|qbsr32, fused}
//     verbose               1: outer iterations, 2: Newton iterations, 3: CG residuals

#include "sfem_PlaygroundContact.hpp"

#ifdef SFEM_ENABLE_RYAML

#include "sfem_BDF2Scheme.hpp"
#include "sfem_CaseRead.hpp"

#ifdef SFEM_ENABLE_SCCD
#include "sfem_ALSelfContactSolver.hpp"
#endif

#include <cstdio>

namespace sfem {

    using namespace case_read;

#ifdef SFEM_ENABLE_SCCD

    namespace {

        /// The history's `contact` columns: the last step's outer loop
        class ALSelfProbe final : public Probe {
        public:
            explicit ALSelfProbe(const std::shared_ptr<ALSelfContactSolver> &solver) : solver_(solver) {}

            std::vector<std::string> columns() const override {
                return {"al_outer",
                        "al_newton",
                        "al_pairs",
                        "al_active",
                        "al_added",
                        "al_mu",
                        "al_beta",
                        "al_linear_its",
                        "al_trust_hits",
                        "al_mu_stalls",
                        "al_mu_balanced",
                        "al_min_distance",
                        "al_crossings",
                        "al_inverted"};
            }

            int sample(const StepRecord &record, real_t *const v) override {
                const auto &s = solver_->stats();
                const bool  z = record.step == 0;
                v[0]          = z ? 0 : s.outer;
                v[1]          = z ? 0 : s.newton;
                v[2]          = z ? 0 : (real_t)s.n_pairs;
                v[3]          = z ? 0 : (real_t)s.n_active;
                v[4]          = z ? 0 : s.added;
                v[5]          = z ? 0 : s.mu;
                v[6]          = z ? 0 : s.beta;
                v[7]          = z ? 0 : (real_t)s.linear_its;
                v[8]          = z ? 0 : s.trust_hits;
                v[9]          = z ? 0 : s.mu_stalls;
                v[10]         = z ? 0 : s.mu_balanced;
                v[11]         = z ? NAN : s.min_distance;
                v[12]         = z ? 0 : (real_t)s.crossings;
                v[13]         = z ? 0 : (real_t)s.inverted;
                return SFEM_SUCCESS;
            }

        private:
            std::shared_ptr<ALSelfContactSolver> solver_;
        };

        int read_options(const ryml::ConstNodeRef &k, ALSelfContactOptions &o) {
            o.delta           = read<real_t>(k, "delta", o.delta);
            o.tol             = read<real_t>(k, "tol", o.tol);
            o.friction        = read<real_t>(k, "friction", o.friction);
            o.C_mu            = read<real_t>(k, "C_mu", o.C_mu);
            o.Gamma           = read<real_t>(k, "Gamma", o.Gamma);
            o.ccd_fraction    = read<real_t>(k, "ccd_fraction", o.ccd_fraction);
            o.eps             = read<real_t>(k, "eps", o.eps);
            o.kmin            = read<int>(k, "kmin", o.kmin);
            o.converge        = read<bool>(k, "converge", o.converge);
            o.tol_rel         = read<real_t>(k, "tol_rel", o.tol_rel);
            o.tol_len_rel     = read<real_t>(k, "tol_len_rel", o.tol_len_rel);
            o.max_outer       = read<int>(k, "max_outer", o.max_outer);
            o.max_newton      = read<int>(k, "max_newton", o.max_newton);
            o.mu_slow         = read<real_t>(k, "mu_slow", o.mu_slow);
            o.mu_grow         = read<real_t>(k, "mu_grow", o.mu_grow);
            o.mu_stall        = read<int>(k, "mu_stall", o.mu_stall);
            o.mu_stall_factor = read<real_t>(k, "mu_stall_factor", o.mu_stall_factor);
            o.mu_stall_max    = read<real_t>(k, "mu_stall_max", o.mu_stall_max);
            o.mu_balance      = read<real_t>(k, "mu_balance", o.mu_balance);
            o.mu_balance_min  = read<real_t>(k, "mu_balance_min", o.mu_balance_min);
            o.pair_growth     = read<real_t>(k, "pair_growth", o.pair_growth);
            o.trust_radius    = read<real_t>(k, "trust_radius", o.trust_radius);
            o.trust_adaptive  = read<bool>(k, "trust_adaptive", o.trust_adaptive);
            o.check_intersections = read<bool>(k, "check_intersections", o.check_intersections);
            o.verbose         = read<int>(k, "verbose", o.verbose);

            const auto ahead = child(k, "lookahead");
            const auto mode  = read_string(ahead, "mode", o.lookahead_mode == ALSelfContactOptions::Lookahead::RELATIVE ? "relative" : "absolute");
            if (mode != "relative" && mode != "absolute") {
                fprintf(stderr, "Playground: contact.al_self.lookahead.mode is relative or absolute\n");
                return SFEM_FAILURE;
            }
            o.lookahead_mode = mode == "relative" ? ALSelfContactOptions::Lookahead::RELATIVE : ALSelfContactOptions::Lookahead::ABSOLUTE;
            o.lookahead      = read<real_t>(ahead, "factor", o.lookahead);

            const auto ccd  = child(k, "ccd");
            o.ccd_max_depth = read<int>(ccd, "max_depth", o.ccd_max_depth);
            o.ccd_tol       = read<real_t>(ccd, "tol", o.ccd_tol);
            o.ccd_face_face = read<bool>(ccd, "face_face", o.ccd_face_face);
            o.ccd_witness   = read<real_t>(ccd, "witness", o.ccd_witness);
            if (!(o.ccd_witness >= 0)) {
                fprintf(stderr, "Playground: contact.al_self.ccd.witness is a fraction of delta (>= 0)\n");
                return SFEM_FAILURE;
            }

            const auto pairs = read_string(k, "new_pairs", "earliest");
            if (pairs != "earliest" && pairs != "all") {
                fprintf(stderr, "Playground: contact.al_self.new_pairs is earliest or all\n");
                return SFEM_FAILURE;
            }
            o.all_impacts = pairs == "all";

            const auto ln   = child(k, "linear");
            const auto type = read_string(ln, "type", "auto");
            if (type == "auto") {
                o.linear = ALSelfContactOptions::Linear::AUTO;
            } else if (type == "cholmod") {
                o.linear = ALSelfContactOptions::Linear::CHOLMOD;
            } else if (type == "cg") {
                o.linear = ALSelfContactOptions::Linear::CG;
            } else {
                fprintf(stderr, "Playground: contact.al_self.linear.type is auto, cholmod or cg\n");
                return SFEM_FAILURE;
            }
            o.cg_min_dofs = read<ptrdiff_t>(ln, "cg_min_dofs", o.cg_min_dofs);
            o.rtol        = read<real_t>(ln, "rtol", o.rtol);
            o.atol        = read<real_t>(ln, "atol", o.atol);
            o.max_it      = read<int>(ln, "max_it", o.max_it);
            o.fused       = read<bool>(ln, "fused", o.fused);
            using S             = ALSelfContactOptions::Storage;
            const auto storage  = read_string(ln, "storage", "f64");
            if (storage == "f64") {
                o.storage = S::F64;
            } else if (storage == "f32") {
                o.storage = S::F32;
            } else if (storage == "qbsr16") {
                o.storage = S::QBSR16;
            } else if (storage == "qbsr8") {
                o.storage = S::QBSR8;
            } else if (storage == "qbsr32") {
                o.storage = S::QBSR32;
            } else {
                fprintf(stderr, "Playground: contact.al_self.linear.storage is f64, f32, qbsr16, qbsr8 or qbsr32\n");
                return SFEM_FAILURE;
            }
            if (o.storage != S::F64 && o.linear == ALSelfContactOptions::Linear::CHOLMOD) {
                fprintf(stderr, "Playground: contact.al_self.linear.storage is CG's; CHOLMOD factorises the tangent in double\n");
                return SFEM_FAILURE;
            }

            if (!(o.delta > 0) || !(o.tol > 0)) {
                fprintf(stderr, "Playground: contact.al_self needs the contact offset delta and the tolerance tol, both positive\n");
                return SFEM_FAILURE;
            }
            if (o.friction < 0 || !(o.ccd_fraction > 0 && o.ccd_fraction <= 1) || o.lookahead < 1 || o.max_outer < 1 || o.max_newton < 1) {
                fprintf(stderr, "Playground: contact.al_self: friction >= 0, 0 < ccd_fraction <= 1, lookahead.factor >= 1, max_outer and max_newton >= 1\n");
                return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

    }  // namespace

    int build_contact_al_self(const ContactBuild &build, ContactSetup *setup) {
        auto mesh = build.f->space()->mesh();
        if (build.regime != "dynamic" || !std::dynamic_pointer_cast<BDF2Scheme>(build.scheme)) {
            fprintf(stderr, "Playground: the al_self contact needs regime dynamic and dynamics.scheme bdf2 (max_order 1: backward Euler)\n");
            return SFEM_FAILURE;
        }
        if (build.consistent_mass) {
            fprintf(stderr, "Playground: the al_self contact needs dynamics.mass lumped\n");
            return SFEM_FAILURE;
        }
        if (mesh->comm()->size() > 1) {
            fprintf(stderr, "Playground: the al_self contact runs on one rank (the host or one GPU)\n");
            return SFEM_FAILURE;
        }
        if (has(build.node, "obstacle") || read_string(build.node, "nodes", "skin") != "skin") {
            fprintf(stderr, "Playground: the al_self contact is the skin's with itself: no contact.obstacle, contact.nodes skin\n");
            return SFEM_FAILURE;
        }

        ALSelfContactOptions options;
        if (read_options(child(build.node, "al_self"), options) != SFEM_SUCCESS) return SFEM_FAILURE;
        auto solver = ALSelfContactSolver::create(build.f, options);
        if (!solver) return SFEM_FAILURE;

        setup->solver = solver;
        setup->start  = [solver](const real_t *const u) { return solver->set_start(u); };
        setup->probe  = [solver]() -> std::shared_ptr<Probe> { return std::make_shared<ALSelfProbe>(solver); };
        setup->account = [solver](MemoryLedger &ledger) { solver->account(ledger); };
        return SFEM_SUCCESS;
    }

#else

    int build_contact_al_self(const ContactBuild &, ContactSetup *) {
        fprintf(stderr, "Playground: the al_self contact needs sccd (SFEM_ENABLE_SCCD)\n");
        return SFEM_FAILURE;
    }

#endif

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
